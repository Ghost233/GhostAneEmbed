import CoreAI
import Foundation

@main struct Probe {
  static func main() async {
    do {
      let source = URL(fileURLWithPath: CommandLine.arguments[1])
      let start = Date()
      func mark(_ s: String) {
        FileHandle.standardError.write(Data("\(s) \(Date().timeIntervalSince(start)) s\n".utf8))
      }
      let options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
      if CommandLine.arguments.contains("--delete-experiment") {
        try AIModelCache.default.deleteEntry(for: source, options: options)
        return
      }
      let model: AIModel
      if let hit = try AIModelCache.default.model(for: source, options: options) {
        model = hit
        mark("HIT")
      } else {
        mark("MISS")
        if CommandLine.arguments.contains("--hit-only") { exit(2) }
        model = try await AIModel.specialize(
          contentsOf: source, options: options, cachePolicy: .persistent)
        mark("specialized")
      }
      guard let f = try model.loadFunction(named: "main") else { exit(3) }
      mark("loaded")
      if CommandLine.arguments.contains("--load-only") { return }
      let dims = [
        "inputs_embeds": [1, 8192, 512], "band_bias": [1, 1, 8192, 1536],
        "key_bias": [1, 1, 1, 8192], "pool": [1, 8192],
      ]
      for n in [8192, 6201] {
        var inputs = [String: NDArray]()
        for (name, shape) in dims {
          let data = try Data(contentsOf: URL(fileURLWithPath: "\(n)-\(name).bin"))
          inputs[name] = data.withUnsafeBytes { bytes in
            NDArray(scalars: bytes.bindMemory(to: Float16.self), shape: shape)
          }
        }
        for i in 0..<2 {
          let tick = Date()
          var out = try await f.run(inputs: inputs)
          guard let value = out.remove("embedding"), let vector = value.ndArray else { exit(4) }
          guard let elements = vector.view(as: Float.self).contiguousElements, elements.count == 768
          else { exit(5) }
          var result = [Float]()
          for j in 0..<768 { result.append(elements[j]) }
          print(n, i, Date().timeIntervalSince(tick))
          try result.withUnsafeBytes {
            try Data($0).write(to: URL(fileURLWithPath: "ai-\(n)-\(i).bin"))
          }
        }
      }
    } catch {
      print(error as NSError)
      exit(1)
    }
  }
}
