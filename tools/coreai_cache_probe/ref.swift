import CoreML
import Foundation

let config = MLModelConfiguration()
config.computeUnits = .cpuAndNeuralEngine
config.functionName = "winl8192_b512"
let model = try MLModel(
  contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]), configuration: config)
let dims = [
  "inputs_embeds": [1, 8192, 512], "band_bias": [1, 1, 8192, 1536], "key_bias": [1, 1, 1, 8192],
  "pool": [1, 8192],
]
for n in [8192, 6201] {
  var inputs = [String: MLMultiArray]()
  for (name, shape) in dims {
    let array = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
    let data = try Data(contentsOf: URL(fileURLWithPath: "\(n)-\(name).bin"))
    precondition(array.count * 2 == data.count)
    _ = array.withUnsafeMutableBytes { buf, _ in data.copyBytes(to: buf) }
    inputs[name] = array
  }
  let x = try MLDictionaryFeatureProvider(dictionary: inputs)
  for i in 0..<2 {
    let tick = Date()
    let out = try model.prediction(from: x).featureValue(for: "embedding")!.multiArrayValue!
    let result = (0..<768).map { out[$0].floatValue }
    print(n, i, Date().timeIntervalSince(tick))
    try result.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: "ref-\(n)-\(i).bin")) }
  }
}
