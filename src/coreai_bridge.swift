import CoreAI
import Dispatch
import Foundation

private func writeCString(_ message: String, to buffer: UnsafeMutablePointer<CChar>?, capacity: Int32) {
  guard let buffer, capacity > 0 else { return }
  let maxBytes = Int(capacity) - 1
  var utf8 = Array(message.utf8)
  if utf8.count > maxBytes {
    utf8 = Array(utf8.prefix(maxBytes))
  }
  for i in 0..<utf8.count {
    buffer[i] = CChar(bitPattern: utf8[i])
  }
  buffer[utf8.count] = 0
}

private func describeError(_ error: Error) -> String {
  let ns = error as NSError
  return "\(ns.domain)(\(ns.code)): \(ns.localizedDescription)"
}

private struct RawTensorSpec: Sendable {
  let name: String
  let scalarType: Int32
  let shape: [Int]
}

private struct RawTensorInput: @unchecked Sendable {
  let name: String
  let shape: [Int]
  let pointer: UnsafePointer<UInt16>
  let elementCount: Int
}

private final class SendableResultBox<T>: @unchecked Sendable {
  var result: Result<T, Error>?
}

private func runBlocking<T: Sendable>(_ work: @escaping @Sendable () async throws -> T) throws -> T {
  let semaphore = DispatchSemaphore(value: 0)
  let box = SendableResultBox<T>()
  Task.detached(priority: .userInitiated) {
    do {
      box.result = .success(try await work())
    } catch {
      box.result = .failure(error)
    }
    semaphore.signal()
  }
  semaphore.wait()
  guard let result = box.result else {
    throw NSError(domain: "GhostAneCoreAI", code: -1,
                  userInfo: [NSLocalizedDescriptionKey: "async Core AI task returned no result"])
  }
  return try result.get()
}

private func parseTensorSpec(at pointer: UnsafeRawPointer) -> RawTensorSpec {
  // Matches GhostaneCoreAiTensorSpec layout:
  //   offset 0:  const char *name (8 bytes)
  //   offset 8:  int32_t scalar_type (4 bytes)
  //   offset 12: int32_t rank (4 bytes)
  //   offset 16: int64_t shape[4] (32 bytes)
  //   total size: 48 bytes
  let namePtr = pointer.load(fromByteOffset: 0, as: UnsafePointer<CChar>?.self)
  let name = namePtr.map { String(cString: $0) } ?? ""
  let scalarType = pointer.load(fromByteOffset: 8, as: Int32.self)
  let rank = Int(pointer.load(fromByteOffset: 12, as: Int32.self))
  var shape: [Int] = []
  shape.reserveCapacity(max(0, min(rank, 4)))
  for i in 0..<max(0, min(rank, 4)) {
    let dim = pointer.load(fromByteOffset: 16 + i * 8, as: Int64.self)
    shape.append(Int(dim))
  }
  return RawTensorSpec(name: name, scalarType: scalarType, shape: shape)
}

private func parseTensorInput(at pointer: UnsafeRawPointer) -> RawTensorInput? {
  // Matches GhostaneCoreAiTensorInput layout:
  //   offset 0:  const char *name (8 bytes)
  //   offset 8:  int32_t rank (4 bytes)
  //   offset 12: padding (4 bytes)
  //   offset 16: int64_t shape[4] (32 bytes)
  //   offset 48: const uint16_t *f16_data (8 bytes)
  //   offset 56: size_t element_count (8 bytes)
  //   total size: 64 bytes
  guard let namePtr = pointer.load(fromByteOffset: 0, as: UnsafePointer<CChar>?.self),
        let dataPtr = pointer.load(fromByteOffset: 48, as: UnsafePointer<UInt16>?.self) else {
    return nil
  }
  let rank = Int(pointer.load(fromByteOffset: 8, as: Int32.self))
  var shape: [Int] = []
  shape.reserveCapacity(max(0, min(rank, 4)))
  for i in 0..<max(0, min(rank, 4)) {
    shape.append(Int(pointer.load(fromByteOffset: 16 + i * 8, as: Int64.self)))
  }
  let elementCount = pointer.load(fromByteOffset: 56, as: Int.self)
  return RawTensorInput(name: String(cString: namePtr), shape: shape, pointer: dataPtr, elementCount: elementCount)
}

@available(macOS 27.0, *)
private final class CoreAiFunctionHolder: @unchecked Sendable {
  let model: AIModel
  let function: InferenceFunction
  init(model: AIModel, function: InferenceFunction) {
    self.model = model
    self.function = function
  }
}

@available(macOS 27.0, *)
private func expectedScalarType(_ code: Int32) -> NDArray.ScalarType? {
  switch code {
  case 0: return .float16
  case 1: return .float32
  default: return nil
  }
}

@available(macOS 27.0, *)
private func validateDescriptor(_ descriptor: InferenceFunctionDescriptor,
                                expectedInputs: [RawTensorSpec],
                                expectedOutput: RawTensorSpec?) -> String? {
  if !expectedInputs.isEmpty {
    if descriptor.inputCount != expectedInputs.count {
      return "input count mismatch: got \(descriptor.inputCount), expected \(expectedInputs.count)"
    }
    for spec in expectedInputs {
      guard let wantedType = expectedScalarType(spec.scalarType) else {
        return "unsupported expected input scalar type for \(spec.name)"
      }
      guard let valueDesc = descriptor.inputDescriptor(of: spec.name) else {
        return "missing input descriptor '\(spec.name)'"
      }
      guard case .ndArray(let arrDesc) = valueDesc else {
        return "input '\(spec.name)' is not an ndArray"
      }
      if arrDesc.hasDynamicShape {
        return "input '\(spec.name)' unexpectedly has dynamic shape"
      }
      if arrDesc.scalarType != wantedType {
        return "input '\(spec.name)' scalar type mismatch: got \(arrDesc.scalarType), expected \(wantedType)"
      }
      if arrDesc.shape != spec.shape {
        return "input '\(spec.name)' shape mismatch: got \(arrDesc.shape), expected \(spec.shape)"
      }
    }
  }
  if let spec = expectedOutput {
    if descriptor.outputCount != 1 {
      return "output count mismatch: got \(descriptor.outputCount), expected 1"
    }
    guard let wantedType = expectedScalarType(spec.scalarType) else {
      return "unsupported expected output scalar type for \(spec.name)"
    }
    guard let valueDesc = descriptor.outputDescriptor(of: spec.name) else {
      return "missing output descriptor '\(spec.name)'"
    }
    guard case .ndArray(let arrDesc) = valueDesc else {
      return "output '\(spec.name)' is not an ndArray"
    }
    if arrDesc.hasDynamicShape {
      return "output '\(spec.name)' unexpectedly has dynamic shape"
    }
    if arrDesc.scalarType != wantedType {
      return "output '\(spec.name)' scalar type mismatch: got \(arrDesc.scalarType), expected \(wantedType)"
    }
    if arrDesc.shape != spec.shape {
      return "output '\(spec.name)' shape mismatch: got \(arrDesc.shape), expected \(spec.shape)"
    }
  }
  return nil
}

@available(macOS 27.0, *)
private func neuralEngineOptions() -> SpecializationOptions {
  return SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
}

@_cdecl("ghostane_coreai_is_supported")
public func ghostane_coreai_is_supported() -> Int32 {
  if #available(macOS 27.0, *) {
    return 1
  }
  return 0
}

@_cdecl("ghostane_coreai_device_arch")
public func ghostane_coreai_device_arch(_ outBuf: UnsafeMutablePointer<CChar>?, _ outCap: Int32) -> Int32 {
  if #available(macOS 27.0, *) {
    let arch = AIModel.deviceArchitectureName
    writeCString(arch, to: outBuf, capacity: outCap)
    return 0
  }
  writeCString("", to: outBuf, capacity: outCap)
  return 3
}

@_cdecl("ghostane_coreai_probe_and_load")
public func ghostane_coreai_probe_and_load(_ aimodelPath: UnsafePointer<CChar>?,
                                           _ functionName: UnsafePointer<CChar>?,
                                           _ expectedInputsPtr: UnsafeRawPointer?,
                                           _ expectedInputCount: Int32,
                                           _ expectedOutputPtr: UnsafeRawPointer?,
                                           _ outHandle: UnsafeMutablePointer<UnsafeMutableRawPointer?>?,
                                           _ errBuf: UnsafeMutablePointer<CChar>?,
                                           _ errCap: Int32) -> Int32 {
  guard #available(macOS 27.0, *) else {
    writeCString("Core AI requires macOS 27 or later", to: errBuf, capacity: errCap)
    return 3
  }
  guard let aimodelPath, let functionName else {
    writeCString("null aimodelPath or functionName", to: errBuf, capacity: errCap)
    return -1
  }
  let url = URL(fileURLWithPath: String(cString: aimodelPath))
  let fnName = String(cString: functionName)
  var expectedInputs: [RawTensorSpec] = []
  if let base = expectedInputsPtr, expectedInputCount > 0 {
    expectedInputs.reserveCapacity(Int(expectedInputCount))
    for i in 0..<Int(expectedInputCount) {
      expectedInputs.append(parseTensorSpec(at: base.advanced(by: i * 48)))
    }
  }
  let expectedOutput = expectedOutputPtr.map { parseTensorSpec(at: $0) }
  let options = neuralEngineOptions()
  let model: AIModel?
  do {
    model = try AIModelCache.default.model(for: url, options: options)
  } catch {
    writeCString("AIModelCache lookup failed: \(describeError(error))", to: errBuf, capacity: errCap)
    return -1
  }
  guard let model else {
    writeCString("AIModelCache miss", to: errBuf, capacity: errCap)
    return 1
  }
  let loadedFunction: InferenceFunction?
  do {
    loadedFunction = try model.loadFunction(named: fnName)
  } catch {
    writeCString("loadFunction('\(fnName)') failed: \(describeError(error))", to: errBuf, capacity: errCap)
    return 2
  }
  guard let loadedFunction else {
    writeCString("loadFunction('\(fnName)') returned nil", to: errBuf, capacity: errCap)
    return 2
  }
  if let mismatch = validateDescriptor(loadedFunction.descriptor,
                                       expectedInputs: expectedInputs,
                                       expectedOutput: expectedOutput) {
    writeCString("Core AI descriptor mismatch: \(mismatch)", to: errBuf, capacity: errCap)
    return 2
  }
  if let outHandle {
    let holder = CoreAiFunctionHolder(model: model, function: loadedFunction)
    outHandle.pointee = Unmanaged.passRetained(holder).toOpaque()
  }
  return 0
}

@_cdecl("ghostane_coreai_specialize_and_load")
public func ghostane_coreai_specialize_and_load(_ aimodelPath: UnsafePointer<CChar>?,
                                                _ functionName: UnsafePointer<CChar>?,
                                                _ expectedInputsPtr: UnsafeRawPointer?,
                                                _ expectedInputCount: Int32,
                                                _ expectedOutputPtr: UnsafeRawPointer?,
                                                _ outHandle: UnsafeMutablePointer<UnsafeMutableRawPointer?>?,
                                                _ outCompileMs: UnsafeMutablePointer<Int64>?,
                                                _ errBuf: UnsafeMutablePointer<CChar>?,
                                                _ errCap: Int32) -> Int32 {
  guard #available(macOS 27.0, *) else {
    writeCString("Core AI requires macOS 27 or later", to: errBuf, capacity: errCap)
    return 3
  }
  guard let aimodelPath, let functionName else {
    writeCString("null aimodelPath or functionName", to: errBuf, capacity: errCap)
    return -1
  }
  let url = URL(fileURLWithPath: String(cString: aimodelPath))
  let fnName = String(cString: functionName)
  var expectedInputs: [RawTensorSpec] = []
  if let base = expectedInputsPtr, expectedInputCount > 0 {
    expectedInputs.reserveCapacity(Int(expectedInputCount))
    for i in 0..<Int(expectedInputCount) {
      expectedInputs.append(parseTensorSpec(at: base.advanced(by: i * 48)))
    }
  }
  let expectedOutput = expectedOutputPtr.map { parseTensorSpec(at: $0) }
  let started = DispatchTime.now().uptimeNanoseconds
  let model: AIModel
  do {
    model = try runBlocking {
      try await AIModel.specialize(contentsOf: url,
                                   options: neuralEngineOptions(),
                                   cache: .default,
                                   cachePolicy: .persistent)
    }
  } catch {
    writeCString("AIModel.specialize failed: \(describeError(error))", to: errBuf, capacity: errCap)
    return -1
  }
  let compileMs = Int64((DispatchTime.now().uptimeNanoseconds - started) / 1_000_000)
  if let outCompileMs {
    outCompileMs.pointee = compileMs
  }
  let loadedFunction: InferenceFunction?
  do {
    loadedFunction = try model.loadFunction(named: fnName)
  } catch {
    writeCString("loadFunction('\(fnName)') failed after specialize: \(describeError(error))", to: errBuf, capacity: errCap)
    return -1
  }
  guard let loadedFunction else {
    writeCString("loadFunction('\(fnName)') returned nil after specialize", to: errBuf, capacity: errCap)
    return -1
  }
  if let mismatch = validateDescriptor(loadedFunction.descriptor,
                                       expectedInputs: expectedInputs,
                                       expectedOutput: expectedOutput) {
    writeCString("Core AI descriptor mismatch after specialize: \(mismatch)", to: errBuf, capacity: errCap)
    return -1
  }
  if let outHandle {
    let holder = CoreAiFunctionHolder(model: model, function: loadedFunction)
    outHandle.pointee = Unmanaged.passRetained(holder).toOpaque()
  }
  return 0
}

@_cdecl("ghostane_coreai_delete_entries")
public func ghostane_coreai_delete_entries(_ aimodelPath: UnsafePointer<CChar>?,
                                           _ errBuf: UnsafeMutablePointer<CChar>?,
                                           _ errCap: Int32) -> Int32 {
  guard #available(macOS 27.0, *) else {
    writeCString("Core AI requires macOS 27 or later", to: errBuf, capacity: errCap)
    return 3
  }
  guard let aimodelPath else {
    writeCString("null aimodelPath", to: errBuf, capacity: errCap)
    return -1
  }
  let url = URL(fileURLWithPath: String(cString: aimodelPath))
  do {
    try AIModelCache.default.deleteEntries(for: url)
    return 0
  } catch {
    let ns = error as NSError
    // Ignore missing entry errors when cleaning up or rebuilding.
    if ns.domain == NSCocoaErrorDomain && (ns.code == NSFileNoSuchFileError || ns.code == NSFileReadNoSuchFileError) {
      return 0
    }
    writeCString("AIModelCache.deleteEntries failed: \(describeError(error))", to: errBuf, capacity: errCap)
    return -1
  }
}

@_cdecl("ghostane_coreai_run_f16_to_f32")
public func ghostane_coreai_run_f16_to_f32(_ handle: UnsafeMutableRawPointer?,
                                           _ inputsPtr: UnsafeRawPointer?,
                                           _ inputCount: Int32,
                                           _ outputNamePtr: UnsafePointer<CChar>?,
                                           _ expectedTotalOutputCount: Int,
                                           _ outData: UnsafeMutablePointer<Float>?,
                                           _ outCount: Int,
                                           _ errBuf: UnsafeMutablePointer<CChar>?,
                                           _ errCap: Int32) -> Int32 {
  guard #available(macOS 27.0, *) else {
    writeCString("Core AI requires macOS 27 or later", to: errBuf, capacity: errCap)
    return 3
  }
  guard let handle, let inputsPtr, let outputNamePtr, let outData, inputCount > 0, outCount > 0 else {
    writeCString("invalid Core AI inference arguments", to: errBuf, capacity: errCap)
    return -1
  }
  let holder = Unmanaged<CoreAiFunctionHolder>.fromOpaque(handle).takeUnretainedValue()
  let outputName = String(cString: outputNamePtr)
  var inputDict: [String: NDArray] = [:]
  inputDict.reserveCapacity(Int(inputCount))
  for i in 0..<Int(inputCount) {
    guard let raw = parseTensorInput(at: inputsPtr.advanced(by: i * 64)) else {
      writeCString("invalid tensor input entry at index \(i)", to: errBuf, capacity: errCap)
      return -1
    }
    let buffer = UnsafeRawBufferPointer(start: raw.pointer, count: raw.elementCount * 2)
    let f16Buffer = buffer.bindMemory(to: Float16.self)
    inputDict[raw.name] = NDArray(scalars: f16Buffer, shape: raw.shape)
  }
  let inputs = inputDict
  do {
    let values: [Float] = try runBlocking {
      var outputs = try await holder.function.run(inputs: inputs)
      guard let value = outputs.remove(outputName), let array = value.ndArray else {
        throw NSError(domain: "GhostAneCoreAI", code: 4,
                      userInfo: [NSLocalizedDescriptionKey: "Core AI output '\(outputName)' missing or not an ndArray"])
      }
      guard let span = array.view(as: Float.self).contiguousElements else {
        throw NSError(domain: "GhostAneCoreAI", code: 5,
                      userInfo: [NSLocalizedDescriptionKey: "Core AI output '\(outputName)' is not contiguous Float32"])
      }
      if span.count != expectedTotalOutputCount || span.count < outCount {
        throw NSError(domain: "GhostAneCoreAI", code: 6,
                      userInfo: [NSLocalizedDescriptionKey: "Core AI output '\(outputName)' count mismatch: got \(span.count), expected \(expectedTotalOutputCount)"])
      }
      var copied = [Float]()
      copied.reserveCapacity(outCount)
      for j in 0..<outCount {
        copied.append(span[j])
      }
      return copied
    }
    for j in 0..<outCount {
      outData[j] = values[j]
    }
    return 0
  } catch {
    writeCString("Core AI run failed: \(describeError(error))", to: errBuf, capacity: errCap)
    return -1
  }
}

@_cdecl("ghostane_coreai_release")
public func ghostane_coreai_release(_ handle: UnsafeMutableRawPointer?) {
  guard #available(macOS 27.0, *), let handle else { return }
  Unmanaged<CoreAiFunctionHolder>.fromOpaque(handle).release()
}
