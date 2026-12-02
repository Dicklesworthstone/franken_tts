import Foundation
import XCTest
@testable import FrankenTTS

final class ModelStoreTests: XCTestCase {
    func testEngineLifecycleFenceRejectsDelayedOlderUnload() {
        var fence = EngineLifecycleFence()

        XCTAssertTrue(fence.accept(1))
        XCTAssertTrue(fence.accept(2))
        XCTAssertFalse(fence.accept(1))
        XCTAssertEqual(fence.latestToken, 2)
    }

    func testWarmRetentionFenceRejectsEvictionAfterForegroundReturn() {
        var fence = EngineWarmRetentionFence()

        let firstBackground = fence.enterBackground()
        XCTAssertTrue(fence.permitsEviction(token: firstBackground))

        fence.enterForeground()
        XCTAssertFalse(fence.permitsEviction(token: firstBackground))

        let secondBackground = fence.enterBackground()
        XCTAssertFalse(fence.permitsEviction(token: firstBackground))
        XCTAssertTrue(fence.permitsEviction(token: secondBackground))

        fence.invalidateEvictionToken()
        XCTAssertFalse(fence.permitsEviction(token: secondBackground))
    }

    @MainActor
    func testMemoryPressureEvictionWaitsForActiveSynthesisThenDrains() {
        let model = LabModel()
        model.isEngineWarm = true
        model.isSynthesizing = true

        model.unloadEngineForMemoryPressure()
        XCTAssertTrue(model.isEngineWarm)

        model.isSynthesizing = false
        model.drainPendingEngineUnloadIfIdle()
        XCTAssertFalse(model.isEngineWarm)
    }

    @MainActor
    func testInstallFinishingInBackgroundOnlyWarmsAfterForegroundReturn() {
        let model = LabModel()
        model.prepareForBackground()
        model.store.phase = .ready
        model.warmEngineIfPossible()
        XCTAssertFalse(model.isLoadingModel)

        model.prepareForForeground()
        model.warmEngineIfPossible()
        XCTAssertTrue(model.isLoadingModel)
        model.unloadEngineForMemoryPressure()
        XCTAssertFalse(model.isLoadingModel)
    }

    @MainActor
    func testMemoryPressureCancelsSpeculativeWarmAndPreventsImmediateRetry() {
        let model = LabModel()
        model.store.phase = .ready
        model.warmEngineIfPossible()
        XCTAssertTrue(model.isLoadingModel)

        model.unloadEngineForMemoryPressure()
        XCTAssertFalse(model.isLoadingModel)
        model.warmEngineIfPossible()
        XCTAssertFalse(model.isLoadingModel)
        XCTAssertTrue(model.canSynthesizeFromCommand)
    }

    @MainActor
    func testSynthesisClaimsTheWarmupAndCanCancelBeforeItStarts() async throws {
        let model = LabModel()
        model.text = "A quiet room."
        model.store.phase = .ready
        model.warmEngineIfPossible()
        XCTAssertTrue(model.isLoadingModel)
        XCTAssertTrue(model.canSynthesizeFromCommand)

        model.synthesize()
        XCTAssertTrue(model.isSynthesizing)
        XCTAssertFalse(model.canSynthesizeFromCommand)
        model.unloadEngineForMemoryPressure()
        XCTAssertTrue(model.isLoadingModel)

        // All calls above run in one main-actor turn, so cancellation happens
        // before the native load starts and the test needs no model weights.
        model.cancelSynthesis()
        let clock = ContinuousClock()
        let deadline = clock.now + .seconds(3)
        while model.isSynthesizing && clock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertFalse(model.isSynthesizing)
        XCTAssertFalse(model.isLoadingModel)
        XCTAssertFalse(model.isEngineWarm)
        XCTAssertNil(model.lastError)
        XCTAssertNil(model.lastAudio)
    }

    @MainActor
    func testBriefBackgroundIntervalKeepsWarmEngineMarker() async throws {
        let model = LabModel(backgroundRetentionDuration: .milliseconds(10))
        model.isEngineWarm = true

        model.prepareForBackground()
        model.prepareForForeground()
        try await Task.sleep(for: .milliseconds(50))

        XCTAssertTrue(model.isEngineWarm)
    }

    @MainActor
    func testBackgroundGraceExpiryUnloadsWarmEngineMarker() async throws {
        let model = LabModel(backgroundRetentionDuration: .milliseconds(10))
        model.isEngineWarm = true

        model.prepareForBackground()
        try await Task.sleep(for: .milliseconds(250))

        XCTAssertFalse(model.isEngineWarm)
    }

    @MainActor
    func testModelClearIsBlockedWhileVoiceWorkOwnsTheEngine() {
        let model = LabModel()
        XCTAssertTrue(model.canClearModel)

        model.isSynthesizing = true
        XCTAssertFalse(model.canClearModel)
        model.isSynthesizing = false

        model.isComparingVoices = true
        XCTAssertFalse(model.canClearModel)
        model.isComparingVoices = false

        model.isEnrolling = true
        XCTAssertFalse(model.canClearModel)
        model.isEnrolling = false

        model.isClearingModel = true
        XCTAssertFalse(model.canClearModel)
    }

    @MainActor
    func testFinishedAudioKeepsItsProducingVoiceLabelAfterSelectionChanges() {
        let model = LabModel()
        model.selectedVoice = "matt"
        model.lastAudioVoiceLabel = model.currentVoiceLabel

        model.selectedVoice = "james"

        XCTAssertEqual(model.currentVoiceLabel, "James")
        XCTAssertEqual(model.lastAudioExportVoiceLabel, "Matt")
    }

    func testFttsqHeaderRejectsAnExactSizeZeroFilledFile() async throws {
        let file = ModelFile(
            asset: "fixture.fttsq",
            relativePath: "fixture.fttsq",
            bytes: 32,
            sha256: "unused"
        )
        let url = temporaryURL(extension: "fttsq")
        defer { try? FileManager.default.removeItem(at: url) }
        try Data(repeating: 0, count: Int(file.bytes)).write(to: url)

        let valid = try await ModelStore.hasValidContainerHeader(file: file, at: url)

        XCTAssertFalse(valid)
    }

    func testFttsqHeaderAcceptsCanonicalDirectory() async throws {
        let contents = try fttsqFixture()
        let file = ModelFile(
            asset: "fixture.fttsq",
            relativePath: "fixture.fttsq",
            bytes: Int64(contents.count),
            sha256: "unused"
        )
        let url = temporaryURL(extension: "fttsq")
        defer { try? FileManager.default.removeItem(at: url) }
        try contents.write(to: url)

        let valid = try await ModelStore.hasValidContainerHeader(file: file, at: url)

        XCTAssertTrue(valid)
    }

    func testFttsqHeaderRejectsMagicFollowedByMalformedDirectoryJSON() async throws {
        var contents = Data("FTTSQ\0\0\0".utf8)
        appendLittleEndian(UInt32(1), to: &contents)
        appendLittleEndian(UInt64(4), to: &contents)
        contents.append(Data("nope".utf8))
        contents.append(Data(repeating: 0, count: 4_096 - contents.count))
        let file = ModelFile(
            asset: "fixture.fttsq",
            relativePath: "fixture.fttsq",
            bytes: Int64(contents.count),
            sha256: "unused"
        )
        let url = temporaryURL(extension: "fttsq")
        defer { try? FileManager.default.removeItem(at: url) }
        try contents.write(to: url)

        let valid = try await ModelStore.hasValidContainerHeader(file: file, at: url)

        XCTAssertFalse(valid)
    }

    func testSafetensorsHeaderRequiresAJsonTensorDirectory() async throws {
        let validURL = temporaryURL(extension: "safetensors")
        let invalidURL = temporaryURL(extension: "safetensors")
        defer {
            try? FileManager.default.removeItem(at: validURL)
            try? FileManager.default.removeItem(at: invalidURL)
        }
        let validData = safetensorsFixture(
            header: "{\"voice.weight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}"
        )
        let invalidData = safetensorsFixture(header: "{\"voice.weight\":{}}")
        try validData.write(to: validURL)
        try invalidData.write(to: invalidURL)
        let validFile = ModelFile(
            asset: "fixture.safetensors",
            relativePath: "fixture.safetensors",
            bytes: Int64(validData.count),
            sha256: "unused"
        )
        let invalidFile = ModelFile(
            asset: "fixture.safetensors",
            relativePath: "fixture.safetensors",
            bytes: Int64(invalidData.count),
            sha256: "unused"
        )

        let valid = try await ModelStore.hasValidContainerHeader(file: validFile, at: validURL)
        let invalid = try await ModelStore.hasValidContainerHeader(file: invalidFile, at: invalidURL)

        XCTAssertTrue(valid)
        XCTAssertFalse(invalid)
    }

    func testSafetensorsHeaderRejectsGapsOverlapsAndTrailingPayload() async throws {
        let headers = [
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[8,12]}}",
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}",
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
        ]
        for header in headers {
            let data = safetensorsFixture(header: header)
            let url = temporaryURL(extension: "safetensors")
            defer { try? FileManager.default.removeItem(at: url) }
            try data.write(to: url)
            let file = ModelFile(
                asset: "fixture.safetensors",
                relativePath: "fixture.safetensors",
                bytes: Int64(data.count),
                sha256: "unused"
            )

            let valid = try await ModelStore.hasValidContainerHeader(file: file, at: url)
            XCTAssertFalse(valid)
        }
    }

    func testSafetensorsHeaderAcceptsAZeroSizedTensorAtTheNextTensorStart() async throws {
        let data = safetensorsFixture(
            header: "{\"empty\":{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[0,0]},\"weight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}"
        )
        let url = temporaryURL(extension: "safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try data.write(to: url)
        let file = ModelFile(
            asset: "fixture.safetensors",
            relativePath: "fixture.safetensors",
            bytes: Int64(data.count),
            sha256: "unused"
        )

        let valid = try await ModelStore.hasValidContainerHeader(file: file, at: url)
        XCTAssertTrue(valid)
    }

    @MainActor
    func testResumeAcceptsACompleteVerifiedResponseAfterEarlierRanges() async throws {
        let directory = temporaryURL(extension: "model")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = ModelStore(modelDirectory: directory)
        let destination = directory.appendingPathComponent("model.bin")
        let temporary = directory.appendingPathComponent("received")
        let file = ModelFile(
            asset: "model.bin", relativePath: "model.bin", bytes: 3,
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        let origin = URL(string: "https://example.invalid/model.bin")!
        let partial = HTTPURLResponse(url: origin, statusCode: 206, httpVersion: nil,
                                      headerFields: ["Content-Range": "bytes 1-1/3"])!
        let full = HTTPURLResponse(url: origin, statusCode: 200, httpVersion: nil,
                                   headerFields: nil)!
        try Data("a".utf8).write(to: destination)
        try Data("b".utf8).write(to: temporary)
        let first = try await store.commitDownload(
            partial, from: temporary, file: file, to: destination, requested: 1...1
        ) {}
        XCTAssertEqual(first, .appendedRange)
        XCTAssertEqual(try Data(contentsOf: destination), Data("ab".utf8))

        // Resuming the last byte can return the whole asset if the CDN ignores Range.
        try Data("abc".utf8).write(to: temporary)
        let second = try await store.commitDownload(
            full, from: temporary, file: file, to: destination, requested: 2...2
        ) {}
        XCTAssertEqual(second, .verifiedFile)
        XCTAssertEqual(try Data(contentsOf: destination), Data("abc".utf8))
    }

    @MainActor
    func testResumePreservesPrefixOnWrongSizeWrongDigestAndLostOwnership() async throws {
        let directory = temporaryURL(extension: "model")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = ModelStore(modelDirectory: directory)
        let destination = directory.appendingPathComponent("model.bin")
        let temporary = directory.appendingPathComponent("received")
        let file = ModelFile(
            asset: "model.bin", relativePath: "model.bin", bytes: 3,
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        let full = HTTPURLResponse(url: URL(string: "https://example.invalid/model.bin")!,
                                   statusCode: 200, httpVersion: nil, headerFields: nil)!
        try Data("a".utf8).write(to: destination)
        for body in ["ab", "bad", "abc"] {
            try Data(body.utf8).write(to: temporary)
            var checks = 0
            do {
                _ = try await store.commitDownload(
                    full, from: temporary, file: file, to: destination, requested: 1...1
                ) {
                    checks += 1
                    if body == "abc", checks == 2 { throw CancellationError() }
                }
                XCTFail("Unexpectedly accepted \(body)")
            } catch {
                if body == "abc" {
                    XCTAssertTrue(error is CancellationError)
                    XCTAssertEqual(checks, 2, "owner must be checked again after hashing")
                } else {
                    XCTAssertEqual(checks, 1)
                }
            }
            XCTAssertEqual(try Data(contentsOf: destination), Data("a".utf8))
        }
    }

    private func fttsqFixture() throws -> Data {
        let payloadOffset = 2_048
        let fileLength = 4_096
        let directory: [String: Any] = [
            "format_version": 1,
            "model_family": "fixture",
            "source_sha256": String(repeating: "a", count: 64),
            "license_notice": "fixture notice",
            "sections": [[
                "name": "weights",
                "access_class": "METADATA",
                "offset": payloadOffset,
                "length": 4,
                "sha256": String(repeating: "0", count: 64),
            ]],
            "tensors": [[
                "name": "voice.weight",
                "section": "weights",
                "dtype": "f32",
                "shape": [1],
                "offset": 0,
                "length": 4,
            ]],
        ]
        let directoryData = try JSONSerialization.data(
            withJSONObject: directory,
            options: [.sortedKeys]
        )
        XCTAssertLessThan(20 + directoryData.count, payloadOffset)
        var data = Data("FTTSQ\0\0\0".utf8)
        appendLittleEndian(UInt32(1), to: &data)
        appendLittleEndian(UInt64(directoryData.count), to: &data)
        data.append(directoryData)
        data.append(Data(repeating: 0, count: payloadOffset - data.count))
        data.append(Data(repeating: 0, count: 4))
        data.append(Data(repeating: 0, count: fileLength - data.count))
        return data
    }

    private func appendLittleEndian<T: FixedWidthInteger>(_ value: T, to data: inout Data) {
        var littleEndian = value.littleEndian
        withUnsafeBytes(of: &littleEndian) { data.append(contentsOf: $0) }
    }

    private func safetensorsFixture(header: String) -> Data {
        let headerData = Data(header.utf8)
        var length = UInt64(headerData.count).littleEndian
        var data = withUnsafeBytes(of: &length) { Data($0) }
        data.append(headerData)
        data.append(Data(repeating: 0, count: 16))
        return data
    }

    private func temporaryURL(extension pathExtension: String) -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("frankentts-model-test-\(UUID().uuidString)")
            .appendingPathExtension(pathExtension)
    }
}
