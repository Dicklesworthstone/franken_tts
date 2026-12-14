import Foundation
import XCTest
@testable import FrankenTTS

final class SynthesisProfileTests: XCTestCase {
    private final class CancellationProbe: EngineCancellationTarget {
        var requests = 0
        func requestCancellation() { requests += 1 }
    }

    private final class LoadProgressProbe: @unchecked Sendable {
        private let lock = NSLock()
        private var recorded: [EngineProgress] = []

        func append(_ event: EngineProgress) {
            lock.lock()
            recorded.append(event)
            lock.unlock()
        }

        var events: [EngineProgress] {
            lock.lock()
            defer { lock.unlock() }
            return recorded
        }
    }

    private func loadFixture() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ftts-open-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(
            at: directory.appendingPathComponent("speech_tokenizer", isDirectory: true),
            withIntermediateDirectories: true)
        for file in [
            "model.safetensors", "speech_tokenizer/model.safetensors",
            "vocab.json", "merges.txt", "tokenizer_config.json",
        ] {
            // Resolvable bundle, deliberately invalid weights: these tests require
            // no downloaded model and must stop before hydration starts.
            try Data("not a model".utf8).write(to: directory.appendingPathComponent(file))
        }
        return directory
    }

    func testModelLoadRefusesCancelledTaskBeforeBundleAccess() async {
        let engine = Engine()
        let progress = LoadProgressProbe()
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            do {
                try await engine.load(
                    modelDirectory: URL(fileURLWithPath: "/no-model-required"),
                    lifecycleToken: 1,
                    onProgress: { progress.append($0) })
                XCTFail("cancelled loading must not publish an engine")
            } catch EngineError.cancelled {
                // A queued load is refused before native code reads the bundle.
            } catch {
                XCTFail("expected cancellation before bundle access, received \(error)")
            }
        }
        await task.value
        XCTAssertTrue(progress.events.isEmpty)
        let loaded = await engine.isLoaded
        XCTAssertFalse(loaded)
    }

    func testTaskCancellationDuringNativeLoadStopsBeforeTheNextStage() async throws {
        let directory = try loadFixture()
        defer { try? FileManager.default.removeItem(at: directory) }
        let engine = Engine()
        let progress = LoadProgressProbe()
        let task = Task {
            do {
                try await engine.load(modelDirectory: directory, lifecycleToken: 1) { event in
                    progress.append(event)
                    if event.kind == .stageStarted, event.stage == .modelBundle {
                        // Exercise Task.cancel alone, without the UI's explicit
                        // cancelCurrentWork signal. Native open is still on-stack.
                        withUnsafeCurrentTask { $0?.cancel() }
                    }
                }
                XCTFail("cancelled loading must not publish an engine")
            } catch EngineError.cancelled {
                // The task handler reaches the operation-owned native token.
            } catch {
                XCTFail("expected cancellation during bundle discovery, received \(error)")
            }
        }
        await task.value
        XCTAssertEqual(progress.events.map(\.stage), [.modelBundle])
        XCTAssertEqual(progress.events.map(\.kind), [.stageStarted])
        let loaded = await engine.isLoaded
        XCTAssertFalse(loaded)
    }

    func testStopDuringNativeLoadLeavesNoEngineAndDoesNotCancelTheNextLoad() async throws {
        let directory = try loadFixture()
        defer { try? FileManager.default.removeItem(at: directory) }
        let engine = Engine()
        let progress = LoadProgressProbe()
        do {
            try await engine.load(modelDirectory: directory, lifecycleToken: 1) { event in
                progress.append(event)
                if event.kind == .stageStarted, event.stage == .modelWeights {
                    engine.cancelCurrentWork()
                }
            }
            XCTFail("stopped loading must not publish an engine")
        } catch EngineError.cancelled {
            // Cancellation occurs after discovery but before invalid weights are read.
        } catch {
            XCTFail("expected cancellation before hydration, received \(error)")
        }
        XCTAssertEqual(progress.events.map(\.stage), [.modelBundle, .modelBundle, .modelWeights])
        let loaded = await engine.isLoaded
        XCTAssertFalse(loaded)
        do {
            try await engine.load(modelDirectory: directory, lifecycleToken: 2)
            XCTFail("invalid fixture weights must fail ordinary loading")
        } catch EngineError.cancelled {
            XCTFail("a new load must own a fresh cancellation token")
        } catch EngineError.native {
            // The fresh operation reaches the malformed fixture's normal load error.
        } catch {
            XCTFail("expected the native fixture error, received \(error)")
        }
        let loadedAfterRetry = await engine.isLoaded
        XCTAssertFalse(loadedAfterRetry)
    }

    func testStopBeforeNativeCallbackRegistrationRefusesQueuedWork() async {
        let controller = EngineCancellationController()
        let queued = Task {
            let probe = CancellationProbe()
            withUnsafeCurrentTask { $0?.cancel() }
            controller.cancel() // No callback has registered yet.
            XCTAssertThrowsError(try controller.begin(probe)) { error in
                guard case EngineError.cancelled = error else {
                    return XCTFail("Expected native cancellation; received \(error)")
                }
            }
            controller.cancel()
            XCTAssertEqual(probe.requests, 0)
        }
        await queued.value
    }

    func testStopAfterRegistrationReachesOnlyTheActiveOperation() throws {
        let controller = EngineCancellationController()
        let first = CancellationProbe()
        try controller.begin(first)
        controller.cancel()
        controller.end(first)
        let next = CancellationProbe()
        try controller.begin(next)
        XCTAssertEqual(next.requests, 0)
        controller.cancel()
        controller.end(next)
        controller.cancel()
        XCTAssertEqual(first.requests, 1)
        XCTAssertEqual(next.requests, 1)
    }

    func testQuickEnrollmentRefusesCancelledTaskBeforeAccessingAnEngine() async {
        let engine = Engine()
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            do {
                _ = try await engine.enroll(pcm: [])
                XCTFail("cancelled enrollment must not start")
            } catch EngineError.cancelled {
                // Cancellation outranks the unloaded engine and empty recording.
            } catch {
                XCTFail("expected cancellation before model access, received \(error)")
            }
        }
        await task.value
        let loaded = await engine.isLoaded
        XCTAssertFalse(loaded)
    }

    func testQuickPackEnrollmentRefusesCancelledTaskBeforeConsentAudioOrEngineWork() async {
        let engine = Engine()
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            do {
                _ = try await engine.enrollQuick(pcm: [], consentAttested: false)
                XCTFail("cancelled enrollment must not create a voice artifact")
            } catch EngineError.cancelled {
                // The queued operation owns neither an engine nor an artifact.
            } catch {
                XCTFail("expected cancellation before model access, received \(error)")
            }
        }
        await task.value
        let loaded = await engine.isLoaded
        XCTAssertFalse(loaded)
    }

    func testQuickPackEnrollmentPreflightsConsentAndFiniteAudioBeforeAnEngine() async {
        let engine = Engine()
        for (samples, consent, message) in [
            ([Float](repeating: 0.25, count: 1_920), false, "permission"),
            ([], true, "finite"),
            ([Float](repeating: .nan, count: 1_920), true, "finite"),
            ([Float](repeating: .infinity, count: 1_920), true, "finite"),
        ] {
            do {
                _ = try await engine.enrollQuick(pcm: samples, consentAttested: consent)
                XCTFail("invalid input must not create a voice artifact")
            } catch {
                XCTAssertTrue(error.localizedDescription.contains(message), "\(error)")
            }
        }
        let loaded = await engine.isLoaded
        XCTAssertFalse(loaded)
    }

    func testLegacyNativeProfileDefaultsNewDiagnosticsWithoutLosingCoreTimings() throws {
        let legacyJSON = Data(
            """
            {
              "total_ms": 1000.0,
              "generation_ms": 800.0,
              "prefill_ms": 100.0,
              "microdecoder_ms": 200.0,
              "feedback_ms": 50.0,
              "talker_ms": 150.0,
              "codec_active_ms": 350.0,
              "frames": 42,
              "team_partitions": 5
            }
            """.utf8)

        let profile = try JSONDecoder().decode(SynthesisProfile.self, from: legacyJSON)

        XCTAssertEqual(profile.totalMs, 1_000)
        XCTAssertEqual(profile.otherGenerationMs, 300)
        XCTAssertEqual(profile.generatorGlueMs, 300)
        XCTAssertEqual(profile.codecBackpressureMs, 0)
        XCTAssertEqual(profile.codecTailMs, 0)
        XCTAssertFalse(profile.codecUserInitiatedQos)
        XCTAssertEqual(profile.frames, 42)
        XCTAssertEqual(profile.teamPartitions, 5)
    }

    func testCurrentNativeProfileDecodesNewDiagnostics() throws {
        let currentJSON = Data(
            """
            {
              "total_ms": 1000.0,
              "generation_ms": 800.0,
              "prefill_ms": 100.0,
              "microdecoder_ms": 200.0,
              "feedback_ms": 50.0,
              "talker_ms": 150.0,
              "codec_active_ms": 350.0,
              "codec_backpressure_ms": 125.0,
              "codec_tail_ms": 25.0,
              "codec_user_initiated_qos": true,
              "frames": 42,
              "team_partitions": 5
            }
            """.utf8)

        let profile = try JSONDecoder().decode(SynthesisProfile.self, from: currentJSON)

        XCTAssertEqual(profile.codecBackpressureMs, 125)
        XCTAssertEqual(profile.codecTailMs, 25)
        XCTAssertTrue(profile.codecUserInitiatedQos)
        XCTAssertEqual(profile.generatorGlueMs, 175)
    }
}
