import Foundation
import XCTest
@testable import FrankenTTS

final class SynthesisProfileTests: XCTestCase {
    private final class CancellationProbe: EngineCancellationTarget {
        var requests = 0
        func requestCancellation() { requests += 1 }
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
