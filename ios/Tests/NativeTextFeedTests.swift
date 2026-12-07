import Foundation
import XCTest
@testable import FrankenTTS

private final class TextFeedCancellationProbe: @unchecked Sendable {
    private let lock = NSLock()
    private var value = 0

    func record() {
        lock.lock()
        value += 1
        lock.unlock()
    }

    var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return value
    }
}

final class NativeTextFeedTests: XCTestCase {
    func testBackpressureAcceptsWholeFragmentsAndFinishNeedsNoSlot() throws {
        let feed = try NativeTextFeed(maximumBytes: 4, maximumParts: 1)
        XCTAssertTrue(try feed.append("full"))
        XCTAssertFalse(try feed.append("x"))
        try feed.finish()
        XCTAssertThrowsError(try feed.append("late"))
    }

    func testUTF8CapacityAndPartCapacityAreExplicit() throws {
        let feed = try NativeTextFeed(maximumBytes: 4, maximumParts: 1)
        XCTAssertThrowsError(try feed.append("café"))
        XCTAssertTrue(try feed.append("é"))
        XCTAssertTrue(try feed.append(""))
        XCTAssertFalse(try feed.append("x"))
        try feed.finish()
        XCTAssertThrowsError(try feed.finish())
        XCTAssertThrowsError(try feed.append("x"))
        XCTAssertThrowsError(try NativeTextFeed(maximumBytes: 0))
        XCTAssertThrowsError(try NativeTextFeed(maximumParts: 0))
    }

    func testCancelBeforeConsumerInvokesLaterWakeupExactlyOnce() throws {
        let feed = try NativeTextFeed()
        let probe = TextFeedCancellationProbe()
        feed.cancel()
        try feed.beginConsuming {
            probe.record()
            feed.cancel() // cancellation hooks may be reentrant
        }
        feed.cancel()
        XCTAssertEqual(probe.count, 1)
        XCTAssertThrowsError(try feed.append("late"))
        XCTAssertThrowsError(try feed.finish())
        feed.endConsuming()
    }

    func testRejectedConsumerAndEarlyFailureLeaveActiveOwnerUntouched() throws {
        let feed = try NativeTextFeed()
        let original = TextFeedCancellationProbe()
        let rejected = TextFeedCancellationProbe()
        try feed.beginConsuming { original.record() }
        XCTAssertThrowsError(try feed.beginConsuming { rejected.record() })
        feed.cancelIfUnconsumed()
        XCTAssertTrue(try feed.append("still active"))
        XCTAssertEqual(original.count, 0)
        feed.cancel()
        XCTAssertEqual(original.count, 1)
        XCTAssertEqual(rejected.count, 0)
        feed.endConsuming()
        XCTAssertThrowsError(try feed.beginConsuming {})
    }

    func testDirectFeedCancellationWakesBlockedPlayback() throws {
        let gate = try LivePlaybackGate(maximumSamples: 2, stallTimeout: 2)
        _ = try gate.reserve(2)
        let feed = try NativeTextFeed()
        try feed.beginConsuming { _ = gate.fail(CancellationError()) }
        defer { feed.endConsuming() }
        let entered = DispatchSemaphore(value: 0)
        let returned = DispatchSemaphore(value: 0)
        let cancelled = TextFeedCancellationProbe()
        DispatchQueue.global().async {
            entered.signal()
            do {
                _ = try gate.reserve(1)
            } catch is CancellationError {
                cancelled.record()
            } catch {}
            returned.signal()
        }
        XCTAssertEqual(entered.wait(timeout: .now() + 2), .success)
        XCTAssertEqual(returned.wait(timeout: .now() + 0.05), .timedOut)
        feed.cancel()
        XCTAssertEqual(returned.wait(timeout: .now() + 2), .success)
        XCTAssertEqual(cancelled.count, 1)
    }

    func testUnloadedEngineFailureClosesUnusedFeedForItsProducer() async throws {
        let engine = Engine()
        let feed = try NativeTextFeed()
        do {
            _ = try await engine.synthesizeTextStream(
                feed: feed, speaker: [Float](repeating: 0, count: 1024), seed: 1
            )
            XCTFail("An unloaded engine must fail")
        } catch {}
        XCTAssertThrowsError(try feed.append("the producer must stop"))
        XCTAssertThrowsError(try feed.finish())
    }

    func testUnloadedSecondEngineCannotCancelAnAlreadyClaimedFeed() async throws {
        let engine = Engine()
        let feed = try NativeTextFeed()
        let probe = TextFeedCancellationProbe()
        try feed.beginConsuming { probe.record() }
        defer { feed.endConsuming() }
        do {
            _ = try await engine.synthesizeTextStream(
                feed: feed, speaker: [Float](repeating: 0, count: 1024), seed: 1
            )
            XCTFail("An unloaded engine must fail")
        } catch {}
        XCTAssertEqual(probe.count, 0)
        XCTAssertTrue(try feed.append("the original consumer remains live"))
    }
}

