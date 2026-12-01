import Foundation
import XCTest
@testable import FrankenTTS

private final class PlaybackResults: @unchecked Sendable {
    private let lock = NSLock()
    private var values: [Result<Void, Error>] = []

    func append(_ value: Result<Void, Error>) {
        lock.lock()
        values.append(value)
        lock.unlock()
    }

    var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return values.count
    }

    var first: Result<Void, Error>? {
        lock.lock()
        defer { lock.unlock() }
        return values.first
    }
}

final class LiveSpeechPlayerTests: XCTestCase {
    func testCapacityWaitsUntilAudioActuallyCompletes() throws {
        let gate = try LivePlaybackGate(maximumSamples: 4, stallTimeout: 2)
        let first = try gate.reserve(3)
        let entered = DispatchSemaphore(value: 0)
        let returned = DispatchSemaphore(value: 0)
        let results = PlaybackResults()
        DispatchQueue.global().async {
            entered.signal()
            do {
                let second = try gate.reserve(2)
                XCTAssertLessThanOrEqual(gate.queuedSamples, 4)
                gate.completed(second)
                results.append(.success(()))
            } catch {
                results.append(.failure(error))
            }
            returned.signal()
        }
        XCTAssertEqual(entered.wait(timeout: .now() + 2), .success)
        XCTAssertEqual(returned.wait(timeout: .now() + 0.05), .timedOut)
        XCTAssertEqual(gate.queuedSamples, 3)
        gate.completed(first)
        XCTAssertEqual(returned.wait(timeout: .now() + 2), .success)
        try XCTUnwrap(results.first).get()
        XCTAssertEqual(gate.queuedSamples, 0)
        XCTAssertLessThanOrEqual(gate.peakQueuedSamples, 4)
    }

    func testCancellationWakesBlockedProducerAndIgnoresLateCompletion() throws {
        let gate = try LivePlaybackGate(maximumSamples: 2, stallTimeout: 2)
        let reservation = try gate.reserve(2)
        let entered = DispatchSemaphore(value: 0)
        let returned = DispatchSemaphore(value: 0)
        let results = PlaybackResults()
        DispatchQueue.global().async {
            entered.signal()
            do {
                _ = try gate.reserve(1)
                results.append(.success(()))
            } catch {
                results.append(.failure(error))
            }
            returned.signal()
        }
        XCTAssertEqual(entered.wait(timeout: .now() + 2), .success)
        XCTAssertEqual(returned.wait(timeout: .now() + 0.05), .timedOut)
        XCTAssertTrue(gate.fail(CancellationError()))
        XCTAssertFalse(gate.fail(LiveSpeechPlaybackError.stalled))
        XCTAssertEqual(returned.wait(timeout: .now() + 2), .success)
        guard case .failure(let error)? = results.first else {
            return XCTFail("A blocked producer must receive cancellation")
        }
        XCTAssertTrue(error is CancellationError)
        XCTAssertFalse(gate.canPlay(reservation))
        gate.completed(reservation)
        XCTAssertEqual(gate.queuedSamples, 0)
    }

    func testFinishWaitsForAllBuffersAndIgnoresDuplicateReceipts() throws {
        let gate = try LivePlaybackGate(maximumSamples: 4)
        let first = try gate.reserve(2)
        let second = try gate.reserve(2)
        let results = PlaybackResults()
        gate.finish { results.append($0) }
        XCTAssertEqual(results.count, 0)
        gate.completed(second)
        gate.completed(second)
        XCTAssertEqual(results.count, 0)
        XCTAssertEqual(gate.queuedSamples, 2)
        gate.completed(first)
        XCTAssertEqual(results.count, 1)
        try XCTUnwrap(results.first).get()
        gate.completed(first)
        XCTAssertEqual(results.count, 1)
        XCTAssertEqual(gate.queuedSamples, 0)
        XCTAssertThrowsError(try gate.reserve(1)) {
            XCTAssertEqual($0 as? LiveSpeechPlaybackError, .inputClosed)
        }
    }

    func testCancellationFinishesPendingDrainExactlyOnce() throws {
        let gate = try LivePlaybackGate(maximumSamples: 4)
        let reservation = try gate.reserve(4)
        let results = PlaybackResults()
        gate.finish { results.append($0) }
        XCTAssertTrue(gate.fail(CancellationError()))
        gate.completed(reservation)
        XCTAssertEqual(results.count, 1)
        guard case .failure(let error)? = results.first else {
            return XCTFail("A pending drain must receive cancellation")
        }
        XCTAssertTrue(error is CancellationError)
    }

    func testCancellingAsyncDrainDoesNotNeedAnAudioCallback() async throws {
        let gate = try LivePlaybackGate(maximumSamples: 4)
        _ = try gate.reserve(4)
        let entered = expectation(description: "drain task entered")
        let returned = expectation(description: "cancelled drain returned")
        let results = PlaybackResults()
        let task = Task.detached {
            entered.fulfill()
            do {
                try await gate.waitUntilFinished()
                results.append(.success(()))
            } catch {
                results.append(.failure(error))
            }
            returned.fulfill()
        }
        defer { gate.fail(CancellationError()) }
        await fulfillment(of: [entered], timeout: 2)
        task.cancel()
        await fulfillment(of: [returned], timeout: 2)
        guard case .failure(let error)? = results.first else {
            return XCTFail("Cancelling the drain must return without a device callback")
        }
        XCTAssertTrue(error is CancellationError)
        XCTAssertEqual(gate.queuedSamples, 0)
    }

    func testEmptyStreamFinishesImmediatelyAndIsClosed() throws {
        let gate = try LivePlaybackGate(maximumSamples: 4)
        let results = PlaybackResults()
        gate.finish { results.append($0) }
        XCTAssertEqual(results.count, 1)
        try XCTUnwrap(results.first).get()
        XCTAssertFalse(gate.fail(CancellationError()))
        XCTAssertThrowsError(try gate.reserve(1)) {
            XCTAssertEqual($0 as? LiveSpeechPlaybackError, .inputClosed)
        }
    }

    func testStalledOutputFailsInsteadOfHangingProducerAndDrain() throws {
        let gate = try LivePlaybackGate(maximumSamples: 1, stallTimeout: 0.03)
        let reservation = try gate.reserve(1)
        XCTAssertThrowsError(try gate.reserve(1)) {
            XCTAssertEqual($0 as? LiveSpeechPlaybackError, .stalled)
        }
        let results = PlaybackResults()
        gate.finish { results.append($0) }
        XCTAssertEqual(results.count, 1)
        guard case .failure(let error)? = results.first else {
            return XCTFail("The stalled output must also fail the drain")
        }
        XCTAssertEqual(error as? LiveSpeechPlaybackError, .stalled)
        XCTAssertFalse(gate.canPlay(reservation))
        gate.completed(reservation)
        XCTAssertEqual(gate.queuedSamples, 0)
    }

    func testAsyncDrainTimesOutWithoutAnyAudioCompletion() async throws {
        let gate = try LivePlaybackGate(maximumSamples: 1, stallTimeout: 0.03)
        _ = try gate.reserve(1)
        let returned = expectation(description: "stalled drain returned")
        let results = PlaybackResults()
        let task = Task.detached {
            do {
                try await gate.waitUntilFinished()
                results.append(.success(()))
            } catch {
                results.append(.failure(error))
            }
            returned.fulfill()
        }
        defer {
            task.cancel()
            gate.fail(CancellationError())
        }
        await fulfillment(of: [returned], timeout: 2)
        guard case .failure(let error)? = results.first else {
            return XCTFail("A drain must fail when the device stops completing buffers")
        }
        XCTAssertEqual(error as? LiveSpeechPlaybackError, .stalled)
        XCTAssertEqual(gate.queuedSamples, 0)
    }

    func testOutputFailureIsPreservedForProducerAndDrain() throws {
        let gate = try LivePlaybackGate(maximumSamples: 4)
        let reservation = try gate.reserve(4)
        XCTAssertTrue(gate.fail(LiveSpeechPlaybackError.interrupted))
        XCTAssertThrowsError(try gate.reserve(1)) {
            XCTAssertEqual($0 as? LiveSpeechPlaybackError, .interrupted)
        }
        let results = PlaybackResults()
        gate.finish { results.append($0) }
        guard case .failure(let error)? = results.first else {
            return XCTFail("An output interruption must reach the drain")
        }
        XCTAssertEqual(error as? LiveSpeechPlaybackError, .interrupted)
        XCTAssertFalse(gate.canPlay(reservation))
    }

    func testFinishReleasesBlockedProducerWithoutDiscardingAcceptedAudio() throws {
        let gate = try LivePlaybackGate(maximumSamples: 1, stallTimeout: 2)
        let reservation = try gate.reserve(1)
        let entered = DispatchSemaphore(value: 0)
        let returned = DispatchSemaphore(value: 0)
        let producerResults = PlaybackResults()
        DispatchQueue.global().async {
            entered.signal()
            do {
                _ = try gate.reserve(1)
                producerResults.append(.success(()))
            } catch {
                producerResults.append(.failure(error))
            }
            returned.signal()
        }
        XCTAssertEqual(entered.wait(timeout: .now() + 2), .success)
        XCTAssertEqual(returned.wait(timeout: .now() + 0.05), .timedOut)
        let drainResults = PlaybackResults()
        gate.finish { drainResults.append($0) }
        XCTAssertEqual(returned.wait(timeout: .now() + 2), .success)
        guard case .failure(let error)? = producerResults.first else {
            return XCTFail("Closing input must release the blocked producer")
        }
        XCTAssertEqual(error as? LiveSpeechPlaybackError, .inputClosed)
        XCTAssertEqual(drainResults.count, 0)
        XCTAssertTrue(gate.canPlay(reservation))
        gate.completed(reservation)
        XCTAssertEqual(drainResults.count, 1)
        try XCTUnwrap(drainResults.first).get()
    }

    func testRejectsInvalidBudgetAndOversizedReservation() throws {
        XCTAssertThrowsError(try LivePlaybackGate(maximumSamples: 0))
        XCTAssertThrowsError(try LivePlaybackGate(maximumSamples: -1))
        XCTAssertThrowsError(try LivePlaybackGate(stallTimeout: 0))
        XCTAssertThrowsError(try LivePlaybackGate(stallTimeout: .infinity))
        XCTAssertThrowsError(try LivePlaybackGate(stallTimeout: .nan))
        let gate = try LivePlaybackGate(maximumSamples: 4)
        for count in [0, -1, 5, Int.max] {
            XCTAssertThrowsError(try gate.reserve(count)) {
                XCTAssertEqual($0 as? LiveSpeechPlaybackError, .invalidSamples)
            }
        }
        XCTAssertEqual(gate.queuedSamples, 0)
        XCTAssertEqual(gate.peakQueuedSamples, 0)
    }
}
