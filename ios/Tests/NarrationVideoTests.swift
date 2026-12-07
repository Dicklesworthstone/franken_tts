import AVFoundation
import Foundation
import XCTest
@testable import FrankenTTS

final class NarrationVideoTests: XCTestCase {
    private func recording(_ samples: [Float]) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("narration-video-\(UUID().uuidString).wav")
        try WavWriter.write(samples, to: url)
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        return url
    }

    func testWindowsMatchWholeFileDecodeWithOverlapAndOutOfOrderReads() throws {
        let url = try recording((0..<1_607).map { Float(sin(Double($0) / 50)) })
        let source = try NarrationVideoAudio(wav: url, fps: 30)
        let file = try AVAudioFile(
            forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
        let expected = try XCTUnwrap(AVAudioPCMBuffer(
            pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
        try file.read(into: expected)
        let pointer = try XCTUnwrap(expected.floatChannelData?[0])
        let samples = Array(UnsafeBufferPointer(start: pointer, count: Int(expected.frameLength)))
        XCTAssertEqual(source.sampleCount, samples.count)
        for range in [800..<1_601, 0..<801, 1_600..<1_607] {
            XCTAssertEqual(
                try source.read(offset: range.lowerBound, count: range.count), Array(samples[range]))
        }
        XCTAssertThrowsError(try source.read(offset: 0, count: 802))
        XCTAssertThrowsError(try source.read(offset: 1_600, count: 8))
        XCTAssertThrowsError(try source.read(offset: Int.max, count: 1))
    }

    func testCancelledWindowReadThrowsBeforeAdvancing() async throws {
        let url = try recording([0.25])
        let source = try NarrationVideoAudio(wav: url, fps: 30)
        do {
            _ = try await Task {
                withUnsafeCurrentTask { $0?.cancel() }
                return try source.read(offset: 0, count: 1)
            }.value
            XCTFail("cancelled document export read audio")
        } catch is CancellationError {}
        XCTAssertEqual(try source.read(offset: 0, count: 1).count, 1)
    }

    func testDocumentExportMuxesAudioAndTheFinalPartialFrame() async throws {
        let wav = try recording((0..<2_001).map { Float(sin(Double($0) / 32)) * 0.5 })
        let output = try await MediaExporter.exportVideo(
            pcm: nil, voiceLabel: "Narrator", wavUrl: wav, progress: { _ in })
        defer { try? FileManager.default.removeItem(at: output) }
        let asset = AVURLAsset(url: output)
        let audioTracks = try await asset.loadTracks(withMediaType: .audio)
        XCTAssertEqual(audioTracks.count, 1)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        let video = try XCTUnwrap(tracks.first)
        let reader = try AVAssetReader(asset: asset)
        let frames = AVAssetReaderTrackOutput(track: video, outputSettings: nil)
        XCTAssertTrue(reader.canAdd(frames))
        reader.add(frames)
        XCTAssertTrue(reader.startReading())
        var frameCount = 0
        while let packet = frames.copyNextSampleBuffer() {
            frameCount += CMSampleBufferGetNumSamples(packet)
        }
        XCTAssertEqual(reader.status, .completed)
        XCTAssertEqual(frameCount, 3)
    }
}
