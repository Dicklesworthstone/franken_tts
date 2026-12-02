import AVFoundation
import SwiftUI

/// Review exactly the take sent to both reference encoders. The recording stays
/// in memory; only the verified transcript, embedding and codec codes are saved.
struct ReferenceEnrollmentForm: View {
    @Bindable var model: LabModel
    @Binding var cloneName: String
    @Binding var hasTake: Bool
    @Environment(\.dismiss) private var dismiss
    @State private var take: [Float]?
    @State private var transcript = "Please call Stella. Ask her to bring these things with her from the store."
    @State private var confirmed = false
    @State private var preview: AVAudioPlayer?

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                TextField("Voice name", text: $cloneName)
                    .textFieldStyle(.roundedBorder)
                    .disabled(model.recorder.isRecording || model.isEnrolling)
                if let take {
                    Button {
                        do {
                            preview?.stop()
                            try AVAudioSession.sharedInstance().setCategory(.playback)
                            let player = try AVAudioPlayer(data: WavWriter.data(from: take))
                            guard player.play() else { throw EngineError.native("could not play the reference") }
                            preview = player
                        } catch { model.lastError = error.localizedDescription }
                    } label: {
                        Label("Listen to the take", systemImage: "play.fill")
                    }
                    .disabled(model.isEnrolling)
                    Text("Enter exactly what you said in the whole recording.")
                    TextField("Verbatim transcript", text: $transcript, axis: .vertical)
                        .textFieldStyle(.roundedBorder)
                        .lineLimit(2...6)
                        .disabled(model.isEnrolling)
                        .accessibilityIdentifier("enrollment-reference-transcript")
                    Toggle("These are the exact words, and I have permission to save and use this voice.", isOn: $confirmed)
                        .disabled(model.isEnrolling)
                    if model.isEnrolling {
                        ProgressView("Encoding the reference…")
                        Button("Stop processing") { model.stopReferenceEnrollment() }
                    } else {
                        Button("Save reference voice") {
                            preview?.stop()
                            model.finishReferenceEnrollment(
                                named: cloneName, samples: take, transcript: transcript, consentAttested: confirmed)
                        }
                        .buttonStyle(PrimaryButtonStyle())
                        .disabled(!confirmed || transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                                  || cloneName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        Button("Discard take and record again") {
                            preview?.stop()
                            preview = nil
                            self.take = nil
                            hasTake = false
                            confirmed = false
                            model.lastError = nil
                        }
                    }
                } else {
                    Text("Read these words or speak your own sentence for 3–30 seconds. After recording, you can listen and correct the transcript.")
                    Text(transcript)
                        .font(.body.italic())
                    if model.recorder.isRecording {
                        ProgressView(value: min(1, Double(model.recorder.level)))
                            .accessibilityLabel("Recording level")
                        Text("Recording · \(Int(model.recorder.seconds))s")
                        Button("Stop and review", action: review)
                            .buttonStyle(PrimaryButtonStyle())
                    } else {
                        Button("Start reference recording") {
                            do {
                                model.lastError = nil
                                try model.recorder.start(maximumSeconds: 30)
                            } catch { model.lastError = error.localizedDescription }
                        }
                        .buttonStyle(PrimaryButtonStyle())
                        .accessibilityIdentifier("enrollment-reference-record")
                    }
                }
                Text("The saved pack includes your transcript and derived voice codes. The microphone audio is discarded.")
                    .font(.caption)
                if let error = model.lastError {
                    Text(error).foregroundStyle(Lab.danger)
                }
                if !model.isEnrolling {
                    Button("Cancel") {
                        preview?.stop()
                        _ = model.recorder.stop()
                        model.enrollmentTarget = nil
                        dismiss()
                    }
                }
            }
        }
        .onChange(of: transcript) { _, _ in confirmed = false }
        .onChange(of: model.recorder.seconds) { _, seconds in
            if seconds >= 30, model.recorder.isRecording { review() }
        }
        .onDisappear {
            preview?.stop()
            hasTake = false
        }
    }

    private func review() {
        let samples = model.recorder.stop()
        confirmed = false
        guard (3 * WavWriter.sampleRate...30 * WavWriter.sampleRate).contains(samples.count) else {
            model.lastError = "Record at least three seconds of speech, then review the words."
            return
        }
        take = samples
        hasTake = true
        model.lastError = nil
    }
}
