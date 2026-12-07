//! Streaming C ABI contract (bead frankentts-omad), against the real model.
//!
//! Model-gated: without a complete model directory each test reports the skip and
//! passes. Proven here:
//! 1. packet concatenation from `ftts_synthesize_streaming` is BIT-IDENTICAL to the
//!    whole buffer from `ftts_synthesize` at the same text/speaker/seed;
//! 2. `frame_index` counts delivered frames exactly (cumulative, packet-aligned);
//! 3. a nonzero callback return cancels: delivery stops promptly and the call
//!    returns FTTS_SYNTH_CANCELLED (6) with fewer packets than the full run.
//!
//! The callback-panic case is deliberately NOT tested: the callback is a C function
//! by contract (no unwinding exists on that side), and Rust's extern "C" aborts on
//! unwind by construction — `guarded` covers the Rust side of the boundary.

#![cfg(feature = "ultra-tests")]

use std::ffi::{CString, c_void};
use std::path::PathBuf;

use ftts_ffi::{
    FTTS_SYNTH_CANCELLED, FttsCancellation, FttsEngine, FttsTextFeed, SPEAKER_WIDTH,
    ftts_cancellation_free, ftts_cancellation_new, ftts_cancellation_request, ftts_engine_close,
    ftts_engine_open, ftts_last_synthesis_profile_json, ftts_pcm_free, ftts_preset_vector,
    ftts_synthesize, ftts_synthesize_streaming, ftts_synthesize_streaming_with_cancellation,
    ftts_synthesize_text_stream, ftts_text_feed_append, ftts_text_feed_finish, ftts_text_feed_free,
    ftts_text_feed_new,
};

fn model_dir() -> Option<PathBuf> {
    let root = std::env::var("FTTS_MODEL_DIR").map_or_else(
        |_| {
            #[allow(deprecated)]
            std::env::home_dir().map(|home| home.join(".cache/franken_tts/model"))
        },
        |dir| Some(PathBuf::from(dir)),
    )?;
    for required in [
        "vocab.json",
        "merges.txt",
        "speech_tokenizer/model.safetensors",
    ] {
        if !root.join(required).is_file() {
            return None;
        }
    }
    root.join("qwen3-tts-12hz-0.6b-base.fttsq")
        .is_file()
        .then_some(root)
}

const TEXT: &str = "The streaming ABI must deliver the same bytes as the whole buffer.";
const SEED: u64 = 4711;

/// The producer runs inside the first PCM callback to prove that native synthesis
/// starts before Finish and permits feed calls without holding an input lock.
struct LiveTextCollector {
    audio: Collector,
    feed: *const FttsTextFeed,
    suffix: &'static str,
    supplied_suffix: bool,
    input_status: i32,
}

#[allow(unsafe_code)]
unsafe extern "C" fn collect_and_continue_text(
    ctx: *mut c_void,
    samples: *const f32,
    len: usize,
    frame_index: u64,
) -> i32 {
    // SAFETY: the test owns this collector and its live feed for the whole native call.
    let collector = unsafe { &mut *ctx.cast::<LiveTextCollector>() };
    if !collector.supplied_suffix {
        collector.supplied_suffix = true;
        // SAFETY: suffix is immutable static UTF-8 and feed remains live.
        collector.input_status = unsafe {
            ftts_text_feed_append(
                collector.feed,
                collector.suffix.as_ptr(),
                collector.suffix.len(),
            )
        };
        if collector.input_status == 0 {
            // SAFETY: the same live feed; every suffix byte was accepted.
            collector.input_status = unsafe { ftts_text_feed_finish(collector.feed) };
        }
        if collector.input_status != 0 {
            return 1;
        }
    }
    // SAFETY: forwards the original borrowed PCM and the inner collector's live address.
    unsafe { collect((&raw mut collector.audio).cast(), samples, len, frame_index) }
}

#[test]
fn live_text_accepts_continuation_after_first_audio_and_finishes_the_same_utterance() {
    let Some(root) = model_dir() else {
        eprintln!(
            "receipt: {{\"test\":\"ffi_live_text\",\"outcome\":\"skipped\",\"reason\":\"model directory unavailable\"}}"
        );
        return;
    };
    let engine = open_engine(&root);
    let speaker = preset();
    let feed = ftts_text_feed_new(65536, 32);
    assert!(!feed.is_null());
    let prefix = "The streaming ABI ";
    // SAFETY: feed and UTF-8 prefix are live; Finish intentionally waits for first PCM.
    #[allow(unsafe_code)]
    let accepted = unsafe { ftts_text_feed_append(feed, prefix.as_ptr(), prefix.len()) };
    assert_eq!(accepted, 0);
    let mut collector = LiveTextCollector {
        audio: Collector {
            samples: Vec::new(),
            packets: 0,
            frame_indices: Vec::new(),
            cancel_after_packets: None,
        },
        feed,
        suffix: "can receive more text after its first audio packet.",
        supplied_suffix: false,
        input_status: 0,
    };
    // SAFETY: engine ownership is exclusive; all arguments and callback context
    // remain alive until the blocking native call and every callback have returned.
    #[allow(unsafe_code)]
    let status = unsafe {
        ftts_synthesize_text_stream(
            engine,
            feed,
            speaker.as_ptr(),
            speaker.len(),
            SEED,
            1,
            Some(collect_and_continue_text),
            (&raw mut collector).cast(),
        )
    };
    assert_eq!(collector.input_status, 0);
    assert!(collector.supplied_suffix, "audio must precede input Finish");
    assert_eq!(status, 0, "live text synthesis reaches EOS after Finish");
    assert!(!collector.audio.samples.is_empty());
    assert!(
        collector
            .audio
            .samples
            .iter()
            .all(|sample| sample.is_finite())
    );
    assert_eq!(
        collector.audio.frame_indices,
        (0..collector.audio.packets as u64).collect::<Vec<_>>(),
    );
    // SAFETY: profile is borrowed from the live serialized engine and read immediately.
    #[allow(unsafe_code)]
    let profile = unsafe { std::ffi::CStr::from_ptr(ftts_last_synthesis_profile_json(engine)) };
    let profile: serde_json::Value = serde_json::from_slice(profile.to_bytes()).unwrap();
    assert_eq!(profile["mode"], "live_text");
    assert_eq!(profile["samples"], collector.audio.samples.len());
    // SAFETY: synthesis and all callback feed uses have returned; allocations freed once.
    #[allow(unsafe_code)]
    unsafe {
        assert_ne!(ftts_text_feed_append(feed, b"late".as_ptr(), 4), 0);
        ftts_text_feed_free(feed);
        ftts_engine_close(engine);
    }
}

struct Collector {
    samples: Vec<f32>,
    packets: usize,
    frame_indices: Vec<u64>,
    cancel_after_packets: Option<usize>,
}

/// The C-shaped callback under test. `ctx` is a `*mut Collector` owned by the caller.
#[allow(unsafe_code)] // audited test shim: this IS the C boundary under test
unsafe extern "C" fn collect(
    ctx: *mut c_void,
    samples: *const f32,
    len: usize,
    frame_index: u64,
) -> i32 {
    // SAFETY: `ctx` is the Collector the test passed; `samples` points at `len` floats
    // for the duration of this call, per the header contract.
    let collector = unsafe { &mut *ctx.cast::<Collector>() };
    let packet = unsafe { std::slice::from_raw_parts(samples, len) };
    collector.samples.extend_from_slice(packet);
    collector.frame_indices.push(frame_index);
    collector.packets += 1;
    match collector.cancel_after_packets {
        Some(limit) if collector.packets >= limit => 1,
        _ => 0,
    }
}

fn open_engine(root: &std::path::Path) -> *mut FttsEngine {
    let dir = CString::new(root.to_str().expect("utf-8 model path")).expect("no NUL");
    // SAFETY: dir is NUL-terminated UTF-8 per construction.
    #[allow(unsafe_code)]
    let engine = unsafe { ftts_engine_open(dir.as_ptr()) };
    assert!(!engine.is_null(), "engine opens");
    engine
}

fn preset() -> Vec<f32> {
    let mut speaker = vec![0.0_f32; SPEAKER_WIDTH];
    let name = CString::new("matt").expect("no NUL");
    // SAFETY: name is NUL-terminated; the buffer holds SPEAKER_WIDTH floats.
    #[allow(unsafe_code)]
    let status = unsafe { ftts_preset_vector(name.as_ptr(), speaker.as_mut_ptr()) };
    assert_eq!(status, 0, "preset vector resolves");
    speaker
}

#[test]
fn streamed_packets_concatenate_to_the_whole_buffer_bit_for_bit() {
    let Some(root) = model_dir() else {
        eprintln!(
            "receipt: {{\"test\":\"ffi_stream_identity\",\"outcome\":\"skipped\",\"reason\":\"model directory unavailable\"}}"
        );
        return;
    };
    let engine = open_engine(&root);
    let speaker = preset();
    let text = CString::new(TEXT).expect("no NUL");

    // Whole-buffer reference.
    let mut out_pcm: *mut f32 = std::ptr::null_mut();
    let mut out_len: usize = 0;
    // SAFETY: all pointers valid per construction; engine access is serialized (one thread).
    #[allow(unsafe_code)]
    let status = unsafe {
        ftts_synthesize(
            engine,
            text.as_ptr(),
            speaker.as_ptr(),
            speaker.len(),
            SEED,
            &raw mut out_pcm,
            &raw mut out_len,
        )
    };
    assert_eq!(status, 0, "whole-buffer synthesis succeeds");
    // SAFETY: (out_pcm, out_len) is the pair the call just returned.
    #[allow(unsafe_code)]
    let whole: Vec<f32> = unsafe { std::slice::from_raw_parts(out_pcm, out_len) }.to_vec();
    #[allow(unsafe_code)]
    unsafe {
        ftts_pcm_free(out_pcm, out_len)
    };

    // Streamed, 1-frame packets.
    let mut collector = Collector {
        samples: Vec::new(),
        packets: 0,
        frame_indices: Vec::new(),
        cancel_after_packets: None,
    };
    // SAFETY: collect + collector form the contract pair; engine serialized.
    #[allow(unsafe_code)]
    let status = unsafe {
        ftts_synthesize_streaming(
            engine,
            text.as_ptr(),
            speaker.as_ptr(),
            speaker.len(),
            SEED,
            1,
            Some(collect),
            (&raw mut collector).cast(),
        )
    };
    assert_eq!(status, 0, "streaming synthesis succeeds");
    assert_eq!(
        collector.samples.len(),
        whole.len(),
        "streamed total diverges from the whole buffer"
    );
    let divergence = collector
        .samples
        .iter()
        .zip(whole.iter())
        .position(|(a, b)| a.to_bits() != b.to_bits());
    assert_eq!(divergence, None, "first divergent sample at {divergence:?}");
    // frame_index is the cumulative count BEFORE each packet: 0,1,2,... at 1-frame packets.
    let expected: Vec<u64> = (0..collector.frame_indices.len() as u64).collect();
    assert_eq!(collector.frame_indices, expected, "frame_index accounting");

    // SAFETY: engine came from ftts_engine_open, closed exactly once.
    #[allow(unsafe_code)]
    unsafe {
        ftts_engine_close(engine)
    };
    eprintln!(
        "receipt: {{\"test\":\"ffi_stream_identity\",\"outcome\":\"passed\",\"packets\":{},\"samples\":{}}}",
        collector.packets,
        collector.samples.len()
    );
}

#[test]
fn a_nonzero_callback_return_cancels_with_the_distinct_status() {
    let Some(root) = model_dir() else {
        eprintln!(
            "receipt: {{\"test\":\"ffi_stream_cancel\",\"outcome\":\"skipped\",\"reason\":\"model directory unavailable\"}}"
        );
        return;
    };
    let engine = open_engine(&root);
    let speaker = preset();
    let text = CString::new(TEXT).expect("no NUL");

    let mut collector = Collector {
        samples: Vec::new(),
        packets: 0,
        frame_indices: Vec::new(),
        cancel_after_packets: Some(3),
    };
    // SAFETY: as above.
    #[allow(unsafe_code)]
    let status = unsafe {
        ftts_synthesize_streaming(
            engine,
            text.as_ptr(),
            speaker.as_ptr(),
            speaker.len(),
            SEED,
            1,
            Some(collect),
            (&raw mut collector).cast(),
        )
    };
    assert_eq!(
        status, FTTS_SYNTH_CANCELLED,
        "callback cancellation reports the distinct status"
    );
    assert!(
        collector.packets >= 3 && collector.packets <= 8,
        "delivery stops within a few packets of the request, got {}",
        collector.packets
    );
    // SAFETY: engine came from ftts_engine_open, closed exactly once.
    #[allow(unsafe_code)]
    unsafe {
        ftts_engine_close(engine)
    };
    eprintln!(
        "receipt: {{\"test\":\"ffi_stream_cancel\",\"outcome\":\"passed\",\"packets_before_stop\":{}}}",
        collector.packets
    );
}

#[test]
#[allow(unsafe_code)] // Exercises the public C ABI with a serialized engine and live handles.
fn external_cancellation_is_request_scoped_and_independent_of_callback_verdict() {
    struct Context {
        handle: *const FttsCancellation,
        calls: usize,
    }

    unsafe extern "C" fn request_cancel(
        ctx: *mut c_void,
        _samples: *const f32,
        _len: usize,
        _frame_index: u64,
    ) -> i32 {
        // SAFETY: each call runs synchronously on the codec worker with the live context.
        let context = unsafe { &mut *ctx.cast::<Context>() };
        context.calls += 1;
        // SAFETY: the test keeps this handle alive until synthesis returns.
        unsafe { ftts_cancellation_request(context.handle) };
        0
    }

    let Some(root) = model_dir() else {
        eprintln!(
            "receipt: {{\"test\":\"ffi_external_cancel\",\"outcome\":\"skipped\",\"reason\":\"model directory unavailable\"}}"
        );
        return;
    };
    let engine = open_engine(&root);
    let speaker = preset();
    let text = CString::new(TEXT).expect("no NUL");
    for (pre_cancelled, expected_calls) in [(true, 0), (false, 1)] {
        let handle = ftts_cancellation_new();
        assert!(!handle.is_null());
        let mut context = Context { handle, calls: 0 };
        // SAFETY: this test owns the engine and handle, and the context remains live
        // through every callback. There are no concurrent frees or engine calls.
        let status = unsafe {
            if pre_cancelled {
                ftts_cancellation_request(handle);
            }
            let status = ftts_synthesize_streaming_with_cancellation(
                engine,
                text.as_ptr(),
                speaker.as_ptr(),
                speaker.len(),
                SEED,
                2,
                Some(request_cancel),
                (&raw mut context).cast(),
                handle,
            );
            ftts_cancellation_free(handle);
            status
        };
        assert_eq!(status, FTTS_SYNTH_CANCELLED);
        assert_eq!(context.calls, expected_calls);
    }
    // SAFETY: all requests have returned; the engine is closed exactly once.
    unsafe { ftts_engine_close(engine) };
    eprintln!("receipt: {{\"test\":\"ffi_external_cancel\",\"outcome\":\"passed\"}}");
}

#[test]
#[ignore = "requires a synthesis model with speaker and reference codec encoders; set FTTS_MODEL_DIR"]
fn native_icl_enrollment_returns_a_streamable_voice_and_honors_cancellation() {
    use ftts_ffi::{
        ftts_enroll, ftts_enroll_icl_voice, ftts_synthesize_voice_streaming, ftts_voice_bytes_free,
        ftts_voice_close, ftts_voice_export_enrolled_private, ftts_voice_from_bytes,
        ftts_voice_is_icl, ftts_voice_vector,
    };

    let root = PathBuf::from(std::env::var_os("FTTS_MODEL_DIR").expect("set FTTS_MODEL_DIR"));
    let engine = open_engine(&root);
    // A synthetic voiced burst between pauses exercises the feature and ABI
    // contracts; this fixture makes no claim about perceived speaker similarity.
    let mut reference = vec![0.0_f32; 48_000];
    for (index, sample) in reference[12_000..36_000].iter_mut().enumerate() {
        *sample = 0.25 * (index as f32 * 0.0576).sin();
    }
    let transcript = "Hello there.".as_bytes();
    let mut voice = std::ptr::null_mut();
    let mut quick = vec![0.0; SPEAKER_WIDTH];
    let mut embedded = vec![0.0; SPEAKER_WIDTH];
    let text = CString::new("Hello again.").unwrap();
    let mut collector = Collector {
        samples: Vec::new(),
        packets: 0,
        frame_indices: Vec::new(),
        cancel_after_packets: Some(1),
    };
    // SAFETY: engine access is serialized, borrowed buffers outlive the calls,
    // the writable slots are distinct and the collector remains live until return.
    #[allow(unsafe_code)]
    unsafe {
        let cancel = ftts_cancellation_new();
        ftts_cancellation_request(cancel);
        assert_eq!(
            ftts_enroll_icl_voice(
                engine,
                reference.as_ptr(),
                reference.len(),
                transcript.as_ptr(),
                transcript.len(),
                cancel,
                &raw mut voice,
            ),
            FTTS_SYNTH_CANCELLED
        );
        assert!(voice.is_null());
        ftts_cancellation_free(cancel);
        assert_eq!(
            ftts_enroll_icl_voice(
                engine,
                reference.as_ptr(),
                reference.len(),
                transcript.as_ptr(),
                transcript.len(),
                std::ptr::null(),
                &raw mut voice,
            ),
            0
        );
        assert_eq!(ftts_voice_is_icl(voice), 1);
        let mut bytes = std::ptr::null_mut();
        let mut len = 0;
        assert_eq!(
            ftts_voice_export_enrolled_private(voice, 1, &raw mut bytes, &raw mut len),
            0
        );
        ftts_voice_close(voice);
        let voice = ftts_voice_from_bytes(bytes, len);
        ftts_voice_bytes_free(bytes, len);
        assert!(
            !voice.is_null(),
            "a fresh private enrollment must reopen independently"
        );
        assert_eq!(ftts_voice_is_icl(voice), 1);
        assert_eq!(ftts_voice_vector(voice, embedded.as_mut_ptr()), 0);
        assert_eq!(
            ftts_enroll(
                engine,
                reference.as_ptr(),
                reference.len(),
                quick.as_mut_ptr()
            ),
            0
        );
        assert_eq!(embedded, quick);
        assert_eq!(
            ftts_synthesize_voice_streaming(
                engine,
                text.as_ptr(),
                voice,
                SEED,
                1,
                Some(collect),
                (&raw mut collector).cast(),
                std::ptr::null(),
            ),
            FTTS_SYNTH_CANCELLED
        );
        ftts_voice_close(voice);
        ftts_engine_close(engine);
    }
    assert_eq!(collector.packets, 1);
    assert_eq!(collector.samples.len(), ftts_core::audio::SAMPLES_PER_FRAME);
}
