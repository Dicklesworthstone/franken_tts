//! Native text-control glue exercised with the real core lease and scheduler.
use super::*;
use ftts_core::audio::SAMPLES_PER_FRAME;
use ftts_core::{
    CodeFrame, CodecDecoder, CodecPacket, EngineConfig, FrameStep, LanguageSpan, NormalizationMode,
    PronunciationEntry,
};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

fn tokenizer() -> QwenTokenizer {
    QwenTokenizer::from_files(
        TokenizerFiles {
            vocab_json: r#"{"a":0,"b":1,"Ġ":2,"Ċ":198}"#,
            merges_txt: "#version: 0.2\n",
            tokenizer_config_json: r#"{"added_tokens_decoder":{"151644":{"content":"<|im_start|>"},"151645":{"content":"<|im_end|>"},"77091":{"content":"assistant"},"1000":{"content":"é"},"1001":{"content":"e\u0301"}}}"#,
        },
        ftts_model_qwen::tokenizer::TokenizerRegex::Official,
    ).unwrap()
}

fn wrapped(tokenizer: &QwenTokenizer, text: &str, options: &NormalizationOptions) -> PreparedText {
    let raw = prepare_continuation_chunk(tokenizer, text, options).unwrap();
    PreparedText::new(
        TalkerCheckpoint::wrap_target_ids(&raw.token_ids),
        raw.normalization_trace,
    )
}

fn pronunciation(spoken: &str) -> NormalizationOptions {
    NormalizationOptions {
        mode: NormalizationMode::LocaleAware,
        pronunciation_lexicon: vec![PronunciationEntry {
            language: "und".into(),
            surface: "a".into(),
            spoken: spoken.into(),
        }],
        ..Default::default()
    }
}

#[derive(Default)]
struct Trace {
    appends: RefCell<Vec<Vec<u32>>>,
    generation_cohorts: RefCell<Vec<usize>>,
    codec_cohorts: RefCell<Vec<usize>>,
    decoder_ends: Cell<usize>,
}

struct Generator {
    trace: Rc<Trace>,
    base: u32,
    tokens: Vec<u32>,
    next: usize,
    finished: bool,
    tail_emitted: bool,
    fail_append: bool,
    cancel_on_append: Option<CancellationToken>,
}

impl FrameGenerator for Generator {
    fn begin_utterance(
        &mut self,
        prepared: &PreparedText,
        mode: UtteranceStart,
    ) -> Result<(), GenerationError> {
        self.tokens = ftts_model_qwen::prompt::extract_prompt_text_ids(&prepared.token_ids, None)
            .map_err(|error| GenerationError::new(error.to_string()))?
            .target;
        self.finished = mode == UtteranceStart::Fresh;
        Ok(())
    }

    fn prompt_geometry(
        &self,
        _: &PreparedText,
        _: UtteranceStart,
    ) -> Result<PromptGeometry, GenerationError> {
        Ok(PromptGeometry {
            prefill_positions: 10,
            kv_dtype: Some(ftts_core::admission::KvDtype::F32),
            continuation_prefills_text: false,
        })
    }

    fn appended_text_tokens(&self, prepared: &PreparedText) -> Result<u64, GenerationError> {
        ftts_model_qwen::prompt::prompt_text_lengths(&prepared.token_ids, None)
            .map(|(target, _)| target as u64)
            .map_err(|error| GenerationError::new(error.to_string()))
    }

    fn append_text(&mut self, prepared: &PreparedText) -> Result<(), GenerationError> {
        let added = ftts_model_qwen::prompt::extract_prompt_text_ids(&prepared.token_ids, None)
            .map_err(|error| GenerationError::new(error.to_string()))?
            .target;
        self.trace.appends.borrow_mut().push(added.clone());
        self.tokens.extend(added);
        if let Some(cancellation) = &self.cancel_on_append {
            cancellation.cancel();
        }
        if self.fail_append {
            Err(GenerationError::new(
                "fixture append failed after allocating rows",
            ))
        } else {
            Ok(())
        }
    }

    fn finish_text(&mut self) -> Result<(), GenerationError> {
        self.finished = true;
        Ok(())
    }

    fn next_frame(&mut self) -> Result<FrameStep, GenerationError> {
        if let Some(&token) = self.tokens.get(self.next) {
            self.next += 1;
            Ok(FrameStep::Frame(CodeFrame {
                codes: vec![self.base + token],
            }))
        } else if !self.finished {
            Ok(FrameStep::AwaitingText)
        } else if !self.tail_emitted {
            self.tail_emitted = true;
            Ok(FrameStep::Frame(CodeFrame {
                codes: vec![self.base + 9_000],
            }))
        } else {
            Ok(FrameStep::Finished)
        }
    }

    fn next_frames(
        generators: &mut [&mut Self],
        outputs: &mut [Result<FrameStep, GenerationError>],
    ) {
        if let Some(first) = generators.first() {
            first
                .trace
                .generation_cohorts
                .borrow_mut()
                .push(generators.len());
        }
        for (generator, output) in generators.iter_mut().zip(outputs) {
            *output = generator.next_frame();
        }
    }

    fn next_frames_with_checkpoints(
        generators: &mut [&mut Self],
        checkpoints: &[ftts_core::WorkCheckpoint<'_>],
        outputs: &mut [Result<FrameStep, EngineError>],
    ) {
        if let Some(first) = generators.first() {
            first
                .trace
                .generation_cohorts
                .borrow_mut()
                .push(generators.len());
        }
        for ((generator, checkpoint), output) in generators.iter_mut().zip(checkpoints).zip(outputs)
        {
            let _scope = checkpoint.scope();
            *output = generator.next_frame_with_checkpoint(&|| checkpoint.check());
        }
    }
}

struct Decoder(Rc<Trace>);
impl CodecDecoder for Decoder {
    fn codes_per_frame(&self) -> usize {
        1
    }

    fn begin_utterance(
        &mut self,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        checkpoint()
    }

    fn decode_packet(
        &mut self,
        codes: &[u32],
        frames: usize,
        output: &mut Vec<f32>,
        checkpoint: &dyn Fn() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        checkpoint()?;
        assert_eq!(codes.len(), frames);
        output.clear();
        for &code in codes {
            output.extend(std::iter::repeat_n(code as f32, SAMPLES_PER_FRAME));
        }
        Ok(())
    }

    fn decode_packets(
        packets: &mut [CodecPacket<'_, Self>],
        outputs: &mut [Result<(), EngineError>],
    ) {
        if let Some(first) = packets.first() {
            first
                .decoder
                .0
                .codec_cohorts
                .borrow_mut()
                .push(packets.len());
        }
        for (packet, output) in packets.iter_mut().zip(outputs) {
            let _scope = packet.checkpoint.scope();
            *output =
                packet
                    .decoder
                    .decode_packet(packet.codes, packet.frames, packet.output, &|| {
                        packet.checkpoint.check()
                    });
        }
    }

    fn end_utterance(&mut self) {
        self.0.decoder_ends.set(self.0.decoder_ends.get() + 1);
    }
}

type Session<'a> = LivePcmSession<'a, Generator, Decoder>;

fn config() -> EngineConfig {
    EngineConfig {
        synthesis_stage_budget: Duration::from_secs(30),
        synthesis_frame_budget: Duration::from_secs(1),
        admission: AdmissionPolicy {
            budget_bytes: 512 * 1024 * 1024,
            weights_resident_bytes: 1024,
            max_new_tokens: 64,
            heuristic_eos_backstop: false,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn scheduler() -> BatchSchedulerConfig {
    BatchSchedulerConfig {
        max_admitted_streams: 8,
        policy: ftts_core::batching::BatchingPolicy::Throughput {
            max_batch_size: 8,
            queue_delay: Duration::ZERO,
        },
        ..Default::default()
    }
}

fn request(
    prepared: PreparedText,
    mode: UtteranceStart,
    base: u32,
    trace: &Rc<Trace>,
) -> LivePcmRequest<Generator, Decoder> {
    LivePcmRequest {
        prepared,
        generator: Generator {
            trace: Rc::clone(trace),
            base,
            tokens: Vec::new(),
            next: 0,
            finished: false,
            tail_emitted: false,
            fail_append: false,
            cancel_on_append: None,
        },
        decoder: Decoder(Rc::clone(trace)),
        cancellation: CancellationToken::new(),
        packet_frames: 2,
        start_mode: mode,
    }
}

fn drain(
    session: &mut Session<'_>,
    inputs: &mut LiveTextInputs,
    audio: &mut BTreeMap<StreamId, Vec<f32>>,
) -> BTreeMap<StreamId, LivePcmCompletion> {
    let mut results = BTreeMap::new();
    for _ in 0..70 {
        for completed in inputs
            .step(session, |id, samples, _| {
                audio.entry(id).or_default().extend_from_slice(samples);
                Ok(())
            })
            .unwrap()
        {
            assert!(results.insert(completed.stream_id, completed).is_none());
        }
        if session.is_empty() {
            break;
        }
    }
    assert!(
        session.is_empty(),
        "fixture must finish within its frame cap"
    );
    assert_eq!(session.reserved_memory_bytes(), 0);
    assert!(inputs.streams.is_empty());
    results
}

fn expected(base: u32, tokens: &[u32]) -> Vec<f32> {
    tokens
        .iter()
        .map(|token| base + token)
        .chain([base + 9_000])
        .flat_map(|code| std::iter::repeat_n(code as f32, SAMPLES_PER_FRAME))
        .collect()
}

#[test]
fn continuation_preparation_is_bounded_and_does_not_renormalize_replacements() {
    let tokenizer = tokenizer();
    let too_long = "x".repeat(MAX_LIVE_TEXT_CHUNK_BYTES + 1);
    let error = prepare_continuation_chunk(&tokenizer, &too_long, &NormalizationOptions::default())
        .unwrap_err();
    assert!(
        error.to_string().contains("UTF-8 bytes"),
        "size refusal must precede unknown-token work"
    );

    let expansion = pronunciation(&"b".repeat(MAX_LIVE_TEXT_CHUNK_BYTES + 1));
    assert!(prepare_continuation_chunk(&tokenizer, "a", &expansion).is_err());

    let nfc = prepare_continuation_chunk(&tokenizer, "e\u{301}", &NormalizationOptions::default())
        .unwrap();
    assert_eq!(nfc.token_ids, [1000]);
    assert_eq!(nfc.normalization_trace.changes.len(), 1);
    let literal = prepare_continuation_chunk(&tokenizer, "a", &pronunciation("e\u{301}")).unwrap();
    assert_eq!(
        literal.token_ids,
        [1001],
        "literal pronunciation output must not receive a second NFC pass"
    );
    assert_eq!(literal.normalization_trace.changes.len(), 1);

    let ranged = NormalizationOptions {
        mode: NormalizationMode::LocaleAware,
        language_spans: vec![LanguageSpan {
            range: 0..1,
            language: "en".into(),
        }],
        ..Default::default()
    };
    let error = prepare_continuation_chunk(&tokenizer, "a", &ranged).unwrap_err();
    assert!(error.to_string().contains("byte-offset language spans"));

    let request = SynthesisRequest::new("a").with_normalization_options(pronunciation(""));
    let voice = VoiceConditioning::XVector(vec![0.25; TALKER_HIDDEN]);
    let row = BatchSynthesisRequest {
        request: &request,
        voice: &voice,
        seed: 1,
        cancellation: CancellationToken::new(),
        packet_frames: 1,
    };
    assert!(prepare_batch_text(&tokenizer, &row, config().admission, 0).is_ok());
    assert!(matches!(
        prepare_live_text(
            &tokenizer,
            &row,
            UtteranceStart::Continuation,
            config().admission,
            2,
            LiveReservation::default(),
            |_| 0
        ),
        Err(FttsError::Input(_))
    ));
    assert!(
        prepare_continuation_chunk(&tokenizer, "", &NormalizationOptions::default())
            .unwrap()
            .token_ids
            .is_empty()
    );
}

#[test]
fn continuation_icl_preflight_requires_the_initial_alignment_prefix() {
    let tokenizer = tokenizer();
    let short = SynthesisRequest::new("ab");
    let enough = SynthesisRequest::new("aba");
    let voice = VoiceConditioning::Icl {
        transcript: "ab".into(),
        codec_codes: vec![0; 4 * 16],
        embedding: vec![0.25; TALKER_HIDDEN],
    };
    let mut row = BatchSynthesisRequest {
        request: &short,
        voice: &voice,
        seed: 7,
        cancellation: CancellationToken::new(),
        packet_frames: 2,
    };
    let policy = config().admission;
    assert!(
        prepare_live_text(
            &tokenizer,
            &row,
            UtteranceStart::Fresh,
            policy,
            2,
            LiveReservation::default(),
            |_| 0
        )
        .is_ok()
    );
    assert!(matches!(
        prepare_live_text(
            &tokenizer,
            &row,
            UtteranceStart::Continuation,
            policy,
            2,
            LiveReservation::default(),
            |_| 0
        ),
        Err(FttsError::Input(_))
    ));
    row.request = &enough;
    let continuation = prepare_live_text(
        &tokenizer,
        &row,
        UtteranceStart::Continuation,
        policy,
        2,
        LiveReservation::default(),
        |_| 0,
    )
    .unwrap();
    let fresh = prepare_live_text(
        &tokenizer,
        &row,
        UtteranceStart::Fresh,
        policy,
        2,
        LiveReservation::default(),
        |_| 0,
    )
    .unwrap();
    assert_eq!(continuation.admission, fresh.admission);
    assert_eq!(continuation.prepared, fresh.prepared);
    assert_eq!(continuation.reference_codes, fresh.reference_codes);
    assert_eq!(
        ftts_model_qwen::prompt::prompt_text_lengths(&continuation.prepared.token_ids, None)
            .unwrap()
            .0,
        3
    );
}

#[test]
fn native_controls_resume_a_stalled_row_and_preserve_whole_text_pcm_and_peer_state() {
    let tokenizer = tokenizer();
    let engine = TtsEngine::new(config()).unwrap();
    let trace = Rc::new(Trace::default());
    let mut caller_options = pronunciation("b");
    let initial = wrapped(&tokenizer, "b", &caller_options);
    let whole = wrapped(&tokenizer, "ba", &caller_options);
    let mut session = engine.live_pcm_session(scheduler()).unwrap();
    let mut inputs = LiveTextInputs::default();
    let a = session
        .admit(request(initial, UtteranceStart::Continuation, 10, &trace))
        .unwrap();
    inputs.register(a, caller_options.clone());
    // A caller's later options mutation cannot change an admitted row's lexicon.
    caller_options.pronunciation_lexicon[0].spoken = "a".into();
    let peer = session
        .admit(request(
            wrapped(&tokenizer, "ab", &NormalizationOptions::default()),
            UtteranceStart::Fresh,
            50,
            &trace,
        ))
        .unwrap();
    let mut audio = BTreeMap::<StreamId, Vec<f32>>::new();
    for _ in 0..2 {
        assert!(
            inputs
                .step(&mut session, |id, pcm, _| {
                    audio.entry(id).or_default().extend_from_slice(pcm);
                    Ok(())
                })
                .unwrap()
                .is_empty()
        );
    }
    assert_eq!(session.stream_status(a), Some(StreamStatus::AwaitingText));
    let stalled_plan = session.stream_admission(a);
    inputs
        .append(&mut session, a, |options| {
            Ok(wrapped(&tokenizer, "", options))
        })
        .unwrap();
    assert_eq!(session.stream_status(a), Some(StreamStatus::AwaitingText));
    assert_eq!(session.stream_admission(a), stalled_plan);
    assert!(trace.appends.borrow().is_empty());
    inputs
        .append(&mut session, a, |options| {
            assert_eq!(options.pronunciation_lexicon[0].spoken, "b");
            Ok(wrapped(&tokenizer, "a", options))
        })
        .unwrap();
    session.finish_text(a).unwrap();
    let completed = drain(&mut session, &mut inputs, &mut audio);
    let result = completed[&a].result.as_ref().unwrap();
    assert_eq!(
        result.synthesis.utterance_start,
        UtteranceStart::Continuation
    );
    assert_eq!(result.synthesis.prepared_token_count, whole.token_ids.len());
    assert_eq!(
        result.synthesis.normalization.mode,
        NormalizationMode::LocaleAware
    );
    assert_eq!(result.synthesis.normalization.change_count, 1);
    assert_eq!(
        result.synthesis.normalization.rules,
        whole.normalization_trace.summary().rules
    );
    assert_eq!(
        completed[&peer]
            .result
            .as_ref()
            .unwrap()
            .synthesis
            .normalization
            .change_count,
        0
    );
    assert_eq!(audio[&a], expected(10, &[1, 1]));
    assert_eq!(audio[&peer], expected(50, &[0, 1]));
    assert!(trace.generation_cohorts.borrow().contains(&2));
    assert!(trace.codec_cohorts.borrow().contains(&2));
    assert_eq!(*trace.appends.borrow(), [vec![1]]);
    assert_eq!(trace.decoder_ends.get(), 2);

    // Exercise the same core with all identical token IDs available from admission.
    drop(session);
    let mut reference = engine.live_pcm_session(scheduler()).unwrap();
    let mut reference_inputs = LiveTextInputs::default();
    let baseline = reference
        .admit(request(whole, UtteranceStart::Fresh, 10, &trace))
        .unwrap();
    let mut baseline_audio = BTreeMap::new();
    let baseline_results = drain(&mut reference, &mut reference_inputs, &mut baseline_audio);
    assert_eq!(audio[&a], baseline_audio[&baseline]);
    assert_eq!(
        result.synthesis.generated_frames,
        baseline_results[&baseline]
            .result
            .as_ref()
            .unwrap()
            .synthesis
            .generated_frames
    );
}

#[test]
fn native_controls_reject_terminal_ids_before_preparation_and_retire_failed_state() {
    let tokenizer = tokenizer();
    let engine = TtsEngine::new(config()).unwrap();
    let trace = Rc::new(Trace::default());
    let options = NormalizationOptions::default();
    let mut session = engine.live_pcm_session(scheduler()).unwrap();
    let mut inputs = LiveTextInputs::default();
    let fresh = session
        .admit(request(
            wrapped(&tokenizer, "ab", &options),
            UtteranceStart::Fresh,
            10,
            &trace,
        ))
        .unwrap();
    let finished = session
        .admit(request(
            wrapped(&tokenizer, "a", &options),
            UtteranceStart::Continuation,
            20,
            &trace,
        ))
        .unwrap();
    inputs.register(finished, options.clone());
    session.finish_text(finished).unwrap();
    let cancelled_request = request(
        wrapped(&tokenizer, "a", &options),
        UtteranceStart::Continuation,
        30,
        &trace,
    );
    let cancellation = cancelled_request.cancellation.clone();
    let cancelled = session.admit(cancelled_request).unwrap();
    inputs.register(cancelled, options.clone());
    cancellation.cancel();
    for id in [StreamId(u64::MAX), fresh, finished, cancelled] {
        assert!(
            inputs
                .append(&mut session, id, |_| panic!(
                    "closed row must not prepare text"
                ))
                .is_err()
        );
    }
    assert!(
        inputs
            .cancel(&mut session, cancelled)
            .unwrap()
            .result
            .is_err()
    );
    assert!(!inputs.streams.contains_key(&cancelled));

    let mut broken_request = request(
        wrapped(&tokenizer, "a", &options),
        UtteranceStart::Continuation,
        40,
        &trace,
    );
    broken_request.generator.fail_append = true;
    let broken = session.admit(broken_request).unwrap();
    inputs.register(broken, options);
    let error = inputs
        .append(&mut session, broken, |options| {
            Ok(wrapped(&tokenizer, "b", options))
        })
        .unwrap_err();
    assert!(
        inputs.streams.contains_key(&broken),
        "failed model state remains owned until core retirement"
    );
    let second = inputs
        .append(&mut session, broken, |_| {
            panic!("pending model error must not prepare again")
        })
        .unwrap_err();
    assert_eq!(second.to_string(), error.to_string());
    let mut audio = BTreeMap::new();
    let completed = drain(&mut session, &mut inputs, &mut audio);
    assert!(completed[&broken].result.is_err());
    assert_eq!(completed[&broken].sample_count, 0);
    assert!(!audio.contains_key(&broken));
    assert_eq!(audio[&fresh], expected(10, &[0, 1]));
    assert_eq!(audio[&finished], expected(20, &[0]));
    assert_eq!(*trace.appends.borrow(), [vec![1]]);
    assert_eq!(trace.decoder_ends.get(), 4);
}

#[test]
fn cancellation_during_failed_preparation_takes_precedence_over_input_error() {
    let tokenizer = tokenizer();
    let engine = TtsEngine::new(config()).unwrap();
    let trace = Rc::new(Trace::default());
    let options = NormalizationOptions::default();
    let mut session = engine.live_pcm_session(scheduler()).unwrap();
    let mut inputs = LiveTextInputs::default();
    let request = request(
        wrapped(&tokenizer, "a", &options),
        UtteranceStart::Continuation,
        10,
        &trace,
    );
    let cancellation = request.cancellation.clone();
    let id = session.admit(request).unwrap();
    inputs.register(id, options);
    let result = inputs.append(&mut session, id, |_| {
        cancellation.cancel();
        Err(FttsError::Input("preparation also failed".into()))
    });
    assert!(matches!(result, Err(FttsError::Cancelled(_))));
    assert!(trace.appends.borrow().is_empty());
    assert!(inputs.streams.contains_key(&id));
    assert!(inputs.cancel(&mut session, id).unwrap().result.is_err());
    assert!(inputs.streams.is_empty());
    assert_eq!(session.reserved_memory_bytes(), 0);
}

#[test]
fn native_append_refusal_preserves_both_rows_and_can_retry_after_peer_retirement() {
    let tokenizer = tokenizer();
    let options = NormalizationOptions::default();
    let initial = wrapped(&tokenizer, "a", &options);
    let mut bounded = config();
    bounded.admission.max_new_tokens = 512;
    bounded.admission.heuristic_eos_backstop = true;
    let budget = {
        let engine = TtsEngine::new(bounded.clone()).unwrap();
        let trace = Rc::new(Trace::default());
        let mut session = engine.live_pcm_session(scheduler()).unwrap();
        session
            .admit(request(
                initial.clone(),
                UtteranceStart::Continuation,
                10,
                &trace,
            ))
            .unwrap();
        session
            .admit(request(initial.clone(), UtteranceStart::Fresh, 20, &trace))
            .unwrap();
        session.reserved_memory_bytes()
    };
    bounded.admission.budget_bytes = budget;
    let engine = TtsEngine::new(bounded).unwrap();
    let trace = Rc::new(Trace::default());
    let mut session = engine.live_pcm_session(scheduler()).unwrap();
    let mut inputs = LiveTextInputs::default();
    let a = session
        .admit(request(
            initial.clone(),
            UtteranceStart::Continuation,
            10,
            &trace,
        ))
        .unwrap();
    inputs.register(a, options.clone());
    let peer = session
        .admit(request(initial, UtteranceStart::Fresh, 20, &trace))
        .unwrap();
    let original = (
        session.stream_admission(a),
        session.stream_admission(peer),
        session.reserved_memory_bytes(),
    );
    assert!(matches!(
        inputs.append(&mut session, a, |options| Ok(wrapped(
            &tokenizer, "aaaa", options
        ))),
        Err(FttsError::BudgetTimeout(_))
    ));
    assert_eq!(
        (
            session.stream_admission(a),
            session.stream_admission(peer),
            session.reserved_memory_bytes()
        ),
        original
    );
    assert!(trace.appends.borrow().is_empty());
    assert_eq!(session.stream_status(a), Some(StreamStatus::Active));
    assert_eq!(session.stream_status(peer), Some(StreamStatus::Active));
    inputs.cancel(&mut session, peer).unwrap();
    inputs
        .append(&mut session, a, |options| {
            Ok(wrapped(&tokenizer, "aaaa", options))
        })
        .unwrap();
    assert_eq!(*trace.appends.borrow(), [vec![0; 4]]);
    session.finish_text(a).unwrap();
    let mut audio = BTreeMap::new();
    let completed = drain(&mut session, &mut inputs, &mut audio);
    assert!(completed[&a].result.is_ok());
    assert_eq!(audio[&a], expected(10, &[0; 5]));
    assert_eq!(trace.decoder_ends.get(), 2);
}

#[test]
fn prepared_controls_preserve_exact_tokens_and_empty_appends_leave_text_waiting() {
    let tokenizer = tokenizer();
    let engine = TtsEngine::new(config()).unwrap();
    let trace = Rc::new(Trace::default());
    let mut session = engine.live_pcm_session(scheduler()).unwrap();
    let mut inputs = LiveTextInputs::default();
    let id = session
        .admit(request(
            wrapped(&tokenizer, "b", &NormalizationOptions::default()),
            UtteranceStart::Continuation,
            10,
            &trace,
        ))
        .unwrap();
    // Prepared IDs must bypass even a captured lexicon that would replace "a".
    inputs.register(id, pronunciation("b"));
    let mut audio = BTreeMap::<StreamId, Vec<f32>>::new();
    for _ in 0..2 {
        inputs
            .step(&mut session, |stream, pcm, _| {
                audio.entry(stream).or_default().extend_from_slice(pcm);
                Ok(())
            })
            .unwrap();
    }
    assert_eq!(session.stream_status(id), Some(StreamStatus::AwaitingText));
    let before = (
        session.stream_admission(id),
        session.reserved_memory_bytes(),
    );
    let mut prepared = wrapped(&tokenizer, "", &NormalizationOptions::default());
    assert_eq!(
        inputs.append_prepared(&mut session, id, &prepared).unwrap(),
        0
    );
    assert_eq!(session.stream_status(id), Some(StreamStatus::AwaitingText));
    assert_eq!(
        (
            session.stream_admission(id),
            session.reserved_memory_bytes(),
        ),
        before
    );
    assert!(trace.appends.borrow().is_empty());

    // 1001 is a decomposed literal replacement in this tokenizer; token 0 is
    // "a", and the vocabulary's final valid row must remain admissible.
    let raw = [1001, 0, ftts_model_qwen::checkpoint::TEXT_VOCAB as u32 - 1];
    prepared.token_ids = TalkerCheckpoint::wrap_target_ids(&raw);
    let original = prepared.clone();
    assert_eq!(
        inputs.append_prepared(&mut session, id, &prepared).unwrap(),
        raw.len()
    );
    assert_eq!(prepared, original);
    assert_eq!(*trace.appends.borrow(), [raw.to_vec()]);
    session.finish_text(id).unwrap();
    let completed = drain(&mut session, &mut inputs, &mut audio);
    assert!(completed[&id].result.is_ok());
    assert_eq!(audio[&id], expected(10, &[1, raw[0], raw[1], raw[2]]));
}

#[test]
fn prepared_controls_reject_invalid_wrappers_vocabulary_and_size_before_model_work() {
    let tokenizer = tokenizer();
    let engine = TtsEngine::new(config()).unwrap();
    let trace = Rc::new(Trace::default());
    let options = NormalizationOptions::default();
    let mut session = engine.live_pcm_session(scheduler()).unwrap();
    let mut inputs = LiveTextInputs::default();
    let id = session
        .admit(request(
            wrapped(&tokenizer, "a", &options),
            UtteranceStart::Continuation,
            10,
            &trace,
        ))
        .unwrap();
    inputs.register(id, options.clone());
    let original = (
        session.stream_admission(id),
        session.reserved_memory_bytes(),
        session.stream_status(id),
    );
    let valid = wrapped(&tokenizer, "b", &options);
    let mut prefix = valid.token_ids.clone();
    prefix[0] = 0;
    let mut suffix = valid.token_ids.clone();
    *suffix.last_mut().unwrap() = 0;
    for token_ids in [
        Vec::new(),
        prefix,
        suffix,
        TalkerCheckpoint::wrap_target_ids(&[ftts_model_qwen::checkpoint::TEXT_VOCAB as u32]),
        TalkerCheckpoint::wrap_target_ids(&[u32::MAX]),
        TalkerCheckpoint::wrap_target_ids(&vec![
            0;
            ftts_core::admission::MAX_CONTEXT_TOKENS as usize
                + 1
        ]),
    ] {
        let prepared = PreparedText::new(token_ids, valid.normalization_trace.clone());
        assert!(matches!(
            inputs.append_prepared(&mut session, id, &prepared),
            Err(FttsError::Input(_))
        ));
        assert_eq!(
            (
                session.stream_admission(id),
                session.reserved_memory_bytes(),
                session.stream_status(id),
            ),
            original
        );
        assert!(trace.appends.borrow().is_empty());
    }
    assert_eq!(inputs.append_prepared(&mut session, id, &valid).unwrap(), 1);
    session.finish_text(id).unwrap();
    let mut audio = BTreeMap::new();
    let completed = drain(&mut session, &mut inputs, &mut audio);
    assert!(completed[&id].result.is_ok());
    assert_eq!(audio[&id], expected(10, &[0, 1]));
}

#[test]
fn prepared_controls_preserve_closed_stream_and_cancellation_errors() {
    let tokenizer = tokenizer();
    let engine = TtsEngine::new(config()).unwrap();
    let trace = Rc::new(Trace::default());
    let options = NormalizationOptions::default();
    let mut session = engine.live_pcm_session(scheduler()).unwrap();
    let mut inputs = LiveTextInputs::default();
    let fresh = session
        .admit(request(
            wrapped(&tokenizer, "a", &options),
            UtteranceStart::Fresh,
            10,
            &trace,
        ))
        .unwrap();
    let finished = session
        .admit(request(
            wrapped(&tokenizer, "a", &options),
            UtteranceStart::Continuation,
            20,
            &trace,
        ))
        .unwrap();
    inputs.register(finished, options.clone());
    session.finish_text(finished).unwrap();
    let pending = request(
        wrapped(&tokenizer, "a", &options),
        UtteranceStart::Continuation,
        30,
        &trace,
    );
    let cancellation = pending.cancellation.clone();
    let cancelled = session.admit(pending).unwrap();
    inputs.register(cancelled, options.clone());
    cancellation.cancel();
    let mut malformed = wrapped(&tokenizer, "b", &options);
    malformed.token_ids.clear();
    for id in [StreamId(u64::MAX), fresh, finished, cancelled] {
        let expected = engine_error(session.check_text_input(id).unwrap_err()).to_string();
        let actual = inputs
            .append_prepared(&mut session, id, &malformed)
            .unwrap_err();
        assert_eq!(actual.to_string(), expected);
        if id == cancelled {
            assert!(matches!(actual, FttsError::Cancelled(_)));
        }
    }
    assert!(trace.appends.borrow().is_empty());
    let mut audio = BTreeMap::new();
    let completed = drain(&mut session, &mut inputs, &mut audio);
    assert!(completed[&cancelled].result.is_err());
    assert!(!audio.contains_key(&cancelled));
    assert_eq!(audio[&fresh], expected(10, &[0]));
    assert_eq!(audio[&finished], expected(20, &[0]));
}

#[test]
fn prepared_control_receipts_distinguish_late_cancellation_from_failed_model_append() {
    let tokenizer = tokenizer();
    let mut bounded = config();
    bounded.admission.max_new_tokens = 512;
    bounded.admission.heuristic_eos_backstop = true;
    let engine = TtsEngine::new(bounded).unwrap();
    let trace = Rc::new(Trace::default());
    let options = NormalizationOptions::default();
    let initial = wrapped(&tokenizer, "a", &options);
    let append = wrapped(&tokenizer, "b", &options);
    let mut session = engine.live_pcm_session(scheduler()).unwrap();
    let mut inputs = LiveTextInputs::default();
    let mut affected = Vec::new();
    for (base, fails) in [(10, false), (20, true)] {
        let mut request = request(initial.clone(), UtteranceStart::Continuation, base, &trace);
        request.generator.fail_append = fails;
        request.generator.cancel_on_append = Some(request.cancellation.clone());
        let id = session.admit(request).unwrap();
        inputs.register(id, options.clone());
        let before = session.stream_prepared_token_count(id).unwrap();
        let before_reservation = session.stream_admission(id).unwrap().predicted_peak_bytes;
        assert_eq!(before, initial.token_ids.len() as u64);
        let error = inputs
            .append_prepared(&mut session, id, &append)
            .unwrap_err();
        if !fails {
            assert!(matches!(error, FttsError::Cancelled(_)));
        }
        assert_eq!(
            session.stream_prepared_token_count(id),
            Some(before + u64::from(!fails)),
            "only a successful model append contributes accepted text"
        );
        // The failed generator may already have allocated new sparse rows; its
        // conservative reservation is intentionally not an acceptance receipt.
        assert!(session.stream_admission(id).unwrap().predicted_peak_bytes > before_reservation);
        affected.push(id);
    }
    let peer = session
        .admit(request(initial, UtteranceStart::Fresh, 30, &trace))
        .unwrap();
    let mut audio = BTreeMap::new();
    let completed = drain(&mut session, &mut inputs, &mut audio);
    for id in affected {
        assert!(completed[&id].result.is_err());
        assert!(!audio.contains_key(&id));
        assert_eq!(session.stream_prepared_token_count(id), None);
    }
    assert_eq!(audio[&peer], expected(30, &[0]));
    assert_eq!(trace.decoder_ends.get(), 3);
}
