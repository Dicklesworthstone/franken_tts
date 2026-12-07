//! The `ftts talk` session wire contract: schema v2.
//!
//! A long-lived session speaks a sibling vocabulary to the one-shot run contract
//! ([`crate::robot`], schema v1): ops arrive on stdin, events leave on stdout under an
//! envelope that adds `session_id` and a monotonic `seq`, and raw PCM flows on a separate
//! channel sequenced by the `audio` events' `byte_offset`/`bytes`. The v1 contract is frozen
//! byte-for-byte by its conformance fixture, so the session vocabulary is versioned
//! separately (v2) instead of growing v1 — the two catalogues are disjoint by design.
//!
//! Everything here is contract, not runtime: the session process itself is bead
//! frankentts-edz0. This module pins the shapes that runtime must speak, validates them
//! through the same strict-closed walk as v1 ([`robot::validate_object`] — parameterized,
//! never forked), freezes the self-description in a conformance fixture, and pins the
//! per-utterance seed derivation with fixed vectors.
//!
//! Bead: frankentts-e3zz.

use serde_json::{Value, json};

use crate::robot::{EventSpec, FieldSpec, Kind, Stream, WireContract, validate_object};

/// The session contract's version, carried by every emitted object.
pub const SESSION_SCHEMA_VERSION: u8 = 2;

/// Maximum wire bytes in one client operation, including its newline. The reader drains
/// oversized frames without retaining them, so even a newline-free producer stays bounded.
pub(crate) const MAX_SESSION_LINE_BYTES: usize = 1_048_576;

/// A session can retain only this many resolved voices and incomplete text tails.
pub(crate) const MAX_SESSION_CONTEXTS: usize = 64;
/// Correlation and context identifiers are bounded in UTF-8 bytes, not characters.
pub(crate) const MAX_SESSION_ID_BYTES: usize = 256;
/// Bound a preset name or local voice path before resolving or quoting it in diagnostics.
pub(crate) const MAX_SESSION_VOICE_BYTES: usize = 4096;
/// Bound one text operation together with the partial word retained from earlier operations.
pub(crate) const MAX_SESSION_TEXT_BYTES: usize = 65_536;
/// The text feed and its receipt reservations use the same bounded capacity.
pub(crate) const SESSION_TEXT_FEED_CAPACITY: usize = 64;
const MAX_SESSION_PENDING_APPENDS: usize = SESSION_TEXT_FEED_CAPACITY + 2;
const MAX_SESSION_DIAGNOSTIC_BYTES: usize = 8192;

pub(crate) fn check_session_context_capacity(
    open_contexts: usize,
    replaces_existing: bool,
) -> Result<(), &'static str> {
    if !replaces_existing && open_contexts >= MAX_SESSION_CONTEXTS {
        Err("the session has 64 open contexts; close a context before opening another")
    } else {
        Ok(())
    }
}

/// Check before allocating or mutating the saved tail, so a refusal is retryable.
pub(crate) fn combine_session_text(tail: &str, text: &str) -> Result<String, &'static str> {
    let length = tail
        .len()
        .checked_add(text.len())
        .filter(|&length| length <= MAX_SESSION_TEXT_BYTES)
        .ok_or("text plus the withheld partial word exceeds 65536 UTF-8 bytes")?;
    let mut combined = String::with_capacity(length);
    combined.push_str(tail);
    combined.push_str(text);
    Ok(combined)
}

#[derive(Debug)]
struct PendingSessionText {
    reservation: u64,
    ids: Vec<u32>,
}

/// Bounded receipt accounting shared by the router and the synthesis observer.
///
/// Enqueueing reserves capacity; it does not make text eligible for a spoken receipt.
/// Only the engine's acceptance event promotes raw target ids into the admitted prefix.
/// The initial wrapped length also counts against the model's strict context ceiling.
#[derive(Debug)]
pub(crate) struct SessionTextLedger {
    admitted_ids: Vec<u32>,
    pending: std::collections::VecDeque<PendingSessionText>,
    accounted_tokens: usize,
    next_reservation: u64,
    failure: Option<&'static str>,
}

impl SessionTextLedger {
    pub(crate) fn new(
        initial_ids: Vec<u32>,
        initial_wrapped_tokens: usize,
    ) -> Result<Self, &'static str> {
        if initial_wrapped_tokens < initial_ids.len() {
            return Err("initial text accounting omitted target tokens");
        }
        Self::check_token_limit(initial_wrapped_tokens)?;
        Ok(Self {
            admitted_ids: initial_ids,
            pending: std::collections::VecDeque::new(),
            accounted_tokens: initial_wrapped_tokens,
            next_reservation: 0,
            failure: None,
        })
    }

    fn check_token_limit(tokens: usize) -> Result<(), &'static str> {
        if u64::try_from(tokens).unwrap_or(u64::MAX) >= ftts_core::admission::MAX_CONTEXT_TOKENS {
            Err("the utterance reaches the model context limit; finish it before sending more text")
        } else {
            Ok(())
        }
    }

    fn check_state(&self) -> Result<(), &'static str> {
        self.failure.map_or(Ok(()), Err)
    }

    pub(crate) fn fail(&mut self, message: &'static str) -> Result<(), &'static str> {
        self.failure = Some(message);
        self.pending.clear();
        Err(message)
    }

    /// Include every queued reservation in the engine's rolling resource check.
    pub(crate) fn requested_tokens(&self, added: usize) -> Result<u64, &'static str> {
        self.check_state()?;
        self.accounted_tokens
            .checked_add(added)
            .and_then(|tokens| u64::try_from(tokens).ok())
            .ok_or("the utterance token count overflowed")
    }

    pub(crate) fn failure(&self) -> Option<&'static str> {
        self.failure
    }

    /// Reserve before sending a control, then release the mutex before trying the queue.
    /// An opaque id lets a failed send undo only its reservation while older acks arrive.
    pub(crate) fn reserve(&mut self, ids: Vec<u32>) -> Result<u64, &'static str> {
        self.check_state()?;
        if self.pending.len() >= MAX_SESSION_PENDING_APPENDS {
            return Err("too many pending text appends; wait for the text feed to drain");
        }
        let total = self
            .accounted_tokens
            .checked_add(ids.len())
            .ok_or("the utterance token count overflowed")?;
        Self::check_token_limit(total)?;
        let reservation = self.next_reservation;
        let next = reservation
            .checked_add(1)
            .ok_or("the utterance exhausted its text reservation identifiers")?;
        self.pending
            .push_back(PendingSessionText { reservation, ids });
        self.accounted_tokens = total;
        self.next_reservation = next;
        Ok(reservation)
    }

    pub(crate) fn rollback(&mut self, reservation: u64) -> Result<(), &'static str> {
        self.check_state()?;
        let Some(index) = self
            .pending
            .iter()
            .position(|pending| pending.reservation == reservation)
        else {
            return self.fail("a failed text send lost its receipt reservation");
        };
        let Some(pending) = self.pending.remove(index) else {
            return self.fail("a failed text send could not release its receipt reservation");
        };
        self.accounted_tokens -= pending.ids.len();
        Ok(())
    }

    pub(crate) fn accept_next(&mut self, added_tokens: u64) -> Result<(), &'static str> {
        self.check_state()?;
        let Some(pending) = self.pending.front() else {
            return self.fail("the engine accepted text without a pending receipt reservation");
        };
        if u64::try_from(pending.ids.len()).unwrap_or(u64::MAX) != added_tokens {
            return self.fail("the engine accepted a different number of target tokens");
        }
        let Some(mut pending) = self.pending.pop_front() else {
            return self.fail("accepted text lost its receipt reservation");
        };
        self.admitted_ids.append(&mut pending.ids);
        Ok(())
    }

    pub(crate) fn reject_next(&mut self) -> Result<(), &'static str> {
        self.check_state()?;
        let Some(pending) = self.pending.pop_front() else {
            return self.fail("the engine rejected text without a pending receipt reservation");
        };
        self.accounted_tokens -= pending.ids.len();
        Ok(())
    }

    /// Reserved raw target ids which have not received an engine outcome.
    pub(crate) fn pending_tokens(&self) -> Result<usize, &'static str> {
        self.check_state()?;
        Ok(self.pending.iter().map(|pending| pending.ids.len()).sum())
    }

    /// Pending and refused chunks never appear here. Invariant failures invalidate receipts.
    pub(crate) fn admitted_ids(&self) -> Result<&[u32], &'static str> {
        self.check_state()?;
        Ok(&self.admitted_ids)
    }
}

/// A framed stdin item. Invalid frames are recoverable: the next call starts at the next line.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum SessionInput {
    Line(String),
    Invalid(&'static str),
    Eof,
}

/// Read exactly one bounded NDJSON frame without letting `read_line` allocate an unbounded
/// string. Keep UTF-8 decoding after framing so a malformed byte sequence cannot discard a
/// later cancel or shutdown operation. This runs only on the dedicated stdin reader thread.
pub(crate) fn read_session_input(
    reader: &mut impl std::io::BufRead,
) -> std::io::Result<SessionInput> {
    let mut bytes = Vec::new();
    let mut oversized = false;
    let mut saw_bytes = false;
    loop {
        let available = match reader.fill_buf() {
            Ok(available) => available,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        };
        if available.is_empty() {
            if !saw_bytes {
                return Ok(SessionInput::Eof);
            }
            break;
        }
        saw_bytes = true;
        let newline = available.iter().position(|&byte| byte == b'\n');
        let consumed = newline.map_or(available.len(), |index| index + 1);
        if !oversized {
            if consumed > MAX_SESSION_LINE_BYTES - bytes.len() {
                oversized = true;
                bytes.clear();
            } else {
                bytes.extend_from_slice(&available[..consumed]);
            }
        }
        reader.consume(consumed);
        if newline.is_some() {
            break;
        }
    }
    if oversized {
        return Ok(SessionInput::Invalid(
            "stdin operation exceeds the 1048576-byte line limit",
        ));
    }
    Ok(match String::from_utf8(bytes) {
        Ok(line) => SessionInput::Line(line),
        Err(_) => SessionInput::Invalid("stdin operation is not valid UTF-8"),
    })
}

/// Envelope fields on every session event, beyond v1's `schema_version` + `event`.
pub const SESSION_COMMON_FIELDS: &[FieldSpec] = &[
    FieldSpec {
        name: "schema_version",
        ty: "u8",
        required: true,
        summary: "contract version; pinned by the frozen fixture",
    },
    FieldSpec {
        name: "event",
        ty: "string",
        required: true,
        summary: "discriminator naming this object's type",
    },
    FieldSpec {
        name: "session_id",
        ty: "string",
        required: true,
        summary: "correlates the events of one session process",
    },
    FieldSpec {
        name: "seq",
        ty: "u64",
        required: true,
        summary: "monotonically increasing per stdout line within the session",
    },
];

/// A named session event, as a constructor for a partially-filled object (the same ergonomic
/// shape as the run contract's [`crate::robot::EventType`], so `schema_version`, `event`,
/// `session_id`, and `seq` cannot be forgotten at a call site).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SessionEvent {
    SessionStart,
    Ack,
    ContextOpen,
    SpeakStart,
    Audio,
    Progress,
    Buffer,
    TextUnderrun,
    SpeakCancelled,
    SpeakComplete,
    ContextClosed,
    SessionEnd,
    SessionError,
    SessionSchema,
}

impl SessionEvent {
    pub const fn name(self) -> &'static str {
        match self {
            Self::SessionStart => "session_start",
            Self::Ack => "ack",
            Self::ContextOpen => "context_open",
            Self::SpeakStart => "speak_start",
            Self::Audio => "audio",
            Self::Progress => "progress",
            Self::Buffer => "buffer",
            Self::TextUnderrun => "text_underrun",
            Self::SpeakCancelled => "speak_cancelled",
            Self::SpeakComplete => "speak_complete",
            Self::ContextClosed => "context_closed",
            Self::SessionEnd => "session_end",
            Self::SessionError => "session_error",
            Self::SessionSchema => "session_schema",
        }
    }

    /// An object carrying the envelope, ready for this event's own fields.
    pub fn object(self, session_id: &str, seq: u64) -> serde_json::Map<String, Value> {
        let mut object = serde_json::Map::new();
        object.insert("schema_version".to_owned(), json!(SESSION_SCHEMA_VERSION));
        object.insert("event".to_owned(), json!(self.name()));
        object.insert("session_id".to_owned(), json!(session_id));
        object.insert("seq".to_owned(), json!(seq));
        object
    }

    /// The catalogue entry for this event.
    pub fn spec(self) -> &'static EventSpec {
        SESSION_EVENTS
            .iter()
            .find(|spec| spec.name == self.name())
            .expect("every SessionEvent variant is catalogued")
    }
}

/// The client-to-server vocabulary: one JSON object per stdin line.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SessionOp {
    Open,
    Say,
    Flush,
    Cancel,
    Close,
    Shutdown,
}

impl SessionOp {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::Say => "say",
            Self::Flush => "flush",
            Self::Cancel => "cancel",
            Self::Close => "close",
            Self::Shutdown => "shutdown",
        }
    }
}

const CONTEXT: FieldSpec = FieldSpec {
    name: "context",
    ty: "string",
    required: true,
    summary: "names one conversation context within the session",
};

const OP_ID: FieldSpec = FieldSpec {
    name: "id",
    ty: "string",
    required: false,
    summary: "optional client correlation id, echoed in the matching ack or session_error",
};

pub const SESSION_EVENTS: &[EventSpec] = &[
    EventSpec {
        name: "session_start",
        kind: Kind::Stream,
        stream: Stream::Events,
        summary: "emitted once when the model is loaded and the session accepts ops",
        fields: &[
            FieldSpec {
                name: "version",
                ty: "string",
                required: true,
                summary: "binary version of the serving process",
            },
            FieldSpec {
                name: "model",
                ty: "string",
                required: true,
                summary: "model digest or artifact identifier in force",
            },
            FieldSpec {
                name: "route",
                ty: "string",
                required: true,
                summary: "kernel route identifier (e.g. the int8 default)",
            },
            FieldSpec {
                name: "pcm",
                ty: "object",
                required: true,
                summary: "negotiated audio shape: s16le/24000 Hz or mulaw-8khz/8000 Hz; mono; mu-law also declares packet_samples=160, packet_bytes=160, packet_ms=20",
            },
            FieldSpec {
                name: "pid",
                ty: "u64",
                required: true,
                summary: "process id of the session, for lifecycle management",
            },
        ],
    },
    EventSpec {
        name: "ack",
        kind: Kind::Stream,
        stream: Stream::Events,
        summary: "acceptance receipt for one well-formed op",
        fields: &[
            FieldSpec {
                name: "id",
                ty: "string|null",
                required: true,
                summary: "the op's client id, or null when the op carried none",
            },
            FieldSpec {
                name: "op",
                ty: "string",
                required: true,
                summary: "the op name being acknowledged",
            },
            FieldSpec {
                name: "context",
                ty: "string|null",
                required: true,
                summary: "the op's context, or null for context-less ops (shutdown)",
            },
            FieldSpec {
                name: "cancel_state",
                ty: "string",
                required: false,
                summary: "reported on request for cancel: active awaits a terminal receipt, buffered discarded unstarted text, idle had no pending speech",
            },
        ],
    },
    EventSpec {
        name: "context_open",
        kind: Kind::Stream,
        stream: Stream::Events,
        summary: "a context exists and its voice is resolved",
        fields: &[
            CONTEXT,
            FieldSpec {
                name: "voice",
                ty: "string",
                required: true,
                summary: "resolved voice descriptor: preset name or file path",
            },
            FieldSpec {
                name: "conditioning",
                ty: "string",
                required: false,
                summary: "xvector accepts live appends; icl buffers its alignment prefix, then accepts live appends",
            },
            FieldSpec {
                name: "language",
                ty: "string",
                required: false,
                summary: "canonical target synthesis language when the open operation specifies language",
            },
            FieldSpec {
                name: "seed",
                ty: "u64",
                required: true,
                summary: "the context seed in force; per-utterance seeds derive from it",
            },
        ],
    },
    EventSpec {
        name: "speak_start",
        kind: Kind::Stream,
        stream: Stream::Events,
        summary: "synthesis began for one utterance",
        fields: &[
            CONTEXT,
            FieldSpec {
                name: "utterance",
                ty: "u64",
                required: true,
                summary: "per-context utterance counter, starting at 0",
            },
            FieldSpec {
                name: "seed",
                ty: "u64",
                required: true,
                summary: "the effective seed for this utterance (derived or overridden)",
            },
        ],
    },
    EventSpec {
        name: "audio",
        kind: Kind::Stream,
        stream: Stream::Events,
        summary: "one encoded audio packet was written and flushed to the audio channel",
        fields: &[
            CONTEXT,
            FieldSpec {
                name: "utterance",
                ty: "u64",
                required: true,
                summary: "which utterance the packet belongs to",
            },
            FieldSpec {
                name: "byte_offset",
                ty: "u64",
                required: true,
                summary: "cumulative offset of this packet's first byte in the session-global \
                          audio stream",
            },
            FieldSpec {
                name: "bytes",
                ty: "u64",
                required: true,
                summary: "packet size in bytes on the audio channel",
            },
            FieldSpec {
                name: "frames",
                ty: "u64",
                required: true,
                summary: "80 ms model frames completed by this packet; mu-law packets may complete zero frames",
            },
            FieldSpec {
                name: "frame_index",
                ty: "u64",
                required: true,
                summary: "index of the 80 ms model frame containing the packet's first sample",
            },
            FieldSpec {
                name: "samples",
                ty: "u64",
                required: false,
                summary: "mu-law only: valid 8 kHz samples in this packet, excluding terminal padding",
            },
            FieldSpec {
                name: "sample_index",
                ty: "u64",
                required: false,
                summary: "mu-law only: index of this packet's first 8 kHz sample within its utterance",
            },
            FieldSpec {
                name: "ttfa_ms",
                ty: "u64",
                required: false,
                summary: "time to first audible sample, present only on an utterance's first \
                          packet",
            },
        ],
    },
    EventSpec {
        name: "progress",
        kind: Kind::Stream,
        stream: Stream::Events,
        summary: "rate-limited (~1/s) generation progress for a speaking utterance",
        fields: &[
            CONTEXT,
            FieldSpec {
                name: "utterance",
                ty: "u64",
                required: true,
                summary: "which utterance is progressing",
            },
            FieldSpec {
                name: "frames_emitted",
                ty: "u64",
                required: true,
                summary: "codec frames delivered so far",
            },
            FieldSpec {
                name: "text_consumed_tokens",
                ty: "u64",
                required: true,
                summary: "tokens the generator has already consumed",
            },
            FieldSpec {
                name: "text_buffered_tokens",
                ty: "u64",
                required: true,
                summary: "tokens appended but not yet consumed",
            },
        ],
    },
    EventSpec {
        name: "buffer",
        kind: Kind::Stream,
        stream: Stream::Events,
        summary: "audio-channel depth: the orchestrator's pacing signal",
        fields: &[
            CONTEXT,
            FieldSpec {
                name: "queued_ms",
                ty: "u64",
                required: true,
                summary: "delivered-but-unconsumed audio, in milliseconds",
            },
        ],
    },
    EventSpec {
        name: "text_underrun",
        kind: Kind::Stream,
        stream: Stream::Events,
        summary: "the generator ran out of text and waited for the client",
        fields: &[
            CONTEXT,
            FieldSpec {
                name: "waited_ms",
                ty: "u64",
                required: true,
                summary: "how long synthesis stalled awaiting text",
            },
        ],
    },
    EventSpec {
        name: "speak_cancelled",
        kind: Kind::Stream,
        stream: Stream::Events,
        summary: "stop with a receipt for delivered audio; mu-law may end within an 80 ms model frame",
        fields: &[
            CONTEXT,
            FieldSpec {
                name: "utterance",
                ty: "u64",
                required: true,
                summary: "which utterance was cut short",
            },
            FieldSpec {
                name: "frames_delivered",
                ty: "u64",
                required: true,
                summary: "complete 80 ms model frames delivered before the stop",
            },
            FieldSpec {
                name: "audio_ms",
                ty: "u64",
                required: true,
                summary: "audio delivered before the stop",
            },
            FieldSpec {
                name: "text_spoken_tokens",
                ty: "u64",
                required: true,
                summary: "UPPER BOUND: target tokens available to the model at the delivered \
                          frames, including partial frames, mu-law filter lookahead and ICL prefill. The \
                          audio may end mid-way through this prefix",
            },
            FieldSpec {
                name: "spoken_text",
                ty: "string",
                required: true,
                summary: "tokenizer-decoded CONSUMED prefix — a safe upper bound on what was \
                          heard, never less. Exact audio<->text alignment is not claimed; an \
                          orchestrator rewriting its turn chooses between possible repetition \
                          (trim harder) and possible phantom context (keep the bound)",
            },
        ],
    },
    EventSpec {
        name: "speak_complete",
        kind: Kind::Stream,
        stream: Stream::Events,
        summary: "an utterance finished on its own (EOS)",
        fields: &[
            CONTEXT,
            FieldSpec {
                name: "utterance",
                ty: "u64",
                required: true,
                summary: "which utterance completed",
            },
            FieldSpec {
                name: "frames",
                ty: "u64",
                required: true,
                summary: "total codec frames",
            },
            FieldSpec {
                name: "audio_ms",
                ty: "u64",
                required: true,
                summary: "total audio duration",
            },
            FieldSpec {
                name: "ttfa_ms",
                ty: "u64",
                required: true,
                summary: "time to first audible sample for this utterance",
            },
            FieldSpec {
                name: "rtf",
                ty: "number",
                required: true,
                summary: "real-time factor: synthesis wall time over audio duration",
            },
        ],
    },
    EventSpec {
        name: "context_closed",
        kind: Kind::Stream,
        stream: Stream::Events,
        summary: "a context is finished; its id may be reused by a later open",
        fields: &[CONTEXT],
    },
    EventSpec {
        name: "session_end",
        kind: Kind::Stream,
        stream: Stream::Events,
        summary: "the session drained and is exiting cleanly",
        fields: &[],
    },
    EventSpec {
        name: "session_error",
        kind: Kind::Stream,
        stream: Stream::Events,
        summary: "a rejected op or a session-level problem; the session survives op errors",
        fields: &[
            FieldSpec {
                name: "kind",
                ty: "string",
                required: true,
                summary: "stable error class the client can branch on",
            },
            FieldSpec {
                name: "message",
                ty: "string",
                required: true,
                summary: "what happened, naming the offending value",
            },
            FieldSpec {
                name: "remediation",
                ty: "string",
                required: true,
                summary: "the action that fixes it",
            },
        ],
    },
    EventSpec {
        name: "session_schema",
        kind: Kind::Reply,
        stream: Stream::Events,
        summary: "self-description of this contract, printed by `ftts robot schema session`",
        fields: &[
            FieldSpec {
                name: "contract",
                ty: "string",
                required: true,
                summary: "always \"session\"; distinguishes the reply from the v1 run schema",
            },
            FieldSpec {
                name: "events",
                ty: "array",
                required: true,
                summary: "the event catalogue",
            },
            FieldSpec {
                name: "ops",
                ty: "array",
                required: true,
                summary: "the op catalogue",
            },
            FieldSpec {
                name: "stdin_contract",
                ty: "string",
                required: true,
                summary: "how a client drives the session",
            },
            FieldSpec {
                name: "audio_contract",
                ty: "string",
                required: true,
                summary: "how encoded audio reaches the client and how it is sequenced",
            },
            FieldSpec {
                name: "seed_derivation",
                ty: "string",
                required: true,
                summary: "the pinned per-utterance seed function",
            },
            FieldSpec {
                name: "environment_variables",
                ty: "array",
                required: true,
                summary: "environment knobs the session reads",
            },
            FieldSpec {
                name: "exit_codes",
                ty: "object",
                required: true,
                summary: "every documented exit code, including the session-transport code",
            },
        ],
    },
];

pub const SESSION_OPS: &[EventSpec] = &[
    EventSpec {
        name: "open",
        kind: Kind::Stream,
        stream: Stream::Events,
        summary: "create a context with a resolved voice and a context seed",
        fields: &[
            CONTEXT,
            FieldSpec {
                name: "voice",
                ty: "string",
                required: false,
                summary: "preset name, .spk or .ftvoice path, or voice-card image path; default voice when \
                          absent",
            },
            FieldSpec {
                name: "language",
                ty: "string",
                required: false,
                summary: "target synthesis language name, two-letter ISO alias, or auto; inherits the talk --language setting when absent",
            },
            FieldSpec {
                name: "seed",
                ty: "u64",
                required: false,
                summary: "context seed; derived from the session default when absent",
            },
            OP_ID,
        ],
    },
    EventSpec {
        name: "say",
        kind: Kind::Stream,
        stream: Stream::Events,
        summary: "speak text in a context; continue:true holds the utterance open for appends",
        fields: &[
            CONTEXT,
            FieldSpec {
                name: "text",
                ty: "string",
                required: true,
                summary: "text to speak; chunks concatenate verbatim across says",
            },
            FieldSpec {
                name: "continue",
                ty: "bool",
                required: false,
                summary: "keep the utterance open for further say ops (default false)",
            },
            FieldSpec {
                name: "seed",
                ty: "u64",
                required: false,
                summary: "per-utterance seed override; the first buffered seed applies unless final say overrides it before synthesis starts",
            },
            OP_ID,
        ],
    },
    EventSpec {
        name: "flush",
        kind: Kind::Stream,
        stream: Stream::Events,
        summary: "commit buffered text or finish the active text stream",
        fields: &[CONTEXT, OP_ID],
    },
    EventSpec {
        name: "cancel",
        kind: Kind::Stream,
        stream: Stream::Events,
        summary: "discard buffered text or stop the speaking utterance at the next frame boundary",
        fields: &[
            CONTEXT,
            FieldSpec {
                name: "report_state",
                ty: "bool",
                required: false,
                summary: "when true, require an id and report the cancellation state in its ack, including an idle open context",
            },
            OP_ID,
        ],
    },
    EventSpec {
        name: "close",
        kind: Kind::Stream,
        stream: Stream::Events,
        summary: "finish and remove a context",
        fields: &[CONTEXT, OP_ID],
    },
    EventSpec {
        name: "shutdown",
        kind: Kind::Stream,
        stream: Stream::Events,
        summary: "drain and exit the session cleanly",
        fields: &[OP_ID],
    },
];

/// The v2 session event contract.
pub(crate) fn session_contract() -> WireContract {
    WireContract {
        version: Some(SESSION_SCHEMA_VERSION),
        discriminator: "event",
        common: SESSION_COMMON_FIELDS,
        catalogue: SESSION_EVENTS,
    }
}

/// The session op contract: unversioned client-to-server objects, strict-closed all the same.
pub(crate) fn session_op_contract() -> WireContract {
    WireContract {
        version: None,
        discriminator: "op",
        common: &[],
        catalogue: SESSION_OPS,
    }
}

/// Check one session event against the v2 catalogue. An empty result means it conforms.
pub fn validate_session_event(value: &Value) -> Vec<String> {
    validate_object(value, &session_contract())
}

/// Check one client op against the v2 catalogue. An empty result means it conforms.
pub fn validate_session_op(value: &Value) -> Vec<String> {
    let mut errors = validate_object(value, &session_op_contract());
    if value.get("report_state").and_then(Value::as_bool) == Some(true)
        && value.get("id").and_then(Value::as_str).is_none()
    {
        errors.push("report_state requires a client id for its acknowledgement".to_owned());
    }
    for field in ["id", "context"] {
        if value
            .get(field)
            .and_then(Value::as_str)
            .is_some_and(|text| text.len() > MAX_SESSION_ID_BYTES)
        {
            errors.push(format!(
                "{field} exceeds {MAX_SESSION_ID_BYTES} UTF-8 bytes"
            ));
        }
    }
    if value
        .get("voice")
        .and_then(Value::as_str)
        .is_some_and(|voice| voice.len() > MAX_SESSION_VOICE_BYTES)
    {
        errors.push(format!(
            "voice exceeds {MAX_SESSION_VOICE_BYTES} UTF-8 bytes; use a shorter preset name or path"
        ));
    }
    if value
        .get("language")
        .and_then(Value::as_str)
        .is_some_and(|language| language.len() > 32)
    {
        errors.push("language exceeds 32 UTF-8 bytes".to_owned());
    }
    if value
        .get("text")
        .and_then(Value::as_str)
        .is_some_and(|text| text.len() > MAX_SESSION_TEXT_BYTES)
    {
        errors.push(format!("text exceeds {MAX_SESSION_TEXT_BYTES} UTF-8 bytes"));
    }
    bounded_session_diagnostics(errors)
}

/// Unknown operation and field names are caller-controlled too. Bound their echo
/// before it enters the output queue, including the separators used by the router.
fn bounded_session_diagnostics(errors: Vec<String>) -> Vec<String> {
    const TRUNCATED: &str = " [truncated]";
    let mut bounded = Vec::new();
    let mut used = 0;
    for error in errors {
        let separator = if bounded.is_empty() { 0 } else { 2 };
        let available = MAX_SESSION_DIAGNOSTIC_BYTES.saturating_sub(used + separator);
        if error.len() <= available {
            used += separator + error.len();
            bounded.push(error);
            continue;
        }
        if available >= TRUNCATED.len() {
            let mut end = available - TRUNCATED.len();
            while !error.is_char_boundary(end) {
                end -= 1;
            }
            let mut brief = String::with_capacity(end + TRUNCATED.len());
            brief.push_str(&error[..end]);
            brief.push_str(TRUNCATED);
            bounded.push(brief);
        }
        break;
    }
    bounded
}

/// The pinned per-utterance seed derivation, part of the frozen contract.
///
/// `effective = splitmix64(context_seed ^ utterance_index)`, with splitmix64 exactly as
/// published (Steele, Lea, Flood 2014): add the golden gamma, then two xor-multiply rounds.
/// Deriving per utterance (instead of reusing the context seed verbatim) makes every
/// utterance independently reproducible given `(context_seed, N)` or its override; a fixed
/// derivation (instead of a std hasher) makes a replay on a future build derive the same
/// seeds. Fixed input/output vectors are asserted in this module's tests.
#[must_use]
pub fn utterance_seed(context_seed: u64, utterance_index: u64) -> u64 {
    splitmix64(context_seed ^ utterance_index)
}

fn splitmix64(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The full exit-code map, including the session-transport code that postdates the frozen
/// v1 schema document. The v1 map stays byte-frozen; this one is the talk process's truth.
fn session_exit_codes() -> std::collections::BTreeMap<String, String> {
    use crate::error::FttsExitCode;
    [
        FttsExitCode::Success,
        FttsExitCode::Generic,
        FttsExitCode::Usage,
        FttsExitCode::ModelNotFound,
        FttsExitCode::Input,
        FttsExitCode::BudgetTimeout,
        FttsExitCode::Cancelled,
        FttsExitCode::ArtifactFormat,
        FttsExitCode::EnrollmentQualityRefusal,
        FttsExitCode::SessionTransport,
    ]
    .into_iter()
    .map(|code| (code.as_u8().to_string(), code.description().to_owned()))
    .collect()
}

/// The machine-readable self-description printed by `ftts robot schema session`.
pub fn session_schema_document(environment_variables: &[&str]) -> Value {
    let render = |contract: &WireContract| {
        contract
            .catalogue
            .iter()
            .map(|spec| {
                let fields: Vec<Value> = contract
                    .common
                    .iter()
                    .chain(spec.fields.iter())
                    .map(|field| {
                        json!({
                            "name": field.name,
                            "type": field.ty,
                            "required": field.required,
                            "summary": field.summary,
                        })
                    })
                    .collect();
                json!({
                    "name": spec.name,
                    "kind": spec.kind.as_str(),
                    "stream": spec.stream.as_str(),
                    "summary": spec.summary,
                    "fields": fields,
                })
            })
            .collect::<Vec<Value>>()
    };
    let contract = session_contract();
    let ops = session_op_contract();

    let mut object = SessionEvent::SessionSchema.object("schema", 0);
    object.insert("contract".to_owned(), json!("session"));
    object.insert("events".to_owned(), json!(render(&contract)));
    object.insert("ops".to_owned(), json!(render(&ops)));
    object.insert(
        "stdin_contract".to_owned(),
        json!(
            "one JSON object per line; unknown fields are rejected; a malformed line yields \
               session_error and the session survives"
        ),
    );
    object.insert(
        "audio_contract".to_owned(),
        json!(
            "raw mono audio on a separate channel, negotiated by session_start.pcm: \
               s16le at 24 kHz by default, or --format mulaw-8khz for G.711 mu-law at \
               8 kHz in 160-byte 20 ms packets; audio events' byte_offset/bytes sequence \
               the session-global stream; mu-law samples/sample_index count 8 kHz samples, \
               while frames/frame_index count completed/containing 80 ms model frames; \
               packets are flushed as available, without real-time pacing or transport headers"
        ),
    );
    object.insert(
        "seed_derivation".to_owned(),
        json!(
            "effective_seed(context_seed, utterance_index) = splitmix64(context_seed ^ \
               utterance_index), pinned with fixed vectors"
        ),
    );
    object.insert(
        "environment_variables".to_owned(),
        json!(environment_variables),
    );
    object.insert("exit_codes".to_owned(), json!(session_exit_codes()));
    Value::Object(object)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_input_limits_count_utf8_bytes_and_keep_control_ops_available() {
        let mut operation = json!({
            "op": "say",
            "context": "c".repeat(MAX_SESSION_ID_BYTES),
            "id": "i".repeat(MAX_SESSION_ID_BYTES),
            "text": "x".repeat(MAX_SESSION_TEXT_BYTES),
        });
        assert!(validate_session_op(&operation).is_empty());
        operation["context"] = json!("é".repeat(MAX_SESSION_ID_BYTES / 2 + 1));
        operation["id"] = json!("x".repeat(MAX_SESSION_ID_BYTES + 1));
        operation["text"] = json!("x".repeat(MAX_SESSION_TEXT_BYTES + 1));
        let errors = validate_session_op(&operation);
        assert!(
            errors
                .iter()
                .any(|error| error.starts_with("context exceeds"))
        );
        assert!(errors.iter().any(|error| error.starts_with("id exceeds")));
        assert!(errors.iter().any(|error| error.starts_with("text exceeds")));
        assert!(validate_session_op(&json!({"op": "cancel", "context": "c"})).is_empty());
        assert!(validate_session_op(&json!({"op": "shutdown"})).is_empty());
        let mut open = json!({
            "op": "open",
            "context": "c",
            "voice": "v".repeat(MAX_SESSION_VOICE_BYTES),
        });
        assert!(validate_session_op(&open).is_empty());
        open["voice"] = json!("é".repeat(MAX_SESSION_VOICE_BYTES / 2 + 1));
        assert!(
            validate_session_op(&open)
                .iter()
                .any(|error| error.starts_with("voice exceeds"))
        );
    }

    #[test]
    fn oversized_unknown_names_cannot_amplify_the_event_queue() {
        let mut operation = json!({"op": "shutdown"});
        operation
            .as_object_mut()
            .unwrap()
            .insert("é".repeat(MAX_SESSION_LINE_BYTES / 2 - 64), Value::Null);
        let errors = validate_session_op(&operation);
        let message = errors.join("; ");
        assert!(message.contains("unknown field"));
        assert!(message.ends_with(" [truncated]"));
        assert!(message.len() <= MAX_SESSION_DIAGNOSTIC_BYTES);
        assert!(std::str::from_utf8(message.as_bytes()).is_ok());

        let many = bounded_session_diagnostics(vec!["problem".repeat(100); 100]);
        assert!(many.len() > 1);
        assert!(many.join("; ").len() <= MAX_SESSION_DIAGNOSTIC_BYTES);
    }

    #[test]
    fn context_limit_allows_replacement_but_requires_closing_before_growth() {
        assert!(check_session_context_capacity(MAX_SESSION_CONTEXTS - 1, false).is_ok());
        assert!(check_session_context_capacity(MAX_SESSION_CONTEXTS, false).is_err());
        assert!(check_session_context_capacity(MAX_SESSION_CONTEXTS, true).is_ok());
    }

    #[test]
    fn repeated_partial_words_cannot_grow_a_context_tail_past_its_limit() {
        let mut tail = String::new();
        for _ in 0..64 {
            tail = combine_session_text(&tail, &"x".repeat(1024)).unwrap();
        }
        assert_eq!(tail.len(), MAX_SESSION_TEXT_BYTES);
        assert!(combine_session_text(&tail, "é").is_err());
        assert_eq!(tail.len(), MAX_SESSION_TEXT_BYTES);
        assert_eq!(combine_session_text("", &tail).unwrap(), tail);
    }

    #[test]
    fn receipt_excludes_queued_and_rejected_text_but_keeps_later_accepted_ids() {
        let mut ledger = SessionTextLedger::new(vec![10], 9).unwrap();
        ledger.reserve(vec![11, 12]).unwrap();
        ledger.reserve(vec![13]).unwrap();
        assert_eq!(ledger.admitted_ids().unwrap(), [10]);
        ledger.reject_next().unwrap();
        assert_eq!(ledger.admitted_ids().unwrap(), [10]);
        ledger.accept_next(1).unwrap();
        assert_eq!(ledger.admitted_ids().unwrap(), [10, 13]);
        assert_eq!(ledger.accounted_tokens, 10);
        assert!(ledger.pending.is_empty());
    }

    #[test]
    fn failed_send_rollback_survives_older_engine_acceptance() {
        let mut ledger = SessionTextLedger::new(vec![10], 9).unwrap();
        ledger.reserve(vec![11]).unwrap();
        ledger.reserve(vec![12]).unwrap();
        let unsent = ledger.reserve(vec![13, 14]).unwrap();
        // The observer may retire older text after the router releases the mutex
        // but before try_send reports Full or Disconnected.
        ledger.accept_next(1).unwrap();
        ledger.rollback(unsent).unwrap();
        ledger.accept_next(1).unwrap();
        assert_eq!(ledger.admitted_ids().unwrap(), [10, 11, 12]);
        assert_eq!(ledger.accounted_tokens, 11);
        assert!(ledger.pending.is_empty());
    }

    #[test]
    fn initial_and_pending_tokens_share_the_strict_model_context_ceiling() {
        let ceiling = usize::try_from(ftts_core::admission::MAX_CONTEXT_TOKENS).unwrap();
        assert!(SessionTextLedger::new(vec![10], ceiling).is_err());
        let mut ledger = SessionTextLedger::new(vec![10], ceiling - 2).unwrap();
        ledger.reserve(vec![11]).unwrap();
        assert!(ledger.reserve(vec![12]).is_err());
        assert_eq!(ledger.admitted_ids().unwrap(), [10]);
        ledger.reject_next().unwrap();
        ledger.reserve(vec![13]).unwrap();
        ledger.accept_next(1).unwrap();
        assert_eq!(ledger.admitted_ids().unwrap(), [10, 13]);
        assert!(ledger.reserve(vec![14]).is_err());
    }

    #[test]
    fn empty_acceptance_retires_one_reservation_without_shifting_receipts() {
        let mut ledger = SessionTextLedger::new(vec![10], 9).unwrap();
        ledger.reserve(Vec::new()).unwrap();
        ledger.reserve(vec![11]).unwrap();
        ledger.accept_next(0).unwrap();
        ledger.accept_next(1).unwrap();
        assert_eq!(ledger.admitted_ids().unwrap(), [10, 11]);
        assert!(ledger.pending.is_empty());
    }

    #[test]
    fn pending_empty_chunks_and_inconsistent_engine_outcomes_are_bounded() {
        let mut ledger = SessionTextLedger::new(vec![10], 9).unwrap();
        for _ in 0..MAX_SESSION_PENDING_APPENDS {
            ledger.reserve(Vec::new()).unwrap();
        }
        assert!(ledger.reserve(Vec::new()).is_err());
        ledger.accept_next(0).unwrap();
        assert!(ledger.reserve(Vec::new()).is_ok());

        let mut mismatch = SessionTextLedger::new(vec![10], 9).unwrap();
        mismatch.reserve(vec![11]).unwrap();
        assert!(mismatch.accept_next(2).is_err());
        assert!(mismatch.admitted_ids().is_err());
        assert!(mismatch.reserve(vec![12]).is_err());
        let mut missing = SessionTextLedger::new(vec![10], 9).unwrap();
        assert!(missing.reject_next().is_err());
        assert!(missing.admitted_ids().is_err());
    }

    #[test]
    fn stdin_frames_survive_small_buffers_crlf_and_a_final_unterminated_line() {
        use std::io::{BufReader, Cursor};
        let mut input =
            BufReader::with_capacity(1, Cursor::new("你好\r\n\n{\"op\":\"shutdown\"}".as_bytes()));
        assert_eq!(
            read_session_input(&mut input).unwrap(),
            SessionInput::Line("你好\r\n".to_owned())
        );
        assert_eq!(
            read_session_input(&mut input).unwrap(),
            SessionInput::Line("\n".to_owned())
        );
        assert_eq!(
            read_session_input(&mut input).unwrap(),
            SessionInput::Line("{\"op\":\"shutdown\"}".to_owned())
        );
        assert_eq!(read_session_input(&mut input).unwrap(), SessionInput::Eof);
    }

    #[test]
    fn stdin_line_limit_includes_delimiter_and_accepts_the_exact_boundary() {
        use std::io::{BufReader, Cursor};
        let mut boundary = vec![b'x'; MAX_SESSION_LINE_BYTES - 1];
        boundary.push(b'\n');
        let mut input = BufReader::with_capacity(31, Cursor::new(boundary));
        let SessionInput::Line(line) = read_session_input(&mut input).unwrap() else {
            panic!("exactly bounded frame must be accepted");
        };
        assert_eq!(line.len(), MAX_SESSION_LINE_BYTES);
        assert_eq!(read_session_input(&mut input).unwrap(), SessionInput::Eof);
    }

    #[test]
    fn oversized_stdin_frame_is_drained_before_the_following_cancel() {
        use std::io::{BufReader, Cursor, Read};
        // Generate the oversized input lazily; the reader must discard it chunk by chunk.
        let source = std::io::repeat(b'x')
            .take((MAX_SESSION_LINE_BYTES as u64) * 4)
            .chain(Cursor::new(b"\n{\"op\":\"cancel\",\"context\":\"c\"}\n"));
        let mut input = BufReader::with_capacity(37, source);
        assert!(matches!(
            read_session_input(&mut input).unwrap(),
            SessionInput::Invalid(_)
        ));
        assert_eq!(
            read_session_input(&mut input).unwrap(),
            SessionInput::Line("{\"op\":\"cancel\",\"context\":\"c\"}\n".to_owned())
        );
        assert_eq!(read_session_input(&mut input).unwrap(), SessionInput::Eof);
    }

    #[test]
    fn invalid_utf8_stdin_frame_does_not_hide_a_later_shutdown() {
        use std::io::{BufReader, Cursor};
        let mut input = BufReader::with_capacity(2, Cursor::new(b"\xff\n{\"op\":\"shutdown\"}\n"));
        assert!(matches!(
            read_session_input(&mut input).unwrap(),
            SessionInput::Invalid(_)
        ));
        assert_eq!(
            read_session_input(&mut input).unwrap(),
            SessionInput::Line("{\"op\":\"shutdown\"}\n".to_owned())
        );
    }

    #[test]
    fn oversized_unterminated_stdin_frame_is_rejected_at_eof() {
        use std::io::{BufReader, Read};
        let source = std::io::repeat(b'x').take(MAX_SESSION_LINE_BYTES as u64 + 1);
        let mut input = BufReader::with_capacity(41, source);
        assert!(matches!(
            read_session_input(&mut input).unwrap(),
            SessionInput::Invalid(_)
        ));
        assert_eq!(read_session_input(&mut input).unwrap(), SessionInput::Eof);
    }

    #[test]
    fn stdin_io_failure_is_not_reported_as_clean_eof() {
        struct BrokenInput;
        impl std::io::Read for BrokenInput {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                Err(std::io::ErrorKind::PermissionDenied.into())
            }
        }
        let mut input = std::io::BufReader::new(BrokenInput);
        assert_eq!(
            read_session_input(&mut input).unwrap_err().kind(),
            std::io::ErrorKind::PermissionDenied
        );
    }

    /// The derivation is a frozen contract: these vectors are load-bearing for replay.
    #[test]
    fn utterance_seed_matches_its_pinned_vectors() {
        let cases = [
            (0_u64, 0_u64, 0xe220_a839_7b1d_cdaf_u64),
            (7, 1, 0xbd64_a5d9_adef_e000),
            (0xDEAD_BEEF, 42, 0xdf4d_f98c_dad6_1b87),
            (u64::MAX, 999, 0xb256_9106_6218_4be2),
        ];
        for (context_seed, index, expected) in cases {
            assert_eq!(
                utterance_seed(context_seed, index),
                expected,
                "context_seed {context_seed:#x}, utterance {index}"
            );
        }
    }

    fn minimal_event(name: &str) -> Value {
        let spec = SESSION_EVENTS
            .iter()
            .find(|spec| spec.name == name)
            .expect("catalogued event");
        let mut object = SessionEvent::SessionSchema.object("s", 0);
        object.insert("event".to_owned(), json!(name));
        for field in spec.fields.iter().filter(|field| field.required) {
            let value = match field.ty.strip_suffix("|null") {
                Some(_) => Value::Null,
                None => match field.ty {
                    "string" => json!("x"),
                    "bool" => json!(true),
                    "object" => json!({}),
                    "array" => json!([]),
                    "number" => json!(1.5),
                    _ => json!(1),
                },
            };
            object.insert(field.name.to_owned(), value);
        }
        Value::Object(object)
    }

    fn minimal_op(name: &str) -> Value {
        let spec = SESSION_OPS
            .iter()
            .find(|spec| spec.name == name)
            .expect("catalogued op");
        let mut object = serde_json::Map::new();
        object.insert("op".to_owned(), json!(name));
        for field in spec.fields.iter().filter(|field| field.required) {
            object.insert(
                field.name.to_owned(),
                match field.ty {
                    "string" => json!("x"),
                    _ => json!(1),
                },
            );
        }
        Value::Object(object)
    }

    #[test]
    fn every_catalogued_session_event_validates_minimally() {
        for spec in SESSION_EVENTS {
            let problems = validate_session_event(&minimal_event(spec.name));
            assert!(problems.is_empty(), "{}: {problems:?}", spec.name);
        }
    }

    #[test]
    fn every_catalogued_session_op_validates_minimally() {
        for spec in SESSION_OPS {
            let problems = validate_session_op(&minimal_op(spec.name));
            assert!(problems.is_empty(), "{}: {problems:?}", spec.name);
        }
    }

    #[test]
    fn session_events_reject_unknown_fields_and_wrong_envelopes() {
        let mut event = minimal_event("buffer");
        event
            .as_object_mut()
            .expect("object")
            .insert("extra".to_owned(), json!(1));
        let problems = validate_session_event(&event);
        assert!(
            problems
                .iter()
                .any(|problem| problem.contains("unknown field `extra`")),
            "{problems:?}"
        );

        // A v1-stamped object is not a session event, and vice versa.
        let mut wrong_version = minimal_event("ack");
        wrong_version["schema_version"] = json!(1);
        assert!(
            validate_session_event(&wrong_version)
                .iter()
                .any(|problem| problem.contains("schema_version")),
            "a v1 stamp must not validate as v2"
        );
    }

    #[test]
    fn session_ops_reject_unknown_fields_and_require_their_discriminator() {
        let mut op = minimal_op("open");
        op.as_object_mut()
            .expect("object")
            .insert("voice".to_owned(), json!("matt"));
        assert!(validate_session_op(&op).is_empty());

        op.as_object_mut()
            .expect("object")
            .insert("bogus".to_owned(), json!(true));
        let problems = validate_session_op(&op);
        assert!(
            problems
                .iter()
                .any(|problem| problem.contains("unknown field `bogus`")),
            "{problems:?}"
        );

        let problems = validate_session_op(&json!({"context": "c1"}));
        assert!(
            problems
                .iter()
                .any(|problem| problem.contains("`op` discriminator")),
            "{problems:?}"
        );
    }

    #[test]
    fn the_schema_document_satisfies_its_own_contract() {
        let document = session_schema_document(&[]);
        let problems = validate_session_event(&document);
        assert!(problems.is_empty(), "{problems:?}");
    }

    #[test]
    fn the_session_exit_code_map_is_total() {
        let map = session_exit_codes();
        let all = [
            crate::error::FttsExitCode::Success,
            crate::error::FttsExitCode::Generic,
            crate::error::FttsExitCode::Usage,
            crate::error::FttsExitCode::ModelNotFound,
            crate::error::FttsExitCode::Input,
            crate::error::FttsExitCode::BudgetTimeout,
            crate::error::FttsExitCode::Cancelled,
            crate::error::FttsExitCode::ArtifactFormat,
            crate::error::FttsExitCode::EnrollmentQualityRefusal,
            crate::error::FttsExitCode::SessionTransport,
        ];
        for code in all {
            assert!(
                map.contains_key(&code.as_u8().to_string()),
                "exit code {} ({}) is missing from the session document",
                code.as_u8(),
                code.description()
            );
        }
        assert!(
            map.contains_key("9"),
            "the transport code must be published"
        );
    }
}
