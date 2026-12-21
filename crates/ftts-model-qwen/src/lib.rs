#![forbid(unsafe_code)]

//! Safe Qwen3-TTS model orchestration.

pub mod af3;
pub mod certification;
pub mod checkpoint;
pub mod codec;
pub mod drafter_ladder;
pub mod driver;
pub mod enrollment;
pub mod generate;
pub mod hot_pack;
mod locale;
pub mod microdecoder;
pub mod prompt;
mod pronunciation;
pub mod sampler;
pub mod speaker;
pub mod speech_encoder;
pub mod streaming;
pub mod surgery;
pub mod talker;
mod taps;
pub mod tokenizer;

/// Identifies this crate's scaffold revision.
pub const SCAFFOLD_REVISION: u8 = 1;

#[cfg(test)]
#[global_allocator]
static GLOBAL_ALLOC: ftts_kernels::test_alloc::CountingAlloc =
    ftts_kernels::test_alloc::CountingAlloc;
