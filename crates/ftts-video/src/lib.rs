//! ftts-video — the branded renderer behind `ftts make-video`.
//!
//! Takes synthesized speech (a WAV) and produces a share-ready 1920×1080
//! video: a Ken Burns pass over the FrankenTTS illustration, a live waveform
//! lane, and the project's overlay text with the voice's name. Every frame
//! is rendered by memory-safe Rust in this crate; the only external step is
//! the optional H.264+AAC encode through the first available system encoder
//! (the same contract as `ftts say`'s `.m4a` path). Without an encoder the
//! renderer still ships its native pair: YUV4MPEG2 video + WAV audio.
//!
//! Design lineage: the glyph pipeline consumes `fmd-font` outlines
//! (franken_markdown's clean-room font subsystem, the same engine
//! franken_manim's Scribe builds on), and the native-output-or-typed-refusal
//! encoder boundary mirrors franken_manim's ffmpeg protocol.

#![cfg_attr(windows, feature(windows_by_handle))]

pub mod encode;
pub mod kenburns;
pub mod overlay;
pub mod qoi;
pub mod raster;
pub mod wav;
pub mod waveform;
pub mod yuv;

use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// The illustration from the repository README, compiled in as QOI.
const ILLUSTRATION_QOI: &[u8] = include_bytes!("../assets/illustration.qoi");

pub const WIDTH: usize = 1920;
pub const HEIGHT: usize = 1080;
pub const FPS: u32 = 30;

/// What to render.
pub struct VideoRequest<'a> {
    /// The finished speech audio (PCM WAV path).
    pub audio: &'a Path,
    /// Destination: `.mp4` (system encoder) or `.y4m` (native).
    pub output: &'a Path,
    /// Voice name shown in the pill, e.g. `Matt` or a custom voice's stem.
    pub voice_label: &'a str,
}

/// Rendering progress, reported once per percent step.
pub struct Progress {
    pub frame: usize,
    pub total_frames: usize,
}

enum Sink {
    Encoder(encode::EncoderSink),
    Y4m(BufWriter<fs::File>),
}

/// Everything needed to draw any frame of the branded video, host-agnostic.
///
/// The CLI drives this through [`render`] into Y4M/ffmpeg; the iOS app drives it through
/// `ftts-ffi` into `AVAssetWriter`, where the system's hardware H.264 encoder replaces
/// ffmpeg. One implementation, two encoders — the frames are identical by construction.
pub struct FrameRenderer {
    scene: WindowedFrameRenderer,
    samples: Vec<f32>,
}

/// Immutable scene for hosts that read one frame's PCM from a seekable source.
/// Its storage is independent of the recording's duration.
pub struct WindowedFrameRenderer {
    background: qoi::Image,
    overlay: raster::Surface,
    sample_count: usize,
    sample_rate: u32,
    total_frames: usize,
}

// Any frame may render concurrently against the shared immutable scene.
const _: fn() = || {
    fn requires_sync<T: Sync>() {}
    requires_sync::<FrameRenderer>();
    requires_sync::<WindowedFrameRenderer>();
};

impl FrameRenderer {
    /// Build a renderer over finished speech PCM (mono, any positive sample rate).
    ///
    /// # Errors
    /// When the audio geometry is invalid or the embedded assets cannot be decoded.
    pub fn new(samples: Vec<f32>, sample_rate: u32, voice_label: &str) -> Result<Self, String> {
        Ok(Self {
            scene: WindowedFrameRenderer::new(samples.len(), sample_rate, voice_label)?,
            samples,
        })
    }

    #[must_use]
    pub fn total_frames(&self) -> usize {
        self.scene.total_frames()
    }

    /// Draw one frame as BGRA32, leaving any row padding unmodified.
    ///
    /// # Panics
    /// If the row stride or buffer is too small.
    pub fn render_into_bgra(&self, frame: usize, bgra: &mut [u8], stride: usize) {
        assert!(stride >= WIDTH * 4, "stride must cover a BGRA row");
        assert!(bgra.len() >= stride * HEIGHT, "bgra must hold HEIGHT rows");
        let mut rgb = vec![0; WIDTH * HEIGHT * 3];
        self.render_into(frame, &mut rgb);
        rgb_to_bgra(&rgb, bgra, stride);
    }

    /// Draw frame `frame` into `rgb`, which must be `WIDTH * HEIGHT * 3` bytes.
    ///
    /// # Panics
    /// If `rgb` has the wrong length.
    pub fn render_into(&self, frame: usize, rgb: &mut [u8]) {
        assert_eq!(rgb.len(), WIDTH * HEIGHT * 3, "rgb must be WIDTH*HEIGHT*3");
        self.scene.draw(frame, &self.samples, 0, rgb);
    }
}

impl WindowedFrameRenderer {
    /// Build the scene without reading or retaining any PCM.
    ///
    /// # Errors
    /// Returns an error for invalid audio geometry or undecodable assets.
    pub fn new(sample_count: usize, sample_rate: u32, voice_label: &str) -> Result<Self, String> {
        if sample_count == 0 || sample_rate == 0 {
            return Err("video needs non-empty audio and a positive sample rate".to_owned());
        }
        let duration = sample_count as f64 / f64::from(sample_rate);
        let frames = (duration * f64::from(FPS)).ceil().max(1.0);
        if frames >= usize::MAX as f64 {
            return Err("video frame count exceeds the addressable range".to_owned());
        }
        Ok(Self {
            background: qoi::decode(ILLUSTRATION_QOI)?,
            overlay: overlay::build(voice_label)?,
            sample_count,
            sample_rate,
            total_frames: frames as usize,
        })
    }

    #[must_use]
    pub fn total_frames(&self) -> usize {
        self.total_frames
    }

    /// Absolute mono sample range needed for a frame, including interpolation lookahead.
    ///
    /// # Errors
    /// Returns an error for a frame outside this clip.
    pub fn frame_window(&self, frame: usize) -> Result<std::ops::Range<usize>, String> {
        if frame >= self.total_frames {
            return Err("frame index past the end of the clip".into());
        }
        Ok(waveform::sample_range(
            self.sample_count,
            self.sample_rate,
            FPS,
            frame,
            WIDTH,
        ))
    }

    /// Draw RGB24 from the samples at exactly [`Self::frame_window`].
    ///
    /// # Errors
    /// Rejects invalid frames, sample counts or buffer lengths before drawing.
    pub fn render_window(
        &self,
        frame: usize,
        samples: &[f32],
        rgb: &mut [u8],
    ) -> Result<(), String> {
        let range = self.frame_window(frame)?;
        if samples.len() != range.len() {
            return Err("incorrect PCM window length for video frame".into());
        }
        if rgb.len() != WIDTH * HEIGHT * 3 {
            return Err("incorrect RGB output length for video frame".into());
        }
        self.draw(frame, samples, range.start, rgb);
        Ok(())
    }

    /// Draw BGRA32 from the same PCM window as [`Self::render_window`].
    ///
    /// # Errors
    /// Rejects an invalid frame, sample count, stride, or output length.
    pub fn render_window_bgra(
        &self,
        frame: usize,
        samples: &[f32],
        bgra: &mut [u8],
        stride: usize,
    ) -> Result<(), String> {
        if stride < WIDTH * 4 || stride.checked_mul(HEIGHT).is_none_or(|n| n > bgra.len()) {
            return Err("incorrect BGRA output geometry for video frame".into());
        }
        let mut rgb = vec![0; WIDTH * HEIGHT * 3];
        self.render_window(frame, samples, &mut rgb)?;
        rgb_to_bgra(&rgb, bgra, stride);
        Ok(())
    }

    fn draw(&self, frame: usize, samples: &[f32], offset: usize, rgb: &mut [u8]) {
        let camera = kenburns::Camera::new(&self.background);
        camera.render(frame, self.total_frames, WIDTH, HEIGHT, rgb);
        composite_overlay(rgb, &self.overlay);
        waveform::draw_window(
            rgb,
            WIDTH,
            HEIGHT,
            samples,
            offset,
            self.sample_rate,
            FPS,
            frame,
            885,
            135.0,
        );
    }
}

fn rgb_to_bgra(rgb: &[u8], bgra: &mut [u8], stride: usize) {
    for (source_row, target_row) in rgb
        .as_chunks::<{ WIDTH * 3 }>()
        .0
        .iter()
        .zip(bgra.chunks_mut(stride))
    {
        for (source, target) in source_row
            .as_chunks::<3>()
            .0
            .iter()
            .zip(target_row.as_chunks_mut::<4>().0.iter_mut())
        {
            *target = [source[2], source[1], source[0], 255];
        }
    }
}

/// Render the video. Calls `progress` as frames complete.
///
/// With a `.y4m` output the WAV is left beside it (same stem) so the pair
/// stays playable; with `.mp4` the audio is muxed in by the encoder.
pub fn render(
    request: &VideoRequest<'_>,
    progress: &mut dyn FnMut(Progress),
) -> Result<(), String> {
    let extension = request
        .output
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase);
    let is_mp4 = match extension.as_deref() {
        Some("mp4") => true,
        Some("y4m") => false,
        other => {
            return Err(format!(
                "unsupported video extension {:?}; use .mp4 (system encoder) or .y4m (native)",
                other.unwrap_or("<none>")
            ));
        }
    };

    if paths_share_file(request.audio, request.output) {
        return Err("video output would overwrite its source audio".into());
    }
    let wav_sibling = request.output.with_extension("wav");
    if !is_mp4 {
        check_separate_destinations(request.output, &wav_sibling)?;
    }
    let file = fs::File::open(request.audio)
        .map_err(|error| format!("cannot read audio {}: {error}", request.audio.display()))?;
    let mut audio = wav::WavReader::new(file)?;
    audio.validate_float_samples()?;
    let renderer = WindowedFrameRenderer::new(
        audio.sample_count(),
        audio.sample_rate(),
        request.voice_label,
    )?;
    let total_frames = renderer.total_frames();

    let mut sink = if is_mp4 {
        if encode::available().is_none() {
            return Err(encode::refusal());
        }
        Sink::Encoder(encode::EncoderSink::spawn(request.audio, request.output)?)
    } else {
        let file = fs::File::create(request.output)
            .map_err(|error| format!("cannot create {}: {error}", request.output.display()))?;
        Sink::Y4m(BufWriter::new(file))
    };

    {
        let stream: &mut dyn Write = match &mut sink {
            Sink::Encoder(encoder) => encoder.stdin()?,
            Sink::Y4m(file) => file,
        };
        yuv::write_y4m_header(stream, WIDTH, HEIGHT, FPS)
            .map_err(|error| format!("writing video header: {error}"))?;

        let mut rgb = vec![0u8; WIDTH * HEIGHT * 3];
        let mut y_plane = vec![0u8; WIDTH * HEIGHT];
        let mut u_plane = vec![0u8; WIDTH * HEIGHT / 4];
        let mut v_plane = vec![0u8; WIDTH * HEIGHT / 4];

        let mut samples = Vec::new();
        for frame in 0..total_frames {
            let range = renderer.frame_window(frame)?;
            samples.resize(range.len(), 0.0);
            audio.read_window(range, &mut samples)?;
            renderer.render_window(frame, &samples, &mut rgb)?;
            yuv::rgb_to_i420(
                &rgb,
                WIDTH,
                HEIGHT,
                &mut y_plane,
                &mut u_plane,
                &mut v_plane,
            );
            yuv::write_y4m_frame(stream, &y_plane, &u_plane, &v_plane)
                .map_err(|error| format!("writing frame {frame}: {error}"))?;
            progress(Progress {
                frame: frame + 1,
                total_frames,
            });
        }
        stream
            .flush()
            .map_err(|error| format!("flushing video stream: {error}"))?;
    }

    match sink {
        Sink::Encoder(encoder) => encoder.finish()?,
        Sink::Y4m(file) => {
            drop(file);
            check_separate_destinations(request.output, &wav_sibling)?;
            if !paths_share_file(request.audio, &wav_sibling) {
                fs::copy(request.audio, &wav_sibling).map_err(|error| {
                    format!("cannot place audio at {}: {error}", wav_sibling.display())
                })?;
            }
        }
    }
    Ok(())
}

fn check_separate_destinations(video: &Path, wav: &Path) -> Result<(), String> {
    if paths_share_file(video, wav) {
        return Err(format!(
            "video output and WAV companion refer to the same file: {} and {}",
            video.display(),
            wav.display()
        ));
    }
    Ok(())
}

// Existing destinations may be hard links. A dangling companion symlink can also
// acquire the video's identity only after it is created.
fn paths_share_file(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(a), Ok(b)) = (fs::metadata(a), fs::metadata(b)) {
            return a.dev() == b.dev() && a.ino() == b.ino();
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        let identity = |path: &Path| {
            let metadata = fs::metadata(path).ok()?;
            Some((metadata.volume_serial_number()?, metadata.file_index()?))
        };
        if let (Some(a), Some(b)) = (identity(a), identity(b))
            && a.1 != 0
            && b.1 != 0
        {
            return a == b;
        }
    }
    matches!((destination_path(a), destination_path(b)), (Some(a), Some(b)) if a == b)
}

// Canonicalize the existing parent even when its final file does not exist.
// Follow dangling final symlinks relative to their own directory. canonicalize
// rejects symlink loops; only a missing target needs this additional traversal.
fn destination_path(path: &Path) -> Option<PathBuf> {
    let mut target = path.to_owned();
    loop {
        match fs::canonicalize(&target) {
            Ok(resolved) => return Some(resolved),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => return None,
        }
        let parent = target
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        match fs::read_link(&target) {
            Ok(next) => target = parent.join(next),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Some(fs::canonicalize(parent).ok()?.join(target.file_name()?));
            }
            Err(_) => return None,
        }
    }
}

/// Composite the premultiplied-free (straight alpha) overlay onto RGB24.
fn composite_overlay(rgb: &mut [u8], overlay: &raster::Surface) {
    for (pixel, source) in rgb
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .zip(overlay.rgba.as_chunks::<4>().0.iter())
    {
        // Almost every overlay pixel is fully transparent; skip before any float work.
        if source[3] == 0 {
            continue;
        }
        let alpha = f32::from(source[3]) / 255.0;
        for c in 0..3 {
            let dst = f32::from(pixel[c]);
            let src = f32::from(source[c]);
            pixel[c] = (src * alpha + dst * (1.0 - alpha))
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }
}
