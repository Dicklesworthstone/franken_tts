use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use ftts_video::{FPS, FrameRenderer, HEIGHT, VideoRequest, WIDTH, render, wav, yuv};

struct RecordingDir(PathBuf);

impl RecordingDir {
    fn new() -> Self {
        let id = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("ftts-video-{}-{id}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for RecordingDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// A stereo source with a fractional samples-per-video-frame ratio and a short final frame.
fn recording() -> Vec<u8> {
    let rate = 22_051u32;
    let pcm: Vec<u8> = (0..750i16)
        .flat_map(|i| [i * 31, 12_000 - i * 19])
        .flat_map(i16::to_le_bytes)
        .collect();
    let mut wav = b"RIFF".to_vec();
    wav.extend_from_slice(&(36 + pcm.len() as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&rate.to_le_bytes());
    wav.extend_from_slice(&(rate * 4).to_le_bytes());
    wav.extend_from_slice(&4u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
    wav.extend_from_slice(&pcm);
    wav
}

#[test]
fn file_backed_y4m_and_sibling_match_the_whole_recording_renderer() {
    let dir = RecordingDir::new();
    let audio = dir.0.join("source.wav");
    let output = dir.0.join("clip.y4m");
    let bytes = recording();
    fs::write(&audio, &bytes).unwrap();
    let mut frames = Vec::new();
    render(
        &VideoRequest { audio: &audio, output: &output, voice_label: "Narrator" },
        &mut |p| frames.push((p.frame, p.total_frames)),
    )
    .unwrap();
    assert_eq!(frames, [(1, 2), (2, 2)]);
    assert_eq!(fs::read(output.with_extension("wav")).unwrap(), bytes);

    let mono = wav::decode(&bytes).unwrap();
    let full = FrameRenderer::new(mono.samples, mono.sample_rate, "Narrator").unwrap();
    let mut expected = Vec::new();
    yuv::write_y4m_header(&mut expected, WIDTH, HEIGHT, FPS).unwrap();
    let mut rgb = vec![0; WIDTH * HEIGHT * 3];
    let mut y = vec![0; WIDTH * HEIGHT];
    let mut u = vec![0; WIDTH * HEIGHT / 4];
    let mut v = u.clone();
    for frame in 0..full.total_frames() {
        full.render_into(frame, &mut rgb);
        yuv::rgb_to_i420(&rgb, WIDTH, HEIGHT, &mut y, &mut u, &mut v);
        yuv::write_y4m_frame(&mut expected, &y, &u, &v).unwrap();
    }
    let actual = fs::read(output).unwrap();
    assert_eq!(actual.len(), expected.len());
    assert!(actual == expected, "encoded frame bytes changed");
}

#[cfg(unix)]
#[test]
fn a_video_destination_linked_to_the_source_cannot_truncate_it() {
    let dir = RecordingDir::new();
    let audio = dir.0.join("source.wav");
    let output = dir.0.join("clip.y4m");
    let bytes = recording();
    fs::write(&audio, &bytes).unwrap();
    fs::hard_link(&audio, &output).unwrap();
    let error = render(
        &VideoRequest { audio: &audio, output: &output, voice_label: "Narrator" },
        &mut |_| panic!("source alias should be refused before rendering"),
    )
    .unwrap_err();
    assert!(error.contains("overwrite"));
    assert_eq!(fs::read(audio).unwrap(), bytes);
}
