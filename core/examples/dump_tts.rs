//! Synthesise a known English sentence through the configured TTS
//! backend, report statistics about the output, and write the PCM to
//! a WAV file for offline analysis.
//!
//! This is a diagnostic tool originally written for Phase-1
//! verification of the "Piper voice produces unrecognizable English"
//! bug (confirmed: the Ukrainian `phoneme_type: "text"` voice has no
//! ASCII-alpha keys in its `phoneme_id_map`, so `PiperTts` silently
//! drops every letter of an English sentence and synthesises a
//! sub-200ms burst of pad-token babble). Kept around as a regression
//! guard.
//!
//! Picks a backend by inspecting the env:
//!
//!   * `VOXTINE_KOKORO_MODEL` set + `arch-kokoro` feature → Kokoro.
//!   * `VOXTINE_PIPER_VOICE` set + `arch-piper` feature → Piper.
//!
//! Run with:
//!
//! ```bash
//! # Kokoro (preferred, produces recognisable English):
//! VOXTINE_KOKORO_MODEL=models/kokoro/model_q8f16.onnx \
//! cargo run --release --example dump_piper_tts -p voxtine-core \
//!     --features arch-kokoro -- "Hello, how are you today?" out.wav
//!
//! # Piper (regression check against the Ukrainian voice):
//! VOXTINE_PIPER_VOICE=models/piper/uk_UA-ukrainian_tts-medium/voice.onnx \
//! cargo run --release --example dump_piper_tts -p voxtine-core \
//!     --features arch-piper -- "Hello, how are you today?" out.wav
//! ```

#![cfg(any(feature = "arch-piper", feature = "arch-kokoro"))]

use anyhow::{Context, Result};
use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

#[cfg(feature = "arch-kokoro")]
use voxtine_core::inference::architectures::kokoro::{KokoroConfig, KokoroTts};
#[cfg(feature = "arch-piper")]
use voxtine_core::inference::architectures::piper::{PiperConfig, PiperTts};
use voxtine_core::inference::traits::TtsProvider;

fn write_wav_mono_f32(path: &std::path::Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    // Minimal PCM-16 WAV writer. Clips to [-1, 1] and quantises. Keeps
    // the example dependency-free so reviewers can eyeball it.
    let file = File::create(path).with_context(|| format!("create {path:?}"))?;
    let mut w = BufWriter::new(file);

    let data_len = (samples.len() * 2) as u32;
    let riff_len = 36 + data_len;

    w.write_all(b"RIFF")?;
    w.write_all(&riff_len.to_le_bytes())?;
    w.write_all(b"WAVE")?;
    w.write_all(b"fmt ")?;
    w.write_all(&16u32.to_le_bytes())?; // PCM fmt chunk size
    w.write_all(&1u16.to_le_bytes())?; // audio format = PCM
    w.write_all(&1u16.to_le_bytes())?; // num channels
    w.write_all(&sample_rate.to_le_bytes())?;
    let byte_rate = sample_rate * 2;
    w.write_all(&byte_rate.to_le_bytes())?;
    w.write_all(&2u16.to_le_bytes())?; // block align
    w.write_all(&16u16.to_le_bytes())?; // bits per sample
    w.write_all(b"data")?;
    w.write_all(&data_len.to_le_bytes())?;
    for s in samples {
        let clipped = s.clamp(-1.0, 1.0);
        let q = (clipped * i16::MAX as f32) as i16;
        w.write_all(&q.to_le_bytes())?;
    }
    w.flush()?;
    Ok(())
}

fn report_stats(label: &str, samples: &[f32], sample_rate: u32) {
    if samples.is_empty() {
        eprintln!("[{label}] EMPTY OUTPUT");
        return;
    }
    let n = samples.len();
    let duration_ms = (n as f64 * 1000.0 / sample_rate as f64) as u64;
    let mut peak = 0.0f32;
    let mut sumsq = 0.0f64;
    let mut zero_crossings = 0usize;
    let mut prev = 0.0f32;
    let mut under_001 = 0usize;
    for &s in samples {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        sumsq += (s as f64) * (s as f64);
        if a < 0.001 {
            under_001 += 1;
        }
        if (prev < 0.0 && s >= 0.0) || (prev > 0.0 && s <= 0.0) {
            zero_crossings += 1;
        }
        prev = s;
    }
    let rms = (sumsq / n as f64).sqrt();
    let dc = samples.iter().map(|&s| s as f64).sum::<f64>() / n as f64;
    let silence_pct = under_001 as f32 / n as f32 * 100.0;
    let zcr = zero_crossings as f32 / (duration_ms.max(1) as f32 / 1000.0);
    eprintln!(
        "[{label}] samples={} duration={}ms sr={}Hz peak={:.4} rms={:.4} dc_bias={:.5} zcr={:.0}/s near_silence={:.1}%",
        n, duration_ms, sample_rate, peak, rms, dc, zcr, silence_pct
    );
}

fn synth(text: &str) -> Result<(Vec<f32>, u32, &'static str)> {
    #[cfg(feature = "arch-kokoro")]
    {
        if let Some(model) = env::var_os("VOXTINE_KOKORO_MODEL") {
            let voices_dir = env::var_os("VOXTINE_KOKORO_VOICES").map(PathBuf::from);
            let voice = env::var("VOXTINE_KOKORO_VOICE").ok();
            let mut tts = KokoroTts::new(KokoroConfig {
                model_path: PathBuf::from(model),
                voices_dir,
                voice,
                ..KokoroConfig::default()
            })
            .context("construct KokoroTts")?;
            let sr = tts.sample_rate();
            let frame = tts.synthesize(text).context("synthesize (kokoro)")?;
            return Ok((frame.samples.to_vec(), sr, "kokoro"));
        }
    }
    #[cfg(feature = "arch-piper")]
    {
        let voice = env::var_os("VOXTINE_PIPER_VOICE")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("models/piper/uk_UA-ukrainian_tts-medium"));
        let mut tts = PiperTts::new(PiperConfig {
            model_path: voice,
            ..PiperConfig::default()
        })
        .context("construct PiperTts")?;
        let sr = tts.sample_rate();
        let frame = tts.synthesize(text).context("synthesize (piper)")?;
        return Ok((frame.samples.to_vec(), sr, "piper"));
    }
    #[allow(unreachable_code)]
    {
        anyhow::bail!("no TTS feature enabled at build time");
    }
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let mut args = env::args().skip(1);
    let text = args
        .next()
        .unwrap_or_else(|| "Hello, how are you today?".to_string());
    let out_path = PathBuf::from(
        args.next()
            .unwrap_or_else(|| "target/tts-dump.wav".to_string()),
    );

    eprintln!("dump_tts:");
    eprintln!("  text: {text:?}");
    eprintln!("  out:  {out_path:?}");

    let (samples, sr, backend) = synth(&text)?;
    report_stats(&format!("{backend}-out"), &samples, sr);

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).ok();
        }
    }
    write_wav_mono_f32(&out_path, &samples, sr)?;
    eprintln!("wrote {out_path:?}");
    Ok(())
}
