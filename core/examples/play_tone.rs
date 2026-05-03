//! Isolated audio-output test. No mic, no STT, no LLM, no TTS.
//!
//! Plays a sequence of test signals through the cpal playback sink
//! to verify the bottom half of the voice pipeline works before
//! debugging the top half:
//!
//! 1. A clean 440 Hz sine at the sink's native rate (should sound
//!    like a pure A4 tone — a dial tone).
//! 2. The same 440 Hz sine SOURCED at 22050 Hz and run through our
//!    [`Resampler`] → sink's native rate (tests the TTS-output
//!    resampler path end-to-end; 22050 Hz is Piper's common rate).
//! 3. The same sourced at 24000 Hz and run through the resampler.
//!
//! ```bash
//! cargo run --example play_tone -p voxtine-core
//! ```
//!
//! Expected: three pure tones, roughly equal volume, no clicks at
//! the transitions. If (1) sounds clean but (2)/(3) sound noisy or
//! pitched wrong, the resampler's anti-alias filter is the bug.
//! If (1) ALSO sounds wrong, playback itself is broken (buffer
//! ordering, sample format conversion, channel layout).

use anyhow::Result;
use std::f32::consts::TAU;
use std::time::Duration;
use voxtine_core::audio::{AudioSink, CpalPlaybackSink, PlaybackConfig, Resampler};
use voxtine_core::media::AudioFrame;

fn sine(freq: f32, rate: u32, seconds: f32, amp: f32) -> Vec<f32> {
    let n = (rate as f32 * seconds) as usize;
    (0..n)
        .map(|i| amp * (TAU * freq * i as f32 / rate as f32).sin())
        .collect()
}

fn push_silence(sink: &impl AudioSink, rate: u32, millis: u64) {
    let n = (rate as u64 * millis / 1000) as usize;
    let frame = AudioFrame::new_mono(vec![0.0; n], rate);
    let _ = sink.push_frame(&frame);
}

fn play_at_sink_rate(label: &str, sink: &impl AudioSink, freq: f32, seconds: f32) -> Result<()> {
    let rate = sink.sample_rate();
    eprintln!("[{label}] {freq:.0} Hz sine @ {rate} Hz (native) for {seconds:.1} s");
    let samples = sine(freq, rate, seconds, 0.3);
    let frame = AudioFrame::new_mono(samples, rate);
    sink.push_frame(&frame)
}

fn play_via_resampler(
    label: &str,
    sink: &impl AudioSink,
    source_rate: u32,
    freq: f32,
    seconds: f32,
) -> Result<()> {
    let target_rate = sink.sample_rate();
    eprintln!(
        "[{label}] {freq:.0} Hz sine sourced @ {source_rate} Hz -> resampler -> {target_rate} Hz, {seconds:.1} s"
    );
    let src = sine(freq, source_rate, seconds, 0.3);
    let mut r = Resampler::new(source_rate, target_rate)?;
    let mut out = r.process(&src);
    out.extend(r.flush());
    let frame = AudioFrame::new_mono(out, target_rate);
    sink.push_frame(&frame)
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let sink = CpalPlaybackSink::new(PlaybackConfig::default())?;
    let handle = sink.handle();
    eprintln!(
        "playback sink: {} Hz, {} channels",
        handle.sample_rate(),
        handle.channels()
    );
    eprintln!();

    // Small delay so the stream is fully running before we push.
    std::thread::sleep(Duration::from_millis(200));

    // 1. Native-rate sine. If this sounds wrong, nothing downstream matters.
    play_at_sink_rate("native", &handle, 440.0, 1.5)?;
    push_silence(&handle, handle.sample_rate(), 400);

    // 2. 22050 Hz source through the resampler. This is Piper's rate.
    play_via_resampler("22050→sink", &handle, 22050, 440.0, 1.5)?;
    push_silence(&handle, handle.sample_rate(), 400);

    // 3. 24000 Hz source through the resampler. This is Kokoro's rate.
    play_via_resampler("24000→sink", &handle, 24000, 440.0, 1.5)?;
    push_silence(&handle, handle.sample_rate(), 400);

    // 4. Frequency sweep through the resampler — exposes aliasing or
    //    imaging more reliably than a single frequency. Any "whistle"
    //    sweeping in the opposite direction as the swept tone is an
    //    aliased image.
    let source_rate = 22050u32;
    let target_rate = handle.sample_rate();
    eprintln!(
        "[sweep] 100→4000 Hz sweep sourced @ {source_rate} Hz -> resampler -> {target_rate} Hz"
    );
    let seconds = 2.0f32;
    let n = (source_rate as f32 * seconds) as usize;
    let swept: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f32 / source_rate as f32;
            // Linear freq sweep 100 -> 4000 Hz.
            let freq = 100.0 + (4000.0 - 100.0) * (t / seconds);
            0.3 * (TAU * freq * t).sin()
        })
        .collect();
    let mut r = Resampler::new(source_rate, target_rate)?;
    let mut out = r.process(&swept);
    out.extend(r.flush());
    let frame = AudioFrame::new_mono(out, target_rate);
    handle.push_frame(&frame)?;

    // Wait for the last sounds to drain out of the buffer before
    // tearing down the stream.
    let pending = handle.pending_samples();
    let drain_ms = (pending as u64 * 1000 / handle.sample_rate() as u64) + 500;
    eprintln!(
        "queued; draining {pending} samples (~{drain_ms} ms) before exit..."
    );
    std::thread::sleep(Duration::from_millis(drain_ms));
    Ok(())
}
