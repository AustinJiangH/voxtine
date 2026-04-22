//! Test-only audio I/O implementations. Handy for driving the engine
//! end-to-end without real audio hardware — CI, integration tests,
//! repro harnesses.
//!
//! `ChannelSource` + `ChannelSourceFeed` let a test pump arbitrary
//! `AudioFrame`s into the pipeline. `CapturingSink` collects every
//! frame the engine synthesises plus flush counts.

use crate::audio::barge_in::Flushable;
use crate::audio::driver::AudioSource;
use crate::audio::playback::AudioSink;
use crate::media::AudioFrame;
use anyhow::{anyhow, Result};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;

/// Audio source driven by an external feed — the test holds a
/// `ChannelSourceFeed`, pushes frames at whatever pace it wants.
pub struct ChannelSource {
    sample_rate: u32,
    sender_slot: Arc<Mutex<Option<mpsc::Sender<AudioFrame>>>>,
    capturing: Arc<AtomicBool>,
}

/// Write-end of a `ChannelSource`. Hand this to the test, keep
/// `ChannelSource` for the engine.
#[derive(Clone)]
pub struct ChannelSourceFeed {
    sender_slot: Arc<Mutex<Option<mpsc::Sender<AudioFrame>>>>,
}

impl ChannelSource {
    pub fn new(sample_rate: u32) -> (Self, ChannelSourceFeed) {
        let slot: Arc<Mutex<Option<mpsc::Sender<AudioFrame>>>> = Arc::new(Mutex::new(None));
        (
            Self {
                sample_rate,
                sender_slot: slot.clone(),
                capturing: Arc::new(AtomicBool::new(false)),
            },
            ChannelSourceFeed { sender_slot: slot },
        )
    }
}

impl AudioSource for ChannelSource {
    fn start(&mut self, tx: mpsc::Sender<AudioFrame>) -> Result<()> {
        *self.sender_slot.lock().unwrap() = Some(tx);
        self.capturing.store(true, Ordering::Relaxed);
        Ok(())
    }
    fn stop(&mut self) -> Result<()> {
        *self.sender_slot.lock().unwrap() = None;
        self.capturing.store(false, Ordering::Relaxed);
        Ok(())
    }
    fn is_capturing(&self) -> bool {
        self.capturing.load(Ordering::Relaxed)
    }
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }
}

impl ChannelSourceFeed {
    /// Push a frame. Returns `Err` if the engine hasn't started the
    /// source yet or the receiver has been dropped.
    pub async fn push(&self, frame: AudioFrame) -> Result<()> {
        let tx = {
            let guard = self.sender_slot.lock().unwrap();
            guard.clone()
        };
        let tx = tx.ok_or_else(|| anyhow!("source not started"))?;
        tx.send(frame)
            .await
            .map_err(|_| anyhow!("receiver dropped"))?;
        Ok(())
    }
}

/// Audio sink that records every frame it receives. Tests read the
/// captured frames via `frames()`; `flush_count()` tracks barge-ins.
pub struct CapturingSink {
    sample_rate: u32,
    channels: u16,
    frames: Mutex<Vec<AudioFrame>>,
    flush_count: AtomicUsize,
}

impl CapturingSink {
    pub fn new(sample_rate: u32, channels: u16) -> Self {
        Self {
            sample_rate,
            channels,
            frames: Mutex::new(Vec::new()),
            flush_count: AtomicUsize::new(0),
        }
    }

    pub fn frames(&self) -> Vec<AudioFrame> {
        self.frames.lock().unwrap().clone()
    }

    pub fn total_samples(&self) -> usize {
        self.frames
            .lock()
            .unwrap()
            .iter()
            .map(|f| f.samples.len())
            .sum()
    }

    pub fn flush_count(&self) -> usize {
        self.flush_count.load(Ordering::Relaxed)
    }
}

impl Flushable for CapturingSink {
    fn flush(&self) {
        self.flush_count.fetch_add(1, Ordering::Relaxed);
        self.frames.lock().unwrap().clear();
    }
}

impl AudioSink for CapturingSink {
    fn push_frame(&self, frame: &AudioFrame) -> Result<()> {
        if frame.sample_rate != self.sample_rate {
            return Err(anyhow!(
                "capturing sink is {} Hz but frame is {} Hz",
                self.sample_rate,
                frame.sample_rate
            ));
        }
        self.frames.lock().unwrap().push(frame.clone());
        Ok(())
    }
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }
    fn channels(&self) -> u16 {
        self.channels
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capturing_sink_records_and_flushes() {
        let sink = CapturingSink::new(16_000, 1);
        sink.push_frame(&AudioFrame::new_mono(vec![0.1, 0.2], 16_000))
            .unwrap();
        sink.push_frame(&AudioFrame::new_mono(vec![0.3], 16_000))
            .unwrap();
        assert_eq!(sink.total_samples(), 3);
        assert_eq!(sink.flush_count(), 0);

        sink.flush();
        assert_eq!(sink.total_samples(), 0);
        assert_eq!(sink.flush_count(), 1);
    }

    #[test]
    fn capturing_sink_rejects_rate_mismatch() {
        let sink = CapturingSink::new(16_000, 1);
        let err = sink
            .push_frame(&AudioFrame::new_mono(vec![0.1], 48_000))
            .unwrap_err();
        assert!(format!("{err}").contains("16000"));
    }

    #[tokio::test]
    async fn channel_source_delivers_frames_to_engine() {
        let (mut source, feed) = ChannelSource::new(16_000);
        let (tx, mut rx) = mpsc::channel(8);
        source.start(tx).unwrap();
        feed.push(AudioFrame::new_mono(vec![0.1; 512], 16_000))
            .await
            .unwrap();

        let received = rx.recv().await.unwrap();
        assert_eq!(received.samples.len(), 512);
        assert_eq!(received.sample_rate, 16_000);
    }

    #[tokio::test]
    async fn channel_source_errors_before_start() {
        let (_, feed) = ChannelSource::new(16_000);
        let err = feed
            .push(AudioFrame::new_mono(vec![0.1; 8], 16_000))
            .await
            .unwrap_err();
        assert!(format!("{err}").contains("not started"));
    }
}
