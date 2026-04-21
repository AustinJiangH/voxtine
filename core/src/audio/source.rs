use crate::audio::driver::AudioSource as DriverAudioSource;
use anyhow::Result;

pub type BoxedAudioSource = Box<dyn DriverAudioSource>;

/// Audio source that combines multiple sources, starting/stopping them as a group.
pub struct AudioSourceCombiner {
    sources: Vec<BoxedAudioSource>,
}

impl AudioSourceCombiner {
    pub fn new() -> Self {
        Self { sources: Vec::new() }
    }

    pub fn add_source(&mut self, source: BoxedAudioSource) {
        self.sources.push(source);
    }

    pub fn start_all(&mut self) -> Result<()> {
        for source in self.sources.iter_mut() {
            source.start_capture()?;
        }
        Ok(())
    }

    pub fn stop_all(&mut self) -> Result<()> {
        for source in self.sources.iter_mut() {
            source.stop_capture()?;
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.sources.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }
}

impl Default for AudioSourceCombiner {
    fn default() -> Self {
        Self::new()
    }
}
