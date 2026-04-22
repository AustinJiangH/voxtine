use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

/// Thread-safe ring buffer for audio samples
pub struct RingBuffer {
    buffer: Arc<Mutex<VecDeque<f32>>>,
    capacity: usize,
}

impl RingBuffer {
    pub fn new(capacity: usize) -> Self {
        Self {
            buffer: Arc::new(Mutex::new(VecDeque::with_capacity(capacity))),
            capacity,
        }
    }

    /// Push samples into the buffer
    pub fn push(&self, samples: &[f32]) {
        if let Ok(mut buffer) = self.buffer.lock() {
            for &sample in samples {
                if buffer.len() >= self.capacity {
                    buffer.pop_front();
                }
                buffer.push_back(sample);
            }
        }
    }

    /// Pop a specific number of samples from the buffer
    pub fn pop(&self, count: usize) -> Vec<f32> {
        if let Ok(mut buffer) = self.buffer.lock() {
            let mut result = Vec::with_capacity(count);
            for _ in 0..count {
                if let Some(sample) = buffer.pop_front() {
                    result.push(sample);
                } else {
                    break;
                }
            }
            result
        } else {
            Vec::new()
        }
    }

    /// Peek at samples without removing them
    pub fn peek(&self, count: usize) -> Vec<f32> {
        if let Ok(buffer) = self.buffer.lock() {
            buffer.iter().take(count).copied().collect()
        } else {
            Vec::new()
        }
    }

    /// Get the current number of samples in the buffer
    pub fn len(&self) -> usize {
        self.buffer.lock().map(|b| b.len()).unwrap_or(0)
    }

    /// Check if the buffer is empty
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clear all samples from the buffer
    pub fn clear(&self) {
        if let Ok(mut buffer) = self.buffer.lock() {
            buffer.clear();
        }
    }

    /// Get the capacity of the buffer
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

impl Default for RingBuffer {
    fn default() -> Self {
        Self::new(4096)
    }
}

/// Audio buffer with read/write positions
pub struct AudioBuffer {
    samples: Vec<f32>,
    read_pos: usize,
    write_pos: usize,
    capacity: usize,
}

impl AudioBuffer {
    pub fn new(capacity: usize) -> Self {
        Self {
            samples: vec![0.0; capacity],
            read_pos: 0,
            write_pos: 0,
            capacity,
        }
    }

    /// Write samples to the buffer
    pub fn write(&mut self, data: &[f32]) -> usize {
        let mut written = 0;
        for &sample in data {
            self.samples[self.write_pos] = sample;
            self.write_pos = (self.write_pos + 1) % self.capacity;
            written += 1;

            // If write catches up to read, advance read position
            if self.write_pos == self.read_pos {
                self.read_pos = (self.read_pos + 1) % self.capacity;
            }
        }
        written
    }

    /// Read samples from the buffer
    pub fn read(&mut self, count: usize) -> Vec<f32> {
        let mut result = Vec::with_capacity(count);
        let available = self.available();

        for _ in 0..count.min(available) {
            let sample = self.samples[self.read_pos];
            self.read_pos = (self.read_pos + 1) % self.capacity;
            result.push(sample);
        }

        result
    }

    /// Get the number of available samples to read
    pub fn available(&self) -> usize {
        if self.write_pos >= self.read_pos {
            self.write_pos - self.read_pos
        } else {
            self.capacity - self.read_pos + self.write_pos
        }
    }

    /// Check if the buffer is empty
    pub fn is_empty(&self) -> bool {
        self.read_pos == self.write_pos
    }

    /// Clear the buffer
    pub fn clear(&mut self) {
        self.read_pos = 0;
        self.write_pos = 0;
    }
}

impl Default for AudioBuffer {
    fn default() -> Self {
        Self::new(4096)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ring_buffer() {
        let buffer = RingBuffer::new(10);
        buffer.push(&[1.0, 2.0, 3.0]);
        assert_eq!(buffer.len(), 3);

        let samples = buffer.pop(2);
        assert_eq!(samples, vec![1.0, 2.0]);
        assert_eq!(buffer.len(), 1);
    }

    #[test]
    fn test_ring_buffer_overflow() {
        let buffer = RingBuffer::new(3);
        buffer.push(&[1.0, 2.0, 3.0, 4.0]);
        // Should only keep last 3 samples
        assert_eq!(buffer.len(), 3);
    }

    #[test]
    fn test_audio_buffer() {
        let mut buffer = AudioBuffer::new(10);
        let written = buffer.write(&[1.0, 2.0, 3.0]);
        assert_eq!(written, 3);
        assert_eq!(buffer.available(), 3);

        let samples = buffer.read(2);
        assert_eq!(samples, vec![1.0, 2.0]);
        assert_eq!(buffer.available(), 1);
    }
}
