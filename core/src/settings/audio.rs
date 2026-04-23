//! Audio I/O settings — device selection + capture/playback shape.

#[derive(Debug, Clone)]
pub struct AudioSettings {
    /// Optional case-insensitive substring matched against the names
    /// the audio backend enumerates. `None` = OS default device.
    /// Useful on Windows for routing around driver-level AEC that
    /// dampens the mic during playback (see the talking_demo
    /// "Barge-in not firing" troubleshooting section).
    pub input_device_name: Option<String>,

    /// Linear gain applied to every captured sample before it leaves
    /// the source. Useful when the OS-level mic level is maxed but
    /// the device still delivers quiet PCM (Surface mic arrays, USB
    /// conference mics with built-in AGC). 1.0 = unity. Values above
    /// ~6.0 risk hard clipping.
    pub capture_gain: f32,

    /// Hint to the capture backend. cpal will fall back to the device
    /// default if this isn't supported.
    pub capture_sample_rate: u32,
    pub capture_channels: u16,

    /// Output device hint, mirroring `input_device_name`.
    pub output_device_name: Option<String>,
}

impl Default for AudioSettings {
    fn default() -> Self {
        Self {
            input_device_name: None,
            capture_gain: 1.0,
            capture_sample_rate: 16_000,
            capture_channels: 1,
            output_device_name: None,
        }
    }
}
