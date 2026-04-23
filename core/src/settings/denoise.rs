//! Denoise settings — backend choice (None today; RNNoise / nsnet2 /
//! DeepFilterNet planned). Mirrors `inference::denoise` /
//! `config::denoise`.

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum DenoiseBackendKind {
    /// Pass-through. No denoise stage in the audio path.
    #[default]
    None,
    // Future variants:
    //   Rnnoise,
    //   Nsnet2,
    //   DeepFilter,
}

#[derive(Debug, Clone, Default)]
pub struct DenoiseSettings {
    pub backend: DenoiseBackendKind,
}
