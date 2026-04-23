//! Denoise provider trait + concrete backends.
//!
//! Currently a structural placeholder: the trait + config types are
//! defined so the pluggability surface is in place, but no backend
//! is wired up yet. Adding one is the same pattern as adding an STT
//! or TTS backend: drop a file in this directory, gate it behind a
//! Cargo feature, register it here.
//!
//! Candidate first backends (in roughly increasing complexity):
//!
//! * **RNNoise** (`xiph/rnnoise`) — small RNN, runs at 48 kHz in
//!   480-sample frames (10 ms). Ships with its own GRU weights;
//!   no external model file needed. Best fit for a first cut.
//! * **nsnet2** (`microsoft/DNS-Challenge`) — ONNX, 16 kHz,
//!   30 ms frames. Pairs naturally with our existing ORT runtime.
//! * **DeepFilterNet** — much higher quality but heavier; 48 kHz,
//!   40 ms frames. ONNX export available.
//!
//! Wiring into the pipeline (placing the denoiser between the mic
//! source and the VAD) is a feature change tracked separately from
//! this trait surface.

mod provider;

pub use provider::*;
