# Re-populate the platform model cache from HuggingFace.
#
# Drop-in recovery script for the voxtine model layout. Downloads every
# model the default `app/src-tauri` build expects into
# `%LOCALAPPDATA%\voxtine\Cache\models\` (the path the runtime resolver
# searches first), preserving the on-disk filenames the engine_driver
# hardcodes.
#
# Usage:
#   pwsh -File tools/download_models.ps1
#
# Models pulled (~2.6 GB total):
#   * Whisper base.en (ONNX, encoder+decoder+tokenizer)
#   * Silero VAD
#   * Kokoro 82M ONNX + the af_heart voice style
#   * Piper Ukrainian voice (legacy default — voice.onnx + .json)
#   * Qwen3-4B-Instruct-2507 Q4_K_M GGUF
#
# Idempotent: skips files that already exist with non-zero size. Re-run
# safely if a download is interrupted.

$ErrorActionPreference = 'Stop'
$ROOT = "$env:LOCALAPPDATA\voxtine\Cache\models"

New-Item -ItemType Directory -Path $ROOT -Force | Out-Null

function Download-To {
    param([string]$Url, [string]$Dest)
    if ((Test-Path -LiteralPath $Dest) -and ((Get-Item -LiteralPath $Dest).Length -gt 0)) {
        Write-Host "  exists: $Dest" -ForegroundColor DarkGray
        return
    }
    $destDir = Split-Path -Parent $Dest
    New-Item -ItemType Directory -Path $destDir -Force | Out-Null
    Write-Host "  fetching: $Dest" -ForegroundColor Cyan
    & curl.exe -sSL -f -o $Dest $Url
    if ($LASTEXITCODE -ne 0) {
        throw "curl failed for $Url (exit $LASTEXITCODE)"
    }
    $size = (Get-Item -LiteralPath $Dest).Length
    Write-Host ("    {0:N1} MB" -f ($size / 1MB)) -ForegroundColor Green
}

Write-Host "Whisper base.en (ONNX)" -ForegroundColor Yellow
$base = "https://huggingface.co/onnx-community/whisper-base.en/resolve/main"
Download-To "$base/onnx/encoder_model.onnx"      "$ROOT/whisper-base.en/encoder_model.onnx"
Download-To "$base/onnx/decoder_model.onnx"      "$ROOT/whisper-base.en/decoder_model.onnx"
Download-To "$base/tokenizer.json"               "$ROOT/whisper-base.en/tokenizer.json"
Download-To "$base/preprocessor_config.json"     "$ROOT/whisper-base.en/preprocessor_config.json"
Download-To "$base/config.json"                  "$ROOT/whisper-base.en/config.json"
Download-To "$base/generation_config.json"       "$ROOT/whisper-base.en/generation_config.json"

Write-Host "Silero VAD" -ForegroundColor Yellow
Download-To "https://huggingface.co/onnx-community/silero-vad/resolve/main/onnx/model.onnx" `
            "$ROOT/silero-vad/silero_vad.onnx"

Write-Host "Kokoro 82M (ONNX) + af_heart voice" -ForegroundColor Yellow
$kokoro = "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main"
Download-To "$kokoro/onnx/model_quantized.onnx"  "$ROOT/kokoro/model_quantized.onnx"
Download-To "$kokoro/voices/af_heart.bin"        "$ROOT/kokoro/voices/af_heart.bin"

Write-Host "Piper uk_UA-ukrainian_tts-medium" -ForegroundColor Yellow
$piper = "https://huggingface.co/rhasspy/piper-voices/resolve/main/uk/uk_UA/ukrainian_tts/medium"
Download-To "$piper/uk_UA-ukrainian_tts-medium.onnx"      "$ROOT/piper/uk_UA-ukrainian_tts-medium/voice.onnx"
Download-To "$piper/uk_UA-ukrainian_tts-medium.onnx.json" "$ROOT/piper/uk_UA-ukrainian_tts-medium/voice.onnx.json"

Write-Host "Qwen3-4B-Instruct-2507 Q4_K_M GGUF (~2.4 GB, will take a few min)" -ForegroundColor Yellow
Download-To "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf" `
            "$ROOT/llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"

# Restore the repo-side junction so cargo / examples that hardcode
# `models/...` paths see the cache transparently.
$junction = "C:\Users\ab12a\repos\voxtine\models"
if (Test-Path -LiteralPath $junction) {
    $item = Get-Item -LiteralPath $junction -Force
    if ($item.LinkType -ne 'Junction') {
        Write-Host "WARNING: $junction exists but is not a junction; leaving alone." -ForegroundColor Yellow
    } else {
        Write-Host "junction already in place: $junction -> $($item.Target)" -ForegroundColor DarkGray
    }
} else {
    cmd /c mklink /J "$junction" "$ROOT" | Out-Null
    Write-Host "created junction: $junction -> $ROOT" -ForegroundColor Green
}

Write-Host ""
Write-Host "Done." -ForegroundColor Green
Write-Host "Cache root: $ROOT"
Get-ChildItem -Recurse -File $ROOT -ErrorAction SilentlyContinue |
    Measure-Object -Sum Length |
    ForEach-Object { Write-Host ("Total: {0:N2} GB across {1} files" -f ($_.Sum/1GB), $_.Count) }
