# STUB / NOT WIRED INTO DEFAULT BUILDS.
#
# Copies ONNX Runtime DLLs (matching the version pyke `ort` expects)
# next to the built voixtin binaries so they win the Windows DLL
# search order against the older `onnxruntime.dll` Windows ships in
# `System32` (Windows ML / Smart App Control component, ~1.17.x).
#
# Without this, a `gpu-directml`-feature build fails at session
# init with `STATUS_STACK_BUFFER_OVERRUN` and the diagnostic:
#
#   "The requested API version [24] is not available, only API
#    versions [1, 17] are supported in this build. Current ORT
#    Version is: 1.17.1"
#
# Usage (one-time, after `cargo build --features gpu-directml`):
#
#   powershell -File scripts\install-ort-dlls.ps1
#
# Required prerequisite once per machine — extract the
# Microsoft.ML.OnnxRuntime.DirectML 1.24.2 NuGet to the location
# this script reads from:
#
#   $dest = Join-Path $env:LOCALAPPDATA 'voixtin\Cache\onnxruntime-directml\1.24.2'
#   New-Item -ItemType Directory -Force -Path $dest | Out-Null
#   Invoke-WebRequest 'https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.24.2/microsoft.ml.onnxruntime.directml.1.24.2.nupkg' -OutFile (Join-Path $dest 'microsoft.ml.onnxruntime.directml.1.24.2.nupkg')
#   Expand-Archive -Path (Join-Path $dest 'microsoft.ml.onnxruntime.directml.1.24.2.nupkg') -DestinationPath (Join-Path $dest 'extracted') -Force
#
# Required pre-build env vars (uncomment in .cargo/config.toml [env]
# block, OR set per-shell):
#
#   ORT_STRATEGY=system
#   ORT_LIB_LOCATION=$env:LOCALAPPDATA\voixtin\Cache\onnxruntime-directml\1.24.2\extracted\runtimes\win-x64\native
#
# Idempotent. Safe to re-run after every `cargo build`.
#
# See `2026-04-23 ORT Runtime Crate (Considered, Deferred).md` for
# the wider context on why this isn't auto-wired.

$ErrorActionPreference = 'Stop'

$NupkgRoot = Join-Path $env:LOCALAPPDATA 'voixtin\Cache\onnxruntime-directml\1.24.2\extracted\runtimes\win-x64\native'

if (-not (Test-Path $NupkgRoot)) {
    Write-Error @"
ONNX Runtime DirectML NuGet not found at:
  $NupkgRoot

Run the prerequisite Invoke-WebRequest + Expand-Archive snippet from
the comments at the top of this file, then re-run this script.
"@
}

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot '..')
$Files = @('onnxruntime.dll', 'onnxruntime_providers_shared.dll')

$Targets = @(
    'target\debug',
    'target\debug\deps',
    'target\debug\examples',
    'target\release',
    'target\release\deps',
    'target\release\examples'
) | ForEach-Object { Join-Path $RepoRoot $_ } | Where-Object { Test-Path $_ }

if ($Targets.Count -eq 0) {
    Write-Warning "No target directories found. Run 'cargo build' first."
    exit 0
}

foreach ($t in $Targets) {
    foreach ($f in $Files) {
        $src = Join-Path $NupkgRoot $f
        $dst = Join-Path $t $f
        Copy-Item -Path $src -Destination $dst -Force
    }
    Write-Host ("copied $($Files.Count) DLLs -> " + (Resolve-Path $t).Path)
}

Write-Host ""
Write-Host "Done." -ForegroundColor Green
