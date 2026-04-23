# Copy ONNX Runtime DLLs (matching the version pyke `ort` expects)
# next to the built voixtin binaries so they win the Windows DLL
# search order against the older onnxruntime.dll that Windows ships
# in System32 (Windows ML / Smart App Control component).
#
# Without this, a `gpu-directml`-feature build fails at session
# init with "The requested API version [24] is not available, only
# API versions [1, 17] are supported in this build" + a fast-fail
# panic via STATUS_STACK_BUFFER_OVERRUN.
#
# Idempotent. Safe to run after every `cargo build`. Bails cleanly
# if the source NuGet hasn't been extracted yet (with instructions).

$ErrorActionPreference = 'Stop'

$NupkgRoot = Join-Path $env:LOCALAPPDATA 'voixtin\Cache\onnxruntime-directml\1.24.2\extracted\runtimes\win-x64\native'

if (-not (Test-Path $NupkgRoot)) {
    Write-Error @"
ONNX Runtime DirectML NuGet not found at:
  $NupkgRoot

Run this once to install:

  `$dest = Join-Path `$env:LOCALAPPDATA 'voixtin\Cache\onnxruntime-directml\1.24.2'
  New-Item -ItemType Directory -Force -Path `$dest | Out-Null
  Invoke-WebRequest 'https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.24.2/microsoft.ml.onnxruntime.directml.1.24.2.nupkg' -OutFile (Join-Path `$dest 'microsoft.ml.onnxruntime.directml.1.24.2.nupkg')
  Expand-Archive -Path (Join-Path `$dest 'microsoft.ml.onnxruntime.directml.1.24.2.nupkg') -DestinationPath (Join-Path `$dest 'extracted') -Force

Then re-run this script.
"@
}

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot '..')
$Files = @('onnxruntime.dll', 'onnxruntime_providers_shared.dll')

# Each cargo profile gets its own target dir — copy into all that
# currently exist. Cargo creates them on demand, so missing ones
# just mean "you haven't built that profile yet."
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
Write-Host "Done. cargo demo-gpu / cargo t-gpu should now find the right onnxruntime.dll." -ForegroundColor Green
