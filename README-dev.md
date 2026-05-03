# Voxtine | Developer Setup

## Windows Development Setup

### 1. Prerequisites
- **Rust Toolchain**: `x86_64-pc-windows-msvc` (Recommended).
- **C++ Build Tools**: Required for linking and compiling C++ dependencies like `whisper.cpp` and `llama.cpp`.

### 2. Installation Commands
Run these in an **Administrator terminal**:

```powershell
# Install Rustup
winget install Rustlang.Rustup

# Install MSVC Build Tools with C++ Workload
winget install --id Microsoft.VisualStudio.2022.BuildTools --override "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

### 3. Critical: The Linker Conflict
If you have Git for Windows installed, its `link.exe` may conflict with the MSVC linker. Ensure you run build commands from a **Developer PowerShell** (installed with Visual Studio) or manually prioritize the MSVC bin directory in your `PATH`.

### 4. Git Hooks
This repo ships a `commit-msg` hook in `.githooks/` that strips
`Co-Authored-By: Claude ...` trailers from commit messages. Enable it once
per clone:

```bash
git config core.hooksPath .githooks
```
