$ErrorActionPreference = "Stop"

# Keep caches under the project root.
$StudioRoot = Split-Path -Parent $PSScriptRoot
$ComfyRoot = Join-Path $StudioRoot "ComfyUI"
$CacheRoot = Join-Path $StudioRoot ".cache"
$env:HF_HOME = Join-Path $CacheRoot "hf"
$env:TORCH_HOME = Join-Path $CacheRoot "torch"
$env:PIP_CACHE_DIR = Join-Path $CacheRoot "pip"
$env:UV_CACHE_DIR = Join-Path $CacheRoot "uv"
$env:TMPDIR = Join-Path $CacheRoot "tmp"
$env:TEMP = Join-Path $CacheRoot "tmp"
$env:TMP = Join-Path $CacheRoot "tmp"

Set-Location $ComfyRoot
& (Join-Path $ComfyRoot ".venv\Scripts\python.exe") main.py --listen 127.0.0.1 --port 8188 --lowvram
