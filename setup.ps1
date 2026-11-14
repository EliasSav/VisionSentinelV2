# VisionSentinel - full setup on Windows (RTX 4060)
#
# Run it from the project folder, in the VS Code terminal:
#   powershell -ExecutionPolicy Bypass -File .\setup.ps1
#
# Options:  -SkipOllama   (do not install Ollama / the verification model)
#           -SkipGpu      (CPU only, no CUDA PyTorch)
param([switch]$SkipOllama, [switch]$SkipGpu)

$ErrorActionPreference = "Continue"
$root = $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
$ok = @(); $fail = @()

function Step($msg) { Write-Host ""; Write-Host "==> $msg" -ForegroundColor Cyan }
function Have($cmd) { return [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }

# 1. virtual environment
Step "1/8 Python environment (.venv)"
if (-not (Test-Path $py)) {
    if (Have "py") { py -3.12 -m venv .venv } else { python -m venv .venv }
}
& $py --version
& $py -m pip install --upgrade pip --quiet

# 2. base dependencies
Step "2/8 Base dependencies (OpenCV, onnxruntime, ...)"
& $py -m pip install -r requirements.txt
if ($LASTEXITCODE -eq 0) { $ok += "base dependencies" } else { $fail += "base dependencies (pip install -r requirements.txt)" }

# 3. PyTorch with CUDA + Ultralytics YOLO26
if (-not $SkipGpu) {
    Step "3/8 PyTorch with CUDA (graphics card) - can take a few minutes (~2.5 GB)"
    $torchOk = $false
    foreach ($cu in @("cu128", "cu130", "cu126")) {
        Write-Host "    trying the $cu index ..."
        & $py -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$cu"
        if ($LASTEXITCODE -eq 0) { $torchOk = $true; break }
    }
    & $py -m pip install -r requirements-gpu.txt
    $cuda = & $py -c "import torch; print('YES' if torch.cuda.is_available() else 'NO', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
    Write-Host "    CUDA available: $cuda"
    if ($torchOk -and $cuda -like "YES*") { $ok += "PyTorch CUDA ($cuda)" } else { $fail += "PyTorch CUDA (check the NVIDIA driver and pytorch.org -> Get Started)" }
} else { Write-Host "    skipped (-SkipGpu)" }

# 4. YOLO26 models
Step "4/8 YOLO26 models (models\)"
& $py scripts\download_models.py
if (Test-Path "models\yolo26m.pt") { $ok += "YOLO26 models" } else { $fail += "YOLO26 models (python scripts\download_models.py)" }

# 5. ffmpeg (H.264 clips that play in the browser)
Step "5/8 ffmpeg"
if (-not (Have "ffmpeg")) {
    if (Have "winget") {
        winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
        Write-Host "    ffmpeg installed - reopen the terminal so it is found on the PATH"
        $ok += "ffmpeg (reopen the terminal)"
    } else { $fail += "ffmpeg (install manually: https://www.gyan.dev/ffmpeg/builds/)" }
} else { $ok += "ffmpeg"; Write-Host "    already installed" }

# 6. Ollama + the verification model (Qwen3-VL, instruct variant), fully local
#    The "instruct" variants answer directly with JSON; the plain "thinking" ones spend their whole
#    budget reasoning and are slow (that was the "only thinking, no JSON" error).
if (-not $SkipOllama) {
    Step "6/8 Ollama + Qwen3-VL 4B instruct (~3.3 GB, downloaded once)"
    if (-not (Have "ollama")) {
        if (Have "winget") {
            winget install --id Ollama.Ollama -e --accept-source-agreements --accept-package-agreements
            $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
        }
    }
    if (Have "ollama") {
        $pulled = $null
        foreach ($m in @("qwen3-vl:4b-instruct", "qwen3-vl:8b-instruct", "qwen3-vl:4b")) {
            Write-Host "    ollama pull $m"
            ollama pull $m
            if ($LASTEXITCODE -eq 0) { $pulled = $m; break }
        }
        if ($pulled) { $ok += "Ollama + $pulled" } else { $fail += "ollama pull qwen3-vl:4b-instruct" }
        & $py scripts\check_ollama.py
    } else { $fail += "Ollama (install from https://ollama.com/download, then run: ollama pull qwen3-vl:4b-instruct)" }
} else { Write-Host "    skipped (-SkipOllama)" }

# 7. tests
Step "7/8 Automated tests"
& $py -m pytest -q
if ($LASTEXITCODE -eq 0) { $ok += "tests" } else { $fail += "tests (python -m pytest)" }

# 8. a trial run on the graphics card
Step "8/8 Trial: one clip on the graphics card"
if (Test-Path "data\videos\bikecrash.mp4") {
    & $py -m visionsentinel.run --source data\videos\bikecrash.mp4 --model models\yolo26m.pt --imgsz 1280 --no-video
} else { Write-Host "    data\videos\bikecrash.mp4 is missing" }

Write-Host ""
Write-Host "==================== SUMMARY ====================" -ForegroundColor Cyan
foreach ($o in $ok) { Write-Host "  OK       $o" -ForegroundColor Green }
foreach ($f in $fail) { Write-Host "  MISSING  $f" -ForegroundColor Yellow }
Write-Host ""
Write-Host "Live dashboard:  python -m visionsentinel.run --source data\videos\bikecrash.mp4 --model models\yolo26m.pt --imgsz 1280 --web"
