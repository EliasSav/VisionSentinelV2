# The presentation from this laptop, with the Vultr server as the public address:
#   - the analysis runs here: YOLO26 on the graphics card, Qwen3-VL through Ollama, Gemini when Qwen is unsure;
#   - https://<server>.sslip.io is served by the Vultr server and reaches this laptop through an ssh tunnel
#     (its own window, it reconnects by itself), so phones use public HTTPS on any network.
# Once, on the server:  bash /opt/visionsentinel/deploy/vultr/mode.sh laptop
# Then, here (PowerShell, in the project folder):
#   powershell -ExecutionPolicy Bypass -File deploy\vultr\laptop.ps1 -Server 80.240.29.128          the demo clip
#   powershell -ExecutionPolicy Bypass -File deploy\vultr\laptop.ps1 -Server 80.240.29.128 -Live    the Giroc camera
#   ... -Domain visionsentinel.duckdns.org    the phones use your own domain (mobile networks in Romania block sslip.io)
#   The live Giroc camera runs on the server at <address>/live/ (mode.sh laptop starts it); the pages link to it.
#   ... -LiveHere    the live Giroc camera at /live/ is analysed on THIS laptop instead (when the server gets no public
#                    stream from the camera's page): its own window, a second tunnel (port 8081), the server's live
#                    page turned off over ssh. Lighter than the demo: the small model at 960 px, -LiveFps a second.
# Ctrl+C stops the analysis; the tunnel window stays for the next run (close it when you are done).
param(
    [Parameter(Mandatory = $true)][string]$Server,
    [switch]$Live,
    [string]$Clip = "data\videos\accident.mp4",
    [double]$Seconds = 12.5,
    [string]$Model = "models\yolo26m.pt",
    [int]$Imgsz = 1280,
    [double]$Fps = 15,
    [string]$Domain = "",
    [switch]$NoLivePage,
    [switch]$LiveHere,
    [double]$LiveFps = 8,
    [switch]$NoTunnel
)
$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "No Python environment in $root (.venv): run setup.ps1 first." -ForegroundColor Red
    exit 1
}
if ($Live -and $LiveHere) {
    Write-Host "-Live already shows the Giroc camera on the main page: use -Live or -LiveHere, not both." -ForegroundColor Red
    exit 1
}
if ($LiveHere) { $NoLivePage = $false }

# the public address: the QR code, the volunteers' pushes and their help pages point there
# -Domain: your own name for the server (its DNS A record -> the server's IP, and gateway.sh run with it there)
if ($Domain) { $public = "https://" + ($Domain -replace '^https?://', '').TrimEnd('/') }
elseif ($Server -match '^\d{1,3}(\.\d{1,3}){3}$') { $public = "https://" + ($Server -replace '\.', '-') + ".sslip.io" }
else { $public = "https://$Server" }
$env:VS_PUBLIC_URL = $public
# the live Giroc camera, analysed by the server itself (mode.sh laptop starts it) at <public>/live/: the main page and
# the dashboard link to it; -NoLivePage = no link (when the server's live page is off)
if ($NoLivePage) { $env:VS_LIVE_URL = "" } else { $env:VS_LIVE_URL = "$public/live/dashboard" }

# the local AI: Ollama must be running (otherwise Gemini alone checks the incidents)
try { Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 3 | Out-Null }
catch {
    Write-Host "Ollama is not answering on this laptop: start the Ollama app, or Gemini alone will check the incidents." `
        -ForegroundColor Yellow
}

# is one of our scripts already running in a window? (its command line has the script's name, and "-Port 8081"
# for the live camera's tunnel)
function Running($script, [bool]$livePort = $false) {
    try {
        return [bool](Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe' OR Name = 'pwsh.exe'" |
            Where-Object { $_.CommandLine -like "*$script*" -and (($_.CommandLine -like "*-Port 8081*") -eq $livePort) })
    } catch { return $false }
}

# -LiveHere: the server's own live page lets go of port 8081 (the live camera's tunnel needs it there); the same ssh
# key as the tunnel, no password
if ($LiveHere) {
    Write-Host "Turning the server's own live page off (this laptop analyses the camera now) ..." -ForegroundColor Gray
    & ssh -n -T -o BatchMode=yes -o ConnectTimeout=10 "root@$Server" "bash /opt/visionsentinel/deploy/vultr/mode.sh live-page off"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Could not reach the server over ssh: on the server run  bash /opt/visionsentinel/deploy/vultr/mode.sh live-page off" `
            -ForegroundColor Yellow
    }
}

# the tunnel, in its own window, only once (a second one could not get the server's port anyway)
if (-not $NoTunnel) {
    $tunnel = Join-Path $PSScriptRoot "tunnel.ps1"
    if (Running "tunnel.ps1") {
        Write-Host "The tunnel window is already open." -ForegroundColor Gray
    } else {
        Start-Process powershell -ArgumentList @("-NoExit", "-ExecutionPolicy", "Bypass", "-File", "`"$tunnel`"",
            "-Server", $Server)
        Write-Host "The tunnel opened in its own window (it reconnects by itself)." -ForegroundColor Gray
    }
    if ($LiveHere) {
        if (Running "tunnel.ps1" $true) {
            Write-Host "The live camera's tunnel window is already open." -ForegroundColor Gray
        } else {
            Start-Process powershell -ArgumentList @("-NoExit", "-ExecutionPolicy", "Bypass", "-File", "`"$tunnel`"",
                "-Server", $Server, "-Port", "8081")
            Write-Host "The live camera's tunnel opened in its own window (port 8081)." -ForegroundColor Gray
        }
    }
}

# -LiveHere: the live Giroc camera, analysed in its own window (it reconnects and retries by itself)
if ($LiveHere) {
    if (Running "live_here.ps1") {
        Write-Host "The live camera window is already open." -ForegroundColor Gray
    } else {
        $inv = [Globalization.CultureInfo]::InvariantCulture
        $here = Join-Path $PSScriptRoot "live_here.ps1"
        Start-Process powershell -ArgumentList @("-NoExit", "-ExecutionPolicy", "Bypass", "-File", "`"$here`"",
            "-Fps", $LiveFps.ToString($inv))
        Write-Host "The live Giroc camera started in its own window (port 8081)." -ForegroundColor Gray
    }
}

# browsers on this laptop (localhost, the projector) get the full picture at full speed; browsers that come through
# the public address get a lighter one, ~10 a second, so the laptop's upload is not the bottleneck
$run = @("-m", "visionsentinel.run", "--model", $Model, "--imgsz", "$Imgsz", "--web",
         "--remote-width", "800", "--remote-quality", "60", "--remote-fps", "10")
if ($Live) {
    $run += @("--camera", "configs\cameras\giroc_cam04.yaml")
} else {
    # a clip plays in real time and frames the laptop cannot keep up with are skipped (14 Nov: 577 of 962 for a 1080p
    # clip, 313 of 810 for the cyclist: the crash moment was missing). 15 frames/s = the rate the rules were tested at,
    # and no annotated.mp4 (an H.264 encode of every frame on the processor; the dossier has its own clip)
    $inv = [Globalization.CultureInfo]::InvariantCulture
    $run += @("--source", $Clip, "--community-demo", "--no-video")
    if ($Fps -gt 0) { $run += @("--target-fps", $Fps.ToString($inv)) }
    if ($Seconds -gt 0) { $run += @("--max-seconds", $Seconds.ToString($inv)) }
}
Write-Host ""
Write-Host "Public address (phones, the jury): $public" -ForegroundColor Green
Write-Host "On this laptop (the projector):    http://localhost:8080" -ForegroundColor Green
if ($LiveHere) { Write-Host "Live Giroc camera (this laptop):    $public/live/dashboard  (here: http://localhost:8081/dashboard)" -ForegroundColor Green }
elseif (-not $NoLivePage) { Write-Host "Live Giroc camera (on the server):  $public/live/dashboard" -ForegroundColor Green }
Write-Host ""
& $py @run
