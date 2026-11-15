# The live Giroc camera analysed on THIS laptop, for <public address>/live/ when the server cannot get the camera's
# stream (15 Nov: camvia gave the Vultr server only a private 100.x link). laptop.ps1 -LiveHere starts it in its own
# window, turns the server's own live page off and opens a second tunnel (port 8081), so /live/ shows this laptop.
#   powershell -ExecutionPolicy Bypass -File deploy\vultr\live_here.ps1
# Lighter than the demo on purpose (the small model, 960 px, ~8 frames a second), so the demo keeps the graphics card.
# Close this window (or Ctrl+C) to stop it; back to the server's live page: bash .../mode.sh live-page on
param(
    [string]$Camera = "configs\cameras\giroc_cam04.yaml",
    [string]$Model = "models\yolo26s.pt",
    [int]$Imgsz = 960,
    [double]$Fps = 8,
    [int]$Port = 8081
)
$ErrorActionPreference = "Continue"
try { $Host.UI.RawUI.WindowTitle = "VisionSentinel live camera (port $Port)" } catch { }
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "No Python environment in $root (.venv): run setup.ps1 first." -ForegroundColor Red
    exit 1
}
if (-not (Test-Path $Model)) { $Model = "models\yolo26m.pt" }

function Say($text, $color = "Gray") { Write-Host ("{0}  {1}" -f (Get-Date -Format "HH:mm:ss"), $text) -ForegroundColor $color }

# the camera only: no volunteer alerts (the demo has the volunteers), a link back to the demo, no link to itself.
# "--live-url=" with the "=": Windows PowerShell drops an empty "" argument on its way to python
$inv = [Globalization.CultureInfo]::InvariantCulture
$run = @("-m", "visionsentinel.run", "--camera", $Camera, "--model", $Model, "--imgsz", "$Imgsz",
         "--web", "--host", "127.0.0.1", "--port", "$Port", "--no-community", "--no-video",
         "--live-url=", "--demo-url=/dashboard",
         "--remote-width", "800", "--remote-quality", "60", "--remote-fps", "10")
if ($Fps -gt 0) { $run += @("--target-fps", $Fps.ToString($inv)) }

while ($true) {
    $t0 = Get-Date
    Say "the live camera: http://localhost:$Port/dashboard here, <public address>/live/ for everyone" "Cyan"
    & $py @run
    # it stopped at once (no public stream on the camera's page right now): ask the page again in 2 min, not 30 s
    $wait = 30
    if (((Get-Date) - $t0).TotalSeconds -lt 60) { $wait = 120 }
    Say "the camera run stopped; again in $wait s (close this window to stop for good)" "Yellow"
    Start-Sleep -Seconds $wait
}
