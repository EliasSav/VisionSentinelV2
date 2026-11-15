# Keeps the ssh tunnel from this laptop to the Vultr server open, so https://<server>.sslip.io shows this laptop's
# analysis (its dashboard on port 8080). When the network drops, it connects again by itself.
# Needs the laptop's ssh key on the server (README, "Cloud"); laptop.ps1 starts it in its own window.
#   powershell -ExecutionPolicy Bypass -File deploy\vultr\tunnel.ps1 -Server 80.240.29.128
param(
    [Parameter(Mandatory = $true)][string]$Server,
    [string]$User = "root",
    [int]$Port = 8080
)
$ErrorActionPreference = "Continue"
try { $Host.UI.RawUI.WindowTitle = "VisionSentinel tunnel -> $Server (port $Port)" } catch { }
# -Port 8081: the live camera analysed on this laptop (laptop.ps1 -LiveHere), shown at <public address>/live/
$what = if ($Port -eq 8080) { "this laptop" } else { "this laptop's live camera at /live/" }
$fix = if ($Port -eq 8080) { "mode.sh laptop" } else { "mode.sh live-page off" }

function Say($text, $color = "Gray") { Write-Host ("{0}  {1}" -f (Get-Date -Format "HH:mm:ss"), $text) -ForegroundColor $color }

# the key must work first: without it ssh would stop at a password prompt and never come back by itself.
# -n: ssh reads nothing from this window (Windows' ssh can otherwise wait on the console after the command ends)
Say "checking the ssh key on $Server ..." "Gray"
& ssh -n -T -o BatchMode=yes -o ConnectTimeout=10 "$User@$Server" "exit"
if ($LASTEXITCODE -ne 0) {
    Say "Cannot log in to $Server without a password (no ssh key there yet, or the server is unreachable)." "Red"
    Say "Set the key up once (README, 'Cloud'), then start this again." "Red"
    exit 1
}

$tries = 0
while ($true) {
    $tries += 1
    Say "tunnel to $Server, port $Port (try $tries): open while nothing else is printed; https://... shows $what" "Cyan"
    # ServerAlive*: notice a dead network within ~45 s; ExitOnForwardFailure: if port 8080 on the server is still held
    # (an old tunnel the server has not dropped yet, or the server's own analysis is running), stop and try again
    & ssh -n -N -T -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 `
        -o ExitOnForwardFailure=yes -R "${Port}:127.0.0.1:${Port}" "$User@$Server"
    $code = $LASTEXITCODE
    if ($code -eq 255) {
        Say "the tunnel closed or could not start (network, or port $Port still busy on the server); again in 5 s" "Yellow"
        Say "if it keeps failing: on the server run  bash /opt/visionsentinel/deploy/vultr/$fix" "Yellow"
    } else {
        Say "the tunnel closed (code $code); again in 5 s" "Yellow"
    }
    Start-Sleep -Seconds 5
}
