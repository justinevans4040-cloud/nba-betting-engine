# Lenovo -> Ichabod: install or update ODIN LineForge NBA.
# Usage (PowerShell, from this folder):  .\Push-OdinNba.ps1
param(
    [string]$Installer = (Join-Path $PSScriptRoot 'install_odin_nba.sh')
)
$ErrorActionPreference = 'Stop'

$Target = 'the_founder@100.77.131.28'
$Stage = 'C:\Users\justi\AppData\Local\Temp\odin-living'

if (-not (Test-Path $Installer)) { throw "Installer not found: $Installer" }
New-Item -ItemType Directory -Force -Path $Stage | Out-Null

# Bash on Ichabod needs LF line endings; Windows checkouts may have turned them into CRLF.
$staged = Join-Path $Stage 'install_odin_nba.sh'
$text = [IO.File]::ReadAllText($Installer) -replace "`r`n", "`n"
[IO.File]::WriteAllText($staged, $text, (New-Object System.Text.UTF8Encoding $false))

Write-Host "Copying installer to Ichabod..."
scp -o BatchMode=yes $staged "${Target}:/tmp/install_odin_nba.sh"
if ($LASTEXITCODE -ne 0) { throw "scp failed (exit $LASTEXITCODE)" }

Write-Host "Installing on Ichabod..."
ssh -o BatchMode=yes $Target 'bash /tmp/install_odin_nba.sh; rc=$?; rm -f /tmp/install_odin_nba.sh; exit $rc'
if ($LASTEXITCODE -ne 0) { throw "Install on Ichabod failed (exit $LASTEXITCODE). The live NBA app was left as it was." }

Write-Host "Done. Price a game with: .\Run-OdinNba.ps1 -GameFile <game.json>"
