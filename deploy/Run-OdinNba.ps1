# Lenovo -> Ichabod: price one game with ODIN LineForge NBA.
# Usage:  .\Run-OdinNba.ps1                      (sample game already on Ichabod)
#         .\Run-OdinNba.ps1 -GameFile .\game.json [-Bankroll 5000] [-Json]
param(
    [string]$GameFile,
    [double]$Bankroll = 0,
    [switch]$Json
)
$ErrorActionPreference = 'Stop'

$Target = 'the_founder@100.77.131.28'
$Stage = 'C:\Users\justi\AppData\Local\Temp\odin-living'
$RemoteGames = '.local/share/odin-lineforge-nba/data/games'

$name = 'sample.json'
if ($GameFile) {
    if (-not (Test-Path $GameFile)) { throw "Game file not found: $GameFile" }
    $name = ([IO.Path]::GetFileName($GameFile)) -replace '[^A-Za-z0-9._-]', '_'
    New-Item -ItemType Directory -Force -Path $Stage | Out-Null
    $staged = Join-Path $Stage $name
    Copy-Item $GameFile $staged -Force
    scp -o BatchMode=yes $staged "${Target}:$RemoteGames/$name"
    if ($LASTEXITCODE -ne 0) { throw "scp failed (exit $LASTEXITCODE)" }
}

$cmd = "~/.local/bin/odin-nba --game ~/$RemoteGames/$name"
if ($Bankroll -gt 0) { $cmd += ' --bankroll ' + $Bankroll.ToString([Globalization.CultureInfo]::InvariantCulture) }
if ($Json) { $cmd += ' --json' }

ssh -o BatchMode=yes $Target $cmd
if ($LASTEXITCODE -ne 0) { throw "odin-nba failed on Ichabod (exit $LASTEXITCODE)" }
