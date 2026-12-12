$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$exe = @('ZoraAITrainer-windows-x64.exe','ZoraAITrainer-windows-arm64.exe','ZoraAITrainer.exe') | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $exe) { throw 'Extract the complete ZIP before setup.' }
$exe = Join-Path $PSScriptRoot $exe
Write-Host 'ZORA / Windows runtime setup'
& $exe llm doctor --device auto
if ($LASTEXITCODE -eq 0) { Write-Host 'A compatible runtime is already installed.'; exit 0 }
Write-Host 'Setup needs an existing 64-bit Python 3.10+ installation and internet access.'
Write-Host 'Python 3.12 is recommended: https://www.python.org/downloads/windows/'
$answer = Read-Host 'Install private CPU PyTorch and NumPy environment now? [y/N]'
if ($answer -ne 'y') { exit 1 }
& $exe llm setup
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $exe llm doctor --device auto
exit $LASTEXITCODE
