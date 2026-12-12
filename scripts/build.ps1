$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot)
go test ./...
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
go build -trimpath -ldflags '-s -w' -o ZoraAITrainer.exe ./cmd/zora
exit $LASTEXITCODE
