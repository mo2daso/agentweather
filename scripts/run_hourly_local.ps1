# Run from PowerShell. Ctrl+C stops local hourly collection.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
$python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Install the project runtime first.' }
$env:ALLOW_EXPERIMENTAL_LIVE = 'true'
while ($true) {
    $issueHour = [DateTime]::UtcNow.Date.AddHours([DateTime]::UtcNow.Hour)
    & $python -m agentweather.run --live
    if ($LASTEXITCODE -ne 0) {
        Write-Warning 'Update failed. Retrying in five minutes.'
        Start-Sleep -Seconds 300
        continue
    }
    $nextUpdate = $issueHour.AddHours(1).AddMinutes(1)
    Start-Sleep -Seconds ([Math]::Max(1, [Math]::Ceiling(($nextUpdate - [DateTime]::UtcNow).TotalSeconds)))
}
