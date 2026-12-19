$ErrorActionPreference = "SilentlyContinue"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PidsFile = Join-Path $RepoRoot ".monitoring_bin\runtime\pids.json"

if (-not (Test-Path $PidsFile)) {
    Write-Host "No hay una instancia local registrada en $PidsFile." -ForegroundColor Yellow
    exit 0
}

$pids = Get-Content $PidsFile -Raw | ConvertFrom-Json
foreach ($entry in @(
    @{ Name = "Grafana";    Pid = $pids.grafana_pid },
    @{ Name = "Prometheus"; Pid = $pids.prometheus_pid },
    @{ Name = "FastAPI";    Pid = $pids.api_pid }
)) {
    if ($entry.Pid) {
        $proc = Get-Process -Id $entry.Pid -ErrorAction SilentlyContinue
        if ($proc) {
            Stop-Process -Id $entry.Pid -Force -ErrorAction SilentlyContinue
            Write-Host "Detenido $($entry.Name) (PID $($entry.Pid))." -ForegroundColor Cyan
        }
    }
}

Remove-Item $PidsFile -Force -ErrorAction SilentlyContinue
Write-Host "Stack local detenido." -ForegroundColor Green
