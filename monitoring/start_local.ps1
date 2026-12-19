param(
    [switch]$SkipBrowser,
    [switch]$Wait
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BinRoot = Join-Path $RepoRoot ".monitoring_bin"
$RuntimeDir = Join-Path $BinRoot "runtime"
$LogsDir = Join-Path $RuntimeDir "logs"
$ProvDir = Join-Path $RuntimeDir "provisioning"
$ProvDsDir = Join-Path $ProvDir "datasources"
$ProvDashDir = Join-Path $ProvDir "dashboards"
$DashDir = Join-Path $RuntimeDir "dashboards"
$PromDataDir = Join-Path $RuntimeDir "prometheus_data"
$GrafDataDir = Join-Path $RuntimeDir "grafana_data"
$GrafLogsDir = Join-Path $RuntimeDir "grafana_logs"
$GrafPluginsDir = Join-Path $RuntimeDir "grafana_plugins"
$PidsFile = Join-Path $RuntimeDir "pids.json"

$PromVersion = "2.54.1"
$GrafVersion = "11.3.0"
$InfinityVersion = "3.7.1"
$PromUrl = "https://github.com/prometheus/prometheus/releases/download/v$PromVersion/prometheus-$PromVersion.windows-amd64.zip"
$GrafUrl = "https://dl.grafana.com/oss/release/grafana-$GrafVersion.windows-amd64.zip"

function Download-File {
    param([string]$Url, [string]$OutFile)
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe -fL --retry 3 -o $OutFile $Url
        if ($LASTEXITCODE -ne 0) {
            throw "Error descargando $Url con curl.exe (exit $LASTEXITCODE)"
        }
    } else {
        Invoke-WebRequest -Uri $Url -OutFile $OutFile -UseBasicParsing
    }
}

function Ensure-Dir {
    param([string]$Path)
    if (-not (Test-Path $Path)) {
        New-Item -ItemType Directory -Path $Path -Force | Out-Null
    }
}

function Wait-HttpOk {
    param([string]$Url, [string]$Name, [int]$TimeoutSec = 60)
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        try {
            $resp = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 10
            if ($resp.StatusCode -ge 200 -and $resp.StatusCode -lt 400) {
                Write-Host "[OK] $Name listo en $Url" -ForegroundColor Green
                return
            }
        } catch {
            Start-Sleep -Milliseconds 1000
        }
    }
    throw "$Name no respondio en $Url despues de $TimeoutSec segundos. Revisa logs en $LogsDir"
}

# 0. Detener corrida previa si existe
if (Test-Path $PidsFile) {
    Write-Host "Deteniendo instancia previa..." -ForegroundColor Yellow
    & (Join-Path $PSScriptRoot "stop_local.ps1")
}

# 1. Crear directorios
foreach ($d in @($BinRoot, $RuntimeDir, $LogsDir, $ProvDsDir, $ProvDashDir, $DashDir, $PromDataDir, $GrafDataDir, $GrafLogsDir, $GrafPluginsDir)) {
    Ensure-Dir $d
}

# 2. Verificar Python .venv
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    throw "No se encontro $PythonExe. Crea el entorno virtual primero (python -m venv .venv; pip install -e .)."
}

# 3. Descargar Prometheus portable si no existe
$PromInstallDir = Join-Path $BinRoot "prometheus"
$PromExe = Get-ChildItem -Path $PromInstallDir -Filter "prometheus.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
if (-not $PromExe) {
    Write-Host "Descargando Prometheus $PromVersion (Windows portable)..." -ForegroundColor Cyan
    $promZip = Join-Path $BinRoot "prometheus.zip"
    Download-File -Url $PromUrl -OutFile $promZip
    Ensure-Dir $PromInstallDir
    Expand-Archive -Path $promZip -DestinationPath $PromInstallDir -Force
    Remove-Item $promZip -Force
    $PromExe = Get-ChildItem -Path $PromInstallDir -Filter "prometheus.exe" -Recurse | Select-Object -First 1 -ExpandProperty FullName
}

# 4. Descargar Grafana portable si no existe
$GrafInstallDir = Join-Path $BinRoot "grafana"
$GrafServerExe = Get-ChildItem -Path $GrafInstallDir -Filter "grafana-server.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
if (-not $GrafServerExe) {
    Write-Host "Descargando Grafana $GrafVersion (Windows portable)..." -ForegroundColor Cyan
    $grafZip = Join-Path $BinRoot "grafana.zip"
    Download-File -Url $GrafUrl -OutFile $grafZip
    Ensure-Dir $GrafInstallDir
    Expand-Archive -Path $grafZip -DestinationPath $GrafInstallDir -Force
    Remove-Item $grafZip -Force
    $GrafServerExe = Get-ChildItem -Path $GrafInstallDir -Filter "grafana-server.exe" -Recurse | Select-Object -First 1 -ExpandProperty FullName
}
$GrafHome = Split-Path (Split-Path $GrafServerExe -Parent) -Parent
$GrafCliExe = Join-Path (Split-Path $GrafServerExe -Parent) "grafana-cli.exe"
if (-not (Test-Path $GrafCliExe)) {
    $GrafCliExe = Join-Path (Split-Path $GrafServerExe -Parent) "grafana.exe"
}

# 5. Instalar plugin Infinity (version compatible con Grafana 11.3.x) si no esta presente
$InfinityPluginDir = Join-Path $GrafPluginsDir "yesoreyeram-infinity-datasource"
$InfinityPluginJson = Join-Path $InfinityPluginDir "plugin.json"
$NeedsInfinity = $true
if (Test-Path $InfinityPluginJson) {
    try {
        $installedVer = (Get-Content $InfinityPluginJson -Raw | ConvertFrom-Json).info.version
        if ($installedVer -eq $InfinityVersion) {
            $NeedsInfinity = $false
        } else {
            Write-Host "Reemplazando plugin Infinity v$installedVer por v$InfinityVersion (compatible con Grafana $GrafVersion)..." -ForegroundColor Yellow
            Remove-Item -Path $InfinityPluginDir -Recurse -Force
        }
    } catch {
        Remove-Item -Path $InfinityPluginDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
if ($NeedsInfinity) {
    Write-Host "Instalando plugin Grafana Infinity v$InfinityVersion..." -ForegroundColor Cyan
    if ($GrafCliExe.EndsWith("grafana.exe")) {
        & $GrafCliExe cli --pluginsDir $GrafPluginsDir plugins install yesoreyeram-infinity-datasource $InfinityVersion
    } else {
        & $GrafCliExe --pluginsDir $GrafPluginsDir plugins install yesoreyeram-infinity-datasource $InfinityVersion
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Fallo la instalacion del plugin Infinity (exit $LASTEXITCODE)"
    }
}

# 6. Generar configuraciones runtime adaptadas a 127.0.0.1
$PromCfgSrc = Get-Content (Join-Path $PSScriptRoot "prometheus\prometheus.yml") -Raw -Encoding UTF8
$PromCfgLocal = $PromCfgSrc -replace "api:8000", "127.0.0.1:8000"
$PromCfgPath = Join-Path $RuntimeDir "prometheus.yml"
[System.IO.File]::WriteAllText($PromCfgPath, $PromCfgLocal, (New-Object System.Text.UTF8Encoding($false)))

$DsSrc = Get-Content (Join-Path $PSScriptRoot "grafana\provisioning\datasources\datasources.yml") -Raw -Encoding UTF8
$DsLocal = $DsSrc -replace "http://prometheus:9090", "http://127.0.0.1:9090"
[System.IO.File]::WriteAllText((Join-Path $ProvDsDir "datasources.yml"), $DsLocal, (New-Object System.Text.UTF8Encoding($false)))

$DashDirPosix = $DashDir -replace "\\", "/"
$DashProvSrc = Get-Content (Join-Path $PSScriptRoot "grafana\provisioning\dashboards\dashboards.yml") -Raw -Encoding UTF8
$DashProvLocal = $DashProvSrc -replace "/etc/grafana/dashboards", $DashDirPosix
[System.IO.File]::WriteAllText((Join-Path $ProvDashDir "dashboards.yml"), $DashProvLocal, (New-Object System.Text.UTF8Encoding($false)))

$DashJsonSrc = Get-Content (Join-Path $PSScriptRoot "grafana\dashboards\enso_flood_dashboard.json") -Raw -Encoding UTF8
$DashJsonLocal = $DashJsonSrc -replace "http://api:8000", "http://127.0.0.1:8000"
$DashJsonPath = Join-Path $DashDir "enso_flood_dashboard.json"
[System.IO.File]::WriteAllText($DashJsonPath, $DashJsonLocal, (New-Object System.Text.UTF8Encoding($false)))

$GrafUser = if ($env:GRAFANA_ADMIN_USER) { $env:GRAFANA_ADMIN_USER } else { "admin" }
$GrafPass = if ($env:GRAFANA_ADMIN_PASSWORD) { $env:GRAFANA_ADMIN_PASSWORD } else { "admin" }

$GrafIni = @"
[paths]
data = $($GrafDataDir -replace "\\", "/")
logs = $($GrafLogsDir -replace "\\", "/")
plugins = $($GrafPluginsDir -replace "\\", "/")
provisioning = $($ProvDir -replace "\\", "/")

[server]
http_addr = 127.0.0.1
http_port = 3000

[security]
admin_user = $GrafUser
admin_password = $GrafPass

[users]
allow_sign_up = false

[dashboards]
default_home_dashboard_path = $($DashJsonPath -replace "\\", "/")
"@
$GrafIniPath = Join-Path $RuntimeDir "grafana.ini"
[System.IO.File]::WriteAllText($GrafIniPath, $GrafIni, (New-Object System.Text.UTF8Encoding($false)))

# 7. Lanzar FastAPI, Prometheus y Grafana
Write-Host "Iniciando FastAPI en http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$apiProc = Start-Process -FilePath $PythonExe `
    -ArgumentList @("-m", "uvicorn", "src.api.main:app", "--host", "127.0.0.1", "--port", "8000") `
    -WorkingDirectory $RepoRoot `
    -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $LogsDir "api.out.log") `
    -RedirectStandardError (Join-Path $LogsDir "api.err.log") `
    -PassThru

Wait-HttpOk -Url "http://127.0.0.1:8000/health" -Name "FastAPI" -TimeoutSec 60

Write-Host "Iniciando Prometheus en http://127.0.0.1:9090 ..." -ForegroundColor Cyan
$promProc = Start-Process -FilePath $PromExe `
    -ArgumentList @(
        "--config.file=$PromCfgPath",
        "--storage.tsdb.path=$PromDataDir",
        "--web.listen-address=127.0.0.1:9090"
    ) `
    -WorkingDirectory (Split-Path $PromExe -Parent) `
    -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $LogsDir "prometheus.out.log") `
    -RedirectStandardError (Join-Path $LogsDir "prometheus.err.log") `
    -PassThru

Wait-HttpOk -Url "http://127.0.0.1:9090/-/ready" -Name "Prometheus" -TimeoutSec 30

Write-Host "Iniciando Grafana en http://127.0.0.1:3000 ..." -ForegroundColor Cyan
$grafProc = Start-Process -FilePath $GrafServerExe `
    -ArgumentList @(
        "--homepath=$GrafHome",
        "--config=$GrafIniPath"
    ) `
    -WorkingDirectory $GrafHome `
    -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $LogsDir "grafana.out.log") `
    -RedirectStandardError (Join-Path $LogsDir "grafana.err.log") `
    -PassThru

Wait-HttpOk -Url "http://127.0.0.1:3000/api/health" -Name "Grafana" -TimeoutSec 60

@{
    api_pid        = $apiProc.Id
    prometheus_pid = $promProc.Id
    grafana_pid    = $grafProc.Id
    started_at     = (Get-Date).ToString("o")
} | ConvertTo-Json | Set-Content -Path $PidsFile -Encoding UTF8

Write-Host ""
Write-Host "=====================================================" -ForegroundColor Green
Write-Host " Stack de monitoreo ENSO-Flood iniciado (sin Docker) " -ForegroundColor Green
Write-Host "=====================================================" -ForegroundColor Green
Write-Host "  Grafana   : http://localhost:3000  (usuario: $GrafUser / clave: $GrafPass)"
Write-Host "  Prometheus: http://localhost:9090"
Write-Host "  FastAPI   : http://localhost:8000/docs"
Write-Host "  Detener   : .\monitoring\stop_local.ps1"
Write-Host ""

if (-not $SkipBrowser) {
    Start-Process "http://localhost:3000"
}

if ($Wait) {
    Write-Host "Manteniendo el stack activo (Ctrl+C para detener)..." -ForegroundColor Cyan
    try {
        Wait-Process -Id $apiProc.Id, $promProc.Id, $grafProc.Id
    } finally {
        & (Join-Path $PSScriptRoot "stop_local.ps1")
    }
}
