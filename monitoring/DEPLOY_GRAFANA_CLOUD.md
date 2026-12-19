# Despliegue en Producción (Camino 1: FastAPI en Cloud + Grafana Cloud Free)

Guía paso a paso para publicar tu tablero con **HTTPS**, **API protegida con `X-API-Key`**, **datos actualizados diariamente desde MotherDuck** y **costo \$0**.

```text
GitHub Actions (13:00 AR)
   ├──▶ MotherDuck (md:flood_monitor) ◀── FastAPI (Render / Cloud Run, X-API-Key) ◀── Grafana Cloud (Infinity)
   └──▶ Grafana Cloud Prometheus (Influx Line Protocol push) ──────────────────────▶ Grafana Cloud (PromQL)
```

---

## Paso 1: Generar una `API_KEY` segura

En PowerShell, generá una clave aleatoria larga (guardala para los pasos 2 y 4):

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

---

## Paso 2: Deployar FastAPI en la nube (elegí Render o Cloud Run)

### Opción A — Render (la más fácil, sin tarjeta de crédito)
1. Subí estos cambios a tu repositorio de GitHub (`git push`).
2. Entrá a https://render.com → **New +** → **Blueprint** → conectá tu repo `enso-flood-mlops` (Render detecta automáticamente `render.yaml`).
3. Cuando Render te pida las variables marcadas como `sync: false`, completá:
   - `MOTHERDUCK_TOKEN`: tu token de MotherDuck.
   - `API_KEY`: la clave que generaste en el Paso 1.
4. Click en **Apply**. En ~3 minutos vas a tener tu URL HTTPS, por ejemplo:
   `https://enso-flood-api.onrender.com`
5. Verificá que `/health` responde OK y que `/overview` pide clave:
   ```powershell
   Invoke-RestMethod https://enso-flood-api.onrender.com/health
   Invoke-RestMethod https://enso-flood-api.onrender.com/overview -Headers @{ "X-API-Key" = "<TU_API_KEY>" }
   ```
   *(Nota: en el plan Free de Render, el servicio se duerme tras 15 min sin uso y tarda ~20–30s en despertar en la primera visita.)*

### Opción B — Google Cloud Run (más rápido al despertar, tier gratis mensual generoso)
```bash
gcloud run deploy enso-flood-api \
  --source . \
  --region southamerica-east1 \
  --allow-unauthenticated \
  --set-env-vars "DB_BACKEND=motherduck,MOTHERDUCK_DB=flood_monitor" \
  --set-env-vars "MOTHERDUCK_TOKEN=<TU_MOTHERDUCK_TOKEN>,API_KEY=<TU_API_KEY>"
```
*(El endpoint queda público en Cloud Run pero protegido por tu header `X-API-Key` en todos los datos excepto `/health`.)*

---

## Paso 3: Configurar Grafana Cloud Free + Push diario desde GitHub Actions

1. Creá tu cuenta gratuita en https://grafana.com y entrá a tu **Grafana Cloud Portal**.
2. En tu stack, buscá la tarjeta **Prometheus** → **Details** (o **Send Metrics**):
   - Copiá el **Username / Instance ID** (un número, ej. `1234567`).
   - Copiá la URL base de Prometheus (ej. `https://prometheus-prod-XX-prod-us-east-0.grafana.net/api/prom/push`) y armá la URL de **Influx Line Protocol** reemplazando `prometheus-` por `influx-` y el path por `/api/v1/push/influx/write` (Grafana Cloud también te la muestra en *Details → Influx / Line Protocol*):
     ```text
     https://influx-prod-XX-prod-us-east-0.grafana.net/api/v1/push/influx/write
     ```
   - Generá un **Cloud Access Policy / API Token** con permiso `metrics:write`.
3. En tu repo de GitHub → **Settings → Secrets and variables → Actions → New repository secret**, agregá estos 3 secrets:
   - `GRAFANA_CLOUD_INFLUX_URL`
   - `GRAFANA_CLOUD_PROM_USER`
   - `GRAFANA_CLOUD_API_TOKEN`
4. Probá el envío de métricas una primera vez (o dispará manualmente el workflow **Daily ENSO Flood Forecast Pipeline** desde la pestaña *Actions*):
   ```powershell
   $env:GRAFANA_CLOUD_INFLUX_URL="https://influx-..."
   $env:GRAFANA_CLOUD_PROM_USER="1234567"
   $env:GRAFANA_CLOUD_API_TOKEN="glc_..."
   .\.venv\Scripts\python.exe -m src.monitoring.push_grafana_cloud
   ```
   A partir de ahí, GitHub Actions va a enviar las métricas todos los días automáticamente al terminar `daily_pipeline.py`.

---

## Paso 4: Configurar el datasource Infinity en Grafana Cloud

1. Entrá a tu instancia de Grafana Cloud (`https://<tu-stack>.grafana.net`).
2. Andá a **Connections → Add new connection**, buscá **Infinity** (`yesoreyeram-infinity-datasource`) e instalalo / agregalo como datasource:
   - **Name:** `FastAPI Infinity`
   - **URL, Headers & Params → Base URL:** `https://enso-flood-api.onrender.com` *(sin barra final)*
   - **Authentication → Auth Type:** `API Key`
     - **Key:** `X-API-Key`
     - **Value:** `<TU_API_KEY>`
     - **Add to:** `Header`
   - **Security → Allowed hosts:** `https://enso-flood-api.onrender.com`
3. Tocá **Save & test**.

---

## Paso 5: Importar el tablero en Grafana Cloud

1. En Grafana Cloud andá a **Dashboards → New → Import**.
2. Tocá **Upload dashboard JSON file** y seleccioná:
   `monitoring/grafana/dashboards/enso_flood_dashboard_cloud.json`
3. Grafana te va a pedir elegir los 2 datasources:
   - **Prometheus:** elegí tu datasource `grafanacloud-<tu-stack>-prom`
   - **FastAPI Infinity:** elegí `FastAPI Infinity` (el del Paso 4)
4. Click en **Import** — ¡listo! Tu tablero productivo ya está online con HTTPS y 2FA.

---

## Paso 6 (opcional): Compartir un link de solo lectura (Portfolio / CV)

Si querés mostrar el tablero sin dar usuario ni clave:
1. Abrí el dashboard en Grafana Cloud → ícono **Share** (arriba) → pestaña **Public dashboard**.
2. Activá **Public dashboard** (solo lectura, nadie puede editar ni ver tus claves).
3. *(Nota: verificá que los paneles Infinity carguen en modo público; si alguno requiere proxy autenticado en el tier free, podés compartir el link con una cuenta viewer o capturas + Grafana live de Prometheus.)*
