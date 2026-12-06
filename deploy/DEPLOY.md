# Deploying IntegrityIQ

Three ways to run it, from easiest to most hands-on:

1. [Render](#1-render-free-tier) – free, one Blueprint file, what the live demo uses.
2. [Docker Compose](#2-docker-compose-local-or-any-vm) – the full stack (Postgres + API + dashboard) on your machine or a VM.
3. [Plain Python](#3-plain-python-no-docker) – two terminals, SQLite, nothing else to install.

All three run the same code. What changes is **which detection backends are installed** – see [Deployment profiles](#deployment-profiles).

---

## Deployment profiles

The API picks its detection backends from environment variables. The default (`auto`) uses the best backend whose packages are installed and falls back to a lightweight one otherwise, so a small host never crashes on a missing neural library.

| Profile | Install | Similarity | AI-text signal | RAM (approx.) | Use it for |
|---|---|---|---|---|---|
| **Light** (default) | `requirements.txt` | lexical hashing | stylistic features | ~200 MB | Render free tier, demos, CI |
| **ONNX** | `requirements-onnx.txt` | MiniLM via ONNX Runtime | stylistic features | not measured; expect ~0.5–1 GB | a small paid instance; real semantic similarity without PyTorch |
| **Full ML** | `requirements-ml.txt` | MiniLM (PyTorch) | GPT-2 perplexity + classifier | not measured; several GB | a VM or a GPU box; the configuration behind the published evaluation numbers |

What the light profile gives up, honestly:

- The **lexical** similarity backend catches copied and lightly reworded text. It will not catch a heavy paraphrase that shares few words with the original – that needs MiniLM (ONNX or Full ML profile).
- The **lite AI-text signal** is a rule-based heuristic until you train it (see [Training the lite AI detector](#training-the-lite-ai-detector)). The dashboard labels it as uncalibrated while that is the case.
- The **style signal** and **risk fusion** are identical in every profile.

Backends are chosen with three variables (set them explicitly in production so behaviour never depends on what happens to be installed):

```
EMBEDDING_BACKEND=auto|minilm|onnx|lexical
AI_DETECTOR_BACKEND=auto|gpt2|lite
GRANITE_BACKEND=auto|watsonx|local|template
```

---

## 1. Render (free tier)

`render.yaml` at the repo root describes everything: a Postgres database, the API and the dashboard.

### Steps

1. Push the repo to GitHub.
2. In Render: **New → Blueprint**, select the repo, and apply. Render creates three resources:
   - `integrity-iq-db` – Postgres
   - `integrity-iq-api` – FastAPI (health check on `/health`)
   - `integrity-iq-dashboard` – Streamlit
3. Wait for both web services to go live (the first build takes a few minutes).
4. Open the dashboard URL, create an account and click **Load demo course** to see it working.

**Already deployed an earlier version?** The Blueprint creates services named `integrity-iq-api` and `integrity-iq-dashboard`. If services with those names exist, either delete the old ones first, or keep them and update their build command, start command and environment variables to match the manual setup below (then use **Manual Deploy → Clear build cache & deploy**).

### Things to check after the first deploy

- **`API_BASE_URL` on the dashboard service.** The Blueprint sets it to `https://integrity-iq-api.onrender.com`. Render service names are global, so if that name was already taken your API got a different subdomain. Copy the real URL from the API service page and update `API_BASE_URL` under the dashboard's **Environment** tab, then redeploy.
- **`JWT_SECRET_KEY`.** The Blueprint generates one. In production the API refuses to start with a secret shorter than 32 characters or with the built-in development default.
- **Watsonx (optional).** Without credentials, reports use a built-in template. To get IBM Granite reports, add `WATSONX_API_KEY` and `WATSONX_PROJECT_ID` to the API service (see [IBM watsonx setup](#ibm-watsonx-setup)). The `ibm-watsonx-ai` package is only imported when credentials are present.

### Free-tier behaviour you should know about

| Fact | What it means | How the app copes |
|---|---|---|
| 512 MB RAM per service | PyTorch will not fit | Light profile (measured ~190 MB; watsonx adds ~95 MB when enabled) |
| Services spin down after 15 min without traffic | The first request after a pause takes about a minute | The dashboard shows a "waking up" screen and retries instead of an error |
| Ephemeral disk | Local files vanish on every deploy | All state (embeddings, style profiles, learned weights) is stored in Postgres |
| Free Postgres expires 30 days after creation (then a short grace period before deletion) | The database is lost unless you upgrade it | Fine for a demo; for anything real, use a paid database or an external Postgres and set `DATABASE_URL` |
| One free Postgres per Render workspace | If you already have one, the Blueprint's database step will not be free | Delete the old one, or point `DATABASE_URL` at an external Postgres |

### Manual setup (without the Blueprint)

**API – New → Web Service**

| Setting | Value |
|---|---|
| Runtime | Python 3 |
| Build command | `pip install -r requirements.txt` |
| Start command | `uvicorn app.api.main:app --host 0.0.0.0 --port $PORT` |
| Health check path | `/health` |

Environment variables:

```
PYTHON_VERSION=3.12.8
ENVIRONMENT=production
DATABASE_URL=<Internal Database URL from your Render Postgres>
JWT_SECRET_KEY=<python -c "import secrets; print(secrets.token_urlsafe(48))">
EMBEDDING_BACKEND=lexical
AI_DETECTOR_BACKEND=lite
GRANITE_BACKEND=auto
```

`postgres://` and `postgresql://` URLs are accepted as Render provides them; the app rewrites them for the installed driver. Database tables are created and upgraded automatically at startup (Alembic), so there is no separate migration step.

**Dashboard – New → Web Service**

| Setting | Value |
|---|---|
| Runtime | Python 3 |
| Build command | `pip install -r requirements-dashboard.txt` |
| Start command | `streamlit run dashboard/app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true` |

Environment variables: `PYTHON_VERSION=3.12.8` and `API_BASE_URL=https://<your-api-service>.onrender.com`.

Run the start command from the repository root (Render does this by default) so Streamlit picks up `.streamlit/config.toml` – that file holds the dark theme and the 5 MB upload limit.

### Using a heavier profile on Render

Only on a paid instance with more than 512 MB of RAM. Change the API build command to `pip install -r requirements-onnx.txt` and set `EMBEDDING_BACKEND=onnx`. These heavier profiles have not been measured on Render; check the service's memory graph after the first analysis. The Full ML profile needs a much larger host and a long first start while model weights download, so it is better suited to a VM or the Docker route below.

---

## 2. Docker Compose (local or any VM)

```bash
cp .env.example .env          # optional: add watsonx credentials
docker compose up --build
```

- Dashboard: <http://localhost:8501>
- API docs: <http://localhost:8000/docs>

Compose starts Postgres 16, the API and the dashboard. The API image uses the light profile by default; pick another with a build argument:

```bash
REQUIREMENTS=requirements-onnx.txt EMBEDDING_BACKEND=onnx docker compose up --build
REQUIREMENTS=requirements-ml.txt  EMBEDDING_BACKEND=minilm AI_DETECTOR_BACKEND=gpt2 docker compose up --build
```

Notes:

- The Compose file ships a development-only `JWT_SECRET_KEY`. Set your own in `.env` for anything that is reachable from outside your machine, and set `ENVIRONMENT=production`.
- Postgres data lives in the `pgdata` volume; `docker compose down -v` deletes it.
- Both images run as a non-root user and include a health check.

---

## 3. Plain Python (no Docker)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt                    # API + dashboard + test tools
uvicorn app.api.main:app --reload                      # terminal 1 → http://localhost:8000
streamlit run dashboard/app.py                         # terminal 2 → http://localhost:8501
```

With no `.env`, the app uses SQLite (`integrity_iq.db` in the working directory) and the best backends that are installed. Delete the file to reset.

---

## IBM watsonx setup

Only needed if you want IBM Granite to write the instructor reports. Without it you still get complete, evidence-cited reports from a built-in template.

1. Create a free IBM Cloud account and a **watsonx.ai** project (the Lite plan is enough). Link a **Watson Machine Learning** service instance to the project.
2. In the project's **Manage** tab, copy the **Project ID**.
3. In IBM Cloud, go to **Manage → Access (IAM) → API keys** and create a key.
4. Set `WATSONX_API_KEY` and `WATSONX_PROJECT_ID` on the API (in `.env` locally, or in the service's environment on Render). Adjust `WATSONX_URL` if your project is not in `us-south`.

With `GRANITE_BACKEND=auto` the API uses watsonx when both values are present. If a watsonx call fails at runtime, that submission falls back to the template report rather than failing the analysis. You can confirm which backend is active on the dashboard's Overview page ("Reports" chip) or at `GET /system/status`.

To run Granite locally instead, install `requirements-ml.txt` and set `GRANITE_BACKEND=local` (`LOCAL_GRANITE_MODEL` defaults to `ibm-granite/granite-3.0-2b-instruct`; it needs several GB of RAM).

---

## Training the lite AI detector

The light profile ships with a rule-based heuristic for the AI-text signal. You can replace it with a model trained on the public HC3 dataset – a small JSON file, no PyTorch needed at runtime. This needs Hugging Face access, so run it on your own machine:

```bash
pip install -r requirements-ml.txt
python -m eval.scripts.train_ai_detector --backend lite
```

This writes `models/ai_detector_lite.json` and its metrics to `eval/results/`. Commit the JSON file; the API loads it automatically on the next deploy and the dashboard stops labelling the signal as uncalibrated. (`models/ai_detector_*.json` is deliberately not git-ignored.)

---

## Environment variable reference

| Variable | Default | Notes |
|---|---|---|
| `ENVIRONMENT` | `development` | `production` enforces a strong `JWT_SECRET_KEY` |
| `DATABASE_URL` | `sqlite:///./integrity_iq.db` | Postgres: `postgresql://user:pass@host:5432/db` |
| `AUTO_MIGRATE` | `true` | Run Alembic migrations at API startup |
| `JWT_SECRET_KEY` | dev default | 32+ random characters in production |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `1440` | Login lifetime |
| `CORS_ORIGINS` | empty | Comma-separated; only needed if a browser app calls the API directly (Streamlit calls it server-side) |
| `EMBEDDING_BACKEND` | `auto` | `auto`, `minilm`, `onnx`, `lexical` |
| `AI_DETECTOR_BACKEND` | `auto` | `auto`, `gpt2`, `lite` |
| `GRANITE_BACKEND` | `auto` | `auto`, `watsonx`, `local`, `template` |
| `WATSONX_API_KEY`, `WATSONX_PROJECT_ID`, `WATSONX_URL` | empty / `us-south` | See above |
| `GRANITE_MODEL_ID` | `ibm/granite-3-8b-instruct` | watsonx model |
| `MIN_LABELS_TO_TRAIN` | `25` | Instructor verdicts needed before a course can retrain (at least 3 of each kind) |
| `MAX_UPLOAD_MB` | `5` | API limit; the dashboard's `maxUploadSize` in `.streamlit/config.toml` should match |
| `MIN_SUBMISSION_WORDS` | `40` | Shorter texts are rejected as too short to analyse |
| `API_BASE_URL` | `http://localhost:8000` | Dashboard only: where the API lives |

---

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| Dashboard shows "waking up" for a minute | Free API service was asleep; it retries automatically |
| Dashboard says it cannot reach the API | `API_BASE_URL` points at the wrong host – check the API service's real URL |
| API exits at start in production | `JWT_SECRET_KEY` is missing, too short, or still the dev default |
| Every login fails with a "password longer than 72 bytes" error | `bcrypt` newer than 4.0.1 is installed; use `pip install -r requirements.txt` (pins 4.0.1) |
| Upload rejected with 413 | File is over `MAX_UPLOAD_MB` |
| Analysis returns 422 | Text is shorter than `MIN_SUBMISSION_WORDS`, or the file has no extractable text (e.g. a scanned PDF) |
| Style drift shows "—" | The student has no earlier essays yet; the signal needs a baseline and roughly 300+ words per essay to be meaningful |
