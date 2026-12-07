<div align="center">

# 🛡️ IntegrityIQ

**An adaptive, multi-signal academic-integrity platform — not another string-matching plagiarism scanner.**

[![CI](https://github.com/nayana3333/Integrity-IQ/actions/workflows/ci.yml/badge.svg)](https://github.com/nayana3333/Integrity-IQ/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/live%20demo-Render-46E3B7?logo=render&logoColor=white)](https://integrity-iq-dashboard.onrender.com)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/backend-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangGraph](https://img.shields.io/badge/agents-LangGraph-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![IBM Granite](https://img.shields.io/badge/LLM-IBM%20Granite-052FAD?logo=ibm&logoColor=white)](https://www.ibm.com/granite)

[Overview](#overview) · [Screenshots](#screenshots) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Deployment](#deployment) · [Evaluation](#evaluation) · [Design decisions](#design-decisions) · [API](#api-reference)

**Live demo:** <https://integrity-iq-dashboard.onrender.com> — free hosting, so the first load after a quiet period takes about a minute to wake up. Click **Load demo course** after signing up.

</div>

---

## Overview

Most plagiarism tools do one thing: string-match a submission against a web index. That catches copy-paste and nothing else. It misses **paraphrased plagiarism**, **AI-generated submissions**, and **contract cheating / ghostwriting**, where the text is original and matches nothing online, so there is nothing to string-match against.

IntegrityIQ fuses **three independent signals**, calibrates how much to trust each one **per course from the instructor's own verdicts**, and has an **IBM Granite** agent turn the result into an evidence-cited report instead of a bare score. A false accusation is a worse failure than a missed detection, so instructors need to see *why* something was flagged, not just *that* it was.

Built as the capstone for the **IBM SkillsBuild × AICTE × Edunet Foundation** Agentic AI internship (Problem Statement #10 — *AI-Driven Plagiarism Intelligence for Assignments*).

## Screenshots

<p align="center">
  <img src="docs/screenshots/overview.png" alt="Course overview: key numbers, risk distribution and the review queue" width="900">
</p>

<p align="center">
  <img src="docs/screenshots/submission-detail.png" alt="A flagged submission with its report, evidence and verdict buttons" width="900">
</p>

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/style-trends.png" alt="Per-student style drift over a semester"></td>
    <td width="50%"><img src="docs/screenshots/risk-model.png" alt="Per-course risk model and retraining"></td>
  </tr>
  <tr>
    <td align="center"><sub>Style drift per student, across the semester</sub></td>
    <td align="center"><sub>Per-course signal weights and retraining</sub></td>
  </tr>
</table>

<sub>Screenshots use the built-in demo course (fictional students) with the light deployment profile: lexical similarity and the uncalibrated AI-text heuristic.</sub>

## How it works

| Signal | Catches | How |
|---|---|---|
| **Semantic similarity** | Copying and paraphrasing between classmates | Text is split into chunks, embedded, and compared by cosine similarity with every chunk already submitted in the course. A student's own earlier work is never counted as a match. |
| **AI-generated-text likelihood** | LLM-written submissions | Either GPT-2 perplexity/burstiness features or lightweight stylistic features, fed to a classifier stored as a small JSON file (no pickles). |
| **Stylometric drift** | Ghostwriting (matches nothing online, so the first two miss it) | A per-student writing-style fingerprint (function words, sentence rhythm, punctuation habits) built with an online Welford mean/variance update. A new essay is scored against that student's **own** baseline. |

The four numbers these produce (`max_similarity`, `flagged_chunk_ratio`, `ai_proba`, `style_drift`) are fused by a per-course logistic model: `risk = sigmoid(bias + Σ weight × signal)`. A new course starts from conservative default weights. After the instructor has recorded enough verdicts (25 by default, at least 3 confirmed and 3 false positives), the course can **retrain** its own weights.

A LangGraph `detect → explain` graph then hands the evidence to **IBM Granite**, which writes an instructor-facing report that cites the matching passages and hedges on weak signals. It never asserts misconduct. If Granite is not configured or a call fails, a deterministic template writes the report instead, so analysis never fails because of the LLM.

### Features

- **Three independent detectors**, each evaluated on its own (see [Evaluation](#evaluation)).
- **Per-course adaptive weighting** from confirm / false-positive verdicts, anchored to the defaults so a handful of labels cannot wreck the model.
- **Evidence-first reports** with side-by-side matching passages and a "why this score" breakdown of each signal's contribution.
- **Ghostwriting detection** via the student's own style baseline, with confirmed cases kept out of that baseline.
- **Honest about uncertainty**: short essays and short histories are discounted, and the dashboard says when the AI-text signal is an uncalibrated heuristic.
- **Complete instructor console**: sign-up, courses, students, upload or paste, review queue, filters, CSV export, style trends, retraining, delete.
- **Built to deploy**: 12-factor config, Alembic migrations on startup, Postgres or SQLite, Docker, a Render Blueprint, and CI.

## Quick start

```bash
git clone https://github.com/nayana3333/Integrity-IQ.git
cd Integrity-IQ

python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt       # API + dashboard + test tools
```

Run the API and the dashboard in two terminals:

```bash
uvicorn app.api.main:app --reload         # terminal 1 → http://localhost:8000/docs
streamlit run dashboard/app.py            # terminal 2 → http://localhost:8501
```

Open <http://localhost:8501>, create an account and click **Load demo course** — four fictional students, nine essays, one of them copied and one with a style break, analysed by the real pipeline. Or create your own course and upload `.pdf`, `.docx`, `.txt` or `.md` files.

No `.env` is needed: it uses SQLite and the best backends that are installed. Copy [`.env.example`](.env.example) to change anything (every variable is documented there).

**With Docker** (Postgres + API + dashboard):

```bash
docker compose up --build
```

## Deployment

The same code runs in three **profiles**, chosen by environment variables, so it fits a 512 MB free host or a machine with PyTorch:

| Profile | Install | Similarity | AI-text signal | Use it for |
|---|---|---|---|---|
| **Light** (default) | `requirements.txt` | lexical hashing | stylistic features | Render free tier, demos, CI |
| **ONNX** | `requirements-onnx.txt` | MiniLM via ONNX Runtime | stylistic features | real semantic similarity without PyTorch |
| **Full ML** | `requirements-ml.txt` | MiniLM (PyTorch) | GPT-2 perplexity | a VM or GPU box; the setup behind the published evaluation numbers |

Select backends with `EMBEDDING_BACKEND`, `AI_DETECTOR_BACKEND` and `GRANITE_BACKEND` (each defaults to `auto`: best installed backend, safe fallback otherwise).

The light profile uses about 190 MB of RAM, which is what lets the API run on [Render](https://render.com)'s free tier. What it gives up: **lexical similarity catches copies and light rewording but not heavy paraphrase** (that needs MiniLM), and **the AI-text signal is a heuristic until you train the lite model** on HC3 (one command, see [`deploy/DEPLOY.md`](deploy/DEPLOY.md#training-the-lite-ai-detector)).

Step-by-step guides for **Render** (one-click Blueprint in [`render.yaml`](render.yaml)), **Docker Compose**, **IBM watsonx** setup, the free-tier caveats (cold starts, 30-day free database) and troubleshooting are in **[`deploy/DEPLOY.md`](deploy/DEPLOY.md)**.

## Evaluation

Each signal was evaluated against a public benchmark before being trusted in the fused score. Raw numbers are in [`eval/results/`](eval/results). **The backend each number was measured with matters**, so it is stated in every row.

| Signal | Measured with | Dataset | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| **AI-text detector** | GPT-2 features + logistic regression | [HC3](https://huggingface.co/datasets/Hello-SimpleAI/HC3), 700 human vs. ChatGPT answers, held-out 175 | 0.91 | 0.99 | **0.95** | **0.99** |
| **Semantic similarity** (realistic task) | MiniLM | [PAWS](https://huggingface.co/datasets/google-research-datasets/paws) paraphrases vs. unrelated text, 488 pairs | 0.99 | 0.98 | **0.99** | **1.00** |
| Semantic similarity (adversarial task) | MiniLM | PAWS hard negatives, 600 pairs (same words, different meaning) | 0.41 | 0.98 | 0.58 | 0.63 |
| **Stylometric drift** | earlier scoring, before the variance floor below | [ELI5 authorship](https://huggingface.co/datasets/manu/eli5_authorship_attribution), 150 authors, ~750-word documents | 0.56 | 0.91 | 0.69 | 0.65 |

How to read these:

- **Similarity has two rows on purpose.** PAWS is deliberately adversarial ("the dog bit the man" vs. "the man bit the dog" share every word), and a generic sentence embedding is expected to struggle there. The realistic row — a reworded paragraph vs. a different student's essay — is what plagiarism detection actually faces, and it is strong. Both are reported so you can see where the signal works and where it does not.
- **Style drift is the weakest signal, and the design says so.** It carries the lowest default weight and is discounted for short essays and short histories. It is kept because it is the only signal that can see ghostwriting. The scoring was later improved: flooring each feature's standard deviation stops a baseline of three essays from producing absurd z-scores. On Project Gutenberg text (14 books, 300 trials, 3-segment baselines), ROC-AUC for telling "same author" from "different author" rose from **0.63 to 0.90 at 700 words** and from 0.57 to 0.85 at 350 words ([`style_variance_floor_ablation.json`](eval/results/style_variance_floor_ablation.json)). That corpus is easier than ELI5 (different books, not different people on the same topic), so **the two stylometry rows are not comparable to each other**; the ELI5 row has not been re-run with the new scoring.

**Not yet benchmarked** (the code is tested, but there are no published numbers): the lexical similarity backend (calibrated on controlled examples only), the lite AI-text model (no trained model file is committed yet), and the ONNX backend. Re-run the evaluations on a machine with Hugging Face access:

```bash
pip install -r requirements-ml.txt
python -m eval.scripts.train_ai_detector --backend gpt2   # or --backend lite
python -m eval.scripts.eval_similarity_detector
python -m eval.scripts.eval_stylometry_detector
python -m eval.scripts.eval_style_variance_floor --sweep  # needs no Hugging Face access
```

## Design decisions

- **A detection core with no web or database imports.** `app/pipeline.py`, `stylometry`, `ai_detector`, `embeddings` and `fusion` take plain callbacks, which is why the same code runs in unit tests, the offline evaluation scripts and the API.
- **Pluggable backends behind one interface.** Embeddings (`minilm` / `onnx` / `lexical`), the AI detector (`gpt2` / `lite`) and Granite (`watsonx` / `local` / `template`) are interchangeable. Optional heavy libraries are imported lazily, so a missing one degrades gracefully instead of crashing the service.
- **All state lives in the database.** Embeddings (float16 bytes), style profiles and fusion weights (JSON) are stored per course, so nothing is lost when a free host restarts and several workers can share state. Schema changes are Alembic migrations, applied at startup.
- **Retraining is a MAP logistic regression, in plain NumPy.** It is a Gaussian prior centred on the default weights, with weights constrained to be non-negative. With 10 verdicts a plain fit can invert the model (in testing, one fit pushed an essay with no signals at all to about 37% risk); anchoring to the defaults keeps early retrains conservative, and as verdicts accumulate the data takes over. A regression test covers this, and scikit-learn is no longer a runtime dependency.
- **Style drift is variance-floored and confidence-weighted.** Each feature's standard deviation is floored, the expected drift for same-author text depends on essay length, and the evidence is scaled by how much baseline and text there is — so a student's first essays are not falsely accused.
- **Brute-force cosine search, not a vector database.** At course scale (thousands of chunks) a single matrix multiplication is faster and simpler than an ANN index, and it removes a native dependency.
- **The explanation agent under-claims.** It cites evidence, hedges, and says plainly that the output is an automated signal, not a verdict.
- **Security basics.** bcrypt password hashing, JWT with a production check for a strong secret, every query scoped to the signed-in instructor, upload size and file-type limits, and HTML escaping of anything student-supplied that reaches the dashboard.
- **Resilient dashboard client.** Typed API client with timeouts and bounded retries (writes are only retried when the request provably never reached the server), a cold-start "waking up" screen for sleeping free hosts, and a clean sign-out when a session expires.

## Testing and quality

```bash
pytest                    # 67 tests: ingestion, stylometry, fusion, embeddings, AI detector, pipeline, API, config
pytest -m ml              # 3 more that need the PyTorch/ONNX stack and model downloads
ruff check . && ruff format --check .
```

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs lint and format checks, the test suite on Python 3.11, 3.12 and 3.13, the same suite against a real **Postgres 16** service, and builds both Docker images.

## API reference

Interactive docs are served at **`/docs`** (Swagger UI). Routes under `/auth/register` and `/auth/login`, plus `/health` and `/system/status`, are public; everything else needs an `Authorization: Bearer <token>` header.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | liveness check |
| `GET` | `/system/status` | active backends and whether the AI-text signal is calibrated |
| `POST` | `/auth/register`, `/auth/login` | create an instructor account, get a JWT |
| `GET` | `/auth/me` | current instructor |
| `POST` | `/demo/course` | load the sample course, analysed by the real pipeline |
| `GET` / `POST` | `/courses` | list / create courses |
| `DELETE` | `/courses/{id}` | delete a course and everything in it |
| `GET` | `/courses/{id}/summary` | dashboard numbers: counts, risk distribution, review queue |
| `GET` / `POST` | `/courses/{id}/students` | list / add students |
| `POST` | `/courses/{id}/students/{sid}/submissions` | upload a file and run detect → explain |
| `POST` | `/courses/{id}/students/{sid}/submissions/text` | same, from pasted text |
| `GET` | `/courses/{id}/submissions` | list analysed submissions, highest risk first |
| `GET` / `DELETE` | `/submissions/{id}` | full result with evidence / delete |
| `POST` / `DELETE` | `/submissions/{id}/feedback` | record / clear a confirm or false-positive verdict |
| `GET` | `/courses/{id}/model` | current weights, label counts, retrain eligibility |
| `POST` | `/courses/{id}/retrain` | retrain the course's fusion weights from its verdicts |

## Project structure

```
app/
  core/         typed settings (pydantic-settings, 12-factor)
  db/           SQLAlchemy models, repository, session, auto-migration
  api/          FastAPI app: auth, courses, submissions, feedback, demo, system
  services/     analysis workflow, style profiles, demo loader, runtime wiring
  agents/       LangGraph detect → explain graph, Granite client, feedback loop
  ingestion/    PDF / DOCX / TXT parsing and sentence-aware chunking
  embeddings/   MiniLM, ONNX and lexical backends + cosine-similarity store
  ai_detector/  GPT-2 and lightweight feature extractors + JSON classifier
  stylometry/   style fingerprint, readability, drift scoring
  fusion/       per-course risk model and MAP retraining
  demo/         sample course data
  pipeline.py   wires the detection modules together
alembic/        database migrations
dashboard/      Streamlit app: pages in views/, API client, theme, components
eval/           evaluation scripts and their results
deploy/         Dockerfiles and the deployment guide
docs/           screenshots and the architecture diagram
models/         trained AI-detector JSON artifacts (committed when present)
tests/          unit, API and (optional) neural-backend tests
render.yaml     Render Blueprint: Postgres + API + dashboard
```

<p align="center">
  <img src="docs/screenshots/architecture.svg" alt="IntegrityIQ system architecture" width="850">
</p>

## Limitations and roadmap

- **It produces evidence, not verdicts.** All three signals have false positives (common phrasing shared by a class, plain writers flagged as "AI-like", legitimate style change). Every report says so, and the verdict is always the instructor's.
- **Style drift needs data.** It is weak until a student has a few earlier essays on file, and essays under roughly 300 words are heavily discounted.
- **The light profile trades accuracy for footprint** (lexical similarity, heuristic AI signal) — see [Deployment](#deployment) for the upgrade path.
- **The AI-text detector is trained on HC3** (question-and-answer text); a very different genre would benefit from in-domain fine-tuning.
- **Comparison is within a course.** There is no web or cross-course search yet; it would slot in as another tool node in the LangGraph graph without changing the fusion design.
- **Free hosting limits**: cold starts after idle time, and Render's free Postgres expires after 30 days.

## Credits

Built by **Nayana S** as the capstone project for the **IBM SkillsBuild for University Engagements — AICTE 2026** Agentic AI internship, in collaboration with Edunet Foundation.
