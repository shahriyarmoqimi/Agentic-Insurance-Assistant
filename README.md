# Bimeh.com Sovereign Agentic Ops, GEO Studio & Sodor-Yar v2 (`v1.1.0`)

A sovereign, local-first **Multi-Agent Insurance Operations, Temporal RAG, Autonomous Fact-Graph GEO Auditor, MCP Sidecar, and Sodor-Yar Pre-Issuance Vehicle Card Auditor** built exclusively from public `bimeh.com/mag` content and **100% synthetic** documents.

> **Interactive GitHub Pages App:** Built to `docs/` using React + Vite + TypeScript with **bundled `Vazirmatn` font** (zero CDN dependency). Works **live in the browser** via client-side PII redaction, BM25 corpus search, deterministic Toman calculators, live draft auditing, two-sided synthetic card generation, and the exact 9-rule Sodor-Yar validator — and connects directly to this laptop's GPU (**Ollama + FastAPI Sidecar**) for live **`qwen3.5-9b`** article Q&A and **`gemma4:12b-it-qat`** two-sided vehicle card OCR/audit.

> **Disclaimer & Legal Firewall:** Independent Applied AI Lab (NHB) proof-of-concept using public web articles and synthetic test cards only. Contains zero private company data, zero personal contact information, zero external LLM API keys, and strictly excludes used-car valuation, repair pricing, and repair-shop marketplace logic.

## What's New in `v1.1.0` — Full Sodor-Yar Integration

* **Perception/Decision Separation:** Integrates the two-sided `sodor-yar` smart card engine into `src/bimeh_ai/sodour_yar/` using a model-agnostic local Ollama VLM (default **`gemma4:12b-it-qat`** with `OLLAMA_VLM_THINK=false` and automatic HTTP `400` fallback for non-thinking models) with JSON-schema constrained decoding for OCR and **9 deterministic Python rules** for auditable `PASS` / `FLAG_FOR_REVIEW` / `REJECT` verdicts.
* **4-Part Structured Iranian Plate Model (`PlateParts`):** Enforces `[2 digits] [Persian letter] [3 digits] [Iran region code]` end-to-end across extraction, normalization, REST API, MCP tools, and the live color-coded visual plate widget (white personal, yellow taxi/public/agricultural, red government), rendered in authentic Persian numerals (`۰–۹`) on cards and normalized to ASCII `0–9` in API/JSON.
* **9 Pre-Issuance Audit Rules:** Readability gate (`UNREADABLE_IMAGE` with `front_unreadable`/`back_unreadable`/`both_unreadable`), 4-part plate match (`ERR_PLATE_MISMATCH`, `UNREADABLE_PLATE`, `ERR_DECLARED_PLATE_FORMAT`), cross-side front-VIN vs. back-chassis integrity (`ERR_VIN_CHASSIS_MISMATCH`), restricted plate-letter usage check (`ERR_PLATE_USAGE_CONFLICT`), vehicle class conflict (`ERR_VEHICLE_CLASS_CONFLICT`, including `سواری-هاچ بک` and `تاکسی`), model year mismatch (`ERR_YEAR_MISMATCH`), discount years vs. vehicle age with HITL transfer exception (`ERR_DISCOUNT_EXCEEDS_AGE`, `ERR_DISCOUNT_TRANSFER_VERIFY`), 5%/yr capped at 70% schedule (`ERR_DISCOUNT_PERCENT_TABLE`), and ISO 3779 17-char VIN validation (`ERR_VIN_FORMAT`).
* **Smart VRAM Model Swap (`src/bimeh_ai/core/ollama_utils.py`):** Cleanly unloads competing models on 6–8 GB laptop GPUs when alternating between **`qwen3.5-9b`** (article Q&A) and **`gemma4:12b-it-qat`** (Sodor-Yar two-sided vision OCR) — preventing OOM and CPU spill.
* **Full Two-Sided Upload & Card Generator on GitHub Pages:** Visitors can upload front & back vehicle card images (JPEG/PNG/WebP, max 10 MB, with swap button), test all **8 Golden Set pairs**, generate custom two-sided smart cards (with independent front/back blur toggles and VIN/chassis mismatch preset), ask questions pinned to any article, and view live bilingual English/Persian results.
* **11 Typed FastMCP Tools** & **Unified REST API** (`/api/v1/sodour-yar/*` plus `/v1/extract`, `/v1/audit`, `/v1/generate-card` compatibility aliases) with hardened CORS, `X-Demo-Key` auth, per-IP rate limiting, and non-blocking serial GPU queueing.
* **Linux & Windows GPU Tunnel Launchers:** Ready-to-run `scripts/start_local_sidecar.sh`, `scripts/start_public_tunnel.sh`, and updated `.ps1` scripts.

## Quick Start (Linux — RTX 5060 8 GB VRAM)

### 1. Local Ollama Models (GPU)
Ensure Ollama is running on `http://127.0.0.1:11434` with both models pulled:
```bash
ollama pull qwen3.5-9b           # Article Q&A & Multi-Agent RAG (~5.3 GB VRAM)
ollama pull gemma4:12b-it-qat    # Sodor-Yar Two-Sided Card OCR (~6.7 GB VRAM, default)
```

### 2. Python Environment & Tests
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -v
ruff check src tests
```

### 3. Start Local Sidecar & Test Live GPU Benchmark
```bash
# Local API (http://127.0.0.1:8000)
./scripts/start_local_sidecar.sh

# Run live 8-case two-sided Sodor-Yar Golden Set GPU benchmark
python scripts/benchmark_sodour_yar_v2.py

# Run MCP stdio server (11 typed bimeh.* tools)
python -m bimeh_ai.mcp_server.server
```

### 4. Share This Laptop's GPU Live With GitHub Pages (HTTPS Tunnel)
GitHub Pages hosts the static frontend (`docs/`), while this laptop's GPU executes the live models through a hardened Cloudflare HTTPS Quick Tunnel (strict CORS for `https://shahriyarmoqimi.github.io`, serial GPU queue, per-IP rate limit, optional `X-Demo-Key` passcode, graceful offline fallback):

```bash
# Optional one-time install of cloudflared (no sudo required):
mkdir -p ~/.local/bin
curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o ~/.local/bin/cloudflared
chmod +x ~/.local/bin/cloudflared

# Start sidecar + HTTPS tunnel and print the auto-connecting GitHub Pages link:
./scripts/start_public_tunnel.sh --demo-key "choose-a-code"
```

Open the printed `https://shahriyarmoqimi.github.io/Agentic-Insurance-Assistant/?api=...&key=...` URL from any laptop or phone to upload vehicle cards for Sodor-Yar and ask questions about the articles directly on this laptop's GPU. When the tunnel is closed, GitHub Pages seamlessly falls back to its live browser-native engine.

*(Windows users can run `.\scripts\start_public_tunnel.ps1 -DemoKey "choose-a-code"`.)*

### 5. Export Snapshot & Build GitHub Pages Frontend (`docs/`)
```bash
python scripts/export_snapshot.py
cd frontend
npm ci
npm run build
```

See [integrations/dotnet/INTEGRATION_ONE_PAGER.md](integrations/dotnet/INTEGRATION_ONE_PAGER.md) for the `< 2 person-day` ASP.NET Core integration guide and `integrations/dotnet/BimehAiSidecarClient.cs` for typed C# methods including `AuditVehicleCardImageAsync`.

## Key REST Endpoints

| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/api/v1/health` | `GET` | Health, dynamic Ollama model discovery, vision readiness, GPU queue status |
| `/api/v1/articles` | `GET` | List substantive articles for targeted Q&A |
| `/api/v1/ask` | `POST` | Stateful LangGraph article Q&A (`use_llm`, optional `article_title`, `model`) |
| `/api/v1/sodour-yar/health` | `GET` | Sodor-Yar VLM readiness and Jalali reference year |
| `/api/v1/sodour-yar/golden-cases` | `GET` | 8 two-sided synthetic golden benchmark cases metadata |
| `/api/v1/sodour-yar/generate-card` (`/v1/generate-card`) | `POST` | Render synthetic front + back Iranian smart card JPEGs (`CardGenerateResponse`) |
| `/api/v1/sodour-yar/extract` (`/v1/extract`) | `POST` | Upload `front_image` + `back_image` -> normalized 4-part plate & 13-field profile |
| `/api/v1/sodour-yar/audit` (`/v1/audit`) | `POST` | Upload `front_image` + `back_image` + applicant form -> verdict & bilingual discrepancies |
| `/api/v1/sodour-yar/evaluate-fields` | `POST` | Zero-GPU deterministic 9-rule re-evaluation of edited fields |
| `/api/v1/audit/corpus`, `/api/v1/audit/draft`, `/api/v1/geo/llms.txt` | `GET/POST` | Zero-hardcode Fact-Graph GEO auditor |
| `/api/v1/tools/penalty`, `/api/v1/tools/installment` | `POST` | Exact Toman delay-penalty & installment calculators |

## License
MIT License — see `LICENSE`.
