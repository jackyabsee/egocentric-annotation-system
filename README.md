# Semantic and Visuo-Tactile Action Annotation for Egocentric Videos

**DSC4116 Data Science Capstone — Individual Final Year Project**  
**Author:** Chan Cheuk Hei  
**Subtitle:** *Content-Driven Multi-Pass Visuo-Tactile Segmentation & Benchmarking Framework Across Vision-Language and Agentic Models*  
**Live Online Workbench:** https://jackyabsee.github.io/egocentric-annotation-system/ *(Serverless GitHub Pages showcase featuring 6 flagship clips `S1, S12, S16, T3, T7, T15` with playable H.264 videos, Contact Sheets, `2×11` tactile glove telemetry, in-session HITL review, and all 7 multi-scene benchmark suites without running a local backend.)*

---

## 1. Overview & Architecture

This repository implements an end-to-end hierarchical video annotation, `2x11` wearable tactile synchronization & calibrated noise filtering, 9-stage localized high-frequency refinement, GT-blind Uncertainty Gate & Selective Human-in-the-Loop (HITL) review (`backend/app/service/hitl.py`), `Qwen2.5-VL` / `Qwen3-VL` LoRA SFT & vLLM Colab workflows (`notebooks/`), in-the-wild scene generalization validation, and multi-model cost–accuracy benchmarking platform fully compatible with `ego-atlas v0.3.0` (*The Robotics Stack*).

### 9-Stage Visuo-Tactile Annotation Workflow
1. **Hash Verification**: Cryptographic SHA-256 container integrity verification (`VideoIngestionService.verifyVideoHash`).
2. **Time Sync & Sampling**: Container PTS diagnostics and coarse `640x360` observation frame extraction.
3. **Contact-Sheet Stitching**: Multi-grid (`2x6`, `3x4`, `5x3`) timestamped composite Contact Sheets for low-cost primary visual compression (with high-resolution `2x6` grids used for calibrated multi-scene annotation).
4. **Frames + Filtered Tactile**: Synchronized `2x11` wearable glove telemetry with calibrated onset/release hysteresis (`on/off` thresholds), rolling `Q0.15` baseline detrending, Stage-1 free-space flexion crosstalk suppression, and Stage-2 lateral blind-spot recovery.
5. **Primary Annotation**: Content-driven Pass 1 overview/object discovery, Pass 2 macro subtask partitioning, and Pass 3 bimanual action extraction (`left`, `right`, `both`, and concurrent `OVERLAP`).
6. **Local Review**: Automatic flagging of uncertain boundaries, brief `< 2s` actions, unknown hand roles, or visual-tactile discrepancies, complemented by GT-blind Uncertainty Gate risk scoring for Selective HITL routing.
7. **High-Freq Sampling**: Localized `10 fps` frame extraction strictly around Local Review windows (`assets/frames/<clip_id>/highfreq_<res>/`).
8. **Temporal Refinement**: High-frequency visuo-tactile boundary refinement (`basis="high_freq_visuo_tactile_refinement"`) and occluded hand disambiguation.
9. **Final Annotation**: Controlled verb normalization, Stage 9 canonical object-slug unification, deterministic 6-rule TRS invariant repair, and multi-run SQLite persistence.

### Core Architectural Decisions
1. **Strict CLI vs. Web Boundary**: All automated model execution (`Gemini`, `Qwen2.5-VL`, `Qwen3-VL`, `9-Stage Agent`), tactile stream synthesis/alignment, SFT dataset preparation, and batch benchmarking run strictly inside standalone Python CLI scripts (`backend/cli/`). The **FastAPI Backend + React 18 TypeScript Workbench** are dedicated exclusively to visualization, coupled-boundary HITL editing, side-by-side comparison, palmar tactile inspection, scene generalization, and benchmark analytics.
2. **Side-by-Side Multi-Run Storage**: Each `ClipRecord` in SQLite (`data/annotations.sqlite3`) stores multiple `AnnotationRunPayload` versions side-by-side across model families (`Qwen2.5-VL`, `Qwen3-VL`, `Gemini 2.5/3.0/3.1`), paradigms (`vlm-zero-shot`, `qwen-vl-sft`, `agent-multi-pass`, `manual`), and tactile modes (`none`, `raw`, `filtered`).
3. **100% Content-Driven Hierarchical Intervals (TRS-First)**: Following *The Robotics Stack* (`ego-atlas v0.3.0`), semantic `subtasks[]` and `actions[]` spans are **never** partitioned into fixed frame or fixed second buckets. Variable-duration actions range from brief `< 2 s` regrips to sustained `> 20 s` strokes with concurrent bimanual overlaps.

---

## 2. Five Evaluation Metrics & Scene Generalization

All benchmarking suites (`backend/app/service/benchmark.py` and the *Benchmark Results* dashboard) evaluate pipelines across five complementary metrics plus tactile ablation gain:
1. **Semantic F1 (`llm_judge`)**: Structured LLM-as-a-Judge equivalence scoring verbs, interacted objects, and causal state transitions.
2. **Segment & Temporal F1**: Interval overlap accuracy (`F1@0.25`, `F1@0.50`, `F1@0.75`) plus duration-stratified F1 across brief (`< 2s`), medium (`2–20s`), and sustained (`> 20s`) actions.
3. **Frame-wise Accuracy & Boundary Error**: Continuous frame coverage (`MoF %`), mean absolute boundary error (`s`), and `Boundary F1@0.50s`.
4. **Attribution & Segment Density**: Bimanual left/right hand attribution accuracy (`Hand %`, `Bimanual Attribution F1`) and predicted vs. reference segment density (`segments/min`).
5. **Annotation Cost & Tactile Gain**: Normalized expenditure in **`$/hr` of video** (and `$/min`), Pareto frontier dominance, and per-run **`ΔF1` Tactile Gain** relative to vision-only baselines.
6. **In-the-Wild Scene Generalization**: Per-scene accuracy, cross-scene standard deviation, and consistency scores across unstructured household and tabletop scenarios (`/api/benchmarks/scene-generalization/{clip_id}`).

---

## 3. Layered System Structure

```text
egocentric-annotation-system/
├── .env.example                        # Environment variable template (API keys & DB URL)
├── start-workbench.ps1                 # One-command launcher for FastAPI + Vite UI
├── data/
│   ├── annotations.sqlite3             # Multi-run clip, tactile, and benchmark store
│   ├── assets/{frames,sheets}/         # Cached PTS-stamped JPEG frames & multi-grid Contact Sheets
│   ├── exports/                        # Exported ego-atlas JSON/CSV & benchmark CSV/MD/LaTeX
│   └── sft_qwen2_5_vl/                 # Scene-disjoint Qwen2.5-VL ChatML JSONL + LoRA YAML
├── notebooks/
│   ├── 01_colab_qwen3_vl_vllm_server.ipynb  # Colab vLLM OpenAI-compatible inference server
│   └── 02_colab_qwen_vl_lora_sft.ipynb      # Colab LLaMA-Factory QLoRA SFT training & export
├── backend/
│   ├── requirements.txt
│   ├── app/
│   │   ├── api/                        # Layer 1: Request parsing & response routers (clips, tactile, benchmarks)
│   │   ├── service/                    # Layer 2: Business logic (ingestion, validator, orchestrator, tactile, hitl, sft, benchmark)
│   │   ├── repository/                 # Layer 3: SQLAlchemy persistence (ClipRepository, TactileRepository, BenchmarkRepository)
│   │   ├── schema/                     # Layer 4: Pydantic v2 models (annotations, prompts, tactile, benchmarks)
│   │   └── model/                      # Layer 5: ORM table definitions (clips, annotation_runs, tactile_streams, benchmark_suites)
│   ├── cli/                            # Standalone CLI pipelines (ingest, ingest_cczip, prepare_venue_clip, prepare_tactile_sheets, annotate, tactile, benchmark, prepare_sft, pack_sft_colab, eval_qwen_val12, run_matrix, run_step2_calibrated_ablation, run_step3_hitl_audit, export_static_demo, track_agent_billing)
│   └── tests/                          # Automated pytest suite (Phases 1–8 & Benchmarks)
└── frontend/
    └── src/
        ├── components/                 # Single-responsibility PascalCase React functional components
        ├── hooks/                      # Custom Hooks (useWorkbenchData, useVideoPlayback, useTactileStream, useBenchmarkData, ...)
        ├── services/                   # Typed fetch API client
        ├── types/                      # Strict TypeScript domain schemas
        └── styles/                     # Dark-theme workbench styles
```

---

## 4. Quick Start

### 4.1 Backend Setup & Test Verification
```powershell
cd egocentric-annotation-system\backend
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

### 4.2 Frontend Setup & Production Build Check
```powershell
cd egocentric-annotation-system\frontend
npm install
npm run build
```

### 4.3 Launch the Interactive Workbench
```powershell
cd egocentric-annotation-system
.\start-workbench.ps1
```
- **Web UI**: `http://localhost:5173` (5 views: *Review Workbench*, *Multi-Run Comparison*, *Contact Sheets & Objects*, *Visuo-Tactile Glove (2×11)*, and *Benchmark Results*)
- **FastAPI OpenAPI Docs**: `http://127.0.0.1:8000/docs`

### Keyboard Shortcuts (Review Workbench)
| Key | Action |
| :--- | :--- |
| `Space` | Play / Pause synchronized video |
| `←` / `→` | Step playhead backward / forward by `0.50 s` |
| `[` / `]` | Jump to previous / next hierarchical span |

---

## 5. Standalone Python CLI Workflows (`backend/cli/`)

Run all CLI commands from `egocentric-annotation-system/backend`:

### 5.1 Ingest Local MP4 Video or Official TRS `ego-atlas` Bundle
```powershell
# Import official TRS ego-atlas v0.3.0 dataset JSON (marks trs-reference-v0.3.0 as Ground Truth)
.\.venv\Scripts\python.exe cli/ingest.py import-trs `
  --annotations ..\..\trs_annotations.json `
  --data-js ..\..\trs_data.js

# Ingest local MP4 with SHA-256, PTS diagnostics, 640x360 observation frames, and multi-grid Contact Sheets
.\.venv\Scripts\python.exe cli/ingest.py ingest-video `
  --video "..\..\Video\Sample video 1.mp4" `
  --clip-id S1 `
  --resolution 640x360
```

### 5.2 Synchronize or Synthesize `2×11` Wearable Tactile Glove Streams
```powershell
# Align a real CSV/JSON/JSONL 2x11 ADC hardware glove log onto video PTS
.\.venv\Scripts\python.exe cli/tactile.py ingest-log `
  --clip-id S1 --log-path path\to\glove_raw.csv --publish-offset-s 0.12

# Synthesize a deterministic 2x11 ADC glove stream with crosstalk & lateral blind spots
.\.venv\Scripts\python.exe cli/tactile.py synthesize --clip-id S1 --sample-rate-hz 5 --seed 42
```

### 5.3 Run 9-Stage Visuo-Tactile Annotation (`--high-freq-refinement`, `--verify-hash`)
```powershell
# Offline dry-run or live API (--provider gemini / --provider openai-compatible)
.\.venv\Scripts\python.exe cli/annotate.py `
  --clip-id S1 `
  --run-name agent-3pass-tac-filtered `
  --provider dry-run `
  --model gemini-2.5-flash `
  --resolution 640x360 `
  --use-contact-sheets `
  --tactile-mode filtered `
  --export-json ..\data\exports\S1_agent_filtered.json `
  --export-csv ..\data\exports\S1_agent_filtered.csv
```

### 5.4 Prepare Scene-Disjoint `Qwen2.5-VL` LoRA SFT Dataset
```powershell
.\.venv\Scripts\python.exe cli/prepare_sft.py `
  --output-dir ..\data\sft_qwen2_5_vl `
  --val-ratio 0.28 `
  --tactile-mode filtered
```

### 5.5 Execute Cross-Method Benchmark Matrix & Scene Generalization Report
```powershell
.\.venv\Scripts\python.exe cli/run_matrix.py `
  --clip-ids S1 `
  --suite-name s1-weekly-report-benchmark `
  --provider-mode dry-run `
  --match-mode llm_judge `
  --export-scene-generalization `
  --export-prefix ..\data\exports\s1_model_comparison
```

### 5.6 Calibrated Real-Glove Ablation & Stage 9 Canonicalization
```powershell
# Reproducible paired ablation across visuo-tactile and vision-only clips with Stage 9 object unification
.\.venv\Scripts\python.exe cli/run_step2_calibrated_ablation.py
```

### 5.7 GT-Blind Uncertainty Gate & Selective HITL Audit
```powershell
# Score span risk without Ground Truth access and evaluate selective HITL review budgets (0%–100%)
.\.venv\Scripts\python.exe cli/run_step3_hitl_audit.py
```

### 5.8 Colab QLoRA SFT Packaging & Val-12 Evaluation (`notebooks/`)
```powershell
# 1. Package scene-disjoint Qwen-VL SFT splits and referenced Contact Sheets into a Colab zip
.\.venv\Scripts\python.exe cli/pack_sft_colab.py

# 2. Train LoRA adapter in Google Colab via notebooks/02_colab_qwen_vl_lora_sft.ipynb
# 3. Serve base + LoRA models via notebooks/01_colab_qwen3_vl_vllm_server.ipynb, then evaluate on 12 val clips:
.\.venv\Scripts\python.exe cli/eval_qwen_val12.py `
  --base-url https://<your-vllm-tunnel>/v1 `
  --base-model qwen2.5-vl-7b `
  --lora-model qwen2.5-vl-7b-ego-lora
```
