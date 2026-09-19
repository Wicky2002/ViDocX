# ViDocX — Spatially Aware PDF Accessibility Framework

An AI-driven multimodal framework that narrates academic PDFs for blind and visually
impaired students, preserving spatial structure (headers, body text, figures, tables)
through spatial audio instead of flattening the document into a single linear stream.
Interaction is entirely voice-first: once a document is uploaded, no visual/mouse
interaction is needed to navigate, ask questions, or get things explained.

## What it does

- **Structural narration**, not a linear text dump — headers, body paragraphs,
  figures, tables, and equations are each narrated distinctly, positioned in 3D
  binaural audio based on where they sit on the page.
- **Plain-language gists by default**, with "read that exactly" as a live opt-out
  to the original verbatim wording.
- **Ask anything, by voice or text** — retrieval-augmented Q&A over the document's
  own content, extractive by default (zero hallucination risk) with an optional
  generative layer, always grounding-checked before use.
- **Spatial navigation by voice** — "go back to the part on the left" jumps
  straight to whatever was narrated in that region of the page.
- **Confidence conveyed as sound** — a distinct tone before an answer signals
  whether it's an exact extractive fact or an AI-generated gist.
- **A persistent knowledge graph** links concepts within a document and recalls
  them across documents ("you've seen this concept before, in another document").
- **English and Sinhala support**, including honest detection of undecodable
  legacy-font Sinhala PDFs rather than silently narrating garbled text.
- **Hybrid, fail-safe architecture throughout**: every AI-generated output is
  validated and grounding-checked, falling back to a deterministic, non-
  hallucinating template on any failure.

## Architecture

```
PDF upload
  -> Ingestion (PyMuPDF): block-level text + image extraction, per-block bbox/font
       metadata, table detection + cell text extraction
  -> Language Detection: Sinhala vs. English (drives TTS voice + template
       language), plus legacy-font detection that warns rather than silently
       mis-narrating an undecodable pre-Unicode Sinhala PDF
  -> Layout Heuristics: deterministic Header / Body / Figure / Table / Equation
       classification (font size vs. document-wide baseline, boldness, position,
       math-marker fonts -- see "Known limitations" below)
  -> LayoutLMv3: runs alongside for joint text-layout embeddings (not used for
       classification decisions -- its head is untrained, see below)
  -> Cognitive Engine:
       Tier 1 (always on): deterministic, graph-aware description templates
         (English + Sinhala) -- cannot hallucinate, always the fallback
       Tier 2 (USE_LLM_TIER=true): local generative model, selected via
         TIER2_BACKEND -- "flan-t5" (bare-code default), "qwen2.5-7b" (zero-shot),
         or "qwen2.5-3b-finetuned" (the frozen production choice, default when
         running via Docker Compose -- beats even zero-shot 7B on accuracy while
         running 5.4x faster; see POST_VIVA_ROADMAP.md's freeze section).
         Every Tier 2 output is validated + grounding-checked before use, with
         automatic fallback to Tier 1 on any failure.
       Math expressions: Tier 1 only, structural description (e.g. "an
         inequality, with subscripted variables"), no semantic translation
  -> Retrieval (for /ask): TF-IDF + semantic embedding retrieval over the
       document's own narrated blocks (including table cell text), top-k passages
  -> Neo4j Knowledge Graph (optional): links figures/tables/paragraphs to
       concepts (document headers) seen earlier in the same document, and
       recalls concepts seen in OTHER previously-processed documents
  -> Spatial Audio Engine: gTTS narration (en/si) + physically-motivated binaural
       rendering (Woodworth ITD + interaural level difference + head-shadow
       low-pass filter), positioned by each element's page location, plus a
       tone-only confidence earcon (Tier 1 vs. Tier 2) before on-demand answers
  -> Document Q&A (/ask): typed text or voice (local faster-whisper STT, with
       confidence-based rejection of unreliable transcriptions) -- answered
       extractively (Tier 1) or paraphrased (Tier 2), or routed to spatial
       navigation / playback control intents instead of Q&A when detected
```

## Running it

**Requires an NVIDIA GPU** if `USE_LLM_TIER=true` (the default) — CPU inference
for Tier 2 was measured at 33.7x slower (minutes per response), which is not
viable for a voice interface. See `docker-compose.yml`'s own comments for the
full reasoning.

### Docker Compose (recommended)

```bash
cp .env.example .env   # set a real NEO4J_PASSWORD
docker compose up -d
```

This builds and runs the backend (with GPU passthrough) and Neo4j together. Open
**http://localhost:8000/demo/** — upload a PDF, see the extracted structure, and
control everything by voice (press and hold Spacebar to talk).

For remote access (e.g. testing from a different device, not required for a
single shared-laptop session — `localhost` already satisfies the browser's
secure-context requirement for microphone access):

```bash
docker compose --profile tunnel up -d cloudflared
docker logs vidocx-tunnel   # prints the assigned https://*.trycloudflare.com URL
```

This is a free, anonymous Cloudflare Quick Tunnel — no account or domain needed,
but also no uptime guarantee and no way to configure its ~100 second proxy
timeout. It's fine for previewing the fast `/ask` endpoint remotely; a full
`/process` call (several minutes for a real document) cannot complete through it
and should always be run directly against the host.

The API itself: `POST /api/v1/document/process` (multipart, field `file`, `.pdf`
only, size-capped via `MAX_UPLOAD_MB`) and `POST /api/v1/document/{doc_id}/ask`
(multipart, field `question` or `audio`).

### Manual / local dev (no Docker)

```bash
cd backend
./venv/Scripts/python.exe -m uvicorn main:app --reload
```

Useful for running the test suite or working without a GPU (Tier 2 falls back to
CPU, or set `USE_LLM_TIER=false` to disable it entirely). Requires the CUDA build
of `torch` installed separately from PyPI's CPU-only wheels if you want GPU
acceleration outside Docker — see `backend/Dockerfile`'s own install step.

### Optional: seeding the knowledge graph ahead of a demo

To guarantee a "related concept" description fires rather than depending on
TF-IDF finding a match:

```bash
python scripts/seed_demo_graph.py path/to/your_demo.pdf scripts/demo_concepts.json
```

(the `pdf_path` argument must be the exact file you'll upload — the seeded
`doc_id` is derived from its filename, matching what `/process` derives at
request time, unless a filename collision forces a disambiguated id — see
`document_store.reserve_doc_id`.)

## Configuration

Set via environment variables (`.env` at the repo root for Docker Compose, or
`backend/.env` for a manual run). Defaults shown are the bare-code defaults;
`docker-compose.yml` overrides a few (noted below).

| Variable | Default | Purpose |
|---|---|---|
| `USE_LLM_TIER` | `false` (`true` under Compose) | Enables the Tier 2 generative model. |
| `TIER2_BACKEND` | `flan-t5` (`qwen2.5-3b-finetuned` under Compose) | Which Tier 2 model: `flan-t5`, `qwen2.5-7b`, or `qwen2.5-3b-finetuned`. |
| `USE_FINETUNED_TIER2` | `false` | Opt in to the fine-tuned flan-t5 checkpoint (flan-t5 backend only). |
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` | `bolt://localhost:7687` / `neo4j` / `password` | Knowledge-graph connection. Compose requires `NEO4J_PASSWORD` to be set explicitly. |
| `MAX_UPLOAD_MB` | `50` | Maximum accepted PDF upload size. |
| `DEMO_MAX_ELEMENTS` | `60` | Caps how many elements get audio narration per document (indexing for Q&A still covers the whole document). |
| `HF_TOKEN` | *(unset)* | Only needed for gated Hugging Face models; the default models are ungated. |

## Known limitations (current milestone)

- **LayoutLMv3's classification head is untrained** (randomly initialized). Header
  / Body / Figure / Table / Equation decisions come from a deterministic
  typographic heuristic (`layout_heuristics.py`, `math_detection.py`) plus
  PyMuPDF's table finder, not from the transformer. LayoutLMv3 still runs per
  page for its embeddings.
- **Tier 2 generation and voice-question transcription are English-only for
  generation** — Sinhala documents are narrated in Sinhala via Tier 1, but Tier 2
  is deliberately gated off for non-English documents (evidence-based go/no-go,
  see `POST_VIVA_ROADMAP.md`'s Week 5 Sinhala findings).
- **Legacy (pre-Unicode) Sinhala fonts cannot be decoded**, only detected —
  `/process` returns an honest `document_language_warning` rather than silently
  narrating garbled text; full glyph-level recovery is unattempted future work.
- **Binaural audio is a physically-motivated approximation** (Woodworth ITD/ILD +
  a head-shadow low-pass filter), not measured HRTF convolution.
- **gTTS requires internet access** for every narration call — not a one-time
  download, a live per-request dependency. No offline TTS fallback yet.
- **In-memory, single-session state** (`document_store.py`) — a server restart
  means re-processing a document; "current focus" tracking is per-document, not
  per-user, by explicit design scope (see that module's own docstrings).
- **No field evaluation against real BVI users yet.** The system has been
  validated through automated tests, generalization checks against real
  documents, and controlled A/B comparisons of retrieval/generation strategies —
  not yet through a real comparison against NVDA with students at the Ceylon
  School for the Deaf and Blind. That's the current project phase.

## Testing

```bash
cd backend
./venv/Scripts/python.exe -m pytest tests/ -v
```

259 tests, covering ingestion (incl. OCR fallback), layout/math/language
detection, both Cognitive Engine tiers (English + Sinhala, all three Tier 2
backends), binaural audio math, the knowledge graph (mocked + live), spatial
deixis, confidence earcons, retrieval, and every `/process`/`/ask`/`/simplify`
endpoint path.

## Requirements

See `requirements.txt`. Python 3.12, an NVIDIA GPU + CUDA-enabled `torch` for
Tier 2 (see `backend/Dockerfile`), FFmpeg (spatial audio rendering, see
`backend/modules/virtual_display/FFMPEG_SETUP.md`), Tesseract OCR (English +
Sinhala language data), Docker (recommended deployment path), Neo4j (optional —
degrades gracefully to generic descriptions if unavailable).
