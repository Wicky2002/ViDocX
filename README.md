# ViDocX — Spatially Aware PDF Accessibility Framework

An AI-driven multimodal framework that narrates academic PDFs for blind and visually
impaired students, preserving spatial structure (headers, body text, figures, tables)
through spatial audio instead of flattening the document into a single linear stream.
Interaction is entirely voice-first: once a document is uploaded, no visual/mouse
interaction is needed to navigate, ask questions, or get things explained.

Undergraduate thesis project, BSc (Hons) Computer Science, General Sir John
Kotelawala Defence University (2026). Built for Sri Lankan school textbooks in
English, Sinhala and Tamil, and runs offline on one laptop.

## Results at a glance

| | |
|---|---|
| Classroom study (26 Oct 2026, 13 students, within-subject) | Against a linear screen reader, students using ViDocX answered more questions about the page correctly (where things are, how many pictures, what is next to what: mean 2.38 vs 1.00 of 4, Holm-corrected p = 0.047), reconstructed the layout better (2.38 vs 1.15, p = 0.058), finished faster (median 132 s vs 199 s, p = 0.007) and reported lower workload (NASA-TLX 37% vs 50%, p < 0.001). Results were on par with a teacher reading the page aloud. Mean rating of ViDocX: 4.0 / 5. |
| Factual questions on 16 unseen whole textbooks | 85% answered correctly and 9% wrong with the extractive reader (generative path: 49% and 36%); 90% of questions about other books correctly declined; about 0.25 s per answer |
| Exam-style question bank | 4,669 questions from 119 Sri Lankan textbooks, split by book so test books are never seen in development |
| Figure descriptions | 85% of key facts conveyed on a 21-figure benchmark; the guardrail caught 63 of 63 deliberately fabricated numbers and names |
| Tests | 1,264 automated tests |

Full statistics are in [`backend/eval/results/study_26oct.md`](backend/eval/results/study_26oct.md);
see "Known limitations" for what the study can and cannot show.

## What it does

- **Structural narration**, not a linear text dump — headers, body paragraphs,
  figures, tables, and equations are each narrated distinctly, positioned in 3D
  binaural audio based on where they sit on the page.
- **Plain-language gists by default**, with "read that exactly" as a live opt-out
  to the original verbatim wording.
- **Factual questions answered in the book's own words** — most Sri Lankan exam
  questions ask for a fact; those are answered by an extractive reader over
  re-ranked paragraphs ("Hindi. The book says: 'He sometimes watches Hindi films.'"),
  which cannot invent an answer and declines when the book does not say. On 16
  unseen whole textbooks: 85% right and 9% wrong (the generative path: 49% and
  36%), with 90% of questions from other books declined, in a quarter of a second.
  When an answer looks doubtful, ViDocX says it is not sure and reads the closest
  sentence of the book instead of guessing.
- **Children's questions about pictures** — "is there a doggy?", "how many birds?",
  "what is the boy doing?" answered instantly from the picture's scene, in
  English, Sinhala or Tamil.
- **Ask anything, by voice or text** — retrieval-augmented Q&A over the document's
  own content, extractive by default (zero hallucination risk) with an optional
  generative layer, always grounding-checked before use.
- **Spatial navigation by voice** — "go back to the part on the left" jumps
  straight to whatever was narrated in that region of the page.
- **Section navigation by voice** — "list the sections", "next section", "go to
  section 3", "go to the methods section": the screen reader's jump-by-heading,
  by voice.
- **Figures are described from the picture itself** (`USE_VISION=true`) — a local
  vision model (Qwen2.5-VL-3B) describes charts, diagrams, maps and plans; every
  description must pass a guardrail that rejects any number or name not actually
  visible in the figure, falling back to a template otherwise. Pictures of text
  (exercise boxes, tables saved as images, common in school textbooks) are read
  aloud with OCR, in English, Sinhala and Tamil.
- **Pictures are read as scenes, in the document's own language**
  (`VISION_SCENES=true`) — for illustrations and photos (the bulk of a school
  textbook's figures) the vision model fills a fixed schema (kind of picture,
  setting, who or what, where, doing what) from a closed vocabulary, each claim
  gets a yes/no second look, and the sentences are built from templates in
  English, Sinhala or Tamil, so nothing is machine-translated and the model
  cannot make the listener hear a made-up verb. "Tell me more" gives a
  left-to-right walkthrough. Sinhala and Tamil wording is unreviewed by a native
  speaker.
- **A virtual finger on a spatial-semantic graph** — each page is held as a graph
  of its headings, paragraphs, tables, figures and the objects inside figures,
  with relations computed from geometry (what is left/right/above/below, which
  caption belongs to which figure, which figure a paragraph mentions, which
  section a thing is under). "Where am I", "what is to the right", "go into the
  picture", "go to the second table", "read the caption": every answer is played
  from the position of the thing it names.
- **An artificial retina** — a page gist (heading, columns, where each figure
  and table is), a skim of the most salient things with where each is, and a
  foveated view of one element with a one-line periphery.
- **Natural speech in three languages** — a sentence-embedding dialogue router
  (multilingual-e5-small) maps what a student says, in English, Sinhala or Tamil,
  to a command or a question, asks back when unsure, and switches the spoken
  language by voice.
- **A classroom for teachers** (`/demo/teacher.html`, usable by sight or by ear) —
  classes and anonymous six-digit student codes, each student with their own
  finger; a readiness check of every book; corrections to what students hear,
  marked "checked by your teacher"; notes pinned to places on the page; exploration
  tasks generated from the page layout and checked against where the student's
  finger is; per-student analytics with a spoken summary; accessible HTML export.
- **Offline voices and a classroom server** — Meta MMS (English, Tamil) and the
  Dialog/UoM Sinhala VITS voice run on the laptop's CPU; `tools/classroom.py`
  makes local HTTPS certificates (phones only allow the microphone over HTTPS),
  prints a join QR code and starts everything in offline mode.
- **Confidence conveyed as sound** — a distinct tone before an answer signals
  whether it's an exact extractive fact or an AI-generated gist.
- **A persistent knowledge graph** links concepts within a document and recalls
  them across documents ("you've seen this concept before, in another document").
- **English, Sinhala and Tamil support**: script detection, per-paragraph voice,
  Tamil and Sinhala templates (Tamil strings not yet reviewed by a native
  speaker), legacy-font pages in either script re-read with OCR, and a retrieval
  model chosen by measurement for Sinhala and Tamil.
- **Hybrid, fail-safe architecture throughout**: every AI-generated output is
  validated and grounding-checked, falling back to a deterministic, non-
  hallucinating template on any failure.

## Architecture

```
PDF upload
  -> Ingestion (PyMuPDF): block-level text + image extraction, per-block bbox/font
       metadata, table detection + cell text extraction (ruled tables, plus a
       conservative borderless-table pass), human reading order for two-column
       pages, running header/footer removal, legacy-Sinhala-font pages re-read
       with OCR, vector charts detected as figures, captions linked to figures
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
         running 5.4x faster).
         Every Tier 2 output is validated + grounding-checked before use, with
         automatic fallback to Tier 1 on any failure.
       Math expressions: Tier 1 only, structural description (e.g. "an
         inequality, with subscripted variables"), no semantic translation
  -> Figure understanding (USE_VISION=true, vision.py): each describable figure is
       cropped; an uncaptioned picture of text is read with OCR, anything else is
       described by a vision model (text model unloaded first -- they do not fit on
       a 6GB GPU together) and the description is checked against the figure's own
       OCR text and caption before it can be spoken. Anything rejected, or with
       nothing readable to verify against, keeps the Tier 1 template.
  -> Retrieval (for /ask): TF-IDF + semantic embedding retrieval over the
       document's own narrated blocks (including table cell text), top-k passages
  -> Neo4j Knowledge Graph (optional): links figures/tables/paragraphs to
       concepts (document headers) seen earlier in the same document, and
       recalls concepts seen in OTHER previously-processed documents
  -> Spatial Audio Engine: gTTS narration (en/si) + physically-motivated binaural
       rendering (Woodworth ITD + interaural level difference + head-shadow
       low-pass filter), positioned by each element's page location, plus a
       tone-only provenance earcon before on-demand answers and vision-described
       figures (three timbres: pure = extractive, octave = generated from text,
       fifth = generated from an image)
  -> Document Q&A (/ask): typed text or voice (local faster-whisper STT, with
       confidence-based rejection of unreliable transcriptions) -- answered
       extractively (Tier 1) or paraphrased (Tier 2), or routed to section
       navigation / spatial navigation / playback control intents instead of Q&A
       when detected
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

Uploads are processed in the background, one document at a time (the GPU holds one
model at a time): `POST /api/v1/jobs` returns `202` with a `job_id` at once,
`GET /api/v1/jobs/{job_id}` reports `status` (queued / running / done / failed), the
current stage, pages done and the queue position, and the finished document is then
at `GET /api/v1/document/{doc_id}`. `GET /api/v1/library` lists every processed
document. Documents, their narration text and their search data are kept in
`backend/data/library/` (SQLite + JSON) and restored when the server starts, so a
restart, a closed laptop or a power cut loses nothing; an upload interrupted by a
restart is queued again. `LIBRARY_DIR` moves the folder.

The original synchronous endpoint is still there: `POST /api/v1/document/process` (multipart, field `file`, `.pdf`
only, size-capped via `MAX_UPLOAD_MB`) and `POST /api/v1/document/{doc_id}/ask`
(multipart, field `question` or `audio`).

### Manual / local dev (no Docker)

```bash
cd backend
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r ../requirements.txt
uvicorn main:app --reload
```

Useful for running the test suite or working without a GPU (Tier 2 falls back to
CPU, or set `USE_LLM_TIER=false` to disable it entirely). Requires the CUDA build
of `torch` installed separately from PyPI's CPU-only wheels if you want GPU
acceleration outside Docker — see `backend/Dockerfile`'s own install step.

### Classroom mode (one laptop, a room of students, no internet)

```bash
cd backend
python tools/classroom.py setup    # once: local CA + this laptop's HTTPS certificate
python tools/classroom.py check    # what is ready (certificates, offline voices, network, admin key)
python tools/classroom.py start    # HTTPS on :8443, offline models and voices, join QR code
```

Students open the printed address, install the classroom certificate once per
device (`/classroom/ca.crt`), and join with their code; the teacher console is
at `/demo/teacher.html`. Set `TEACHER_KEY` in `.env` so only the laptop owner
can create classes. The Sinhala voice needs its own environment (see
`backend/tools/sinhala_tts_worker.py` for the two install commands).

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
| `USE_VISION` | `false` (`true` under Compose) | Figure understanding: a vision model describes figures, OCR reads text-heavy pictures. Needs the GPU; adds roughly 15-30 s per described figure to `/process`. |
| `VISION_BACKEND` | `qwen2.5-vl-3b` | `qwen2.5-vl-3b` (chosen by a measured bake-off), `smolvlm-500m` or `florence-2`. |
| `VISION_MAX_FIGURES` / `VISION_MAX_FIGURES_PER_PAGE` | `24` / `6` | Caps on vision-described figures per document, and per page (a page with more is a picture collage, not figures). |
| `VISION_SCENES` / `VISION_SCENE_VERIFY` / `VISION_SCENE_MOOD` | `true` / `true` / `false` | Structured scene reading of pictures in all three languages; the yes/no second look at each claimed subject and the setting; and whether a mood is narrated (off: the model said "excited" for nearly every picture). |
| `VISION_ALLOW_UNGROUNDED` | `false` | Speak vision descriptions of figures with nothing readable in them (no OCR text, caption or labels) to check against. Off by default: audited errors were concentrated there. |
| `MIN_SEMANTIC_SIMILARITY` | `0.35` | Retrieval floor for honest abstention: English `/ask` questions whose best match scores below this (with no active focus, and not who/when/where questions) get the "couldn't find anything" answer. `0` disables it. |
| `USE_ANSWER_VERIFIER` | `true` | A second Tier 2 check that turns an answer the passage doesn't actually support into an abstention (Qwen backends only). |
| `QWEN_CONTEXT_CHARS` | `3000` | How much retrieved text a Qwen answer/verification prompt may carry (flan-t5 stays at 800). |
| `CHANNEL_SPATIAL` / `CHANNEL_FRAMING` / `CHANNEL_CONFIDENCE` | `true` | Default state of the three audio channels (binaural position, structural framing cue, confidence tone) for study ablations. Per document, `POST /process` accepts `channels` (e.g. `no_spatial`, `baseline`, or `spatial=off,framing=on`), also `/demo/?channels=...`. |
| `ROUTER_ENABLED` | `true` | The dialogue router (natural speech to commands); `false` falls back to the older pattern handlers. |
| `TTS_BACKEND` | `auto` | `auto`: offline voices when installed, gTTS otherwise; `offline`: never go online; `gtts`: the old online voice. |
| `SINHALA_TTS_PYTHON` | `../tts_si_venv/Scripts/python.exe` | Interpreter of the separate environment the Sinhala voice runs in. |
| `ANSWER_AUDIO` | `true` | Render answers as audio; the simulated students and load test turn it off. |
| `SCENE_DETECTOR` / `DETECTOR_DEVICE` / `DETECTOR_THRESHOLD` | `true` / `cpu` / `0.2` | OWLv2 boxes for the objects the scene reader confirmed. |
| `TEACHER_KEY` | *(unset)* | Administrator key required to create a class (strongly recommended in a classroom). |
| `EXTRACTIVE_ANSWERS` / `SPAN_ANSWER_MARGIN` / `SPAN_NO_ANSWER_MARGIN` | `true` / `0.0` / `-3.0` | Answer factual questions with the span reader first; the margins (chosen on development books) for answering and for declining. |
| `RERANK_POOL` / `KEYWORD_POOL` / `READER_PASSAGES` / `RERANK_WEIGHT` / `RERANK_ANSWER_MIN` | `50` / `25` / `5` / `1.0` / `-6` | Candidate paragraphs from embedding and keyword search, how many the reader reads, how much the re-ranker counts when choosing, and the relevance below which a question is declined (all chosen on development books). |
| `ANSWER_GATE` / `ANSWER_GATE_THRESHOLD` | `true` / from `models/answer_gate.json` | The confidence gate (trained on development books) and its threshold; below it a doubtful answer becomes "not sure" plus the closest sentence. |
| `EXTRACT_ALL` | `true` | The reader also takes why/how/describe questions first; `false` limits it to factual ones. |
| `SPAN_READER_FINE_TUNED` | `false` | Use `models/span-reader` (fine-tuned on the bank's training books) instead of the base reader; it tied the base reader on development and test books. |
| `ASK_RATE` / `ASK_BURST` | `3` / `12` | Per-device limit on model-running requests (per second, burst); `0` turns it off. |
| `INTERACTION_LOG` / `INTERACTION_LOG_DIR` / `INTERACTION_LOG_TEXT` | `true` / `data/logs/interactions` / `false` | Study interaction logging (one JSONL per document, opaque `participant_id`). Metadata only; question/answer text is logged only if `INTERACTION_LOG_TEXT=true`. |

## Known limitations (current milestone)

- **LayoutLMv3's classification head is untrained** (randomly initialized). Header
  / Body / Figure / Table / Equation decisions come from a deterministic
  typographic heuristic (`layout_heuristics.py`, `math_detection.py`) plus
  PyMuPDF's table finder, not from the transformer. LayoutLMv3 still runs per
  page for its embeddings.
- **Tier 2 generation and voice-question transcription are English-only for
  generation** — Sinhala documents are narrated in Sinhala via Tier 1, but Tier 2
  is deliberately gated off for non-English documents (evidence-based go/no-go,
  based on a measured go/no-go on Sinhala output quality).
- **Vision descriptions are guarded, not guaranteed.** On a 21-figure benchmark
  (charts, diagrams, maps, school-textbook figures; `eval/figure_bench/`) the
  vision model conveys 85% of the key facts, but only about half of its
  descriptions pass the guardrail and get spoken; the rest fall back to the
  template. The guardrail rejected every deliberately fabricated number or name
  it was tested with (63 of 63), but it cannot see a wrong claim made of ordinary
  words — an audit of what would be spoken found a circle pattern described as a
  "spiral staircase". Gold facts were drafted during development and are not yet
  independently verified; the benchmark is small. Vision descriptions are English
  only, take roughly 15-30 s per figure, and are marked with their own tone.
- **Pictures of text are read by OCR**, which can misread words; an uncaptioned
  image that reads like running text is narrated as text and not also described,
  so a diagram that carries a text box may be read as text only.
- **Legacy (pre-Unicode) Sinhala fonts are recovered with OCR, not decoded.**
  A page whose text is mostly in a legacy font (FM Abhaya and similar) has its
  garbled native text replaced by Tesseract OCR of the rendered page, and
  `/process` says so in `document_language_warning`, because OCR output can
  contain recognition errors. Glyph-level decoding (exact text) is still
  unattempted, and OCR accuracy on Sinhala has not been measured against a
  ground-truth transcription. Detection covers the "FM" family (verified on a
  real textbook) and a best-effort list of others.
  This is not an edge case: profiling the textbooks downloaded so far from the
  Educational Publications Department (`eval/profile_documents.py`; 64 documents,
  4,089 pages, a partial and download-order-biased subset of the catalogue) found
  **all 16 Sinhala-medium books use legacy fonts and none uses Unicode Sinhala**
  (legacy-font pages are 43% of all pages profiled). OCR recovery is therefore
  what makes Sinhala textbooks readable at all, and its accuracy is the most
  important unmeasured number in the project.
- **Binaural audio is a physically-motivated approximation** (Woodworth ITD/ILD +
  a head-shadow low-pass filter), not measured HRTF convolution.
- **Offline voices are unreviewed by listeners.** English and Tamil survive a
  round trip through the local recogniser (6% and 15% character error); the
  Sinhala voice cannot be checked that way and needs a native speaker's ear.
- **Documents survive restarts and each signed-in student has their own cursor**,
  but "current focus" for follow-up questions is still per document, not per
  student.
- **Abstention is good, not perfect.** On the 28-question benchmark the system
  correctly says "I couldn't find that" for 5 of 6 unanswerable questions
  (Phase A: 0 of 6) with no false refusals on the 22 answerable ones. The
  remaining failure is a wrong answer built entirely from the document's own
  words, which the deterministic "does the answer introduce a name or number the
  passage lacks?" gate cannot see; a small judge model is used only behind that
  gate because on its own it wrongly refused correct answers. One document, six
  unanswerable questions: a wider benchmark is still needed before quoting this
  as a general rate.
- **The wider generalization benchmark is a work in progress.** A catalog of
  real Sri Lankan school textbooks (`eval/real_documents/edupub/`, gitignored,
  59 files so far via `backend/scripts/download_edupub.py`) is being gathered
  from the Educational Publications Department for testing across grades,
  subjects and both languages — not yet large enough to draw conclusions
  from, and not yet run through the harness.
- **The classroom study is small and its order was fixed.** The 26 October 2026
  study had 13 students. It was designed with counterbalanced condition order,
  but on the day every student met the conditions in the same order (teacher,
  AI summary, screen reader, then ViDocX last), so practice and familiarity
  with the pages may favour ViDocX. Against the AI summary, only workload was
  significantly lower; against the teacher, no measure differed. Delayed
  retention (the same questions asked again in the evening) did not differ
  between conditions. The linear baseline was a browser screen reader, not
  NVDA; a counterbalanced study against NVDA with blind students is the next
  step.

## Testing

```bash
cd backend
python -m pytest tests/ -v      # with the venv above active
```

1,264 tests (29 Nov 2026). A few load real models (the retrieval embedders and the span reader, downloaded from Hugging Face on first run) or call the Tesseract binary with Sinhala and Tamil data, so they need internet access once and Tesseract installed. The suite covers extractive answering, children's picture questions, the spatial-semantic graph, retina and cursor, the dialogue router, the classroom layer, offline voices, the object detector, ingestion (incl. OCR fallback, legacy-Sinhala OCR routing,
two-column reading order, running-header removal, borderless tables, figure
detection and caption linking), layout/math/language detection (document- and
paragraph-level), both Cognitive Engine tiers (English + Sinhala, all three Tier 2
backends), honest abstention and the answer verifier, the vision pipeline
(guardrail, text-panel routing, memory discipline, fallbacks), section navigation,
binaural audio math (three provenance timbres) and the per-channel ablation
switches, study interaction logging and statistics, the knowledge graph (mocked +
live), spatial deixis, retrieval, and every `/process`/`/ask`/`/simplify`
endpoint path. The vision model and OCR are faked in tests; the measured
behaviour of the real models is in the evaluation scripts below.

### Evaluation scripts (`backend/eval/`)

Each writes its result to `eval/results/` so every number in the thesis traces to a file.

| Script | Measures |
|---|---|
| `run_harness.py` | 28-question Q&A benchmark through the real `/process` + `/ask`: lookup accuracy, explain coverage, abstention, latency. |
| `vision_bakeoff.py`, `vision_guardrail_replay.py` | The 21-figure vision benchmark (`figure_bench/`): fact coverage per model, guardrail pass rate, and detection of deliberately fabricated numbers/names. `figure_bench/extract_images.py` rebuilds the (uncommitted) images from the source documents. |
| `profile_documents.py` | What kinds of PDF are in the real-document catalog: Unicode vs legacy-font Sinhala vs scanned vs English, by grade and language. |
| `ocr_language_bench.py`, `embedder_language_bench.py` | Sinhala/Tamil OCR character error for the fast and best Tesseract models, and known-item retrieval (recall, MRR) for MiniLM, LaBSE and multilingual-E5 against keyword matching, on Wikipedia text fetched by `scripts/fetch_language_corpus.py`. |
| `study_statistics.py` | NASA-TLX / SUS scoring and paired Wilcoxon tests with effect sizes and Holm correction for the user studies; `analyze_interactions.py` summarises the interaction logs. |
| `proof_benchmark.py` | Is it more than a summarizer? Layout questions on unseen textbook pages answered by a fixed reader model from what a linear screen reader, an AI summary, the retina alone and full ViDocX let a listener hear; McNemar tests and words heard. |
| `blind_agent.py` | Simulated blind students that only hear ViDocX: LLM students on teacher worksheets (three personas), a chaos agent of hostile input, and a 20-student load test over HTTP. |
| `dialogue_eval.py`, `dialogue_fresh.py` | The router on its development set and, once, on a fresh set written after it was frozen (accuracy and harmful misroutes per language). |
| `exam_style.py`, `qa_bank.py`, `qa_bank_eval.py`, `qa_judge.py` | What Sri Lankan exam papers ask; a 4,669-question exam-style bank from 119 textbooks (split by book); answers measured on whole held-out books (generative vs extractive); a second grading of strict-wrong answers by a larger model. |
| `picture_bank.py` | Thousands of children's picture questions (three languages, child words, absent things) on 300 new pictures: understood, faithful to the scene, routed, and checked by a separate look. |
| `train_reader.py`, `export_finetune.py`, `../notebooks/finetune_answer_model_kaggle.ipynb` | Fine-tuning the span reader locally and the answer model on Kaggle's free GPU, on the bank's training books only. |
| `detector_trial.py`, `voice_roundtrip.py` | Object boxes in textbook pictures (located rate, crop check against mirrored controls); offline voice intelligibility by speech-recognition round trip. |
| `abstention_*.py`, `leakage_check.py` | The abstention calibration and verifier experiments, and the train/test leakage check. |

## Requirements

See `requirements.txt`. Python 3.12, an NVIDIA GPU + CUDA-enabled `torch` for
Tier 2 (see `backend/Dockerfile`), FFmpeg (spatial audio rendering, see
`backend/modules/virtual_display/FFMPEG_SETUP.md`), Tesseract OCR (English,
Sinhala and Tamil language data), Docker (recommended deployment path), Neo4j (optional —
degrades gracefully to generic descriptions if unavailable).

## Author

Dinuka Wickramasinghe ([@Wicky2002](https://github.com/Wicky2002)), undergraduate thesis,
Department of Computer Science, General Sir John Kotelawala Defence University, Sri Lanka.
