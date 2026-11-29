# ViDocX: hearing the shape of a page

**A software-only, offline framework that lets blind and visually impaired students explore PDF textbooks
by sound, in English, Sinhala and Tamil, on one consumer laptop.**

A linear screen reader turns a page into a single line of words: pictures, tables and equations drop out of
context, and nobody can say what is next to what. Refreshable braille and tactile displays keep the layout
but cost thousands of dollars, and AI summaries hallucinate in ways the listener cannot check. ViDocX holds
each page as a **spatial-semantic graph** and lets the student move around it: an **artificial retina**
gives the page overview first, an **artificial finger** moves over the graph by voice, and an **audio
pointer** lets the student slide a finger over the screen while a tone follows it. Every reply is played
in stereo from the position of the thing it names, and questions are answered in the book's own words.

![The same page delivered four ways: linear screen reader, AI summary, teacher reading aloud and ViDocX](docs/images/one-page-four-ways.jpg)

Undergraduate thesis, BSc (Hons) Computer Science, General Sir John Kotelawala Defence University, 2026,
evaluated with students at the **Ceylon School for the Deaf and Blind**.

## Results

| | |
|---|---|
| **Page layout reaches the listener** | On 130 layout questions about 40 unseen government textbook pages, a fixed reader model answered **79% correctly from ViDocX**, against **19% for a linear screen reader** and **9% for an AI summary** (exact McNemar p < 10⁻¹⁸), using about a third of the screen reader's words |
| **Students at a school for the blind** | 13 students (Grades 8–10) at the Ceylon School for the Deaf and Blind each heard a page four ways. ViDocX gave a **median of 3 of 4 correct answers, against 1 for the screen reader and the AI summary and 2 for a teacher reading aloud**. Against the screen reader, students answered more questions correctly (p = 0.047, effect r = 0.91), **answered 33% faster** (p = 0.007) and **reported lower workload** (NASA-TLX, p < 0.001). ViDocX had the fewest "I don't know" answers, the best layout recall and the best evening recall, and **matched the teacher without a sighted helper**. Rated 4 of 5 |
| **Primary-grade case study** | 7 younger children listened to Sinhala picture-book pages through ViDocX and drew what was on them: 5 of the 6 finished drawings were fairly or very accurate |
| **Answers from the book's own words** | 693 exam-style questions on 16 unseen whole textbooks: **85.4% right, 9.4% wrong**, 89.6% of questions about other books correctly declined, **0.25 s median reply** (the earlier generative path: 49% right, 36% wrong) |
| **Three languages** | Sinhala 92.2% right on held-out documents; Tamil 86.4% (every Tamil textbook found uses a legacy font and is read through OCR); 90.8% of free-form requests in English, Sinhala and Tamil routed as intended |
| **Children's questions about pictures** | 3,285 questions on 300 new pictures: 99.6% understood |
| **A classroom on one laptop** | 20 simulated students for 4 minutes: 1,390 requests, **0.16 s median**; a full session runs with every outside connection blocked (16 of 16 steps) |
| **Robustness** | 166 hostile and injection inputs, all handled with none followed; **1,264 automated tests** |

Every number traces to a file in [`backend/eval/results/`](backend/eval/results/); the student study's full
statistics are in [`study_26oct.md`](backend/eval/results/study_26oct.md).

## What makes it different

![Coverage against the three baselines, and the artificial retina, artificial finger and audio pointer](docs/images/what-makes-vidocx-different.jpg)

- **Artificial retina.** The page is taken in whole first and every element is ranked by a stated salience
  prior (kind, size, position), so the student hears what is on the page, how many of each and where, before
  any detail: the coarse-to-fine order of human vision.
- **Artificial finger.** A cursor that moves over the page by voice or keys ("what is below?", "go to the
  picture", "back to where I was"), giving the free movement of a finger on a braille display without the
  hardware.
- **Audio pointer.** The student slides a finger, mouse or pen over the page; a tone follows it, panned left
  to right and rising toward the top, changes timbre over a heading, picture or table, and the part under
  the finger is spoken from its own position.
- **A spatial-semantic graph that cannot invent a layout.** Positions, neighbours, captions and references
  are computed from the page's geometry and text, never asserted by a model, so every spatial statement can
  be checked against the page.
- **Software only and offline.** One consumer laptop (6 GB GPU) serves a class on the students' own devices
  over the local network, in English, Sinhala and Tamil, including legacy-font Sinhala textbooks.
- **Teacher in the loop.** A teacher console plans lessons by subject and grade, checks each book before a
  lesson, sets exploration tasks checked against the student's finger, keeps marks and follows each
  student's progress.

The two components were also measured separately: on another fresh sample the artificial retina alone
answered 55–59% of the layout questions and the graph alone 27%, against 72% for both together, so each
contributes and neither explains the result alone.

## Architecture

![Layered architecture: perception, spatial-semantic graph, artificial retina, cognitive engine, virtual display, interaction](docs/images/architecture.png)

| | |
|---|---|
| ![The page graph as it is built](docs/images/page-graph.jpg) | ![The audio pointer](docs/images/audio-pointer.jpg) |
| The spatial-semantic graph of a page | The audio pointer |

![Teacher console overview](docs/images/teacher-console.jpg)

## Publications from this research

1. **Bridging Sensory Frontiers: A Spatio-Semantic Framework for Context-Aware Assistive Technology for the
   Deaf and Blind.** ICCUBEA 2026, IEEE Xplore. [doi:10.1109/ICCUBEA69821.2026.11702054](https://doi.org/10.1109/ICCUBEA69821.2026.11702054)
2. **AI-Driven Inclusive Digital Infrastructure: A Unified Cognitive Load Framework for Accessible Smart
   Education in Sustainable Cities.** Book chapter, CRC Press (Taylor & Francis). [doi:10.1201/9781003743774](https://doi.org/10.1201/9781003743774)
3. **A Systematic Review of Document AI and Multimodal Interfaces for Digital Accessibility in STEM
   Education for Visually Impaired Learners.** *Discover Education*, Springer Nature. Accepted, in press.

## Features in detail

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

## Processing pipeline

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

## Known limitations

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
- **Legacy (pre-Unicode) Sinhala and Tamil fonts are recovered with OCR, not decoded.** Most Sri Lankan
  government textbooks in Sinhala and Tamil use legacy fonts (FM Abhaya and similar), so ViDocX detects
  them, re-reads those pages with Tesseract OCR and says so in `document_language_warning`. OCR can
  misread words; glyph-level decoding to exact text is future work.
- **Binaural audio is a physically-motivated approximation** (Woodworth ITD/ILD +
  a head-shadow low-pass filter), not measured HRTF convolution.
- **Offline voices are unreviewed by listeners.** English and Tamil survive a
  round trip through the local recogniser (6% and 15% character error); the
  Sinhala voice cannot be checked that way and needs a native speaker's ear.
- **Documents survive restarts and each signed-in student has their own cursor**,
  but "current focus" for follow-up questions is still per document, not per
  student.
- **Study design.** As the thesis sets out (Section 6.5.4), the 26 October study used a fixed condition
  order (teacher, AI summary, screen reader, ViDocX), pages that were not balanced across conditions and a
  facilitator who was also the developer, with 13 students from one school. Answers were scored against a
  key generated from the page geometry in advance. A counterbalanced study with an independent facilitator
  is the next step.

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
