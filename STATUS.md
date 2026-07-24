# ViDocX — Viva Status & Talking Points (as of this working session)

One-page honest reference: what's real, what's a deliberate substitute, what's
off by default, and what to say if a panelist asks about any of it.

Legend: ✅ Done as proposed &nbsp;·&nbsp; 🟡 Working, but a deliberate substitute for the proposed approach &nbsp;·&nbsp; 🔵 Implemented, optional/off by default &nbsp;·&nbsp; ⬜ Not started

| # | Proposal claim | Status | What to say if asked |
|---|---|---|---|
| 1 | PDF ingestion (text + layout) | ✅ | PyMuPDF extracts block-level text, font metadata, and images with bounding boxes. |
| 2 | LayoutLMv3 for semantic/layout understanding | 🟡 | The pretrained encoder runs on every page and produces real joint text-layout embeddings, but its **classification head is untrained** (randomly initialized, no labeled data, no time to fine-tune). We don't use its predictions to make decisions. Instead, Header/Body/Figure/Table classification is a **deterministic typographic heuristic** (font size vs. document-wide median, boldness, word count) — fully explainable, no black box. Fine-tuning the head on a labeled dataset (DocVQA/PubLayNet/custom) is the next milestone, matching Phase 4+ on our own Gantt chart. |
| 3 | Table structure recognition | 🟡 | Uses PyMuPDF's built-in table-finder (ruling-line based), not a custom model. Row/column counts are extracted and fed into the description. Cell-level "query-based navigation" (Kim et al., one of our own cited gaps) is not implemented. |
| 4 | Spatial Audio Engine (3D / HRTF) | 🟡 | Currently stereo panning (left/right) + volume attenuation (foreground/background) mapped from each element's page position — not full HRTF binaural rendering. This is a real, working spatial cue, just a simpler one than the proposal's "3D audio" framing. |
| 5 | AI-generated contextual descriptions (figures/tables) | 🟡 | **Hybrid, as decided**: Tier 1 is a deterministic, graph-aware template engine (cannot hallucinate — always one of a small validated set of sentences, optionally citing a related concept from earlier in the document). Tier 2 is an optional local generative model (`flan-t5-small`, no external API, no API key) that can produce richer prose; its output is validated and silently falls back to Tier 1 on any failure. Tier 2 is **off by default** (`USE_LLM_TIER=false`) — turn on only if you want to demo it and have tested it beforehand. |
| 6 | Knowledge graph / "Semantic Coupling" | 🔵 | Neo4j linking figures/tables to concepts seen earlier in the same document — this is what makes Tier 1's "related to X, introduced earlier" descriptions possible. **Not currently running locally** (confirmed during this session) — the app degrades gracefully to generic descriptions without it. Stand up Neo4j before the viva if you want this feature visibly demonstrated (see README). |
| 7 | Text-to-Speech | ✅ | gTTS. Requires internet (it's a cloud service, not offline) — **this is a live-demo dependency worth knowing about**: if there's no internet in the room, TTS fails entirely regardless of anything else in the pipeline. |
| 8 | End-to-end working prototype | ✅ | Full documents process now (not a 3-word stub): headers/body narrated verbatim, figures/tables get generated descriptions, everything spatially positioned. Verified via automated tests and a live HTTP round-trip. |
| 9 | User interface | 🟡 | Minimal browser demo (`/demo`) — upload a PDF, see structure, play audio per element or the whole document in order. Not the proposed React Native/Flutter mobile app; that was explicitly triaged out given the timeline. |
| 10 | Automated tests | ✅ | 12 tests in `backend/tests/`: ingestion, classification (including a regression test for a baseline bug found during this session), cognitive engine (both tiers), and one real end-to-end HTTP test. |
| 11 | User requirement gathering (Ceylon School for the Deaf and Blind) | ⬜/❓ | Fieldwork, not code — state actual status directly; not something this session could verify. |
| 12 | Evaluation vs. NVDA (NASA-TLX, SUS) | ⬜ | Not started. Per your own Gantt chart this is Phase 6 (Aug 2026) — say so plainly rather than let it be discovered. |
| 13 | Sinhala language support | ⬜ | Not started — English only currently. |
| 14 | Fine-tuning LayoutLMv3 | ⬜ | Needs a labeled dataset and GPU time neither available in this window — explicitly deferred, see #2. |

## Bugs found and fixed during this session (good-faith engineering evidence, not just features)

- **Neo4j "connected" false positive**: `graph_db.py` was leaving a broken driver object set after a failed connectivity check, so every downstream call thought it was connected and paid a multi-second timeout before failing. Fixed to null it out immediately on failure.
- **bbox normalization bug**: block bounding boxes (in PDF-point space) were being normalized against the *rasterized* image's pixel dimensions instead of the page's own point dimensions — would have subtly misaligned every spatial-audio pan/volume cue. Fixed to normalize against `page.rect`.
- **Tier 2 banned-word filter used substring matching**, so it rejected valid descriptions containing words like "compared" (contains "red"). Fixed to word-boundary matching.
- **Tier 2 validation gap**: the small local model could return a bare 2-3 word noun phrase (e.g. "a table or figure") that passed all original checks but added no value. Added a minimum word-count check.
- **Per-page classification baseline was unstable on short pages** (a subheading could set its own comparison baseline and get misclassified as body text). Fixed to a document-wide baseline.

## Suggested demo script

1. Open `/demo`, upload a real multi-page academic PDF (ideally one with at least one figure and, if you want to show table detection, one with a ruled/gridded table).
2. Narrate live: point out a header being read distinctly from body text, a figure getting a generated (not hardcoded) description, and the stereo pan shifting as elements move across the page.
3. If asked "is that really AI or hardcoded" — walk through the LayoutLMv3 embeddings running per page (show the log line), then explain the heuristic classification decision honestly (#2 above), and show the Tier 1 template pulling a related concept from the graph if Neo4j is running.
4. Have a backup: if live network/Neo4j/FFmpeg has any hiccup during the actual session, the automated test suite (`pytest tests/ -v`, all 12 passing) is evidence the pipeline works even if the live demo has an environment hiccup on the day.
