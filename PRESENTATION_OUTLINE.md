# ViDocX — Progress Viva Presentation Outline

Draft slide-by-slide content + speaker notes. Build this into PowerPoint/Google
Slides. Will refine after real-PDF testing and the NVDA comparison — a couple of
slides below have placeholders marked `[TODO after testing]`.

---

## Slide 1 — Title

**ViDocX: An AI-Driven Multimodal Framework for Spatially Aware PDF Accessibility for Blind Students**
Dinuka Nuhan Wickramasinghe — D/BCS/23/0010
Supervisor: Dr. Kaneeka Vidanage · Co-Supervisor: Mr. Daminda Herath

*Speaker note: state this is a progress viva — you're presenting a working prototype, not a finished product, and you'll be explicit throughout about what's done vs. still in progress.*

---

## Slide 2 — The Problem

- Screen readers (NVDA, JAWS) hyper-linearize documents: complex 2D layout → flat 1D audio stream
- Destroys "Semantic Coupling" — the relationship between text and layout, tables and headers, figures and their captions
- Refreshable Braille displays cost USD 1,500–15,000 — economically inaccessible in Sri Lanka and the wider Global South
- Result: BVI students are functionally excluded from STEM material specifically (tables, figures, equations)

*Speaker note: this slide is unchanged from your proposal — it's still the correct framing of the problem.*

---

## Slide 3 — The Gap in Existing Work

- Individual pieces exist (Document AI, spatial audio, TTS) but nothing integrates them for PDF accessibility specifically
- Your lit review: PDF accessibility research = only ~7% of spatial-access research; integration/scalability = only ~10%
- ViDocX's contribution is the **integration**, not any single novel algorithm

---

## Slide 4 — Solution Overview: ViDocX Architecture

Walk through the pipeline diagram (see README.md's architecture block):

```
PDF → Ingestion → Language Detection → Layout Classification
    → Cognitive Engine (figures/tables) → Binaural Spatial Audio
    → Knowledge Graph (concept linking) → Document Q&A
```

*Speaker note: this is the moment to say plainly that this is a working, tested, end-to-end system — not a collection of disconnected scripts. 33 automated tests back that claim.*

---

## Slide 5 — Technical Highlight 1: Layout Understanding

- LayoutLMv3 runs on every page, producing real joint text-layout embeddings
- **Honest disclosure**: its classification head is untrained (no labeled dataset, no GPU time in this window) — so Header/Body/Figure/Table decisions currently come from a deterministic typographic heuristic (font size vs. document-wide baseline, boldness, position) instead
- Why this is defensible: fully explainable, no black box, and it's an intentional substitution while a labeled fine-tuning dataset is assembled (next milestone)
- Table detection uses PyMuPDF's built-in ruling-line table finder — row/column counts are extracted and narrated

---

## Slide 6 — Technical Highlight 2: Spatial Audio → Binaural Rendering

- Not just stereo panning: a physically-motivated binaural model
  - Interaural Time Difference (Woodworth's formula)
  - Interaural Level Difference
  - Head-shadow low-pass filtering on the far ear
- Self-contained — no external HRTF measurement dataset needed (avoids a licensing/download dependency on demo day)
- Verified: panning right measurably increases right-channel energy relative to left, scaling with azimuth angle

*Speaker note: be precise if asked — this is a citable psychoacoustic approximation, not measured HRTF convolution. Don't oversell it as "real HRTF."*

---

## Slide 7 — Technical Highlight 3: The Cognitive Engine (Hybrid Design)

- **Tier 1 (default)**: deterministic, graph-aware description templates. Cannot hallucinate — always one of a small validated set of sentences, optionally citing a concept from earlier in the document via a live Neo4j knowledge graph
- **Tier 2 (optional)**: a small local generative model (`flan-t5-small`, no external API/no API key), validated before use, falling back to Tier 1 on any failure
- **The fine-tuning finding** (good research-process story): fine-tuned Tier 2 on 45 hand-written examples — fixed output format compliance (40%→100%) but started fabricating unsupported claims not grounded in the source text. Deliberately *not* shipped as the default, locked in by an automated test. This is evidence the hybrid architecture's premise is correct, not a failure.

*Speaker note: this slide is your strongest "we did real engineering, not just prompting" evidence. Don't rush it.*

---

## Slide 8 — Technical Highlight 4: Sinhala Support + Document Q&A

- Sinhala: document-wide language detection (Unicode block ratio) drives TTS voice + template language — narrates a Sinhala-authored document in Sinhala (does not translate between languages)
- Document Q&A: ask a question about anywhere in the document, by voice (local Whisper speech-to-text, no external API) or by typing
- Answers are extractive by default (reads back the actual matched passage — zero hallucination risk), with an optional Tier 2 paraphrase layered on top
- Directly addresses your own cited literature gap (Kim et al. — "query-based" interaction vs. cell-by-cell navigation)

---

## Slide 9 — Live Demo

`[TODO after testing: pick the actual PDF(s) you'll demo with, note which figure/table/concept you'll point at, and whether Neo4j is seeded for it]`

Suggested flow (from STATUS.md):
1. Upload a real academic PDF with at least one figure and one table
2. Point out: header read distinctly from body, a figure/table description citing a related concept from the graph, binaural pan shifting across elements (headphones recommended for the panel)
3. Ask a spoken question about the document, show the transcription + grounded answer
4. (If available) a Sinhala document, showing `document_language: "si"` in the response

---

## Slide 10 — Comparison with a Traditional Screen Reader

`[TODO after NVDA comparison session — fill in with your actual observations]`

Suggested structure once you've run it:
- Same PDF, same table/figure, side by side
- NVDA: linearizes the table into a stream of cell values with no row/column context; announces a figure generically ("graphic") with no description
- ViDocX: narrates the table with structure ("3 rows and 2 columns"), gives a generated description grounded in document context, and conveys the figure's page position spatially
- Frame this as illustrative, not a formal study — the formal NASA-TLX/SUS evaluation remains future work (Phase 6 on your Gantt chart)

---

## Slide 11 — Engineering Rigor

- 33 automated tests, all passing — ingestion, classification, cognitive engine (both tiers, both languages), binaural audio math, language detection, the Q&A endpoint, and a regression test locking in the fine-tuning decision
- Several real bugs found and fixed through actual testing, not just written and hoped for — e.g. a `.env` loading bug that had silently existed since the project's inception, a graph-pollution bug that made a figure match against its own earlier description, a startup crash from a non-critical component that could have taken down a live demo
- This slide exists to show the panel a working engineering process, not just a finished artifact

---

## Slide 12 — Honest Limitations (say this before they ask)

- LayoutLMv3 classification head: untrained, heuristic substitute in place (Slide 5)
- Tables: row/column count narrated, but no cell-level query ("what's in row 3, column 2")
- No formal NASA-TLX/SUS evaluation yet (Phase 6, Aug 2026 per Gantt chart)
- Sinhala templates are hand-translated, not yet reviewed by a native speaker
- No mobile app (React Native/Flutter) — browser-based demo UI instead, an explicit scope decision given the timeline
- User requirement gathering at Ceylon School for the Deaf and Blind: `[fill in actual status]`

---

## Slide 13 — Next Steps

- Fine-tune LayoutLMv3's classification head on a labeled dataset
- Formal comparative evaluation vs. NVDA (NASA-TLX, SUS, real BVI participants)
- Native-speaker review of Sinhala output
- Cell-level table Q&A
- Real-world pilot at Ceylon School for the Deaf and Blind

---

## Slide 14 — Conclusion

- ViDocX is a working, tested, end-to-end prototype — not a concept
- Where it substitutes a heuristic for a proposed ML approach, that substitution is deliberate, documented, and explained by capacity/time, not hidden
- The architecture (hybrid deterministic/generative Cognitive Engine, graph-aware concept linking, binaural spatial audio, Sinhala + Q&A support) directly targets the equity and integration gaps identified in your own literature review

## Slide 15 — Q&A

*Speaker note: keep STATUS.md open on a second screen/tab during questions — it has a full claim-by-claim honest status table you can reference live if you get a specific technical question you don't want to answer from memory.*
