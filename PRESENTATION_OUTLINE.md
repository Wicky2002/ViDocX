# ViDocX — Progress Review 2: Slide-by-Slide Content

Built for the same illustrated-slide format as your last review (`PR 1.pdf`).
That deck ended on Phase 3 at 50%, spatial audio at 15%, LLM integration
"pending," and alpha testing "upcoming." This deck's job is to show the panel
what closed that gap — a working, tested, end-to-end prototype — and to be
completely honest about what's still open. `[TODO: ...]` marks the handful of
things only you can fill in (demo file choice, NVDA session notes, fieldwork
status).

---

## Slide 1 — Title

**ViDocX: An AI-Driven Multimodal Framework for Spatially Aware PDF Accessibility for Blind Students**
Progress Review 2
Name: D.N. Wickramasinghe — Index: D/BCS/23/0010
Supervisors: Dr. Kaneeka Vidanage & Mr. Daminda Herath

*Speaker note: open by naming the contrast directly — "last time I presented an architecture and a 50%-complete Phase 3. Today I'm presenting a working prototype you can watch process a real PDF and talk back to you." Sets the frame for everything after.*

---

## Slide 2 — Recap: The Problem (30 seconds)

- Screen readers hyper-linearize 2D layout into a flat 1D audio stream — destroys the spatial relationship between headers, body text, figures, and tables
- Refreshable Braille displays cost $1,500+ — not viable for local institutions like the Ceylon School for the Deaf and Blind
- Research question unchanged: integrate Document AI with spatial audio to preserve spatial context, without extra hardware

*Speaker note: keep this to one breath — the panel already approved this framing. Don't re-litigate it.*

---

## Slide 3 — Since Last Review, At a Glance

| | Last review | Now |
|---|---|---|
| Phase 3 (Implementation) | 50% | Core pipeline functionally complete |
| Spatial audio | 15%, stereo pan only | Physically-modeled binaural (ITD/ILD/head-shadow), verified |
| LLM integration | Pending | Live, hybrid Tier 1/Tier 2, with a real fine-tuning finding (Slide 9) |
| Alpha testing | Upcoming | Self-testing under way — found and fixed real bugs across four rounds (Slide 11) |
| Interface | Not built | Working browser demo, fully voice-controlled |
| Automated tests | 0 | 77, all passing |

*Speaker note: this is the "don't make them dig for it" slide — the headline delta in one table before you go deep on any of it.*

---

## Slide 4 — Architecture, As Actually Built

```
PDF → Ingestion (PyMuPDF) → Layout Classification (heuristic + LayoutLMv3 embeddings)
    → Artificial Retina: Semantic Framing (new topic / continuation / related concept)
    → Cognitive Engine (Tier 1 template + Tier 2 gist, validated & grounded)
    → Binaural Spatial Audio (earcon + framing cue + gisted content)
    → Live Neo4j Knowledge Graph (concept linking)
    → Voice-controlled playback + Document Q&A
```

- Every box in this diagram is running code, exercised by 77 automated tests and multiple live end-to-end runs — not a proposed pipeline
- Two boxes are honest, deliberate substitutions for the originally proposed approach (heuristic classifier instead of a fine-tuned LayoutLMv3 head; a physically-modeled binaural approximation instead of measured HRTF) — both explained precisely on Slide 10

---

## Slide 5 — Headline Feature: The Artificial Retina, Realized

Your own proposal named this module "Artificial Retina" — this review is the
first time it's actually doing what a retina does: preprocessing a raw signal
into meaning before it reaches the user, rather than passing it through
unmodified.

- **Structural framing**: every paragraph is classified — is this a *new topic*, a *continuation* of what came before, or *related to a concept introduced earlier in the document*? A distinct earcon (synthesized tone, not a sample) plus a short spoken cue announces which, at a fixed, unpanned position — a persistent structural channel, separate from the spatially-varying content that follows it
- **Content is now a gist by default**, not raw text-to-speech — a locally-run model compresses each paragraph to its main idea, the same way a retina discards redundant signal and keeps contrast and edges
- **User stays in control**: saying "read that exactly" bypasses the gist and returns the original wording verbatim, word for word — no forced paternalism

*Speaker note: this is the single biggest differentiator from "a chatbot reading your PDF to you." Spend real time here.*

---

## Slide 6 — Headline Feature: Voice-First Interaction

Direct response to testing the system from the actual target user's
perspective: a blind user cannot see or precisely target an on-screen button.

- **No buttons to find.** One control: press and hold Spacebar, speak, release
- **Playback by voice**: "start," "pause"/"stop," "next," "previous" — all handled locally, no document lookup needed, so control feels instant
- **Interruptible**: stop narration mid-paragraph to ask a question, then resume
- **Spoken system feedback**: a synthesized readiness announcement after upload ("Document ready — press and hold spacebar and say start") replaces reliance on visual status text
- Deliberately chose push-to-talk over always-on listening: with the mic and speaker both active on one device, continuous voice detection would need real echo-cancellation research to avoid the mic hearing its own narration — not something to gamble on the night before a review

---

## Slide 7 — Headline Feature: Live Knowledge Graph

- Neo4j running locally, populated automatically as each document is processed — headers become graph concepts
- Figures, tables, and now every narrated paragraph (Slide 5) are matched against those concepts — exact-name match first, TF-IDF cosine similarity as fallback
- Verified live: a paragraph or figure near a mention of an earlier concept correctly says "related to [X], introduced earlier" instead of a generic description
- Degrades gracefully with no crash if Neo4j isn't running — falls back to non-graph-informed descriptions

---

## Slide 8 — Supporting Features: Sinhala + Document Q&A

- **Sinhala support**: document-wide language detection (Unicode block ratio) drives both the TTS voice and the template language — narrates a Sinhala-authored document in Sinhala. Scope is precise: this is not translation between languages
- **Document Q&A**: ask a spoken or typed question about anywhere in the document. Answers are extractive by default (reads back the real matched passage — zero hallucination risk), with an optional validated LLM paraphrase layered on top. Directly answers your own cited literature gap (Kim et al. — query-based interaction, not just linear reading)
- Real regression case: "who wrote it," asked against a signed letter — a question sharing zero vocabulary with the answer (a bare name). Fixed with a whole-document fallback pass, now a permanent test case

---

## Slide 9 — The Cognitive Engine: A Hybrid, Not a Wrapper

- **Tier 1 (default, always on)**: deterministic, graph-aware templates — cannot hallucinate, always one of a small validated set of sentences
- **Tier 2 (optional)**: a small local model (`flan-t5-small`, no external API, no API key) generates richer output, validated for length/content and checked for grounding against the source text before it's ever used; falls back to Tier 1 silently on any failure
- **The fine-tuning finding**: fine-tuned Tier 2 on 45 hand-written examples. Format compliance jumped 40% → 100% — but the fine-tuned model started fabricating unsupported claims the validator couldn't catch (e.g. inventing a "decline" the source text never mentioned). Deliberately **not shipped** as default, locked in by an automated regression test
- This is presented as a *finding*, not a failure: it's direct evidence for why the hybrid Tier 1/Tier 2 architecture is the right call in the first place

*Speaker note: strongest "we did real engineering, not just prompting" slide — don't rush it.*

---

## Slide 10 — Honest Disclosures (say these before they're asked)

- **LayoutLMv3's classification head is untrained** — no labeled dataset, no GPU time in this window. The pretrained encoder runs on every page and produces real joint text-layout embeddings, but Header/Body/Figure/Table decisions come from a deterministic typographic heuristic instead (font size vs. document baseline, boldness, position) — fully explainable, no black box, and an intentional substitution while a labeled dataset is assembled
- **Spatial audio is a physically-modeled binaural approximation** (Woodworth ITD + interaural level difference + head-shadow filtering) — verified to measurably shift channel energy with azimuth, but this is **not** measured HRTF convolution; say so precisely if asked
- **Table Q&A is passage-level, not cell-level** — "what's in row 3, column 2" isn't answered yet; row/column counts are narrated, and Q&A answers about a table's surrounding text
- **Gist compression has a ceiling on already-short, dense text** — a small zero-shot model can trim redundancy but won't meaningfully compress a sentence that has none

---

## Slide 11 — Engineering Rigor: Bugs Found and Fixed Through Real Testing

A sample from four rounds of hands-on testing, not just code review:

- **`.env` silently never loaded** since the project's inception — every setting, including the Neo4j password, was falling back to hardcoded defaults. Found while wiring up real credentials
- **Graph self-pollution**: a figure's own generated description was being written back into the graph as a "concept," so later runs could match a figure against its own earlier description instead of real content
- **"Who wrote it" had zero vocabulary overlap** with the actual answer (a bare signature name) — a structural blind spot of keyword-only retrieval, not a tuning issue
- **Gist narration was silently a no-op**: the first prompt caused the local model to echo input back completely unchanged — passing validation because `output == input` is trivially "valid" and "grounded." Caught by testing the model directly, bypassing the API, specifically because the response looked suspiciously identical to the source. Fixed by reframing the prompt as summarization and switching to beam search
- Each fix above is backed by a permanent regression test — these bugs cannot silently return

*Speaker note: this slide exists to demonstrate process, not just a finished artifact. If you only have time for one "proof of rigor" slide, use this one.*

---

## Slide 12 — Automated Test Evidence

- **77 tests, all passing** (up from 0 last review) — `backend/tests/`
- Coverage: ingestion, layout classification, the Cognitive Engine (both tiers, both languages), binaural audio math, language detection, the Q&A and simplify endpoints (including the two regression cases above), voice playback intent detection, the semantic framing classifier, and the fine-tuning safety regression
- Backup plan for the day: if anything live hiccups (network, mic, Neo4j), the test suite is standing evidence the pipeline works independent of the room's conditions

---

## Slide 13 — Live Demonstration

`[TODO: pick the actual demo PDF, confirm Neo4j is seeded for it, confirm USE_LLM_TIER=true is set on the server you demo from — the gist behavior is invisible with it off]`

Suggested flow:
1. Upload a real academic PDF (ideally with a figure/table and at least two related paragraphs)
2. Press and hold Spacebar, say "start" — narration begins with no click, no visible control
3. Let one paragraph play: earcon → spoken framing cue ("related to X" / "new topic") → gisted content, binaurally positioned
4. Interrupt mid-paragraph: say "stop," then ask a question about the document by voice
5. Say "read that exactly" on the last paragraph — confirm the original wording plays back verbatim
6. (If available) a Sinhala test document, showing `document_language: "si"` and Sinhala narration

---

## Slide 14 — Comparison with a Traditional Screen Reader

`[TODO: fill in after the NVDA session with your actual observations]`

Suggested structure:
- Same PDF, same table/figure, side by side
- NVDA: linearizes structure into flat text with no spatial cue and no generated description
- ViDocX: structural framing cue before each paragraph, a graph-grounded description for figures/tables, binaural positioning, and full voice control with no visual interaction required
- Frame as illustrative, not the formal study — NASA-TLX/SUS remains upcoming (Slide 15)

---

## Slide 15 — Updated Timeline

| Phase | Then | Now |
|---|---|---|
| 1: Discovery | 100% | 100% |
| 2: Design | 100% | 100% |
| 3: Implementation | 50% | Core pipeline functionally complete; LayoutLMv3 head fine-tuning explicitly deferred (Slide 10) |
| 4: Testing & Evaluation | Upcoming | Informally under way — self-testing has already found and fixed real bugs (Slide 11); formal NASA-TLX/SUS study with BVI participants not yet run |
| 5: Finalization | Not started | Not started |

`[TODO: fieldwork status at the Ceylon School for the Deaf and Blind — state plainly, whatever it is]`

---

## Slide 16 — Next Steps

- Formal comparative evaluation vs. NVDA (NASA-TLX, SUS) with real BVI participants
- Fine-tune LayoutLMv3's classification head once a labeled dataset exists
- Native-speaker review of the Sinhala templates and narration
- Cell-level table Q&A
- Pilot at the Ceylon School for the Deaf and Blind
- Begin thesis writing (Phase 5)

---

## Slide 17 — Conclusion

- ViDocX has moved from an approved architecture to a working, tested, end-to-end prototype in the time since the last review
- Every substitution for a proposed approach (heuristic classifier, binaural approximation) is disclosed precisely, not hidden — and every substitution is backed by a specific, stated reason
- The two newest additions — voice-first interaction and the Artificial Retina's semantic framing/gist layer — came directly from testing the system as its actual target user would experience it, not from a feature backlog
- 77 automated tests and a running log of real bugs found and fixed are the evidence this is genuine engineering, not a demo built to survive one presentation

## Slide 18 — Thank You / Q&A

*Speaker note: keep `STATUS.md` open on a second screen during questions — it has the full claim-by-claim honest status table, including the exact wording to use if pressed on any specific technical point.*
