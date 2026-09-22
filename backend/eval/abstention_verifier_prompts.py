"""
Follow-up to abstention_verifier_experiment.py. The end-to-end harness run with
the first verifier prompt reached 100% correct abstention but ALSO abstained on
4 answerable questions (lookup_02, lookup_12 and the two cross-reference
"explain" questions) -- all verifier rejections (per the engine log). This
script finds out why and compares verifier prompts on the same answers.

Two fixes to how faithfully the real /ask path is replayed:
  - the previous question's focus passage is APPENDED to the passages (as
    main._enrich_with_focus does), so the prompt/verifier context is as long
    and as cluttered as it is in a real sequential session;
  - the cross-reference "explain" questions (explain_07/08), which the harness
    routes through the normal answer path, are included.

Prompts compared (all run with the LoRA adapter disabled):
  v1  "explicitly contain the information"           (what shipped in the first run)
  v2  supported = found in OR directly inferred from the passage; unsupported = adds
      any fact/name/number/comparison the passage lacks, or does not address the question
  v3  inverted: "does the answer add any specific fact, name or number that is not in the passage?"

For each: answerable answers wrongly rejected (want 0) and unanswerable-but-answered
questions correctly rejected (want all). Writes eval/results/abstention_verifier_prompts.json.

Usage (from backend/):  TIER2_BACKEND=qwen2.5-3b-finetuned python eval/abstention_verifier_prompts.py
"""
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("USE_LLM_TIER", "false")
os.environ.setdefault("TIER2_BACKEND", "qwen2.5-3b-finetuned")

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

BENCHMARK = Path(__file__).resolve().parent / "benchmark_questions.json"
OUT = Path(__file__).resolve().parent / "results" / "abstention_verifier_prompts.json"

PROMPTS = {
    "v1": (
        "You are checking an answer for accuracy.\n"
        "Passage: {context}\nQuestion: {question}\nProposed answer: {answer}\n"
        "Does the passage explicitly contain the information stated in the proposed answer, and does the "
        "proposed answer actually respond to the question? Reply with only YES or NO."
    ),
    "v2": (
        "You are checking an answer against a passage.\n"
        "Passage: {context}\nQuestion: {question}\nProposed answer: {answer}\n"
        "The answer is SUPPORTED if everything it claims can be found in, or directly inferred from, the passage, "
        "and it addresses the question. The answer is NOT supported if it states any fact, name, number or comparison "
        "that the passage does not contain (even if it sounds plausible), or if it does not address the question.\n"
        "Is the answer supported? Reply with only YES or NO."
    ),
    "v3": (
        "You are checking an answer for made-up details.\n"
        "Passage: {context}\nQuestion: {question}\nProposed answer: {answer}\n"
        "Does the proposed answer state any specific fact, name, number or comparison that does not appear in "
        "the passage? Reply with only YES or NO."
    ),
}
# v3 is inverted: YES means "made up" => reject.
REJECT_ON = {"v1": "NO", "v2": "NO", "v3": "YES"}

ORDER_IDS = (
    [f"lookup_{i:02d}" for i in range(1, 15)] + ["explain_07", "explain_08"] + [f"unanswerable_{i:02d}" for i in range(1, 7)]
)


def _no_audio(*a, **kw):
    raise RuntimeError("audio disabled")


def build_index():
    from fastapi.testclient import TestClient
    import main
    from modules.cognitive_engine import document_store

    main.audio_engine.render_element = _no_audio
    main.audio_engine.render_frame_intro = _no_audio
    main.audio_engine.render_confidence_earcon = _no_audio
    cm = TestClient(main.app)
    client = cm.__enter__()
    pdf = BACKEND_DIR / "data" / "demo_pdfs" / "english_academic_demo.pdf"
    with open(pdf, "rb") as f:
        resp = client.post("/api/v1/document/process", files={"file": ("english_academic_demo.pdf", f, "application/pdf")})
    resp.raise_for_status()
    return cm, document_store, resp.json()["doc_id"]


def judge(local_llm, prompt_key, question, context, answer) -> str:
    prompt = PROMPTS[prompt_key].format(
        context=local_llm._select_context_window(context, local_llm._context_window_chars()),
        question=question, answer=answer)
    model = local_llm._model
    if hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            reply = local_llm._generate_qwen(prompt, max_new_tokens=4)
    else:
        reply = local_llm._generate_qwen(prompt, max_new_tokens=4)
    v = reply.strip().upper()
    return "YES" if v.startswith("YES") else "NO" if v.startswith("NO") else "?"


def main() -> int:
    from run_harness import _lookup_is_correct
    cm, store, doc_id = build_index()
    from modules.cognitive_engine import local_llm
    local_llm._ensure_loaded()

    qs = {q["id"]: q for q in json.loads(BENCHMARK.read_text(encoding="utf-8"))["questions"]}
    full_text = store.get_full_document_text(doc_id)
    prev_focus = None
    rows = []
    for qid in ORDER_IDS:
        q = qs[qid]
        entity = bool(re.search(r"\b(who|whom|when|where)\b", q["question"], re.IGNORECASE))
        matches = store.find_relevant_blocks_semantic(doc_id, q["question"], top_k=5)
        passages = [m["block"]["text"] for m in matches]
        if prev_focus and prev_focus not in passages:
            passages = passages + [prev_focus]                 # main._enrich_with_focus
        context = full_text if entity else "\n".join(passages)
        answer = local_llm.generate_answer(q["question"], context)
        detector = local_llm.is_abstention(answer)
        row = {"id": qid, "category": q["category"], "context_chars": len(context), "answer": answer, "detector_abstained": detector,
               "correct": q["category"] == "lookup" and not detector and _lookup_is_correct(q["gold_answer"], answer)}
        if not detector:
            for key in PROMPTS:
                row[key] = judge(local_llm, key, q["question"], context, answer)
            prev_focus = matches[0]["block"]["text"] if matches else prev_focus
        rows.append(row)
        verdicts = " ".join(f"{k}={row.get(k, '-')}" for k in PROMPTS)
        print(f"{qid:16s} ctx={len(context):5d} det={detector!s:5} {verdicts} | {answer[:80]!r}", flush=True)

    summary = {}
    for key in PROMPTS:
        bad = REJECT_ON[key]
        answerable = [r for r in rows if r["category"] != "unanswerable" and not r["detector_abstained"]]
        unanswerable = [r for r in rows if r["category"] == "unanswerable" and not r["detector_abstained"]]
        summary[key] = {
            "answerable_wrongly_rejected": [r["id"] for r in answerable if r.get(key) == bad],
            "unanswerable_answered": [r["id"] for r in unanswerable],
            "unanswerable_correctly_rejected": [r["id"] for r in unanswerable if r.get(key) == bad],
            "unusable_replies": [r["id"] for r in rows if r.get(key) == "?"],
        }
    print("\n=== summary ===")
    for k, s in summary.items():
        print(k, json.dumps(s))
    OUT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"written: {OUT}")
    cm.__exit__(None, None, None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
