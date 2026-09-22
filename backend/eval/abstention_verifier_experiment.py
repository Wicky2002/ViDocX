"""
Experiment: what actually moves correct abstention without hurting real answers?

Replays the /ask "answer" path on the benchmark document with the real
fine-tuned Qwen model, for the 14 answerable lookup questions and 6
unanswerable ones, under several variants:

  window800    current behaviour: the model sees at most 800 chars of the
               retrieved text (first 400 + last 400) -- a limit sized for
               flan-t5's 400-token input, not for Qwen's 32k context
  window3000   same, but the model sees up to 3000 chars
  +verifier    a second, adapter-disabled yes/no call checking that the
               proposed answer is stated in the passage and responds to the question

For each: lookup accuracy (answerable questions answered correctly),
correct-abstention rate (unanswerable questions abstained on, via the
NOT_FOUND / natural-language detector or a verifier "NO"), and false
abstention on answerable questions. Retrieval is the real semantic index;
focus and graph facts are not used (matches a fresh session).

Writes eval/results/abstention_verifier_experiment.json.
Usage (from backend/):  TIER2_BACKEND=qwen2.5-3b-finetuned python eval/abstention_verifier_experiment.py
"""
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_LLM_TIER", "false")   # building the index needs no generation model
os.environ.setdefault("TIER2_BACKEND", "qwen2.5-3b-finetuned")

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

DEMO_PDF = BACKEND_DIR / "data" / "demo_pdfs" / "english_academic_demo.pdf"
BENCHMARK = Path(__file__).resolve().parent / "benchmark_questions.json"
OUT = Path(__file__).resolve().parent / "results" / "abstention_verifier_experiment.json"

VERIFIER_PROMPT = (
    "You are checking an answer for accuracy.\n"
    "Passage: {context}\n"
    "Question: {question}\n"
    "Proposed answer: {answer}\n"
    "Does the passage explicitly contain the information stated in the proposed answer, and does the "
    "proposed answer actually respond to the question? Reply with only YES or NO."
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
    client_cm = TestClient(main.app)
    client = client_cm.__enter__()
    with open(DEMO_PDF, "rb") as f:
        resp = client.post("/api/v1/document/process", files={"file": ("english_academic_demo.pdf", f, "application/pdf")})
    resp.raise_for_status()
    return client_cm, document_store, resp.json()["doc_id"]


def verify(local_llm, question, context, answer) -> bool:
    """Adapter-disabled yes/no check -- the fine-tune was trained to ANSWER, not to judge."""
    prompt = VERIFIER_PROMPT.format(
        context=local_llm._select_context_window(context), question=question, answer=answer)
    model = local_llm._model
    if hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            reply = local_llm._generate_qwen(prompt, max_new_tokens=4)
    else:
        reply = local_llm._generate_qwen(prompt, max_new_tokens=4)
    return reply.strip().upper().startswith("YES")


def main() -> int:
    from run_harness import _lookup_is_correct
    client_cm, document_store, doc_id = build_index()
    from modules.cognitive_engine import local_llm
    local_llm._ensure_loaded()
    original_window = local_llm._select_context_window

    questions = [q for q in json.loads(BENCHMARK.read_text(encoding="utf-8"))["questions"] if q["category"] != "explain"]
    full_text = document_store.get_full_document_text(doc_id)

    variants = {"window800": 800, "window3000": 3000}
    report = {}
    for name, window in variants.items():
        local_llm._select_context_window = lambda t, max_chars=window: original_window(t, max_chars)
        rows = []
        for q in questions:
            is_entity = bool(re.search(r"\b(who|whom|when|where)\b", q["question"], re.IGNORECASE))
            if is_entity:
                context = full_text
            else:
                matches = document_store.find_relevant_blocks_semantic(doc_id, q["question"], top_k=5)
                context = "\n".join(m["block"]["text"] for m in matches)
            t0 = time.time()
            answer = local_llm.generate_answer(q["question"], context)
            gen_s = time.time() - t0
            detector = local_llm.is_abstention(answer)
            verified = None if detector else verify(local_llm, q["question"], context, answer)
            rows.append({
                "id": q["id"], "category": q["category"], "entity_question": is_entity, "answer": answer,
                "detector_abstained": detector, "verifier_says_supported": verified,
                "correct": (q["category"] == "lookup" and not detector and _lookup_is_correct(q["gold_answer"], answer)),
                "gen_s": round(gen_s, 1),
            })
            print(f"[{name}] {q['id']:16s} detector={detector!s:5} verifier={verified!s:5} | {answer[:90]!r}", flush=True)
        report[name] = rows
    local_llm._select_context_window = original_window

    def summarize(rows, use_verifier):
        look = [r for r in rows if r["category"] == "lookup"]
        un = [r for r in rows if r["category"] == "unanswerable"]

        def abstained(r):
            return r["detector_abstained"] or (use_verifier and r["verifier_says_supported"] is False)

        def still_correct(r):
            return r["correct"] and not (use_verifier and r["verifier_says_supported"] is False)

        return {
            "lookup_accuracy": round(sum(still_correct(r) for r in look) / len(look), 3),
            "lookup_false_abstentions": sum(abstained(r) and not r["detector_abstained"] for r in look)
                                         + sum(r["detector_abstained"] for r in look),
            "correct_abstention_rate": round(sum(abstained(r) for r in un) / len(un), 3),
            "unanswerable_not_caught": [r["id"] for r in un if not abstained(r)],
            "avg_gen_s": round(sum(r["gen_s"] for r in rows) / len(rows), 1),
        }

    summary = {}
    for name, rows in report.items():
        summary[name] = summarize(rows, use_verifier=False)
        summary[name + "+verifier"] = summarize(rows, use_verifier=True)
    print("\n=== summary (lookup n=14, unanswerable n=6) ===")
    for name, s in summary.items():
        print(f"{name:20s} {s}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"summary": summary, "rows": report}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"written: {OUT}")
    client_cm.__exit__(None, None, None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
