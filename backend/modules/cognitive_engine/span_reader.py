"""
Answers by pointing at the book: an extractive reader picks the exact words in a passage that answer a question.

Why a second answering model beside the generative one. Sri Lankan exam questions are mostly factual (eval/
exam_style.py, 83 English-medium past papers: 41% ask for a fact, 18% a fact or a short list, 10% a number), and
for those a reader trained on SQuAD 2.0 is both more accurate than a 3B chat model and unable to invent anything:
its answer is always a span of the book, and it can say there is no answer in the passage (SQuAD 2.0 trains exactly
that). It runs in well under a second, so twenty students can share it.

  SpanReader(model).best(question, passages) -> {"answer", "score", "no_answer", "passage", "start", "end", "sentence"}

score and no_answer are logit sums (start + end), compared as in the SQuAD 2.0 evaluation: the passage holds an
answer when the best span beats the no-answer score by a margin (calibrated on the development books of the question
bank, eval/qa_bank.py). "sentence" is the sentence of the passage the span sits in, spoken after a short answer so
the student hears the evidence.

Default model: deepset/roberta-base-squad2 (English); deepset/xlm-roberta-base-squad2 for Sinhala and Tamil. A model
fine-tuned on the question bank (eval/train_reader.py) is used instead when present (models/span-reader).
"""
import logging
import os
import re
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

ENGLISH = "deepset/roberta-base-squad2"
MULTILINGUAL = "deepset/xlm-roberta-base-squad2"
FINE_TUNED = Path(__file__).resolve().parents[2] / "models" / "span-reader"
MAX_LENGTH, STRIDE, MAX_ANSWER_TOKENS, TOP_K = 384, 128, 30, 20
MAX_QUESTION_TOKENS = 64      # a longer question left the passage too little room and the tokenizer panicked (load test)

_readers: dict = {}
_lock = threading.Lock()


def model_for(lang: str) -> str:
    # The reader fine-tuned on the question bank tied the base reader on development and test books, so it is opt-in.
    if lang == "en" and (FINE_TUNED / "config.json").exists() and os.getenv("SPAN_READER_FINE_TUNED", "false").lower() == "true":
        return str(FINE_TUNED)
    return ENGLISH if lang == "en" else MULTILINGUAL


def get(lang: str = "en") -> "SpanReader":
    name = model_for(lang)
    if name not in _readers:
        with _lock:
            if name not in _readers:
                _readers[name] = SpanReader(name)
    return _readers[name]


class SpanReader:
    def __init__(self, model_name: str, device: str | None = None):
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        self.torch = torch
        self.device = device or os.getenv("SPAN_READER_DEVICE") or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name).to(self.device).eval()
        self.name = model_name
        self._run_lock = threading.Lock()
        logger.info(f"Span reader ready: {model_name} on {self.device}")

    def best(self, question: str, passages: list) -> dict:
        """The best answer span over all passages, with the strongest no-answer score among them."""
        passages = [p for p in passages if p and p.strip()]
        if not passages:
            return {"answer": "", "score": float("-inf"), "no_answer": 0.0, "passage": None, "start": None, "end": None, "sentence": ""}
        ids = self.tok(question, add_special_tokens=False)["input_ids"]
        if len(ids) > MAX_QUESTION_TOKENS:
            question = self.tok.decode(ids[:MAX_QUESTION_TOKENS])
        enc = self.tok([question] * len(passages), passages, truncation="only_second", max_length=MAX_LENGTH, stride=STRIDE,
                       return_overflowing_tokens=True, return_offsets_mapping=True, padding=True, return_tensors="pt")
        mapping = enc.pop("overflow_to_sample_mapping").tolist()
        offsets = enc.pop("offset_mapping").tolist()
        inputs = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
        with self._run_lock, self.torch.no_grad():
            out = self.model(**inputs)
        starts, ends = out.start_logits.float().cpu(), out.end_logits.float().cpu()
        best = {"answer": "", "score": float("-inf"), "no_answer": float("-inf"), "passage": None, "start": None, "end": None}
        for f in range(len(mapping)):
            seq = enc.sequence_ids(f)
            null = float(starts[f][0] + ends[f][0])
            best["no_answer"] = max(best["no_answer"], null)
            k = min(TOP_K, starts.shape[1])                  # a very short passage has fewer tokens than TOP_K
            s_idx = self.torch.topk(starts[f], k).indices.tolist()
            e_idx = self.torch.topk(ends[f], k).indices.tolist()
            for s in s_idx:
                if seq[s] != 1:
                    continue
                for e in e_idx:
                    if seq[e] != 1 or e < s or e - s + 1 > MAX_ANSWER_TOKENS:
                        continue
                    score = float(starts[f][s] + ends[f][e])
                    if score > best["score"]:
                        p = mapping[f]
                        a, b = offsets[f][s][0], offsets[f][e][1]
                        best.update(answer=passages[p][a:b].strip(), score=score, passage=p, start=a, end=b)
        best["sentence"] = sentence_around(passages[best["passage"]], best["start"], best["end"]) if best["passage"] is not None else ""
        best["margin"] = best["score"] - best["no_answer"]
        return best


# a sentence ends at . ! ? or the Sinhala/Tamil danda, but not after an initial ("M. R. S. K. Ganegoda") or a title
_SENTENCE_END = re.compile(r"(?<![\s(][A-Z]\.)(?<!^[A-Z]\.)(?<!Mr\.)(?<!Ms\.)(?<!Dr\.)(?<!St\.)(?<!No\.)(?<!Mrs\.)(?<!Rev\.)(?<!e\.g\.)(?<!i\.e\.)(?<=[.!?।])\s+")


def sentence_around(text: str, start: int, end: int) -> str:
    """The sentence of `text` that holds the span [start, end): the evidence to speak after a short answer."""
    pos = 0
    for sentence in _SENTENCE_END.split(text):
        s = text.find(sentence, pos)
        e = s + len(sentence)
        if s <= start < e or (s < end <= e):
            return sentence.strip()
        pos = e
    return text[max(0, start - 120): end + 120].strip()
