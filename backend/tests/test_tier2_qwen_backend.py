"""
Roadmap Phase A, Week 4, Wednesday: wire Qwen2.5-7B-Instruct (Jul 31's
inference winner) into Tier 2 as a second backend, selected via
TIER2_BACKEND, behind the exact same validated/grounded/fallback pattern
already proven for flan-t5-small (local_llm.py's module docstring).

These tests mock the model/tokenizer directly (bypassing the real
multi-gigabyte download and GPU load) to prove the DISPATCH logic is
correct: the right chat-template/greedy-decoding path is used for the
Qwen backend, beam search is never used for it, and the pre-existing
flan-t5 default is untouched. Real, live generation through the actual
7B model is verified manually/via the eval harness (see
eval/qwen_vs_flant5.py), not here -- that's real GPU time, not something
to spend on every test run.
"""
import importlib

# Import order matters here, empirically (Aug 27): if `transformers` gets
# imported before `peft` anywhere in this process, sys.modules["transformers"]
# ends up replaced with a DIFFERENT module object partway through peft's own
# initialization -- any monkeypatch applied to the transformers module a test
# imports becomes invisible to code (like local_llm.py) that does its own
# `import transformers` afterward, since it's no longer the same object.
# Importing peft first avoids the replacement (transformers settles once, as
# part of peft's own import, before anything else touches it).
import peft  # noqa: F401
import transformers  # noqa: F401
import torch

from modules.cognitive_engine import local_llm


class _FakeBatch(dict):
    def to(self, device):
        return self


class _FakeQwenTokenizer:
    def __init__(self, reply: str = "This is a fake Qwen generated answer with enough words."):
        self.reply = reply
        self.last_messages = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        self.last_messages = messages
        return "CHAT_PROMPT"

    def __call__(self, text, return_tensors="pt"):
        return _FakeBatch(input_ids=torch.tensor([[1, 2, 3]]))

    def decode(self, token_ids, skip_special_tokens=True):
        return self.reply


class _FakeQwenModel:
    device = "cpu"

    def __init__(self):
        self.last_kwargs = None
        self.eval_called = False

    def generate(self, **kwargs):
        self.last_kwargs = kwargs
        # 3 "prompt" tokens (matches the fake tokenizer's input_ids above)
        # followed by 3 "generated" tokens -- _generate_qwen slices off
        # the prompt using input_len, so only the tail should get decoded.
        return torch.tensor([[1, 2, 3, 4, 5, 6]])

    def eval(self):
        self.eval_called = True
        return self


def _install_fake_qwen_backend(monkeypatch, reply: str = "This is a fake Qwen generated answer with enough words."):
    tokenizer = _FakeQwenTokenizer(reply)
    model = _FakeQwenModel()
    monkeypatch.setattr(local_llm, "_backend", "qwen2.5-7b")
    monkeypatch.setattr(local_llm, "_tokenizer", tokenizer)
    monkeypatch.setattr(local_llm, "_model", model)
    return tokenizer, model


def test_default_backend_is_flan_t5(monkeypatch):
    """No TIER2_BACKEND set at all must reproduce the exact original behavior -- Aug 19 added a second backend, it didn't change the default."""
    monkeypatch.delenv("TIER2_BACKEND", raising=False)
    reloaded = importlib.reload(local_llm)
    assert reloaded._TIER2_BACKEND == "flan-t5"
    importlib.reload(local_llm)  # restore for any test importing this module afterward


def test_generate_uses_chat_template_and_greedy_decoding_for_qwen_backend(monkeypatch):
    tokenizer, model = _install_fake_qwen_backend(monkeypatch)

    result = local_llm.generate("figure", "Some context.", "fallback")

    assert result == tokenizer.reply
    assert len(tokenizer.last_messages) == 1
    assert tokenizer.last_messages[0]["role"] == "user"
    assert "figure" in tokenizer.last_messages[0]["content"]
    assert model.last_kwargs["do_sample"] is False
    assert "num_beams" not in model.last_kwargs


def test_generate_answer_uses_qwen_backend_when_selected(monkeypatch):
    tokenizer, model = _install_fake_qwen_backend(monkeypatch, reply="A grounded short answer.")

    result = local_llm.generate_answer("What is this about?", "The document discusses training configuration.")

    assert result == "A grounded short answer."
    assert model.last_kwargs["do_sample"] is False


def test_simplify_never_uses_beam_search_on_the_qwen_backend(monkeypatch):
    """
    The one deliberate behavioral difference from flan-t5's simplify(),
    which keeps num_beams=4 -- beam search is not worth the extra latency
    at 7B for a voice interface (Aug 19 finding, see module docstring).
    """
    tokenizer, model = _install_fake_qwen_backend(monkeypatch)

    local_llm.simplify("A passage to simplify.")

    assert model.last_kwargs["do_sample"] is False
    assert "num_beams" not in model.last_kwargs
    assert "no_repeat_ngram_size" not in model.last_kwargs


def test_generate_qwen_decodes_only_the_newly_generated_tokens(monkeypatch):
    """
    Causal LM generation returns prompt+output concatenated -- decoding
    the whole sequence would echo the prompt back as part of the "answer".
    _generate_qwen must slice using the real input length, not a
    hardcoded guess.
    """
    calls = {}

    class _RecordingTokenizer(_FakeQwenTokenizer):
        def decode(self, token_ids, skip_special_tokens=True):
            calls["decoded_token_ids"] = list(token_ids)
            return "ok"

    tokenizer = _RecordingTokenizer()
    model = _FakeQwenModel()
    monkeypatch.setattr(local_llm, "_backend", "qwen2.5-7b")
    monkeypatch.setattr(local_llm, "_tokenizer", tokenizer)
    monkeypatch.setattr(local_llm, "_model", model)

    local_llm._generate_qwen("A prompt.", max_new_tokens=80)

    # The fake tokenizer's input_ids is [[1, 2, 3]] (length 3); the fake
    # model returns [1, 2, 3, 4, 5, 6] -- only [4, 5, 6] are "new".
    assert calls["decoded_token_ids"] == [4, 5, 6]


def test_ensure_loaded_selects_the_qwen_model_and_causal_lm_classes(monkeypatch):
    import transformers

    loaded = {}

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(name, device_map=None):
            loaded["model_name"] = name
            loaded["device_map"] = device_map
            return _FakeQwenModel()

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(name):
            loaded["tokenizer_name"] = name
            return _FakeQwenTokenizer()

    monkeypatch.setattr(transformers, "AutoModelForCausalLM", _FakeAutoModel)
    monkeypatch.setattr(transformers, "AutoTokenizer", _FakeAutoTokenizer)
    monkeypatch.setattr(local_llm, "_model", None)
    monkeypatch.setattr(local_llm, "_tokenizer", None)
    monkeypatch.setattr(local_llm, "_backend", None)
    monkeypatch.setattr(local_llm, "_TIER2_BACKEND", "qwen2.5-7b")

    local_llm._ensure_loaded()

    assert local_llm._backend == "qwen2.5-7b"
    assert loaded["model_name"] == local_llm._QWEN_MODEL_NAME
    assert loaded["tokenizer_name"] == local_llm._QWEN_MODEL_NAME
    assert loaded["device_map"] == "cuda:0"


def test_ensure_loaded_is_a_no_op_once_a_model_is_already_set(monkeypatch):
    """Guards against re-downloading/re-loading on every call -- _model being non-None must short-circuit regardless of backend."""
    sentinel = _FakeQwenModel()
    monkeypatch.setattr(local_llm, "_model", sentinel)
    monkeypatch.setattr(local_llm, "_TIER2_BACKEND", "qwen2.5-7b")

    local_llm._ensure_loaded()

    assert local_llm._model is sentinel


def test_ensure_loaded_calls_eval_so_lora_dropout_is_inactive_at_inference(monkeypatch):
    """
    Regression guard for a real correctness concern found Aug 27: LoRA's
    own dropout (see finetune_qwen_lora.py's LoraConfig) is only meant to
    apply during training. Without .eval(), it would stay active at
    inference, silently injecting randomness into what generate()'s
    do_sample=False greedy decoding is supposed to make deterministic.
    """
    import transformers

    fake_model = _FakeQwenModel()
    monkeypatch.setattr(transformers, "AutoModelForCausalLM", type("M", (), {"from_pretrained": staticmethod(lambda name, device_map=None: fake_model)}))
    monkeypatch.setattr(transformers, "AutoTokenizer", type("T", (), {"from_pretrained": staticmethod(lambda name: _FakeQwenTokenizer())}))
    monkeypatch.setattr(local_llm, "_model", None)
    monkeypatch.setattr(local_llm, "_tokenizer", None)
    monkeypatch.setattr(local_llm, "_backend", None)
    monkeypatch.setattr(local_llm, "_TIER2_BACKEND", "qwen2.5-7b")

    local_llm._ensure_loaded()

    assert fake_model.eval_called is True


def test_ensure_loaded_selects_the_finetuned_qwen_3b_model_and_applies_the_lora_adapter(monkeypatch):
    import transformers
    import peft

    loaded = {}

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(name, device_map=None):
            loaded["base_model_name"] = name
            loaded["device_map"] = device_map
            return "FAKE_BASE_MODEL"

    class _FakePeftModel:
        @staticmethod
        def from_pretrained(base_model, adapter_dir):
            loaded["base_model_passed_in"] = base_model
            loaded["adapter_dir"] = adapter_dir
            return _FakeQwenModel()

    monkeypatch.setattr(transformers, "AutoModelForCausalLM", _FakeAutoModel)
    monkeypatch.setattr(transformers, "AutoTokenizer", type("T", (), {"from_pretrained": staticmethod(lambda name: _FakeQwenTokenizer())}))
    monkeypatch.setattr(peft, "PeftModel", _FakePeftModel)
    monkeypatch.setattr(local_llm, "_model", None)
    monkeypatch.setattr(local_llm, "_tokenizer", None)
    monkeypatch.setattr(local_llm, "_backend", None)
    monkeypatch.setattr(local_llm, "_TIER2_BACKEND", "qwen2.5-3b-finetuned")

    local_llm._ensure_loaded()

    assert local_llm._backend == "qwen2.5-3b-finetuned"
    assert loaded["base_model_name"] == local_llm._QWEN_3B_MODEL_NAME
    assert loaded["base_model_passed_in"] == "FAKE_BASE_MODEL"
    assert loaded["adapter_dir"] == str(local_llm._QWEN_FINETUNED_ADAPTER_DIR)
    assert local_llm._model.eval_called is True


def test_finetuned_qwen_3b_backend_dispatches_through_generate_qwen_like_the_7b_backend(monkeypatch):
    """The 3B fine-tuned backend shares _generate_qwen's chat-template/greedy-decode path -- the LoRA adapter is the only difference, not a separate generation shape."""
    tokenizer = _FakeQwenTokenizer(reply="A fine-tuned style answer.")
    model = _FakeQwenModel()
    monkeypatch.setattr(local_llm, "_backend", "qwen2.5-3b-finetuned")
    monkeypatch.setattr(local_llm, "_tokenizer", tokenizer)
    monkeypatch.setattr(local_llm, "_model", model)

    result = local_llm.generate("table", "Some context.", "fallback")

    assert result == "A fine-tuned style answer."
    assert model.last_kwargs["do_sample"] is False
    assert "num_beams" not in model.last_kwargs
