"""
Cognitive Engine: generates spoken descriptions for non-text elements
(figures/tables) encountered while narrating a document.

Two tiers:
  Tier 1 (default, always available): a deterministic, graph-aware
    template engine (template_engine.py). Cannot hallucinate.
  Tier 2 (optional, env-gated via USE_LLM_TIER=true): a small locally-run
    generative model (local_llm.py) that produces richer prose. Its
    output is validated before use; anything that fails validation, or
    any error loading/running the model, silently falls back to Tier 1
    so a bad generation never reaches the user.
"""
import os
import logging

from . import template_engine

logger = logging.getLogger(__name__)

# Confidence value meaning "the model judged the evidence does not answer the
# question" -- distinct from "tier1"/"tier2". Callers render the honest
# no-match message; see generate_answer_from_passages_with_confidence.
ABSTAIN = "abstain"

USE_LLM_TIER = os.getenv("USE_LLM_TIER", "false").lower() == "true"

# Second-opinion check on generated answers (local_llm.verify_answer_supported):
# an explicit "NO" turns the answer into an abstention. Only takes effect on the
# Qwen backends; USE_ANSWER_VERIFIER=false switches it off.
USE_ANSWER_VERIFIER = os.getenv("USE_ANSWER_VERIFIER", "true").strip().lower() != "false"


def _answer_is_supported(llm, question: str, context: str, answer: str) -> bool:
    """False only on an explicit verifier "NO"; a missing verifier, an error or an unusable reply never blocks an answer."""
    if not USE_ANSWER_VERIFIER:
        return True
    verify = getattr(llm, "verify_answer_supported", None)
    if verify is None:
        return True
    # The judge model is noisy, so it may only overrule an answer that ALSO
    # introduces a number or name the passage lacks (see novel_specific_terms).
    # An answer built entirely from the passage's own specifics is left alone.
    try:
        from .local_llm import novel_specific_terms
        novel = novel_specific_terms(answer, context, question)
    except Exception as e:
        logger.warning(f"Novelty check unavailable, not blocking the answer: {e}")
        return True
    if not novel:
        return True
    logger.info(f"Answer introduces terms absent from the passage {novel}; asking the verifier.")
    try:
        verdict = verify(question, context, answer)
    except Exception as e:
        logger.warning(f"Answer verification failed, not blocking the answer: {e}")
        return True
    if verdict is False:
        logger.info(
            f"Answer verifier judged the answer unsupported by the passage -- abstaining instead. "
            f"question={question[:120]!r} answer={answer[:160]!r} novel_terms={novel}"
        )
        return False
    return True

_local_llm = None
if USE_LLM_TIER:
    try:
        from . import local_llm as _local_llm
    except Exception as e:
        logger.warning(f"Tier 2 local LLM module unavailable, staying on Tier 1 templates only: {e}")
        _local_llm = None


class CognitiveEngine:
    def __init__(self):
        mode = "Tier 1 + Tier 2 (validated, auto-fallback)" if _local_llm else "Tier 1 only"
        logger.info(f"Cognitive Engine initialized ({mode}).")

    def generate_description(
        self,
        element_type: str,
        context_text: str = "",
        concepts: list | None = None,
        table_shape: tuple | None = None,
        doc_language: str = "en",
    ) -> str:
        concepts = concepts or []
        baseline = template_engine.generate_description(element_type, context_text, concepts, doc_language=doc_language)

        # Tier 2 (flan-t5-small) has no meaningful Sinhala capability -- only
        # attempt it for English documents, otherwise stay on the Tier 1
        # Sinhala templates.
        description = baseline
        if _local_llm and doc_language == "en":
            try:
                candidate = _local_llm.generate(element_type, context_text, baseline)
                # is_grounded added Aug 24 -- this was the one Tier 2 path
                # (unlike generate_answer and simplify_text) that checked
                # format validity only, never whether the description was
                # actually grounded in context_text. Found and flagged
                # Aug 21 while building the fine-tuning dataset: a
                # real Qwen response for a Sinhala passage passed
                # is_valid() while fabricating an entirely unrelated
                # English claim. min_overlap_words=2, matching
                # simplify_text_with_confidence's own threshold for the
                # same "longer restated content" task shape (generate_answer
                # uses 1, appropriate for much shorter answers).
                if _local_llm.is_valid(candidate) and _local_llm.is_grounded(candidate, context_text, min_overlap_words=2):
                    description = candidate
                else:
                    logger.info("Tier 2 output failed validation/grounding, falling back to Tier 1 template.")
            except Exception as e:
                logger.warning(f"Tier 2 generation failed, falling back to Tier 1 template: {e}")

        # Applied regardless of which tier produced `description`, so the
        # row/column count from PyMuPDF's table finder never silently
        # disappears if Tier 2 is enabled and its output wins.
        if element_type == "table" and table_shape and all(table_shape):
            rows, cols = table_shape
            description += template_engine.TABLE_SHAPE_SENTENCE.get(doc_language, template_engine.TABLE_SHAPE_SENTENCE["en"]).format(rows=rows, cols=cols)

        return description

    def generate_answer(self, question: str, retrieved_text: str, doc_language: str = "en") -> str:
        """
        Tier 1 (default): reads back the retrieved passage directly --
        100% grounded in the source document, zero hallucination risk.
        Tier 2 (optional, English only -- flan-t5-small has no meaningful
        Sinhala capability): the local model paraphrases a short answer
        grounded in that passage. Validated with is_valid_answer() (NOT
        is_valid() -- that one requires >=6 words, which would wrongly
        reject a correct short answer like a name) plus a grounding check
        against the retrieved passage, falling back to Tier 1 on any failure.
        """
        baseline = retrieved_text

        answer = baseline
        if _local_llm and doc_language == "en":
            try:
                candidate = _local_llm.generate_answer(question, retrieved_text)
                if _local_llm.is_valid_answer(candidate) and _local_llm.is_grounded(candidate, retrieved_text):
                    answer = candidate
                else:
                    logger.info("Tier 2 answer failed validation/grounding, falling back to the retrieved passage.")
            except Exception as e:
                logger.warning(f"Tier 2 answer generation failed, falling back to the retrieved passage: {e}")

        return answer

    def generate_answer_from_passages(
        self, question: str, passages: list, doc_language: str = "en", graph_facts: list | None = None,
        subject_concept: str | None = None, known_concepts: list | None = None,
    ) -> str:
        """Thin wrapper over generate_answer_from_passages_with_confidence() for callers that don't need the confidence tag."""
        return self.generate_answer_from_passages_with_confidence(
            question, passages, doc_language=doc_language, graph_facts=graph_facts,
            subject_concept=subject_concept, known_concepts=known_concepts,
        )[0]

    def generate_answer_from_passages_with_confidence(
        self, question: str, passages: list, doc_language: str = "en", graph_facts: list | None = None,
        subject_concept: str | None = None, known_concepts: list | None = None,
    ) -> tuple[str, str]:
        """
        Returns (answer, confidence) where confidence is "tier1" (the
        extractive baseline, cannot hallucinate), "tier2" (a validated
        Tier 2 generation), or ABSTAIN ("abstain": the Tier 2 model judged the
        retrieved passages do not answer the question -- answer is "" and the
        caller must say so honestly rather than read a passage aloud) -- the
        first two pick which earcon timbre plays
        before the spoken answer (Aug 12, see spatial_audio.py's
        generate_earcon). generate_answer_from_passages() itself stays a
        plain string return so no existing caller/test needed to change.

        Like generate_answer, but grounded in MULTIPLE retrieved passages
        (top-k semantic retrieval, see document_store.find_relevant_blocks_semantic)
        instead of one -- most of what a single-passage TF-IDF match
        misses is a retrieval-recall problem, not a generation problem
        (confirmed: semantic top-1 alone only lifts recall from 36% to
        43%, but top-3/top-5 reaches 50%, the ceiling given the
        now-separately-fixed table-indexing gap).

        Tier 1 baseline reads back the single most relevant passage
        (passages[0], assumed already ranked by the caller) unchanged --
        still zero hallucination risk, still the safe default. Tier 2
        paraphrases using ALL passages joined as context, so a fact split
        across two retrieved blocks (or simply ranked second) still has a
        chance to reach the answer.

        graph_facts: names of concepts the knowledge graph has recorded as
        genuinely RELATES_TO the concept this question is about (see
        graph_db.get_concept_neighborhood) -- structured, already-true
        facts, not free text pulled from anywhere. Only reaches Tier 2's
        prompt (as an explicitly labeled, separate line so the model can't
        confuse it with the retrieved passage itself); Tier 1's baseline
        is untouched, since it must stay pure extractive readback.

        subject_concept / known_concepts: together with graph_facts (as
        the subject's valid neighbors), these feed the HYBRID grounding
        check -- text grounding (is_grounded, unchanged) catches fabricated
        text, and is_graph_grounded additionally catches a candidate that
        confidently claims a connection between two real document concepts
        that were never actually linked in the graph. Both checks must
        pass. Omitting these two params (main.py always supplies them, but
        callers aren't required to) simply skips the graph half, same as
        before this check existed.
        """
        if not passages:
            return "", "tier1"

        baseline = passages[0]
        combined_context = "\n".join(passages)
        if graph_facts:
            combined_context = f"Related concepts from the document's knowledge graph: {', '.join(graph_facts)}.\n{combined_context}"

        answer, confidence = baseline, "tier1"
        if _local_llm and doc_language == "en":
            try:
                candidate = _local_llm.generate_answer(question, combined_context)
                if _local_llm.is_abstention(candidate):
                    # The model read the retrieved passages and said they do not
                    # answer the question. Falling back to the top passage here
                    # (the old behaviour) turned a CORRECT "I don't know" into a
                    # confident-sounding but unrelated answer -- the root cause of
                    # 0% correct abstention in every Phase A run. Surface it as an
                    # abstention; the caller renders the honest no-match message.
                    logger.info("Tier 2 multi-passage answer: model reported the passages do not contain the answer -- abstaining.")
                    return "", ABSTAIN
                text_grounded = _local_llm.is_valid_answer(candidate) and _local_llm.is_grounded(candidate, combined_context)
                graph_grounded = _local_llm.is_graph_grounded(
                    candidate, subject_concept, known_concepts or [], graph_facts or [],
                )
                if text_grounded and graph_grounded:
                    if not _answer_is_supported(_local_llm, question, combined_context, candidate):
                        return "", ABSTAIN
                    answer, confidence = candidate, "tier2"
                elif not graph_grounded:
                    logger.info("Tier 2 multi-passage answer claimed an unverified graph relationship, falling back to the top passage.")
                else:
                    logger.info("Tier 2 multi-passage answer failed validation/grounding, falling back to the top passage.")
            except Exception as e:
                logger.warning(f"Tier 2 multi-passage answer generation failed, falling back to the top passage: {e}")

        return answer, confidence

    def answer_from_full_document(self, question: str, full_document_text: str, doc_language: str = "en") -> str | None:
        """Thin wrapper over answer_from_full_document_detailed() for callers that only need the answer (or None)."""
        return self.answer_from_full_document_detailed(question, full_document_text, doc_language=doc_language)[0]

    def answer_from_full_document_detailed(
        self, question: str, full_document_text: str, doc_language: str = "en",
    ) -> tuple[str | None, str]:
        """
        Returns (answer, status) with status "answer", "abstained" (the model
        read the whole document and said it does not contain the answer -- a
        positive signal the caller should honour, not fall through from), or
        "unavailable" (no model, Sinhala, generation failed, or the output was
        judged invalid/ungrounded -- the caller may try another route).

        Fallback for when document_store.find_relevant_block() finds no
        single passage sharing vocabulary with the question -- e.g. "who
        wrote this" against a bare signature name has zero lexical
        overlap even though the answer is right there in the document.
        Keyword retrieval simply cannot find it; only reading the whole
        document can.

        Unlike the Tier 2 description enhancement (opt-in via
        USE_LLM_TIER, given its demonstrated hallucination risk on that
        task), this ALWAYS attempts the local model regardless of that
        flag: a "couldn't find anything" response is strictly worse than
        attempting a grounded answer over the full text, and this path's
        output is additionally checked with is_grounded() against the
        actual document, not just format-validated.

        Returns None if unavailable, failed, or judged unreliable --
        callers must fall back to a "couldn't find anything" message.
        """
        if doc_language != "en" or not full_document_text.strip():
            return None, "unavailable"  # flan-t5-small has no meaningful Sinhala capability

        try:
            from . import local_llm
        except Exception as e:
            logger.warning(f"Whole-document Q&A fallback unavailable: {e}")
            return None, "unavailable"

        try:
            candidate = local_llm.generate_answer(question, full_document_text)
        except Exception as e:
            logger.warning(f"Whole-document Q&A fallback generation failed: {e}")
            return None, "unavailable"

        if local_llm.is_abstention(candidate):
            logger.info("Whole-document Q&A fallback: model reported the document doesn't contain the answer.")
            return None, "abstained"

        if not local_llm.is_valid_answer(candidate):
            logger.info("Whole-document Q&A fallback answer failed validation.")
            return None, "unavailable"

        if not local_llm.is_grounded(candidate, full_document_text):
            logger.info("Whole-document Q&A fallback answer failed grounding check (looks fabricated), discarding.")
            return None, "unavailable"

        if not _answer_is_supported(local_llm, question, full_document_text, candidate):
            return None, "abstained"

        return candidate, "answer"

    def explain_visual_element(
        self, element_type: str, context_text: str, description: str, doc_language: str = "en",
        graph_facts: list | None = None,
    ) -> str:
        """Thin wrapper over explain_visual_element_with_confidence() for callers that don't need the confidence tag."""
        return self.explain_visual_element_with_confidence(
            element_type, context_text, description, doc_language=doc_language, graph_facts=graph_facts,
        )[0]

    def explain_visual_element_with_confidence(
        self, element_type: str, context_text: str, description: str, doc_language: str = "en",
        graph_facts: list | None = None,
    ) -> tuple[str, str]:
        """
        Returns (explanation, confidence) for the Aug 12 earcon wiring.
        Simplification, disclosed rather than hidden: this response is a
        composite (the figure/table's own stored description, generated
        at /process time, plus a freshly-generated context gist) and
        genuinely tracking the FIRST part's original tier would need
        threading confidence through document_store's stored visual
        elements too. Instead, this uses the freshly-generated context
        gist's own confidence (simplify_text_with_confidence, computed
        right now, not stored) as representative of the whole utterance --
        the part that's actually being generated live, at the moment the
        earcon plays, is the more relevant signal for "how certain is
        what I'm about to hear", even if not a complete picture.

        On-demand comprehensive explanation of a figure/table, requested
        via "tell me about this figure"/"explain this table" -- distinct
        from generate_description() (the short blurb narrated
        automatically). `context_text` here is deliberately the last
        SUBSTANTIAL body paragraph (see main.py's
        `last_substantial_context`), not just whatever text immediately
        preceded the figure -- a bare caption is body-classified text
        too and was found, live, to silently become the only "context" a
        figure had, producing a thin, unhelpful explanation ("epoch" and
        nothing else).

        Deliberately does NOT ask the local model to synthesise the
        description and the context passage together in a single
        generation call -- tested directly against real document text
        and found unreliable at this model size: asked to relate two
        separate text segments, flan-t5-small simply echoed back
        whichever one was shorter instead of genuinely combining them.

        Instead, reuses simplify_text() -- already validated, already
        proven reliable -- to gist the context passage on its own, and
        combines it with the figure/table's own already-validated
        description deterministically (plain string concatenation, not
        a further generation call). This carries no additional
        hallucination risk: both halves were independently validated
        before this function ever runs.

        graph_facts: names of concepts the knowledge graph has recorded as
        genuinely RELATES_TO the concept this figure/table is about (see
        graph_db.get_concept_neighborhood). Appended the same way as the
        row/column count in generate_description -- plain string
        concatenation of an already-true fact, not fed to the LLM, so this
        cannot introduce a new hallucination risk.
        """
        if not context_text.strip():
            return description, "tier1"  # nothing generated -- just the already-validated stored description

        context_gist, confidence = self.simplify_text_with_confidence(context_text, doc_language=doc_language)
        explanation = f"{description} {context_gist}".strip()

        if graph_facts:
            if doc_language == "si":
                explanation += f" මෙය {', '.join(graph_facts)} සමඟද සම්බන්ධ වේ."
            elif doc_language == "ta":
                explanation += f" இது {', '.join(graph_facts)} உடனும் தொடர்புடையது."
            else:
                explanation += f" This also relates to {', '.join(graph_facts)}, covered elsewhere in this document."

        return explanation, confidence

    def simplify_text(self, text: str, doc_language: str = "en") -> str:
        """Thin wrapper over simplify_text_with_confidence() for callers that don't need the confidence tag."""
        return self.simplify_text_with_confidence(text, doc_language=doc_language)[0]

    def simplify_text_with_confidence(self, text: str, doc_language: str = "en") -> tuple[str, str]:
        """
        Returns (text, confidence) for the Aug 12 earcon wiring --
        confidence is "tier1" whenever this falls back to the original
        text unchanged (any failure case below), "tier2" only when a
        validated, grounded Tier 2 gist is actually used.

        On-demand plain-language rewrite of a paragraph, requested
        explicitly by the user via the UI's "Simplify" action -- NOT
        applied automatically to every paragraph. Verbatim narration
        stays the default reading experience (accurate, zero hallucination
        risk -- critical when exact wording matters), per this project's
        own "User Autonomy: avoid paternalism, user control over
        verbosity" principle. This exists so the app offers something
        beyond a screen reader's raw text-to-speech when the user
        actually asks for it.

        Always attempts the local model regardless of USE_LLM_TIER (like
        answer_from_full_document) -- without it, "Simplify" would be a
        no-op. Falls back to the ORIGINAL text unchanged if the model is
        unavailable or its output fails validation/grounding -- there is
        no Tier 1 deterministic simplification of arbitrary prose, so
        "give back what was asked, unmodified" is the safe floor here.
        """
        if doc_language != "en" or not text.strip():
            return text, "tier1"  # flan-t5-small has no meaningful Sinhala capability

        try:
            from . import local_llm
        except Exception as e:
            logger.warning(f"Simplification unavailable: {e}")
            return text, "tier1"

        try:
            candidate = local_llm.simplify(text)
        except Exception as e:
            logger.warning(f"Simplification generation failed: {e}")
            return text, "tier1"

        if not local_llm.is_valid_answer(candidate):
            logger.info("Simplified text failed validation, returning original.")
            return text, "tier1"

        if not local_llm.is_grounded(candidate, text, min_overlap_words=2):
            logger.info("Simplified text failed grounding check (looks fabricated), returning original.")
            return text, "tier1"

        return candidate, "tier2"
