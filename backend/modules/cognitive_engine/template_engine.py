"""
Tier 1 Cognitive Engine: a deterministic, graph-aware description
generator for non-text document elements (figures/tables).

This is the default, always-available path -- it cannot hallucinate,
because its output is always one of a small set of validated sentence
templates. See local_llm.py for the optional Tier 2 enhancement layered
on top of this by engine.py.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

RELATION_SIMILARITY_THRESHOLD = 0.12

FIGURE_TEMPLATES = {
    "with_concept": "This is a figure related to '{concept}', a concept introduced earlier in this document.",
    "generic": "This is a figure. Refer to the surrounding text for context.",
}

TABLE_TEMPLATES = {
    "with_concept": "This is a table related to '{concept}'. Refer to the surrounding text for the specific values.",
    "generic": "This is a table. Refer to the surrounding text for the specific values.",
}


def _best_matching_concept(context_text: str, concepts: list):
    """Find the most relevant previously-seen concept for this element's surrounding text."""
    if not concepts or not context_text.strip():
        return None

    corpus = [context_text] + [f"{c['name']} {c['definition']}" for c in concepts]
    try:
        vectors = TfidfVectorizer(stop_words="english").fit_transform(corpus)
    except ValueError:
        # context_text was only stopwords/too short -- no signal to match on
        return None

    similarities = cosine_similarity(vectors[0:1], vectors[1:]).flatten()
    best_idx = int(similarities.argmax())
    if similarities[best_idx] >= RELATION_SIMILARITY_THRESHOLD:
        return concepts[best_idx]["name"]
    return None


def generate_description(element_type: str, context_text: str, concepts: list) -> str:
    """
    element_type: "figure" or "table"
    context_text: nearby body text, used to find a related concept
    concepts: [{"name", "definition"}, ...] already linked to this document
              in the knowledge graph (empty list if the graph is
              unavailable -- must still return a sensible description)
    """
    templates = TABLE_TEMPLATES if element_type == "table" else FIGURE_TEMPLATES
    concept_name = _best_matching_concept(context_text, concepts)

    if concept_name:
        return templates["with_concept"].format(concept=concept_name)
    return templates["generic"]
