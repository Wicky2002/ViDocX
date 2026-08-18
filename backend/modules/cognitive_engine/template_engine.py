"""
Tier 1 Cognitive Engine: a deterministic, graph-aware description
generator for non-text document elements (figures/tables).

This is the default, always-available path -- it cannot hallucinate,
because its output is always one of a small set of validated sentence
templates. See local_llm.py for the optional Tier 2 enhancement layered
on top of this by engine.py.
"""
import re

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

# Hand-translated -- not native-speaker-reviewed. Flag for a native Sinhala
# speaker to check before relying on these in the actual demo.
FIGURE_TEMPLATES_SI = {
    "with_concept": "මෙය '{concept}' ට සම්බන්ධ රූපයකි, එය මෙම ලේඛනයේ මීට පෙර හඳුන්වා දී ඇති සංකල්පයකි.",
    "generic": "මෙය රූපයකි. වැඩි විස්තර සඳහා අවට පෙළ බලන්න.",
}

TABLE_TEMPLATES_SI = {
    "with_concept": "මෙය '{concept}' ට සම්බන්ධ වගුවකි. නිශ්චිත අගයන් සඳහා අවට පෙළ බලන්න.",
    "generic": "මෙය වගුවකි. නිශ්චිත අගයන් සඳහා අවට පෙළ බලන්න.",
}

# Used by the /ask Q&A endpoint when document_store.find_relevant_block
# finds nothing relevant enough to answer from.
NO_MATCH_ANSWER = {
    "en": "I couldn't find anything in the document related to that question.",
    "si": "එම ප්‍රශ්නයට අදාළ කිසිවක් ලේඛනයේ සොයාගත නොහැකි විය.",
}

# Used by the /ask endpoint's spatial-deixis jump (Aug 18) when the
# requested region (e.g. "top left") has no registered blocks tagged with
# it -- distinct from NO_MATCH_ANSWER above, which is about a content
# question finding no relevant passage, not a place on the page having
# nothing narrated there.
SPATIAL_REGION_NO_MATCH_ANSWER = {
    "en": "I couldn't find anything narrated in that part of the document.",
    "si": "ලේඛනයේ එම කොටසේ කථනය කළ කිසිවක් සොයාගත නොහැකි විය.",
}

# "Semantic retina" structural framing cues (see artificial_retina/
# semantic_framing.py) -- spoken immediately before a paragraph's own
# content, at a fixed spatial position, alongside a distinct earcon tone
# (spatial_audio.py's generate_earcon). Deterministic, fixed set -- cannot
# hallucinate, same pattern as FIGURE_TEMPLATES/TABLE_TEMPLATES above.
FRAME_TEMPLATES = {
    "new_topic": "New topic.",
    "continuation": "Continuing.",
    "related_concept": "Related to {concept}.",
}

# Hand-translated -- not native-speaker-reviewed, same caveat as the
# figure/table Sinhala templates above.
FRAME_TEMPLATES_SI = {
    "new_topic": "අලුත් මාතෘකාවක්.",
    "continuation": "දිගටම.",
    "related_concept": "{concept} ට සම්බන්ධයි.",
}


def generate_frame_cue(frame_type: str, concept_name: str | None, doc_language: str = "en") -> str:
    """Renders a structural framing cue for the given frame classification (see semantic_framing.classify_frame)."""
    templates = FRAME_TEMPLATES_SI if doc_language == "si" else FRAME_TEMPLATES
    template = templates.get(frame_type, templates["new_topic"])
    if frame_type == "related_concept" and concept_name:
        return template.format(concept=concept_name)
    return template


def best_matching_concept(context_text: str, concepts: list, doc_language: str = "en"):
    """
    Find the most relevant previously-seen concept for this element's
    surrounding text. Public (no leading underscore) because
    semantic_framing.py's classify_frame() also reuses this exact logic
    for the "semantic retina" framing layer -- don't reimplement it there.

    Primary signal: does the concept's own name appear, verbatim and
    case-insensitive, in the surrounding text? This is checked first and
    deterministically, rather than relying only on TF-IDF cosine
    similarity -- a concept name that's a short phrase inside a much
    longer paragraph gets diluted by every other word in that paragraph,
    which was observed to keep a genuine, explicit mention (e.g. "...which
    discusses spatial audio.") just under the similarity threshold.

    Fallback: TF-IDF keyword-overlap similarity, for paraphrased mentions
    that don't literally repeat the concept's name.
    """
    if not concepts or not context_text.strip():
        return None

    for concept in concepts:
        name = concept["name"].strip()
        if name and re.search(rf"\b{re.escape(name)}\b", context_text, re.IGNORECASE):
            return concept["name"]

    corpus = [context_text] + [f"{c['name']} {c['definition']}" for c in concepts]
    # sklearn has no built-in Sinhala stopword list -- only filter for English,
    # rather than silently applying English stopwords to Sinhala text.
    stop_words = "english" if doc_language == "en" else None
    try:
        vectors = TfidfVectorizer(stop_words=stop_words).fit_transform(corpus)
    except ValueError:
        # context_text was only stopwords/too short -- no signal to match on
        return None

    similarities = cosine_similarity(vectors[0:1], vectors[1:]).flatten()
    best_idx = int(similarities.argmax())
    if similarities[best_idx] >= RELATION_SIMILARITY_THRESHOLD:
        return concepts[best_idx]["name"]
    return None


def generate_description(element_type: str, context_text: str, concepts: list, doc_language: str = "en") -> str:
    """
    element_type: "figure" or "table"
    context_text: nearby body text, used to find a related concept
    concepts: [{"name", "definition"}, ...] already linked to this document
              in the knowledge graph (empty list if the graph is
              unavailable -- must still return a sensible description)
    doc_language: "en" or "si" -- selects which template set is used. This
              narrates a Sinhala-authored document in Sinhala; it does not
              translate an English document into Sinhala or vice versa.
    """
    if doc_language == "si":
        templates = TABLE_TEMPLATES_SI if element_type == "table" else FIGURE_TEMPLATES_SI
    else:
        templates = TABLE_TEMPLATES if element_type == "table" else FIGURE_TEMPLATES

    concept_name = best_matching_concept(context_text, concepts, doc_language=doc_language)

    if concept_name:
        return templates["with_concept"].format(concept=concept_name)
    return templates["generic"]
