"""
Deterministic "semantic retina" framing classifier.

The retina doesn't relay raw photoreceptor signal to the brain -- it
pre-processes (contrast, edges, motion) into a compressed, meaningful
signal before transmission. This module is the narration pipeline's
equivalent: rather than transmitting each paragraph as raw, unprocessed
text, it derives a brief structural signal about the paragraph's
relationship to what came before -- a new topic, a continuation of the
previous paragraph, or related to a concept already introduced in this
document (via the knowledge graph). That signal drives a short, spatially
FIXED earcon + spoken cue (see spatial_audio.py's generate_earcon and
template_engine.py's FRAME_TEMPLATES) played immediately before the
paragraph's own content, which continues to play at ITS spatially-varying
position -- two channels, mirroring the retina's structural/coarse vs.
fine-detail parallel pathways.

Entirely deterministic: reuses the exact TF-IDF/exact-name matching
already validated in template_engine.py's best_matching_concept(), rather
than inventing new machinery. Cannot hallucinate -- it only ever picks
between three known labels.
"""
from sklearn.feature_extraction.text import TfidfVectorizer

from modules.artificial_retina.language_detection import tfidf_options
from sklearn.metrics.pairwise import cosine_similarity

from modules.cognitive_engine.template_engine import best_matching_concept

CONTINUATION_SIMILARITY_THRESHOLD = 0.15


def classify_frame(paragraph_text: str, previous_text: str, concepts: list, doc_language: str = "en") -> dict:
    """
    Returns {"frame_type": "new_topic" | "continuation" | "related_concept",
              "concept_name": str | None}.

    Checked in priority order: concept-relatedness first (a paragraph can
    both continue the previous one AND relate to an established concept --
    the concept link is the more informative signal to surface), then
    continuity with the immediately preceding paragraph, else new topic.
    """
    concept_name = best_matching_concept(paragraph_text, concepts, doc_language=doc_language)
    if concept_name:
        return {"frame_type": "related_concept", "concept_name": concept_name}

    if previous_text and previous_text.strip() and paragraph_text.strip():
        try:
            vectors = TfidfVectorizer(**tfidf_options(doc_language)).fit_transform([previous_text, paragraph_text])
            similarity = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
            if similarity >= CONTINUATION_SIMILARITY_THRESHOLD:
                return {"frame_type": "continuation", "concept_name": None}
        except ValueError:
            pass  # one of the two texts was only stopwords/too short -- no signal to match on

    return {"frame_type": "new_topic", "concept_name": None}
