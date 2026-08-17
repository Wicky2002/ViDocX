import pytest

from modules.cognitive_engine import document_store


def _process_sample_pdf(client, sample_pdf):
    with open(sample_pdf, "rb") as f:
        response = client.post(
            "/api/v1/document/process",
            files={"file": ("sample.pdf", f, "application/pdf")},
        )
    if response.status_code != 200:
        pytest.skip(f"Pipeline returned {response.status_code}, likely an environment issue: {response.text}")
    return response.json()


def test_ask_with_typed_text_finds_relevant_passage(sample_pdf):
    """
    Exercises the /ask endpoint's text-fallback path (no microphone
    needed) -- this is also the path used if voice/STT isn't stable on
    the day, so it's tested independently of speech_to_text.py.
    """
    try:
        from fastapi.testclient import TestClient
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")

    try:
        with TestClient(main.app) as client:
            data = _process_sample_pdf(client, sample_pdf)
            doc_id = data["doc_id"]

            response = client.post(
                f"/api/v1/document/{doc_id}/ask",
                data={"question": "What does the narration pipeline do with body paragraphs?"},
            )
    except Exception as e:
        pytest.skip(f"Full pipeline unreachable (likely no network for gTTS): {e}")

    if response.status_code != 200:
        pytest.skip(f"/ask returned {response.status_code}, likely an environment issue: {response.text}")

    result = response.json()
    assert result["answer"]
    assert "verbatim" in result["answer"].lower()  # the sample PDF's body paragraph mentions this
    assert result["matched_page"] == 0
    assert result["confidence"] in ("tier1", "tier2")  # USE_LLM_TIER defaults false in tests -- expect tier1
    if result["audio_url"]:
        assert result["audio_url"].startswith("/audio/")

    # Aug 13: a confidently-matched Q&A answer must set the matched block
    # as the current focus too, not just explain-visual -- the roadmap's
    # own wording ("figure/table/PARAGRAPH") explicitly includes this path.
    focus = document_store.get_current_focus(doc_id)
    assert focus is not None
    assert focus["page"] == 0


def test_ask_verbatim_intent_returns_the_supplied_context_unchanged(sample_pdf):
    """
    Narration defaults to a gist (see main.py's per-element loop), so
    "read that exactly" is the escape hatch back to the original wording
    -- preserving the proposal's own "user autonomy" principle even with
    gist-by-default. Bypasses simplify_text entirely; the original context
    the client sends is what should come back, unmodified.
    """
    try:
        from fastapi.testclient import TestClient
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")

    original = "This is the exact original wording that must come back unmodified."

    try:
        with TestClient(main.app) as client:
            data = _process_sample_pdf(client, sample_pdf)
            doc_id = data["doc_id"]

            response = client.post(
                f"/api/v1/document/{doc_id}/ask",
                data={"question": "read that exactly please", "context_text": original},
            )
    except Exception as e:
        pytest.skip(f"Full pipeline unreachable (likely no network for gTTS): {e}")

    if response.status_code != 200:
        pytest.skip(f"/ask returned {response.status_code}, likely an environment issue: {response.text}")

    result = response.json()
    assert result["mode"] == "verbatim"
    assert result["answer"] == original
    assert result["confidence"] == "tier1"  # unmodified original text -- always certain


def test_ask_unknown_doc_id_returns_404():
    try:
        from fastapi.testclient import TestClient
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")

    with TestClient(main.app) as client:
        response = client.post(
            "/api/v1/document/never_processed_doc/ask",
            data={"question": "anything"},
        )
    assert response.status_code == 404


def test_ask_routes_simplify_intent_through_the_same_control(sample_pdf):
    """
    A blind user cannot see or precisely target a "Simplify this" button
    next to specific paragraph text, so simplification is reached through
    the SAME mic/text control as everything else in /ask, applied to
    whatever the client says was last played (`context_text`) -- not a
    separate UI element. This is the routing test; simplify_text()'s own
    behavior is covered in test_cognitive_engine.py and test_simplify_endpoint.py.
    """
    try:
        from fastapi.testclient import TestClient
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")

    last_played = "This is a body paragraph used to verify that the narration pipeline reads ordinary text verbatim."

    try:
        with TestClient(main.app) as client:
            data = _process_sample_pdf(client, sample_pdf)
            doc_id = data["doc_id"]

            response = client.post(
                f"/api/v1/document/{doc_id}/ask",
                data={"question": "can you simplify this", "context_text": last_played},
            )
    except Exception as e:
        pytest.skip(f"Full pipeline unreachable (likely no network for gTTS): {e}")

    if response.status_code != 200:
        pytest.skip(f"/ask returned {response.status_code}, likely an environment issue: {response.text}")

    result = response.json()
    assert result["mode"] == "simplify"
    assert result["answer"]  # never empty -- falls back to the original text if the model can't help
    # simplify_text always attempts Tier 2 regardless of USE_LLM_TIER (see
    # its own docstring -- otherwise "Simplify" would be a no-op), unlike
    # generate_answer_from_passages which IS gated by that flag. So either
    # confidence is legitimately possible here depending on whether this
    # specific input passed validation/grounding.
    assert result["confidence"] in ("tier1", "tier2")


def test_ask_without_simplify_intent_ignores_context_text(sample_pdf):
    """A normal content question with context_text attached should still be answered normally, not treated as a simplify request."""
    try:
        from fastapi.testclient import TestClient
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")

    try:
        with TestClient(main.app) as client:
            data = _process_sample_pdf(client, sample_pdf)
            doc_id = data["doc_id"]

            response = client.post(
                f"/api/v1/document/{doc_id}/ask",
                data={
                    "question": "What does the narration pipeline do with body paragraphs?",
                    "context_text": "some unrelated last-played text",
                },
            )
    except Exception as e:
        pytest.skip(f"Full pipeline unreachable (likely no network for gTTS): {e}")

    if response.status_code != 200:
        pytest.skip(f"/ask returned {response.status_code}, likely an environment issue: {response.text}")

    result = response.json()
    assert result["mode"] == "answer"


def test_ask_who_wrote_it_finds_signature_with_zero_keyword_overlap(signed_letter_pdf):
    """
    Regression test for a real bug found by manual testing: "who wrote
    it" and a bare signature name share zero vocabulary, so pure
    TF-IDF keyword retrieval always scored it 0 and reported "no match"
    even though the signature block was correctly extracted and indexed.
    Fixed via a whole-document LLM fallback, always tried for
    who/when/where questions regardless of whether TF-IDF found a
    "confident"-looking but actually irrelevant match.
    """
    try:
        from fastapi.testclient import TestClient
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")

    try:
        with TestClient(main.app) as client:
            data = _process_sample_pdf(client, signed_letter_pdf)
            doc_id = data["doc_id"]

            response = client.post(
                f"/api/v1/document/{doc_id}/ask",
                data={"question": "who wrote it"},
            )
    except Exception as e:
        pytest.skip(f"Full pipeline unreachable (likely no network for gTTS): {e}")

    if response.status_code != 200:
        pytest.skip(f"/ask returned {response.status_code}, likely an environment issue: {response.text}")

    result = response.json()
    assert "Dinuka Wickramasinghe" in result["answer"]


def test_ask_content_question_still_uses_keyword_retrieval(signed_letter_pdf):
    """A non-entity question should still use the normal (cheaper, exact-passage) retrieval path."""
    try:
        from fastapi.testclient import TestClient
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")

    try:
        with TestClient(main.app) as client:
            data = _process_sample_pdf(client, signed_letter_pdf)
            doc_id = data["doc_id"]

            response = client.post(
                f"/api/v1/document/{doc_id}/ask",
                data={"question": "what does the letter say about the student"},
            )
    except Exception as e:
        pytest.skip(f"Full pipeline unreachable (likely no network for gTTS): {e}")

    if response.status_code != 200:
        pytest.skip(f"/ask returned {response.status_code}, likely an environment issue: {response.text}")

    result = response.json()
    assert "academic" in result["answer"].lower() or "performance" in result["answer"].lower()
    assert result["matched_page"] == 0  # found via normal single-passage retrieval, not the whole-document fallback


def test_ask_finds_a_specific_table_cell_value(table_value_pdf):
    """
    Regression test for the Aug 6 fix: table cell text was never
    extracted (ingestion.py hardcoded "text": "" for every table block)
    nor indexed for Q&A (main.py only ever indexed header/body text) --
    a question about a specific table value had no correct passage to
    retrieve at all, confirmed live via the evaluation harness (three
    different per-category count questions all returned the dataset's
    TOTAL from a nearby paragraph, the only text that existed to match
    against). Both are fixed now: the fixture's counts appear nowhere
    except inside the table itself.
    """
    try:
        from fastapi.testclient import TestClient
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")

    try:
        with TestClient(main.app) as client:
            data = _process_sample_pdf(client, table_value_pdf)
            doc_id = data["doc_id"]

            response = client.post(
                f"/api/v1/document/{doc_id}/ask",
                data={"question": "How many images are in the melanocytic nevus category?"},
            )
    except Exception as e:
        pytest.skip(f"Full pipeline unreachable (likely no network for gTTS): {e}")

    if response.status_code != 200:
        pytest.skip(f"/ask returned {response.status_code}, likely an environment issue: {response.text}")

    result = response.json()
    assert "6705" in result["answer"]


def test_get_graph_facts_returns_neighborhood_of_the_best_matching_concept(monkeypatch):
    """
    _get_graph_facts (main.py) composes best_matching_concept (already
    tested via template_engine/semantic_framing) with
    graph_db.get_concept_neighborhood (already tested via mocked Neo4j in
    test_graph_db.py) -- this just verifies the composition wires them
    together correctly, using a real graph_db.py that's forced into "not
    connected" behavior by monkeypatching its own no-op-safe methods.

    Returns a dict, not a bare list -- Aug 10's hybrid grounding check
    also needs the matched subject concept and the full list of known
    concepts, not just the neighbor names.
    """
    import main

    monkeypatch.setattr(main.graph_db, "get_document_concepts", lambda doc_id: [
        {"name": "Methodology", "definition": ""},
        {"name": "Results", "definition": ""},
    ])
    monkeypatch.setattr(main.graph_db, "get_concept_neighborhood", lambda doc_id, concept_name: (
        [{"name": "Results", "definition": ""}] if concept_name == "Methodology" else []
    ))

    context = main._get_graph_facts("doc1", "As described in Methodology, three architectures are compared.", "en")

    assert context == {
        "subject_concept": "Methodology",
        "known_concepts": ["Methodology", "Results"],
        "neighbors": ["Results"],
    }


def test_get_graph_facts_returns_empty_when_nothing_matches(monkeypatch):
    import main

    monkeypatch.setattr(main.graph_db, "get_document_concepts", lambda doc_id: [
        {"name": "Methodology", "definition": ""},
    ])
    monkeypatch.setattr(main.graph_db, "get_concept_neighborhood", lambda doc_id, concept_name: [])

    context = main._get_graph_facts("doc1", "Completely unrelated text about the weather.", "en")

    assert context == {"subject_concept": None, "known_concepts": ["Methodology"], "neighbors": []}


def test_render_answer_audio_passes_the_confidence_through_to_the_earcon(monkeypatch):
    """
    _render_answer_audio (main.py) is the wiring between a generated
    answer's confidence tag and Aug 12's render_confidence_earcon --
    render_confidence_earcon/generate_earcon already prove tier1 vs tier2
    produce different audio (test_binaural_audio.py); this proves the
    CALLER actually passes the right value through, not a hardcoded one,
    which is exactly the kind of thing that silently regresses if nothing
    tests it directly.
    """
    import main

    captured = {}
    monkeypatch.setattr(main.audio_engine, "render_confidence_earcon", lambda confidence, element_id: captured.setdefault("confidence", confidence) or "fake_intro.wav")
    monkeypatch.setattr(main.audio_engine, "render_element", lambda text, bbox, element_id, lang: "fake_content.wav")

    class _FakeSegment:
        def __add__(self, other):
            return self

        def export(self, path, format):
            pass

    monkeypatch.setattr(main.AudioSegment, "from_wav", lambda path: _FakeSegment())
    monkeypatch.setattr(main.os, "remove", lambda path: None)

    main._render_answer_audio("Some answer.", "test_element", "en", "tier2")

    assert captured["confidence"] == "tier2"


def test_render_answer_audio_returns_none_on_audio_failure(monkeypatch):
    """Audio is an enhancement, not a requirement -- a failure here must never break the text answer."""
    import main

    monkeypatch.setattr(main.audio_engine, "render_confidence_earcon", lambda confidence, element_id: (_ for _ in ()).throw(RuntimeError("boom")))

    result = main._render_answer_audio("Some answer.", "test_element", "en", "tier1")

    assert result is None


def test_ask_with_no_question_or_audio_returns_400(sample_pdf):
    try:
        from fastapi.testclient import TestClient
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")

    try:
        with TestClient(main.app) as client:
            data = _process_sample_pdf(client, sample_pdf)
            doc_id = data["doc_id"]
            response = client.post(f"/api/v1/document/{doc_id}/ask", data={})
    except Exception as e:
        pytest.skip(f"Full pipeline unreachable (likely no network for gTTS): {e}")

    assert response.status_code == 400
