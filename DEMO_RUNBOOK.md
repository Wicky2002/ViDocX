# ViDocX — Demo Runbook (Setup + Run + Neo4j + Demo Script)

Everything below assumes you're in the project root
`C:\Users\aDMIN\OneDrive\Documents\GitHub\ViDocX` unless a `cd` is shown.
Commands are PowerShell/Git-Bash compatible as written.

---

## 0. Absolute step-by-step, no assumptions

Do these in order. Don't skip ahead.

**Step 1 — Open a terminal in VS Code**
- At the very top of the VS Code window, click the word **Terminal** in the menu bar.
- Click **New Terminal** in the dropdown.
- A panel opens at the **bottom** of the VS Code window with a dark background — that's your terminal. All typed commands below go here.

**Step 2 — Start Docker Desktop**
- Click the Windows **Start** button (bottom-left of your screen), type `Docker Desktop`, click it to open.
- Wait 30-60 seconds. You can ignore/minimize whatever window pops up.
- Check it's ready: in the terminal, type `docker ps` and press Enter. If you see a table header (words like `CONTAINER ID`, `IMAGE`) with no red error text, it's ready. If you get an error, wait longer and try again.

**Step 3 — Start the Neo4j database**
- In the same terminal, type exactly:
  ```
  docker start vidocx-neo4j
  ```
- Press Enter. It should print `vidocx-neo4j` back at you.
- Wait about 30 seconds before continuing (it needs a moment to fully boot).

**Step 4 — Start the ViDocX server**
- In the same terminal, type:
  ```
  cd backend
  ```
  Press Enter.
- Then type:
  ```
  export USE_LLM_TIER=true
  ./venv/Scripts/python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
  ```
  Press Enter after each line. **`USE_LLM_TIER=true` is not optional for this demo** — without
  it, Tier 2 never runs, so body paragraphs narrate as plain verbatim text instead of the
  gist-by-default "semantic retina" behavior. The pipeline still works either way (that's the
  point of the fallback), but the panel won't see the actual gist feature without this set.
- Text will scroll for a bit. Wait until you see a line that says `Uvicorn running on http://127.0.0.1:8000`.
- **Do not close this terminal or press Ctrl+C.** Leave it running for the entire demo. Closing it stops the server.

**Step 5 — Open the ViDocX page**
- Open your web browser (Chrome/Edge/whatever you normally use).
- Click the address bar at the top, type `127.0.0.1:8000/demo`, press Enter.
- You should see the ViDocX page with a title and a button to upload a PDF.

**Step 6 (optional) — Open Neo4j Browser to show the graph**
- Open a **new tab** in the same browser (Ctrl+T).
- Click the address bar, type `localhost:7474`, press Enter.
- A "Connect to Neo4j" page appears with fields:
  - **Connect URL**: leave it as-is (should already say `bolt://localhost:7687`)
  - **Username**: type `neo4j`
  - **Password**: type `vidocx123`
- Click **Connect**.
- Once connected, there's a query box near the top of the page. Click into it, type:
  ```
  MATCH (n) RETURN n
  ```
  Press Enter (or click the blue play button next to the box).
- Colored circles connected by lines should appear — that's the graph.

You're now fully set up: server running in the VS Code terminal, ViDocX open in one browser tab, Neo4j Browser open in another. Go upload a PDF and try it.

**When you're done for the day**: click into the VS Code terminal running the server and press `Ctrl+C` to stop it. Neo4j is fine to leave running.

---

## 1. One-time prerequisites (already done on this machine, listed for completeness)

- Docker Desktop installed
- Python venv at `backend/venv` with all dependencies installed
- FFmpeg installed and on PATH (needed by `pydub` for audio rendering)
- `backend/.env` configured with:
  - `NEO4J_URI=bolt://localhost:7687`
  - `NEO4J_USER=neo4j`
  - `NEO4J_PASSWORD=vidocx123`

If setting up on a **different machine**, you'd additionally need to:
```bash
cd backend
python -m venv venv
./venv/Scripts/python.exe -m pip install -r ../requirements.txt
```
and create the Neo4j container fresh (see step 2b below) instead of starting an existing one.

**Tesseract OCR + language data** (needed for the scanned-page OCR fallback; not gitignored
because it's a large third-party binary, not project code):
```bash
winget install --id UB-Mannheim.TesseractOCR
mkdir backend/data/tessdata
cp "C:/Program Files/Tesseract-OCR/tessdata/eng.traineddata" backend/data/tessdata/
cp "C:/Program Files/Tesseract-OCR/tessdata/osd.traineddata" backend/data/tessdata/
curl -sL -o backend/data/tessdata/sin.traineddata "https://github.com/tesseract-ocr/tessdata/raw/main/sin.traineddata"
```
Everything else (ordinary digital PDFs, no scanned pages) works fine without this.

---

## 2. Every-time startup sequence

### 2a. Start Docker Desktop
Docker Desktop must be running before Neo4j can start. Launch it from the Start Menu and
wait for the whale icon in the system tray to stop animating (usually 30-90 seconds).

Check it's ready:
```bash
docker ps
```
If this returns a table header with no error, Docker is ready.

### 2b. Start the Neo4j container

**If the container already exists** (it does, on this machine — named `vidocx-neo4j`):
```bash
docker start vidocx-neo4j
```

**If it doesn't exist yet** (fresh machine/setup):
```bash
docker run --name vidocx-neo4j -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/vidocx123 -d neo4j
```

Either way, wait ~30-60 seconds for Neo4j to finish booting before starting the backend.
Check readiness:
```bash
docker logs vidocx-neo4j
```
Look for a line ending in `Started.` — that means it's ready to accept connections.

### 2c. Start the backend server
```bash
cd backend
export USE_LLM_TIER=true
./venv/Scripts/python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```
**`USE_LLM_TIER=true` is required to see the gist-by-default narration and semantic retina
behavior** — without it, Tier 2 never runs and paragraphs narrate verbatim instead. Check the
startup log for `Cognitive Engine initialized (Tier 1 + Tier 2 (validated, auto-fallback))`
(not `Tier 1 only`) to confirm it's actually on.

Leave this running in its own terminal window — it's your live server for the whole demo.

Wait for it to print `Uvicorn running on http://127.0.0.1:8000`, then verify in a **second**
terminal (or browser):
```bash
curl http://127.0.0.1:8000/
```
You should see `"neo4j_status":"Connected"` in the response. If it says `"Disconnected"`,
Neo4j either isn't running yet or the container/credentials don't match — re-check step 2b.

### 2d. Open the demo UI
Browser → **http://127.0.0.1:8000/demo/**

---

## 3. Viewing the knowledge graph in the Neo4j Browser UI

1. Browser → **http://localhost:7474**
2. It will ask you to connect:
   - Connection URL: `bolt://localhost:7687` (should be pre-filled)
   - Username: `neo4j`
   - Password: `vidocx123`
3. Click **Connect**.
4. In the query box at the top, run:
   ```cypher
   MATCH (n) RETURN n
   ```
   This draws every node currently in the graph as a visual node-and-edge diagram — you
   should see blue **Document** nodes connected by `CONTAINS` edges to **Concept** nodes
   (each Concept created automatically from a document's headers, or manually via the seed
   script below).

5. To see the structure more specifically (documents and their linked concepts only):
   ```cypher
   MATCH (d:Document)-[r:CONTAINS]->(c:Concept) RETURN d, r, c
   ```

6. To inspect one specific document's concepts as a table instead of a graph picture:
   ```cypher
   MATCH (d:Document {id: "your_doc_id_here"})-[:CONTAINS]->(c:Concept)
   RETURN c.name, c.definition
   ```
   (`your_doc_id_here` is the PDF's filename without the extension, spaces replaced with
   underscores — e.g. `smoke_test_v2.pdf` → `smoke_test_v2`.)

Keep this Neo4j Browser tab open in the background during the demo so you can flip to it
right after a figure/table description cites a concept, to show the panel *where* that
came from.

---

## 3b. Ready-made demo PDFs

Two realistic demo documents live in `backend/data/demo_pdfs/` (built via
`backend/scripts/build_demo_pdfs.py` — re-run that script if you want to regenerate them):

- **`english_academic_demo.pdf`** — a pure-English academic paper (skin lesion classification)
  with multiple headers, related/continuation body paragraphs, a ruled table, and a generated
  accuracy chart figure. Good default for the main walkthrough.
- **`sinhala_mixed_demo.pdf`** — English title/abstract followed by Sinhala section headers and
  body text, plus an English/numeric results table — the realistic Sri Lankan academic pattern.
  Use this to show `document_language: "si"` and Sinhala narration.
  **Caveat**: the Sinhala sentences are AI-drafted with moderate confidence — have a native
  speaker glance at them before the actual review if you can.

Scanned/image-only PDFs (no selectable text layer) are now handled too — OCR (English +
Sinhala) automatically kicks in when a page has no text layer. Requires Tesseract OCR
installed (`winget install UB-Mannheim.TesseractOCR` if setting up on a new machine); this
project bundles its own English+Sinhala language data in `backend/data/tessdata/` so no admin
rights are needed beyond installing the Tesseract binary itself.

## 4. Seeding the graph before the demo (recommended, not required)

Without seeding, a figure/table's "related concept" line only fires if a document header
happens to share vocabulary with the surrounding text (TF-IDF/exact-name matching against
whatever headers got auto-registered while processing). That usually works, but to
**guarantee** it fires live rather than leaving it to chance:

1. Pick your real demo PDF and write 2-3 genuine concepts from it into
   `backend/scripts/demo_concepts.json` (it currently has placeholder concepts for the
   synthetic test PDF — replace them with real ones from your actual document, e.g. terms
   from its headers/section titles).
2. Run:
   ```bash
   cd backend
   ./venv/Scripts/python.exe scripts/seed_demo_graph.py path\to\your_demo.pdf scripts/demo_concepts.json
   ```
   **Important**: the PDF path here must be the exact file you'll upload live — the script
   derives the same `doc_id` from the filename that `/process` will use later, so they have
   to match.
3. The script prints a verification list of what got seeded — confirm it looks right.

---

## 5. Demo script for tomorrow

1. **Before the panel arrives**: run the full startup sequence (section 2) and do one
   complete dry run yourself — upload the real PDF, confirm narration plays, confirm a
   figure/table cites a concept, ask a question, say "simplify this." This is the single
   best insurance against a surprise on the day.

2. **Live, in front of the panel**:
   - Open `/demo`, upload the real academic PDF (ideally with at least one figure and one
     ruled/gridded table).
   - Let it process, then narrate: point out a **header** read distinctly from **body**
     text, then a **figure/table** getting a generated description that cites a concept
     ("related to X, introduced earlier") — flip to the Neo4j Browser tab to show that
     concept node and where it came from.
   - Put on headphones (or ask the panel to) and click through a couple of elements at
     different positions on the page to demonstrate the binaural pan/level shift.
   - Click **"🎤 Record"**, ask a real question about the document out loud, show the
     transcription and the grounded answer read back.
   - Play a paragraph, then say **"simplify this"** into the same mic control — show that
     no separate button was needed, since that's the whole point (a blind user can't
     target a button next to invisible text).
   - If asked "is that really AI or hardcoded" — be ready to explain the heuristic
     classifier substitution for LayoutLMv3 (`STATUS.md` #2) and the fine-tuning
     hallucination finding (`STATUS.md` #14) plainly and confidently — these are evidence
     of real engineering, not things to hide.

3. **Backup plan**: if live network/Neo4j/mic has any hiccup, mention (or show) that the
   automated test suite passes in full:
   ```bash
   cd backend
   ./venv/Scripts/python.exe -m pytest tests/ -v
   ```
   47/47 passing is real, checkable evidence the pipeline works even if something
   environmental glitches live.

---

## 6. Shutting down afterward

```bash
# Stop the backend server: Ctrl+C in its terminal, or:
# (find and kill whatever is listening on port 8000)

# Stop Neo4j (optional -- fine to leave running, but if you want a clean stop):
docker stop vidocx-neo4j
```

---

## 7. Quick troubleshooting reference

| Symptom | Likely cause | Fix |
|---|---|---|
| `neo4j_status: "Disconnected"` at `http://127.0.0.1:8000/` | Neo4j container not running, or not finished booting yet | `docker start vidocx-neo4j`, wait 30-60s, restart the backend |
| Server fails to boot with a LayoutLMv3/network error | Should self-heal now (Day 3 fix) -- if it still hard-fails, check actual internet connectivity | `ping huggingface.co`; the classifier degrades gracefully, the rest of the app should still work |
| gTTS / audio generation fails | No internet, or the venue blocks the endpoint | Test `curl -I https://translate.google.com` beforehand; have a mobile hotspot as backup |
| Mic button doesn't work | Browser blocked microphone permission | Check the browser's address-bar permission icon; allow microphone for `127.0.0.1` |
| Port 8000 already in use | A previous server instance is still running | Find and stop it, or use a different `--port` and update the URL you open |
| `docker ps` errors with a pipe/connection error | Docker Desktop isn't running yet | Launch Docker Desktop from the Start Menu, wait for it to fully start |
