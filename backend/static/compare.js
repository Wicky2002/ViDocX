// The comparison view: one page as a linear screen reader, an AI summary and ViDocX give it, and the ViDocX steps
// in between (routes_compare.py). Everything shown is computed by the system for the chosen page; nothing is mocked.
(function () {
  const $ = (id) => document.getElementById(id);
  const live = (msg) => { $("live").textContent = msg; };
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  let data = null, step = "perceive", selected = null;

  const KIND_TAG = { heading: "H", paragraph: "P", figure: "F", table: "T", equation: "E", object: "O" };
  const RELATION_COLOUR = { caption: "#b7791f", refers_to: "#7c3aed", mentions: "#7c3aed", section: "#2b6cb0", link: "#0f9d8f", footnote: "#0f9d8f" };

  async function loadBooks() {
    const r = await fetch("/api/v1/library");
    const docs = (await r.json()).documents || [];
    $("book").innerHTML = docs.map((d) => `<option value="${esc(d.doc_id)}">${esc(d.filename || d.doc_id)}</option>`).join("");
    live(docs.length ? `${docs.length} processed books. Choose one and a page.` : "No processed books yet: upload one on the main page first.");
  }

  async function show(withSummary) {
    const doc = $("book").value;
    const page = Math.max(0, (parseInt($("page").value, 10) || 1) - 1);
    if (!doc) return;
    live(withSummary ? "Making the AI summary with the local model…" : "Reading the page…");
    const r = await fetch(`/api/v1/document/${encodeURIComponent(doc)}/compare?page=${page}${withSummary ? "&summary=1" : ""}`);
    const body = await r.json();
    if (!r.ok) { live((body.detail && body.detail.error) || "Could not read that page."); return; }
    data = body;
    $("page").max = data.page_count;
    selected = null;
    renderHeard();
    renderLoops();
    renderStage();
    $("heardCard").classList.remove("hidden");
    $("insideCard").classList.remove("hidden");
    live(`Page ${data.page + 1} of ${data.page_count}: ${data.vidocx.nodes.length} elements, ${data.vidocx.edges.length} relations.`);
  }

  const loops = {};
  function renderLoops() {
    [["linear", "loopLinear"], ["summary", "loopSummary"], ["teacher", "loopTeacher"], ["vidocx", "loopVidocx"],
     ["retina", "novRetina"], ["finger", "novFinger"], ["pointer", "novPointer"]].forEach(([kind, id]) => {
      if (loops[kind]) loops[kind].setData(data);
      else loops[kind] = new VidocxViz.ConditionLoop($(id), kind, data);
    });
  }

  // the 26 October study: one small chart per measure, from eval/results/study_26oct.json
  const MEASURES = [
    ["correct", "Questions right (of 4)", "higher is better", 4],
    ["layout_recon", "Layout rebuilt (0-3)", "higher is better", 3],
    ["task_time_s", "Time on the task (s)", "lower is better"],
    ["tlx_pct", "Workload, NASA-TLX (%)", "lower is better", 100],
    ["evening_correct", "Right again that evening", "higher is better", 4],
    ["dont_know", "“I don't know” answers", "lower is better"],
  ];
  async function loadStudy() {
    try {
      const r = await fetch("/api/v1/study/results");
      if (!r.ok) throw new Error();
      const study = await r.json();
      const byName = Object.fromEntries(study.metrics.map((m) => [m.metric, m]));
      $("charts").innerHTML = MEASURES.filter(([m]) => byName[m]).map(([m, title, better, max]) =>
        `<div class="vizbox">${VidocxViz.studyChart(byName[m], { title, better, max })}</div>`).join("");
      $("studyNote").textContent = `${study.participants} students, each tried all ${study.conditions.length} conditions on matched pages (within-subject, order counterbalanced). ` +
        "Bars are medians, the white line the interquartile range, the ring the mean; the p value is the Friedman test across the four conditions.";
    } catch (e) { $("studyNote").textContent = "The study results are not on this laptop."; }
  }
  loadStudy();
  new VidocxViz.NoveltyRadar($("novRadar"));

  function renderHeard() {
    $("linText").textContent = data.linear.text || "(no text on this page)";
    $("linMeta").textContent = `${data.linear.words} words, always in the same order`;
    const s = data.summary;
    $("sumText").textContent = s.available ? s.text : s.reason;
    $("sumMeta").textContent = s.available ? `${s.words} words, written by the model` : "not made yet";
    const v = data.vidocx;
    const moves = v.moves.map((m) => `Student: “${m.command}”\nViDocX: ${m.spoken}`).join("\n\n");
    $("vdText").textContent = `Overview (“what is on this page?”)\n${v.gist}\n\nSkim (“what stands out?”)\n${v.skim}\n\n${moves}`;
    $("vdMeta").textContent = `${v.words} words for overview and skim; the rest only when the student asks`;
  }

  // ---------- the page map ----------

  function centre(b) { return [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]; }

  function drawMap(opts = {}) {
    const nodes = data.vidocx.nodes;
    const maxSal = Math.max(...nodes.map((n) => n.salience), 0.01);
    let html = nodes.map((n, i) => {
      const [x0, y0, x1, y1] = n.bbox;
      const op = opts.salience ? (0.25 + 0.75 * n.salience / maxSal).toFixed(2) : 1;
      const rank = opts.salience ? `<span class="tag">#${data.vidocx.ranking.findIndex((r) => r.id === n.id) + 1}</span>` : `<span class="tag">${KIND_TAG[n.kind] || "?"}</span>`;
      return `<div class="box ${esc(n.kind)}${selected === n.id ? " selected" : ""}" tabindex="0" role="button" data-id="${esc(n.id)}"
        aria-label="${esc(n.kind)} at ${esc(n.region)}: ${esc(n.text.slice(0, 60))}"
        style="left:${x0 / 10}%;top:${y0 / 10}%;width:${Math.max(1.5, (x1 - x0) / 10)}%;height:${Math.max(1.5, (y1 - y0) / 10)}%;opacity:${op}">${rank}${esc(n.text.slice(0, 50))}</div>`;
    }).join("");
    if (opts.edges) {
      const byId = Object.fromEntries(nodes.map((n) => [n.id, n]));
      const lines = data.vidocx.edges.map((e) => {
        const a = byId[e.from], b = byId[e.to];
        if (!a || !b) return "";
        const [ax, ay] = centre(a.bbox), [bx, by] = centre(b.bbox);
        const meaning = !["up", "down", "left", "right"].includes(e.relation);
        if (!meaning && !["down", "right"].includes(e.relation)) return "";      // each neighbour pair once
        const colour = meaning ? (RELATION_COLOUR[e.relation] || "#7c3aed") : "#94a3b8";
        return `<line x1="${ax}" y1="${ay}" x2="${bx}" y2="${by}" stroke="${colour}" stroke-width="${meaning ? 6 : 4}" ${meaning ? 'stroke-dasharray="14 8"' : ""} marker-end="url(#arrow)"/>`;
      }).join("");
      html += `<svg viewBox="0 0 1000 1000" preserveAspectRatio="none" aria-hidden="true"><defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#475569"/></marker></defs>${lines}</svg>`;
    }
    $("map").innerHTML = html;
    $("map").querySelectorAll(".box").forEach((el) => {
      const pick = () => { selected = el.dataset.id; renderStage(); };
      el.addEventListener("click", pick);
      el.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); pick(); } });
    });
  }

  // ---------- the five steps ----------

  const STAGES = {
    perceive() {
      drawMap();
      const rows = data.vidocx.nodes.map((n) => `<tr><td>${esc(n.kind)}</td><td>${esc(n.region)}</td><td>${n.bbox.map(Math.round).join(", ")}</td>
        <td>${esc((n.original || "").slice(0, 70))}</td><td>${esc(n.text.slice(0, 70))}</td></tr>`).join("");
      return `<h3>1. Perceive: every element, its role and its place</h3>
        <p>The page is read as separate elements, each with a bounding box on a 1000 × 1000 board and a role (heading, paragraph, figure, table, equation), from the PDF itself, with OCR for scanned or legacy-font pages. A linear reader keeps only the order of the words; this keeps the layout. Long paragraphs are spoken as a short summary that must pass a check against the page’s own words, and a figure as a description built from what the picture reader confirmed; the original text is always available (“read it exactly”).</p>
        <table><thead><tr><th>Role</th><th>Region</th><th>Box (x0, y0, x1, y1)</th><th>On the page</th><th>What ViDocX will say</th></tr></thead><tbody>${rows}</tbody></table>`;
    },
    relate() {
      drawMap({ edges: true });
      const byId = Object.fromEntries(data.vidocx.nodes.map((n) => [n.id, n]));
      const label = (id) => `${byId[id] ? byId[id].kind : id} “${esc((byId[id] ? byId[id].text : "").slice(0, 30))}”`;
      const meaning = data.vidocx.edges.filter((e) => !["up", "down", "left", "right"].includes(e.relation));
      const geometry = data.vidocx.edges.filter((e) => ["down", "right"].includes(e.relation));
      const list = (es) => es.map((e) => `<li>${label(e.from)} → <b>${esc(e.relation === "down" ? "below it" : e.relation === "right" ? "to its right" : e.relation)}</b> → ${label(e.to)}</li>`).join("");
      return `<h3>2. Relate: the spatial-semantic graph</h3>
        <p>The elements become nodes of a graph. <b>Grey arrows</b> are neighbours computed from geometry (what is directly below or to the right, allowing for columns and overlap). <b>Dashed coloured arrows</b> are meaning links: a caption to its figure, a sentence that mentions “Figure 2” to the figure, a heading to its section, a link or a footnote. This graph is what the student’s finger moves over.</p>
        <p><b>Meaning links (${meaning.length})</b></p><ul>${list(meaning) || "<li class='muted'>none on this page</li>"}</ul>
        <p><b>Neighbours (${geometry.length})</b></p><ul>${list(geometry)}</ul>`;
    },
    prioritise() {
      drawMap({ salience: true });
      const w = data.vidocx.weights;
      const max = Math.max(...data.vidocx.ranking.map((r) => r.salience), 0.01);
      const byId = Object.fromEntries(data.vidocx.nodes.map((n) => [n.id, n]));
      const rows = data.vidocx.ranking.map((r, i) => `<tr><td>#${i + 1}</td><td>${esc(r.kind)}</td><td>${esc((byId[r.id].text || "").slice(0, 40))}</td>
        <td style="width:35%"><div class="bar" style="width:${(100 * r.salience / max).toFixed(0)}%"></div></td><td>${r.salience.toFixed(2)}</td></tr>`).join("");
      return `<h3>3. Prioritise: the artificial retina</h3>
        <p>An eye does not take in a page word by word: it sees the whole page coarsely, is drawn to large things, headings and pictures, and looks closely only where it is pointed. The retina gives every element a salience score from stated weights, and uses it to choose what the overview and the skim mention first. Faded boxes on the map matter less.</p>
        <p class="formula">salience = ${w.kind} × kind + ${w.size} × size + ${w.position} × position (top and left first)</p>
        <p class="muted">kind prior: ${Object.entries(w.kind_prior).map(([k, v]) => `${k} ${v}`).join(", ")}</p>
        <table><thead><tr><th>Rank</th><th>Role</th><th>Text</th><th>Salience</th><th></th></tr></thead><tbody>${rows}</tbody></table>`;
    },
    formulate() {
      drawMap();
      const v = data.vidocx;
      const node = selected ? v.nodes.find((n) => n.id === selected) : null;
      const moves = v.moves.map((m) => `<div class="said"><b>Student:</b> “${esc(m.command)}”<br><b>ViDocX:</b> ${esc(m.spoken)}</div>`).join("");
      return `<h3>4. Formulate: the words, chosen for where the finger is</h3>
        <p>Only now are words made, and only for what the student asks: an overview from the retina’s counts and regions, a skim of the most salient elements, or, when the finger moves, the element it lands on and what lies around it. Where things are, how many there are and what is next to what come from the graph’s geometry, not from a language model.</p>
        <div class="said"><b>Overview:</b> ${esc(v.gist)}</div>
        <div class="said"><b>Skim:</b> ${esc(v.skim)}</div>
        ${moves}
        <p><b>Click any box on the map</b> to see what ViDocX says with the finger on it (the element in full, its caption or link, and one short line for each neighbour).</p>
        ${node ? `<div class="said"><b>Finger on this ${esc(node.kind)}:</b> ${esc(node.fovea)}</div>` : ""}`;
    },
    place() {
      drawMap();
      const rows = data.vidocx.nodes.map((n) => `<tr><td>${esc(n.kind)}</td><td>${esc(n.text.slice(0, 32))}</td>
        <td style="width:38%"><div class="stereo" title="${n.azimuth_deg} degrees"><div class="dot" style="left:${(n.azimuth_deg + 90) / 180 * 100}%"></div></div></td>
        <td>${n.azimuth_deg > 0 ? n.azimuth_deg + "° right" : n.azimuth_deg < 0 ? -n.azimuth_deg + "° left" : "centre"}</td><td>${n.depth_db} dB</td></tr>`).join("");
      return `<h3>5. Place in sound: the words come from where the element is</h3>
        <p>The speech for each element is rendered binaurally: its horizontal position becomes a direction between 90° left and 90° right (interaural time and level differences and head shadow), and its height becomes depth, so things lower on the page sound further away. With headphones, the student hears the layout as well as the words.</p>
        <table><thead><tr><th>Role</th><th>Text</th><th>Left ←→ Right</th><th>Direction</th><th>Depth</th></tr></thead><tbody>${rows}</tbody></table>`;
    },
  };

  function renderStage() {
    if (!data) return;
    document.querySelectorAll("[role=tab]").forEach((t) => t.setAttribute("aria-selected", String(t.dataset.step === step)));
    $("panel").setAttribute("aria-labelledby", `tab-${step}`);
    $("explain").innerHTML = STAGES[step]();
  }

  document.querySelectorAll("[role=tab]").forEach((tab, i, tabs) => {
    tab.addEventListener("click", () => { step = tab.dataset.step; renderStage(); live(`Step ${i + 1}: ${tab.textContent.split("·")[1].trim()}`); });
    tab.addEventListener("keydown", (ev) => {
      if (ev.key !== "ArrowRight" && ev.key !== "ArrowLeft") return;
      const next = tabs[(i + (ev.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
      next.focus(); next.click();
    });
  });
  $("show").addEventListener("click", () => show(false));
  $("makeSummary").addEventListener("click", () => show(true));
  loadBooks().then(() => { if ($("book").value) show(false); });
})();
