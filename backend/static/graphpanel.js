// The student page's two new panels: the spatial-semantic graph drawn live while a document is processed (and kept,
// with the finger on it, once it is open), and the audio pointer: a pad the student slides a finger over, with a tone
// that follows the finger in stereo and a part spoken when the finger rests on it.
(function () {
  const $ = (id) => document.getElementById(id);
  if (!$("liveGraph") || !window.VidocxViz) return;

  // ---------------- the live graph ----------------
  const graph = new VidocxViz.LiveGraph($("liveGraph"), {
    onHover: (n) => { $("graphHud").innerHTML = `<b>${n.kind}</b> p${(n.page || 0) + 1}<br>${(n.label || "").replace(/[<&]/g, "")}`; },
  });
  let polling = null, watched = null;

  function chips(view) {
    const s = graph.stats();
    const stage = view.live ? `${view.stage} · page ${Math.min((view.narrated_pages || 0) + 1, view.page_count)} of ${view.page_count}` : "ready";
    $("graphChips").innerHTML = [
      `<span class="chip ${view.live ? "on" : ""}">${view.live ? "● live" : "◼ built"} <b>${stage}</b></span>`,
      `<span class="chip">nodes <b>${s.nodes}</b></span>`, `<span class="chip">narrated <b>${s.voiced}</b></span>`,
      `<span class="chip">neighbour links <b>${s.spatial}</b></span>`, `<span class="chip">meaning links <b>${s.meaning}</b></span>`,
      ...Object.entries(s.kinds).map(([k, v]) => `<span class="chip">${k} <b>${v}</b></span>`),
    ].join("");
    $("graphSummary").textContent = view.live ? "" :
      `Graph built: ${s.nodes} elements, ${s.spatial} neighbour links and ${s.meaning} meaning links across ${view.page_count} pages.`;
  }

  async function fetchGraph(docId) {
    const r = await fetch(`/api/v1/document/${encodeURIComponent(docId)}/graph`);
    if (!r.ok) return null;
    const view = await r.json();
    graph.set(view);
    chips(view);
    return view;
  }

  function stop() { if (polling) clearInterval(polling); polling = null; }

  window.vidocxGraphPanel = {
    // while a job runs: poll the live graph (404 until perception is done)
    watch(docId) {
      stop(); watched = docId;
      $("graphChips").innerHTML = `<span class="chip on">● live <b>reading the PDF</b></span>`;
      polling = setInterval(() => { if (watched === docId) fetchGraph(docId).catch(() => {}); }, 700);
    },
    async show(docId) { stop(); watched = docId; await fetchGraph(docId).catch(() => {}); },
    finger(audioIndex) { graph.focusAudioIndex(audioIndex); },
    fingerNode(nodeId) { graph.focusNodeId(nodeId); },
    stop,
  };

  // ---------------- the audio pointer ----------------
  const pad = $("pad"), dot = $("padDot");
  let pages = [], page = 0, under = null, dwell = null, audioCtx = null, osc = null, gain = null, pan = null, toneOn = true, playing = null;
  const COLOUR = { header: "#60a5fa", body: "#8ea0bd", figure: "#fbbf24", table: "#a3e635", equation: "#a78bfa" };
  const NAME = { header: "heading", body: "paragraph", figure: "picture", table: "table", equation: "equation" };
  const WAVE = { header: "square", body: "sine", figure: "triangle", table: "sawtooth", equation: "triangle" };
  pad.tabIndex = 0;

  function drawPad() {
    pad.querySelectorAll(".el").forEach((e) => e.remove());
    const els = (pages[page] && pages[page].elements) || [];
    els.forEach((el, i) => {
      const [x0, y0, x1, y1] = el.bbox;
      const d = document.createElement("div");
      d.className = "el"; d.dataset.i = i;
      d.style.cssText = `left:${x0 / 10}%;top:${y0 / 10}%;width:${Math.max(1, (x1 - x0) / 10)}%;height:${Math.max(1, (y1 - y0) / 10)}%;` +
        `color:${COLOUR[el.type] || "#8ea0bd"};border-color:currentColor;background:color-mix(in srgb, currentColor 18%, transparent)`;
      pad.appendChild(d);
    });
    $("padPage").textContent = pages.length ? `${page + 1} / ${pages.length}` : "–";
  }

  function tone(x, y, kind) {
    if (!toneOn) return;
    try {
      if (!audioCtx) {
        audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        gain = audioCtx.createGain(); gain.gain.value = 0;
        pan = audioCtx.createStereoPanner ? audioCtx.createStereoPanner() : null;
        if (pan) { gain.connect(pan); pan.connect(audioCtx.destination); } else gain.connect(audioCtx.destination);
      }
      if (!osc) { osc = audioCtx.createOscillator(); osc.connect(gain); osc.start(); }
      osc.type = WAVE[kind] || "sine";
      const t = audioCtx.currentTime;
      osc.frequency.setTargetAtTime(220 + (1 - y) * 660, t, 0.03);                // higher on the page, higher pitch
      if (pan) pan.pan.setTargetAtTime(Math.max(-1, Math.min(1, (x - 0.5) * 2)), t, 0.03);   // left to right
      gain.gain.setTargetAtTime(kind ? (kind === "body" ? 0.05 : 0.035) : 0.012, t, 0.05);    // quieter in the margins
    } catch (e) { /* no audio on this device: the pad still says what is under the finger */ }
  }

  function silence() { if (gain && audioCtx) gain.gain.setTargetAtTime(0, audioCtx.currentTime, 0.05); }

  function speakElement(el) {
    if (playing) { playing.pause(); playing = null; }
    silence();
    if (window.speechSynthesis) window.speechSynthesis.cancel();
    $("padSaid").textContent = `${NAME[el.type] || el.type}: ${el.text}`;
    if (el.audio_url && typeof makeAudio === "function") {
      playing = makeAudio(el.audio_url);                 // the narration already rendered binaurally at this element's place
      playing.play().catch(() => {});
    } else if (window.speechSynthesis) {
      window.speechSynthesis.speak(new SpeechSynthesisUtterance(`${NAME[el.type] || ""}. ${el.text}`));
    }
    if (typeof logEvent === "function") logEvent("pointer_rest", { page, element_type: el.type, region: el.region });
    if (el.audio_url && typeof allElements !== "undefined") {
      const k = allElements.findIndex((a) => a.audioUrl === el.audio_url);
      if (k >= 0) graph.focusAudioIndex(k);
    }
  }

  function at(x, y) {
    const els = (pages[page] && pages[page].elements) || [];
    let best = null, area = Infinity;
    els.forEach((el, i) => {
      const [x0, y0, x1, y1] = el.bbox;
      if (x * 1000 >= x0 && x * 1000 <= x1 && y * 1000 >= y0 && y * 1000 <= y1) {
        const a = (x1 - x0) * (y1 - y0);
        if (a < area) { area = a; best = i; }
      }
    });
    return best;
  }

  function point(x, y) {
    x = Math.max(0, Math.min(1, x)); y = Math.max(0, Math.min(1, y));
    dot.style.display = "block"; dot.style.left = `${x * 100}%`; dot.style.top = `${y * 100}%`;
    const i = at(x, y), els = (pages[page] && pages[page].elements) || [];
    tone(x, y, i === null ? null : els[i].type);
    if (i !== under) {
      under = i;
      pad.querySelectorAll(".el").forEach((e) => e.classList.toggle("hit", Number(e.dataset.i) === i));
      $("padUnder").textContent = i === null ? "margin" : NAME[els[i].type] || els[i].type;
      clearTimeout(dwell);
      if (i !== null) dwell = setTimeout(() => speakElement(els[i]), 650);
    }
    pad.dataset.x = x; pad.dataset.y = y;
  }

  pad.addEventListener("pointerdown", (e) => { pad.setPointerCapture(e.pointerId); move(e); });
  pad.addEventListener("pointermove", (e) => { if (e.pointerType === "mouse" || e.buttons) move(e); });
  pad.addEventListener("pointerup", () => silence());
  pad.addEventListener("pointerleave", () => { silence(); clearTimeout(dwell); });
  function move(e) { const r = pad.getBoundingClientRect(); point((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height); }
  pad.addEventListener("keydown", (e) => {
    const step = 0.05, x = parseFloat(pad.dataset.x || 0.5), y = parseFloat(pad.dataset.y || 0.1);
    const d = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key];
    if (!d) return;
    e.preventDefault(); e.stopPropagation();
    point(x + d[0], y + d[1]);
  });
  pad.addEventListener("blur", silence);

  function turn(by) { if (!pages.length) return; page = Math.max(0, Math.min(pages.length - 1, page + by)); under = null; drawPad(); }
  $("padPrev").addEventListener("click", () => turn(-1));
  $("padNext").addEventListener("click", () => turn(1));
  $("padSound").addEventListener("click", () => {
    toneOn = !toneOn; if (!toneOn) silence();
    $("padSound").setAttribute("aria-pressed", String(toneOn));
    $("padSound").textContent = toneOn ? "Pointer tone on" : "Pointer tone off";
  });

  window.vidocxPointer = { setDocument(data) { pages = data.pages || []; page = 0; under = null; drawPad(); } };
})();
