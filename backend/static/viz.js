// ViDocX visualisations, drawn on <canvas> and animated in a loop. Everything drawn comes from what the system computed:
// the spatial-semantic graph (GET /api/v1/document/{id}/graph) and one page as each condition gives it
// (GET /api/v1/document/{id}/compare). Nothing is mocked; the teacher loop is marked as illustrative, because a
// teacher's own order cannot be computed.
(function () {
  const KIND_COLOUR = { heading: "#60a5fa", paragraph: "#8ea0bd", figure: "#fbbf24", table: "#a3e635", equation: "#a78bfa", object: "#fb923c" };
  const REL_COLOUR = { section: "#60a5fa", caption_of: "#fbbf24", refers_to: "#a78bfa", links_to: "#22d3ee", footnote: "#22d3ee",
                       contains: "#fb923c", below: "rgba(120,170,255,.22)", right_of: "rgba(120,170,255,.22)" };
  const SPATIAL = new Set(["below", "right_of", "down", "right", "up", "left"]);
  const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function fitCanvas(canvas) {
    const r = canvas.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(10, Math.round(r.width)), h = Math.max(10, Math.round(r.height));
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) { canvas.width = w * dpr; canvas.height = h * dpr; }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function glow(ctx, colour, blur) { ctx.shadowColor = colour; ctx.shadowBlur = blur; }
  function noGlow(ctx) { ctx.shadowBlur = 0; }
  function rrect(ctx, x, y, w, h, r) { ctx.beginPath(); ctx.roundRect ? ctx.roundRect(x, y, w, h, r) : ctx.rect(x, y, w, h); }
  function ease(t) { return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2; }

  // ===================================================================================================================
  // The live graph: pages laid out side by side, each node held near where it sits on its page (so the layout stays
  // the page's layout), springs along the edges, and pulses travelling the relations. New nodes are born with a ring;
  // nodes already narrated are filled and glowing, perceived-only nodes are hollow.
  // ===================================================================================================================
  class LiveGraph {
    constructor(canvas, opts = {}) {
      this.canvas = canvas; this.opts = opts;
      this.nodes = new Map(); this.edges = []; this.particles = []; this.pageCount = 0; this.stage = ""; this.focusId = null;
      this.narratedPages = 0; this.live = false; this.started = performance.now();
      this.onHover = opts.onHover || null; this.hover = null;
      canvas.addEventListener("pointermove", (e) => this._pointer(e));
      canvas.addEventListener("pointerleave", () => { this.hover = null; });
      const loop = (t) => { this._frame(t); this.raf = requestAnimationFrame(loop); };
      this.raf = requestAnimationFrame(loop);
    }

    set(view) {
      const now = performance.now();
      const keyOf = (n) => (view.live ? n.key : n.id);
      const seen = new Set();
      const idToKey = {};
      this.pageCount = Math.max(1, view.page_count || 1);
      this.stage = view.stage || (view.live ? "processing" : "ready");
      this.narratedPages = view.narrated_pages || 0;
      this.live = !!view.live;
      for (const n of view.nodes) {
        const k = keyOf(n);
        idToKey[n.id] = k;
        seen.add(k);
        const old = this.nodes.get(k);
        if (old) { Object.assign(old, { id: n.id, kind: n.kind, label: n.label, bbox: n.bbox, salience: n.salience, voiced: n.voiced,
                                        page: n.page, parent: n.parent, audio_index: n.audio_index });
                   if (n.voiced && !old.voicedAt) old.voicedAt = now; }
        else {
          const a = this._anchor(n);
          this.nodes.set(k, { ...n, x: a.x + (Math.random() - .5) * 30, y: a.y + (Math.random() - .5) * 30, vx: 0, vy: 0, born: now,
                              voicedAt: n.voiced ? now : 0 });
        }
      }
      for (const k of [...this.nodes.keys()]) if (!seen.has(k)) this.nodes.delete(k);
      const fresh = new Set(this.edges.map((e) => e.a + ">" + e.b + e.rel));
      this.edges = view.edges.map((e) => ({ a: idToKey[e.a], b: idToKey[e.b], rel: e.rel }))
        .filter((e) => this.nodes.has(e.a) && this.nodes.has(e.b))
        .map((e) => ({ ...e, born: fresh.has(e.a + ">" + e.b + e.rel) ? 0 : now }));
      this.idToKey = idToKey;
      this._layout();
    }

    focusAudioIndex(i) {
      for (const [k, n] of this.nodes) if (n.audio_index === i) { this.focusId = k; return; }
    }

    focusNodeId(id) { if (this.idToKey && this.idToKey[id]) this.focusId = this.idToKey[id]; }

    stats() {
      let voiced = 0; const kinds = {};
      for (const n of this.nodes.values()) { if (n.voiced) voiced++; kinds[n.kind] = (kinds[n.kind] || 0) + 1; }
      const meaning = this.edges.filter((e) => !SPATIAL.has(e.rel)).length;
      return { nodes: this.nodes.size, voiced, edges: this.edges.length, meaning, spatial: this.edges.length - meaning, kinds };
    }

    // ---------- layout: a grid of pages, a node held near its spot on its page ----------
    _layout() {
      const { w, h } = fitCanvas(this.canvas);
      const n = this.pageCount;
      const cols = Math.max(1, Math.min(n, Math.round(Math.sqrt(n * (w / h) / 1.414 * 1.1)) || 1));
      const rows = Math.ceil(n / cols);
      const pad = 18;
      const cellW = (w - pad) / cols, cellH = (h - pad - 14) / rows;
      const pw = Math.min(cellW - pad, (cellH - pad) / 1.414), ph = pw * 1.414;
      this.grid = { cols, rows, cellW, cellH, pw, ph, pad, w, h };
    }

    _page(p) {
      const g = this.grid;
      const c = p % g.cols, r = Math.floor(p / g.cols);
      const x = g.pad / 2 + c * g.cellW + (g.cellW - g.pw) / 2, y = 14 + g.pad / 2 + r * g.cellH + (g.cellH - g.ph) / 2;
      return { x, y, w: g.pw, h: g.ph };
    }

    _anchor(n) {
      if (!this.grid) this._layout();
      const P = this._page(n.page || 0);
      const b = n.bbox || [0, 0, 1000, 1000];
      return { x: P.x + ((b[0] + b[2]) / 2000) * P.w, y: P.y + ((b[1] + b[3]) / 2000) * P.h };
    }

    _radius(n) {
      const base = { heading: 4.2, figure: 5.2, table: 5, equation: 3.6, paragraph: 3, object: 2.4 }[n.kind] || 3;
      const s = Math.min(1, this.grid ? this.grid.pw / 220 : 1);
      return (base + 5 * (n.salience || 0)) * Math.max(.55, s);
    }

    _pointer(e) {
      const r = this.canvas.getBoundingClientRect();
      const x = e.clientX - r.left, y = e.clientY - r.top;
      let best = null, bd = 14 * 14;
      for (const n of this.nodes.values()) { const d = (n.x - x) ** 2 + (n.y - y) ** 2; if (d < bd) { bd = d; best = n; } }
      this.hover = best;
      if (best && this.onHover) this.onHover(best);
    }

    _frame(t) {
      const { ctx, w, h } = fitCanvas(this.canvas);
      if (!this.grid || this.grid.w !== w || this.grid.h !== h) this._layout();
      ctx.clearRect(0, 0, w, h);
      const now = performance.now();

      // pages: frames, numbers, and a scan line over the page being narrated
      const current = this.live ? Math.min(this.narratedPages, this.pageCount - 1) : -1;
      for (let p = 0; p < this.pageCount; p++) {
        const P = this._page(p);
        ctx.strokeStyle = p === current ? "rgba(34,211,238,.75)" : "rgba(120,170,255,.18)";
        ctx.lineWidth = p === current ? 1.6 : 1;
        if (p === current) glow(ctx, "#22d3ee", 14);
        rrect(ctx, P.x, P.y, P.w, P.h, 5); ctx.stroke(); noGlow(ctx);
        if (P.w > 40) { ctx.fillStyle = "rgba(147,163,189,.7)"; ctx.font = "10px Consolas, monospace"; ctx.fillText(`P${p + 1}`, P.x + 2, P.y - 4); }
        if (p === current && !reduced) {
          const sy = P.y + ((now / 1600) % 1) * P.h;
          const grad = ctx.createLinearGradient(0, sy - 18, 0, sy);
          grad.addColorStop(0, "rgba(34,211,238,0)"); grad.addColorStop(1, "rgba(34,211,238,.28)");
          ctx.fillStyle = grad; ctx.fillRect(P.x + 1, sy - 18, P.w - 2, 18);
        }
      }

      // physics: anchor springs, light repulsion within a page, edge springs
      const list = [...this.nodes.values()];
      if (!reduced || !this._settled) {
        const byPage = {};
        for (const n of list) (byPage[n.page] = byPage[n.page] || []).push(n);
        for (const n of list) {
          const a = this._anchor(n);
          n.vx += (a.x - n.x) * 0.035; n.vy += (a.y - n.y) * 0.035;
        }
        if (list.length < 1500) for (const ns of Object.values(byPage)) {
          for (let i = 0; i < ns.length; i++) for (let j = i + 1; j < ns.length; j++) {
            const A = ns[i], B = ns[j]; let dx = A.x - B.x, dy = A.y - B.y; const d2 = dx * dx + dy * dy + .01;
            const min = (this._radius(A) + this._radius(B) + 3) ** 2;
            if (d2 < min) { const f = (min - d2) / min * 0.6; const d = Math.sqrt(d2); dx /= d; dy /= d; A.vx += dx * f; A.vy += dy * f; B.vx -= dx * f; B.vy -= dy * f; }
          }
        }
        for (const n of list) {
          if (!reduced) { n.vx += Math.sin(now / 900 + n.x) * 0.012; n.vy += Math.cos(now / 1100 + n.y) * 0.012; }
          n.vx *= 0.82; n.vy *= 0.82; n.x += n.vx; n.y += n.vy;
        }
        this._settled = true;
      }

      // edges
      for (const e of this.edges) {
        const A = this.nodes.get(e.a), B = this.nodes.get(e.b);
        if (!A || !B) continue;
        const fade = e.born ? Math.min(1, (now - e.born) / 700) : 1;
        const spatial = SPATIAL.has(e.rel);
        ctx.globalAlpha = fade * (spatial ? 1 : 0.85);
        ctx.strokeStyle = REL_COLOUR[e.rel] || "#a78bfa";
        ctx.lineWidth = spatial ? 0.8 : 1.3;
        ctx.beginPath();
        if (spatial || A.page === B.page) { ctx.moveTo(A.x, A.y); ctx.lineTo(B.x, B.y); }
        else { const mx = (A.x + B.x) / 2, my = Math.min(A.y, B.y) - 40; ctx.moveTo(A.x, A.y); ctx.quadraticCurveTo(mx, my, B.x, B.y); }
        ctx.stroke();
      }
      ctx.globalAlpha = 1;

      // pulses along the relations, on a loop
      if (!reduced && this.edges.length) {
        const want = Math.min(160, 12 + this.edges.length / 3);
        while (this.particles.length < want) {
          const e = this.edges[Math.floor(Math.random() * this.edges.length)];
          this.particles.push({ e, t: 0, sp: 0.006 + Math.random() * 0.012 });
        }
        for (const p of this.particles) {
          p.t += p.sp;
          const A = this.nodes.get(p.e.a), B = this.nodes.get(p.e.b);
          if (!A || !B) { p.t = 2; continue; }
          let x, y;
          if (SPATIAL.has(p.e.rel) || A.page === B.page) { x = A.x + (B.x - A.x) * p.t; y = A.y + (B.y - A.y) * p.t; }
          else { const mx = (A.x + B.x) / 2, my = Math.min(A.y, B.y) - 40, u = 1 - p.t; x = u * u * A.x + 2 * u * p.t * mx + p.t * p.t * B.x; y = u * u * A.y + 2 * u * p.t * my + p.t * p.t * B.y; }
          const c = SPATIAL.has(p.e.rel) ? "#7dd3fc" : (REL_COLOUR[p.e.rel] || "#a78bfa");
          ctx.fillStyle = c; glow(ctx, c, 8);
          ctx.beginPath(); ctx.arc(x, y, SPATIAL.has(p.e.rel) ? 1.1 : 1.8, 0, 7); ctx.fill();
        }
        noGlow(ctx);
        this.particles = this.particles.filter((p) => p.t < 1);
      }

      // nodes
      for (const n of list) {
        const r = this._radius(n), c = KIND_COLOUR[n.kind] || "#8ea0bd";
        const age = (now - n.born) / 600, s = Math.min(1, age) * (1 + 0.04 * Math.sin(now / 500 + n.x));
        if (age < 1.6 && !reduced) { ctx.strokeStyle = c; ctx.globalAlpha = Math.max(0, 1 - age / 1.6); ctx.lineWidth = 1;
          ctx.beginPath(); ctx.arc(n.x, n.y, r + age * 14, 0, 7); ctx.stroke(); ctx.globalAlpha = 1; }
        if (n.voiced) {
          const flash = n.voicedAt && now - n.voicedAt < 900 ? 1 - (now - n.voicedAt) / 900 : 0;
          glow(ctx, c, 10 + 18 * flash); ctx.fillStyle = c;
          ctx.beginPath(); ctx.arc(n.x, n.y, r * s * (1 + flash * .6), 0, 7); ctx.fill(); noGlow(ctx);
        } else {
          ctx.strokeStyle = c; ctx.globalAlpha = .7; ctx.lineWidth = 1.2;
          ctx.beginPath(); ctx.arc(n.x, n.y, r * s, 0, 7); ctx.stroke(); ctx.globalAlpha = 1;
        }
      }

      // the finger
      const f = this.focusId && this.nodes.get(this.focusId);
      if (f) {
        const r = this._radius(f) + 7, a = now / 600;
        ctx.strokeStyle = "#fbbf24"; ctx.lineWidth = 2; glow(ctx, "#fbbf24", 12);
        for (let i = 0; i < 4; i++) { ctx.beginPath(); ctx.arc(f.x, f.y, r, a + i * Math.PI / 2, a + i * Math.PI / 2 + 0.9); ctx.stroke(); }
        ctx.beginPath(); ctx.arc(f.x, f.y, r + 6 + 4 * Math.sin(now / 300), 0, 7); ctx.globalAlpha = .35; ctx.stroke(); ctx.globalAlpha = 1; noGlow(ctx);
      }

      // hover label
      if (this.hover) {
        const n = this.hover, text = `${n.kind}: ${n.label || ""}`.slice(0, 60);
        ctx.font = "11px Consolas, monospace";
        const tw = ctx.measureText(text).width + 12;
        const x = Math.min(w - tw - 4, n.x + 10), y = Math.max(4, n.y - 26);
        ctx.fillStyle = "rgba(5,8,15,.92)"; ctx.strokeStyle = "rgba(34,211,238,.6)"; rrect(ctx, x, y, tw, 20, 5); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#e6edf7"; ctx.fillText(text, x + 6, y + 14);
      }
    }
  }

  // ===================================================================================================================
  // One page, four ways: a looping animation per condition, drawn over the page's real elements.
  // ===================================================================================================================
  const LOOP_MS = 10000;

  class ConditionLoop {
    constructor(canvas, kind, data) {
      this.canvas = canvas; this.kind = kind; this.data = data; this.t0 = performance.now();
      const loop = (t) => { this._frame(t); this.raf = requestAnimationFrame(loop); };
      this.raf = requestAnimationFrame(loop);
    }
    setData(data) { this.data = data; this.t0 = performance.now(); }
    stop() { cancelAnimationFrame(this.raf); }

    _frame(now) {
      const { ctx, w, h } = fitCanvas(this.canvas);
      ctx.clearRect(0, 0, w, h);
      if (!this.data) return;
      const v = this.data.vidocx;
      const t = reduced ? 0.999 : ((now - this.t0) % LOOP_MS) / LOOP_MS;
      // the page on the left, the output channel on the right
      const solo = ["retina", "finger", "pointer"].includes(this.kind);
      const ph = h - 16, pw = solo ? Math.min(ph / 1.414, w - 16) : Math.min(ph / 1.414, w * 0.48);
      const P = solo ? { x: (w - pw) / 2, y: 8, w: pw, h: pw * 1.414 } : { x: 8, y: 8, w: pw, h: pw * 1.414 };
      const O = { x: P.x + P.w + 14, y: 8, w: w - P.w - 30, h: ph };
      const box = (n) => ({ x: P.x + n.bbox[0] / 1000 * P.w, y: P.y + n.bbox[1] / 1000 * P.h,
                            w: Math.max(2, (n.bbox[2] - n.bbox[0]) / 1000 * P.w), h: Math.max(2, (n.bbox[3] - n.bbox[1]) / 1000 * P.h) });
      ctx.strokeStyle = "rgba(120,170,255,.35)"; ctx.lineWidth = 1; rrect(ctx, P.x, P.y, P.w, P.h, 4); ctx.stroke();
      this["_" + this.kind](ctx, t, now, v.nodes, box, P, O);
    }

    _drawBoxes(ctx, nodes, box, alphaOf) {
      for (const n of nodes) {
        const b = box(n), c = KIND_COLOUR[n.kind] || "#8ea0bd", a = alphaOf ? alphaOf(n) : .35;
        ctx.globalAlpha = a; ctx.fillStyle = c; ctx.fillRect(b.x, b.y, b.w, b.h);
        ctx.globalAlpha = Math.min(1, a + .25); ctx.strokeStyle = c; ctx.strokeRect(b.x + .5, b.y + .5, b.w - 1, b.h - 1);
      }
      ctx.globalAlpha = 1;
    }

    _readout(ctx, O, lines, y0) {
      ctx.font = "11px Consolas, monospace";
      lines.forEach(([k, val, colour], i) => {
        const y = (y0 ?? O.y + O.h - lines.length * 16) + i * 16;
        ctx.fillStyle = "#93a3bd"; ctx.fillText(k, O.x, y);
        ctx.fillStyle = colour || "#e6edf7"; ctx.fillText(val, O.x + Math.min(96, O.w * .52), y);
      });
    }

    _stereo(ctx, O, az, depth, colour, label) {
      // a listener seen from above: the arc is left to right, a source sits where its sound comes from
      const cx = O.x + O.w / 2, cy = O.y + 104, R = Math.min(O.w / 2 - 6, 62);
      ctx.strokeStyle = "rgba(120,170,255,.3)"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(cx, cy, R, Math.PI, 2 * Math.PI); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy); ctx.stroke();
      ctx.fillStyle = "#1e2a44"; ctx.strokeStyle = "#93a3bd"; ctx.beginPath(); ctx.arc(cx, cy, 8, 0, 7); ctx.fill(); ctx.stroke();
      ctx.fillStyle = "#93a3bd"; ctx.font = "9px Consolas, monospace"; ctx.fillText("L", cx - R - 2, cy + 12); ctx.fillText("R", cx + R - 4, cy + 12);
      if (az === null) {
        ctx.fillStyle = colour; glow(ctx, colour, 10); ctx.beginPath(); ctx.arc(cx, cy - 18, 4, 0, 7); ctx.fill(); noGlow(ctx);
        return;
      }
      const ang = (-90 + az) * Math.PI / 180, dist = R * (0.45 + 0.5 * (depth || 0));
      const sx = cx + Math.cos(ang) * dist, sy = cy + Math.sin(ang) * dist;
      ctx.fillStyle = colour; glow(ctx, colour, 14); ctx.beginPath(); ctx.arc(sx, sy, 5, 0, 7); ctx.fill(); noGlow(ctx);
      const ring = (performance.now() % 900) / 900;
      ctx.strokeStyle = colour; ctx.globalAlpha = 1 - ring; ctx.beginPath(); ctx.arc(sx, sy, 5 + ring * 16, 0, 7); ctx.stroke(); ctx.globalAlpha = 1;
    }

    // ---- 1. linear screen reader: one fixed path, every word, a picture is "Graphic" ----
    _linear(ctx, t, now, nodes, box, P, O) {
      const order = (this.data.linear.order || nodes.map((n) => n.id)).map((id) => nodes.find((n) => n.id === id)).filter(Boolean);
      const words = order.map((n) => n.kind === "figure" ? 1 : Math.max(2, (n.original || n.text || "").split(/\s+/).length));
      const total = words.reduce((a, b) => a + b, 0) || 1;
      let acc = 0, cur = order.length - 1, local = 1;
      for (let i = 0; i < order.length; i++) { const s = acc / total, e = (acc + words[i]) / total; if (t < e) { cur = i; local = (t - s) / (e - s); break; } acc += words[i]; }
      this._drawBoxes(ctx, order, box, (n) => order.indexOf(n) < cur ? .28 : order.indexOf(n) === cur ? .6 : .1);
      const n = order[cur];
      if (n) {
        const b = box(n);
        if (n.kind === "figure") { ctx.fillStyle = "#fb7185"; ctx.font = "bold 14px Segoe UI Emoji, sans-serif"; ctx.fillText("✖", b.x + b.w / 2 - 6, b.y + b.h / 2 + 5); }
        else { ctx.fillStyle = "#e6edf7"; glow(ctx, "#22d3ee", 8); ctx.fillRect(b.x + b.w * local - 1, b.y, 2, b.h); noGlow(ctx); }
        // the reading path so far
        ctx.strokeStyle = "rgba(251,113,133,.55)"; ctx.setLineDash([3, 3]); ctx.beginPath();
        order.slice(0, cur + 1).forEach((m, i) => { const c = box(m); const x = c.x + 4, y = c.y + 4; i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
        ctx.stroke(); ctx.setLineDash([]);
      }
      // the output: one long tape of words, in one order
      let x = O.x; const bw = O.w;
      order.forEach((m, i) => {
        const wpx = words[i] / total * bw;
        ctx.fillStyle = KIND_COLOUR[m.kind] || "#8ea0bd"; ctx.globalAlpha = i < cur ? .8 : i === cur ? 1 : .15;
        ctx.fillRect(x, O.y + 18, Math.max(1, wpx - 1), 10); x += wpx;
      });
      ctx.globalAlpha = 1;
      this._stereo(ctx, O, null, 0, "#8ea0bd");
      this._meters(ctx, O, [0, 0, 0, 1], t);
    }

    // ---- 2. AI summary: everything poured into one paraphrase; what survives is measured ----
    _summary(ctx, t, now, nodes, box, P, O) {
      const s = this.data.summary, cov = s.coverage || {};
      const phase = Math.min(1, t / 0.55);
      this._drawBoxes(ctx, nodes, box, (n) => s.available ? (.12 + .5 * (1 - phase) + phase * .55 * (cov[n.id] || 0)) : .3);
      const funnel = { x: O.x + O.w / 2, y: O.y + 40 };
      if (!reduced && t < 0.7) for (const n of nodes) {
        const b = box(n), k = s.available ? (cov[n.id] || 0) : .5, count = Math.round(1 + 5 * k);
        for (let i = 0; i < count; i++) {
          const u = ((t * 2.2 + i / count + b.x * .01) % 1);
          const x = b.x + b.w / 2 + (funnel.x - b.x - b.w / 2) * ease(u), y = b.y + b.h / 2 + (funnel.y - b.y - b.h / 2) * ease(u);
          ctx.fillStyle = KIND_COLOUR[n.kind]; ctx.globalAlpha = .8; ctx.beginPath(); ctx.arc(x, y, 1.6, 0, 7); ctx.fill();
        }
      }
      ctx.globalAlpha = 1;
      ctx.fillStyle = "#a78bfa"; glow(ctx, "#a78bfa", 16); ctx.beginPath();
      ctx.moveTo(funnel.x - 22, funnel.y - 16); ctx.lineTo(funnel.x + 22, funnel.y - 16); ctx.lineTo(funnel.x + 6, funnel.y + 6); ctx.lineTo(funnel.x - 6, funnel.y + 6);
      ctx.closePath(); ctx.fill(); noGlow(ctx);
      const grow = Math.max(0, Math.min(1, (t - .45) / .3));
      ctx.fillStyle = "#a78bfa"; ctx.globalAlpha = .85; ctx.fillRect(funnel.x - O.w * .4 * grow, funnel.y + 14, O.w * .8 * grow, 8); ctx.globalAlpha = 1;
      // a picture the summary never mentions is lost
      if (s.available && t > .55) for (const n of nodes) if (n.kind === "figure" && !(cov[n.id] > 0)) {
        const b = box(n); ctx.strokeStyle = "#fb7185"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(b.x, b.y); ctx.lineTo(b.x + b.w, b.y + b.h);
        ctx.moveTo(b.x + b.w, b.y); ctx.lineTo(b.x, b.y + b.h); ctx.stroke(); ctx.lineWidth = 1;
      }
      const kept = Object.values(cov), mean = kept.length ? Math.round(100 * kept.reduce((a, b) => a + b, 0) / kept.length) : null;
      this._stereo(ctx, O, null, 0, "#a78bfa");
      this._meters(ctx, O, [0, 0.5, 0, 0], t);
    }

    // ---- 3. a teacher reading aloud: illustrative, because each teacher chooses their own order ----
    _teacher(ctx, t, now, nodes, box, P, O) {
      const order = [...nodes.filter((n) => n.kind === "heading"), ...nodes.filter((n) => n.kind === "figure" || n.kind === "table"),
                     ...nodes.filter((n) => !["heading", "figure", "table"].includes(n.kind))];
      const cur = Math.min(order.length - 1, Math.floor(t * order.length));
      this._drawBoxes(ctx, nodes, box, (n) => order.indexOf(n) < cur ? .3 : order.indexOf(n) === cur ? .65 : .1);
      const hx = O.x + O.w - 22, hy = O.y + 34;
      ctx.fillStyle = "#34d399"; glow(ctx, "#34d399", 10);
      ctx.beginPath(); ctx.arc(hx, hy - 8, 6, 0, 7); ctx.fill(); ctx.fillRect(hx - 5, hy, 10, 14); noGlow(ctx);
      const n = order[cur];
      if (n) {
        const b = box(n); const wob = Math.sin(now / 200) * 2;
        ctx.strokeStyle = "rgba(52,211,153,.6)"; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(hx - 6, hy + 2); ctx.lineTo(b.x + b.w / 2, b.y + b.h / 2 + wob); ctx.stroke(); ctx.setLineDash([]);
      }
      ctx.fillStyle = "#fbbf24"; ctx.font = "10px Consolas, monospace"; ctx.fillText("≈ example", O.x, O.y + 10);
      this._stereo(ctx, O, null, 0, "#34d399");
      this._meters(ctx, O, [0.5, 1, 0.5, 0.5], t);
    }

    // ---- 4. ViDocX: the retina's scanpath, then the finger moving along the graph, each part sounding from its place ----
    _vidocx(ctx, t, now, nodes, box, P, O) {
      const v = this.data.vidocx, byId = Object.fromEntries(nodes.map((n) => [n.id, n]));
      const ranking = v.ranking.map((r) => byId[r.id]).filter(Boolean);
      const maxSal = Math.max(...nodes.map((n) => n.salience), .01);
      // spatial edges on the page
      ctx.lineWidth = 1;
      for (const e of v.edges) {
        const a = byId[e.from], b = byId[e.to]; if (!a || !b) continue;
        if (["up", "left"].includes(e.relation)) continue;
        const A = box(a), B = box(b);
        ctx.strokeStyle = SPATIAL.has(e.relation) ? "rgba(125,211,252,.35)" : (REL_COLOUR[e.relation] || "#a78bfa");
        ctx.beginPath(); ctx.moveTo(A.x + A.w / 2, A.y + A.h / 2); ctx.lineTo(B.x + B.w / 2, B.y + B.h / 2); ctx.stroke();
      }
      let focus = null, label = "";
      if (t < 0.4) {
        // the artificial retina: the whole page coarsely, then the salient things first
        const k = Math.min(ranking.length - 1, Math.floor(t / 0.4 * Math.min(ranking.length, 5)));
        this._drawBoxes(ctx, nodes, box, (n) => .1 + .5 * n.salience / maxSal);
        ctx.strokeStyle = "rgba(251,191,36,.8)"; ctx.beginPath();
        ranking.slice(0, k + 1).forEach((n, i) => { const b = box(n); const x = b.x + b.w / 2, y = b.y + b.h / 2; i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
        ctx.stroke();
        focus = ranking[k]; label = "RETINA  salience scanpath";
      } else {
        // the artificial finger: hops along the graph's neighbour edges, as the student asks
        this._drawBoxes(ctx, nodes, box, () => .22);
        if (!this.walk || this.walkFor !== this.data) this._makeWalk(v, byId);
        const k = Math.min(this.walk.length - 1, Math.floor((t - 0.4) / 0.6 * this.walk.length));
        focus = this.walk[k].node; label = `FINGER  “${this.walk[k].say}”`;
        for (let i = 1; i <= k; i++) {
          const A = box(this.walk[i - 1].node), B = box(this.walk[i].node);
          ctx.strokeStyle = "#fbbf24"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(A.x + A.w / 2, A.y + A.h / 2); ctx.lineTo(B.x + B.w / 2, B.y + B.h / 2); ctx.stroke();
        }
        ctx.lineWidth = 1;
      }
      if (focus) {
        const b = box(focus), c = KIND_COLOUR[focus.kind];
        glow(ctx, c, 16); ctx.strokeStyle = c; ctx.lineWidth = 2; ctx.strokeRect(b.x - 2, b.y - 2, b.w + 4, b.h + 4); ctx.lineWidth = 1; noGlow(ctx);
        const r = (now % 1000) / 1000;
        ctx.strokeStyle = "#fbbf24"; ctx.globalAlpha = 1 - r; ctx.beginPath(); ctx.arc(b.x + b.w / 2, b.y + b.h / 2, 4 + r * 22, 0, 7); ctx.stroke(); ctx.globalAlpha = 1;
      }
      this._stereo(ctx, O, focus ? focus.azimuth_deg : 0, focus ? Math.min(1, -focus.depth_db / 15) : 0, focus ? KIND_COLOUR[focus.kind] : "#22d3ee");
      this._meters(ctx, O, [1, 1, 1, 1], t);
    }

    // four gauges under the output: 📍 where things are · 🖼 pictures · ↪ jump on demand · ≡ faithful to the page
    _meters(ctx, O, vals, t) {
      const icons = ["📍", "🖼", "↪", "≡"], n = vals.length, gw = O.w / n, y = O.y + O.h - 46;
      vals.forEach((v, i) => {
        const x = O.x + i * gw + 4, w = gw - 8, hgt = 30;
        ctx.strokeStyle = "rgba(120,170,255,.3)"; rrect(ctx, x, y, w, hgt, 4); ctx.stroke();
        const fill = v * Math.min(1, (t * 4) % 1.25);
        const c = v >= 1 ? "#a3e635" : v > 0 ? "#fbbf24" : "#fb7185";
        if (v > 0) { ctx.fillStyle = c; ctx.globalAlpha = .75; glow(ctx, c, 8); rrect(ctx, x + 2, y + 2 + (hgt - 4) * (1 - fill), w - 4, (hgt - 4) * fill, 3); ctx.fill(); noGlow(ctx); ctx.globalAlpha = 1; }
        else { ctx.strokeStyle = c; ctx.beginPath(); ctx.moveTo(x + 5, y + 5); ctx.lineTo(x + w - 5, y + hgt - 5); ctx.moveTo(x + w - 5, y + 5); ctx.lineTo(x + 5, y + hgt - 5); ctx.stroke(); }
        ctx.font = "13px Segoe UI Emoji, sans-serif"; ctx.fillStyle = "#e6edf7"; ctx.textAlign = "center"; ctx.fillText(icons[i], x + w / 2, y + hgt + 15); ctx.textAlign = "left";
      });
    }

    // ---- the three novelties, each on its own: retina, finger, pointer ----
    _retina(ctx, t, now, nodes, box, P) {
      const ranking = this.data.vidocx.ranking.map((r) => nodes.find((n) => n.id === r.id)).filter(Boolean);
      const maxSal = Math.max(...nodes.map((n) => n.salience), .01);
      // coarse first: the whole page blurred, then the salient parts sharpen in rank order
      const shown = Math.min(ranking.length, 6), k = Math.min(shown - 1, Math.floor(t * (shown + 2)) - 1);
      this._drawBoxes(ctx, nodes, box, (n) => { const r = ranking.indexOf(n); return r <= k ? .2 + .65 * n.salience / maxSal : .06; });
      const sweep = (t * 3) % 1;
      const g = ctx.createRadialGradient(P.x + P.w / 2, P.y + P.h / 2, 0, P.x + P.w / 2, P.y + P.h / 2, P.h * .8);
      g.addColorStop(Math.max(0, sweep - .05), "rgba(34,211,238,0)"); g.addColorStop(sweep, "rgba(34,211,238,.18)"); g.addColorStop(Math.min(1, sweep + .02), "rgba(34,211,238,0)");
      ctx.fillStyle = g; ctx.fillRect(P.x, P.y, P.w, P.h);
      ctx.strokeStyle = "#fbbf24"; ctx.lineWidth = 1.5; ctx.beginPath();
      ranking.slice(0, Math.max(0, k + 1)).forEach((n, i) => { const b = box(n); const x = b.x + b.w / 2, y = b.y + b.h / 2; i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.stroke(); ctx.lineWidth = 1;
      ranking.slice(0, Math.max(0, k + 1)).forEach((n, i) => {
        const b = box(n), x = b.x + b.w / 2, y = b.y + b.h / 2;
        ctx.fillStyle = "#05080f"; ctx.strokeStyle = "#fbbf24"; ctx.beginPath(); ctx.arc(x, y, 8, 0, 7); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#fbbf24"; ctx.font = "bold 9px Consolas, monospace"; ctx.textAlign = "center"; ctx.fillText(String(i + 1), x, y + 3); ctx.textAlign = "left";
      });
    }

    _finger(ctx, t, now, nodes, box, P) {
      const v = this.data.vidocx, byId = Object.fromEntries(nodes.map((n) => [n.id, n]));
      for (const e of v.edges) {
        const a = byId[e.from], b = byId[e.to]; if (!a || !b || ["up", "left"].includes(e.relation)) continue;
        const A = box(a), B = box(b);
        ctx.strokeStyle = SPATIAL.has(e.relation) ? "rgba(125,211,252,.4)" : (REL_COLOUR[e.relation] || "#a78bfa");
        ctx.beginPath(); ctx.moveTo(A.x + A.w / 2, A.y + A.h / 2); ctx.lineTo(B.x + B.w / 2, B.y + B.h / 2); ctx.stroke();
      }
      this._drawBoxes(ctx, nodes, box, () => .18);
      if (!this.walk || this.walkFor !== this.data) this._makeWalk(v, byId);
      const pos = t * (this.walk.length - 1), k = Math.floor(pos), u = ease(pos - k);
      const A = box(this.walk[k].node), B = box(this.walk[Math.min(k + 1, this.walk.length - 1)].node);
      const x = A.x + A.w / 2 + (B.x + B.w / 2 - A.x - A.w / 2) * u, y = A.y + A.h / 2 + (B.y + B.h / 2 - A.y - A.h / 2) * u;
      for (let i = 1; i <= k; i++) {
        const a = box(this.walk[i - 1].node), b = box(this.walk[i].node);
        ctx.strokeStyle = "#fbbf24"; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(a.x + a.w / 2, a.y + a.h / 2); ctx.lineTo(b.x + b.w / 2, b.y + b.h / 2); ctx.stroke();
      }
      ctx.lineWidth = 1;
      const on = box(this.walk[Math.round(pos)].node);
      glow(ctx, "#fbbf24", 18); ctx.strokeStyle = "#fbbf24"; ctx.lineWidth = 2; ctx.strokeRect(on.x - 2, on.y - 2, on.w + 4, on.h + 4); noGlow(ctx); ctx.lineWidth = 1;
      ctx.font = "22px Segoe UI Emoji, sans-serif"; ctx.fillText("☝", x - 8, y + 10);
    }

    _pointer(ctx, t, now, nodes, box, P) {
      // a finger tracing a slow loop over the page; the tone follows it: left-right is stereo, height is pitch
      const fx = P.x + P.w * (0.5 + 0.38 * Math.sin(t * Math.PI * 2)), fy = P.y + P.h * (0.5 + 0.4 * Math.sin(t * Math.PI * 4 + 1));
      const hit = nodes.filter((n) => { const b = box(n); return fx >= b.x && fx <= b.x + b.w && fy >= b.y && fy <= b.y + b.h; })
        .sort((a, b) => (a.bbox[2] - a.bbox[0]) * (a.bbox[3] - a.bbox[1]) - (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1]))[0];
      this._drawBoxes(ctx, nodes, box, (n) => n === hit ? .75 : .15);
      if (!this.trail) this.trail = [];
      this.trail.push([fx, fy]); if (this.trail.length > 40) this.trail.shift();
      ctx.strokeStyle = "rgba(251,191,36,.45)"; ctx.beginPath(); this.trail.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke();
      const c = hit ? KIND_COLOUR[hit.kind] : "#93a3bd";
      glow(ctx, c, 16); ctx.fillStyle = c; ctx.beginPath(); ctx.arc(fx, fy, 6, 0, 7); ctx.fill(); noGlow(ctx);
      // the tone: its wave drawn under the page, panned and pitched by where the finger is
      const pan = (fx - P.x) / P.w, pitch = 1 - (fy - P.y) / P.h, wy = P.y + P.h - 26;
      ctx.fillStyle = "rgba(5,8,15,.8)"; ctx.fillRect(P.x + 2, wy - 18, P.w - 4, 40);
      ctx.strokeStyle = c; ctx.lineWidth = 1.6; ctx.beginPath();
      for (let i = 0; i <= 120; i++) {
        const x = P.x + 6 + (P.w - 12) * i / 120, amp = hit ? 12 : 4;
        const y = wy + Math.sin(i * (0.18 + pitch * 0.5) - now / 80) * amp * (0.35 + 0.65 * (1 - Math.abs(i / 120 - pan)));
        i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      }
      ctx.stroke(); ctx.lineWidth = 1;
      ctx.font = "10px Consolas, monospace"; ctx.fillStyle = "#93a3bd"; ctx.fillText("L", P.x + 6, wy + 18); ctx.fillText("R", P.x + P.w - 12, wy + 18);
      ctx.font = "13px Segoe UI Emoji, sans-serif"; ctx.fillText("♪", P.x + 6 + (P.w - 12) * pan - 4, wy - 20 + 4);
    }

    _makeWalk(v, byId) {
      // a walk the student could take: from the top heading, along real neighbour edges, never repeating a part
      const nb = {};
      for (const e of v.edges) if (["down", "right", "up", "left"].includes(e.relation)) (nb[e.from] = nb[e.from] || []).push(e);
      const words = { down: "what is below?", right: "what is to the right?", up: "what is above?", left: "what is to the left?" };
      const start = byId[(v.ranking.find((r) => r.kind === "heading") || v.ranking[0] || {}).id];
      const walk = start ? [{ node: start, say: "where am I?" }] : [];
      const seen = new Set(start ? [start.id] : []);
      while (walk.length && walk.length < 7) {
        const options = (nb[walk[walk.length - 1].node.id] || []).filter((e) => !seen.has(e.to) && byId[e.to]);
        if (!options.length) break;
        const pick = options.find((e) => e.relation === "down") || options[0];
        seen.add(pick.to); walk.push({ node: byId[pick.to], say: words[pick.relation] });
      }
      this.walk = walk.length ? walk : [{ node: Object.values(byId)[0], say: "where am I?" }];
      this.walkFor = this.data;
    }
  }

  // ===================================================================================================================
  // Study charts: the 26 October results, one small chart per measure, bars that grow on a loop.
  // ===================================================================================================================
  const COND = { linear: ["Screen reader", "#8ea0bd"], summary: ["AI summary", "#a78bfa"], teacher: ["Teacher", "#34d399"], vidocx: ["ViDocX", "#22d3ee"] };

  function studyChart(metric, opts) {
    const conds = metric.conditions.filter((c) => metric.descriptives[c]);
    const W = 300, H = 170, L = 34, B = 22, T = 44;
    const max = opts.max ?? Math.max(...conds.map((c) => metric.descriptives[c].iqr[1]), ...conds.map((c) => metric.descriptives[c].mean)) * 1.15;
    const bw = (W - L - 10) / conds.length;
    const y = (v) => T + (H - T - B) * (1 - v / max);
    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${opts.title}: ${conds.map((c) => `${COND[c][0]} median ${metric.descriptives[c].median}`).join(", ")}">`;
    svg += `<text x="4" y="14" class="st-title">${opts.title}</text><text x="${W - 4}" y="14" text-anchor="end" class="st-sub">${opts.better}</text>`;
    for (let i = 0; i <= 4; i++) { const v = max * i / 4; svg += `<line x1="${L}" x2="${W - 6}" y1="${y(v)}" y2="${y(v)}" class="st-grid"/><text x="${L - 4}" y="${y(v) + 3}" text-anchor="end" class="st-ax">${v >= 10 ? Math.round(v) : v.toFixed(1)}</text>`; }
    conds.forEach((c, i) => {
      const d = metric.descriptives[c], x = L + i * bw + bw * .2, w = bw * .6, top = y(d.median);
      svg += `<g class="st-bar ${c === "vidocx" ? "ours" : ""}" style="--d:${i * 0.18}s">
        <rect x="${x}" y="${top}" width="${w}" height="${y(0) - top}" rx="3" fill="${COND[c][1]}" style="transform-origin:${x}px ${y(0)}px"/>
        <line x1="${x + w / 2}" x2="${x + w / 2}" y1="${y(d.iqr[0])}" y2="${y(d.iqr[1])}" class="st-iqr"/>
        <circle cx="${x + w / 2}" cy="${y(d.mean)}" r="2.6" class="st-mean"/>
        <text x="${x + w / 2}" y="${Math.min(top, y(d.iqr[1]), y(d.mean)) - 5}" text-anchor="middle" class="st-val">${+d.median.toFixed(1)}</text>
        <text x="${x + w / 2}" y="${H - 6}" text-anchor="middle" class="st-ax">${COND[c][0]}</text></g>`;
    });
    const f = metric.friedman;
    svg += `<text x="${W - 4}" y="27" text-anchor="end" class="st-sub">Friedman p = ${f.p < 0.001 ? "<0.001" : f.p.toFixed(3)}</text></svg>`;
    return svg;
  }

  // ===================================================================================================================
  // The coverage radar: each axis is one thing the student can do; a condition reaches 1 (yes), 0.5 (in part) or 0
  // (no), exactly as in the side-by-side table. Rotating sweep, polygons breathing on a loop.
  // ===================================================================================================================
  const AXES = ["📍", "🖼", "↪", "≡", "✓", "⏱"];
  const COVER = {   // where · pictures · jump by asking · exact wording · adds nothing · alone, any time
    linear: [0, 0, 0, 1, 1, 1], summary: [0, 0.5, 0, 0, 0, 1], teacher: [0.5, 1, 0.5, 1, 0.5, 0], vidocx: [1, 1, 1, 1, 1, 1],
  };

  class NoveltyRadar {
    constructor(canvas) {
      this.canvas = canvas;
      const loop = (t) => { this._frame(t); this.raf = requestAnimationFrame(loop); };
      this.raf = requestAnimationFrame(loop);
    }
    _frame(now) {
      const { ctx, w, h } = fitCanvas(this.canvas);
      ctx.clearRect(0, 0, w, h);
      const cx = w / 2, cy = h / 2 + 6, R = Math.min(w, h) / 2 - 30, n = AXES.length;
      const ang = (i) => -Math.PI / 2 + i * 2 * Math.PI / n;
      for (let r = 1; r <= 4; r++) {
        ctx.strokeStyle = "rgba(120,170,255,.14)"; ctx.beginPath();
        for (let i = 0; i <= n; i++) { const a = ang(i % n), x = cx + Math.cos(a) * R * r / 4, y = cy + Math.sin(a) * R * r / 4; i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
        ctx.stroke();
      }
      ctx.font = "15px Segoe UI Emoji, sans-serif"; ctx.textAlign = "center";
      for (let i = 0; i < n; i++) {
        const a = ang(i);
        ctx.strokeStyle = "rgba(120,170,255,.2)"; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + Math.cos(a) * R, cy + Math.sin(a) * R); ctx.stroke();
        ctx.fillStyle = "#e6edf7"; ctx.fillText(AXES[i], cx + Math.cos(a) * (R + 16), cy + Math.sin(a) * (R + 16) + 5);
      }
      ctx.textAlign = "left";
      if (!reduced) {
        const s = (now / 2500) % 1 * Math.PI * 2 - Math.PI / 2;
        const g = ctx.createConicGradient ? ctx.createConicGradient(s - 0.6, cx, cy) : null;
        if (g) { g.addColorStop(0, "rgba(34,211,238,0)"); g.addColorStop(0.1, "rgba(34,211,238,.14)"); g.addColorStop(0.101, "rgba(34,211,238,0)");
                 ctx.fillStyle = g; ctx.beginPath(); ctx.arc(cx, cy, R, 0, 7); ctx.fill(); }
      }
      const order = ["linear", "summary", "teacher", "vidocx"];
      order.forEach((c, k) => {
        const phase = reduced ? 1 : 0.92 + 0.08 * Math.sin(now / 700 + k);
        const col = COND[c][1];
        ctx.beginPath();
        COVER[c].forEach((v, i) => { const a = ang(i), r = R * Math.max(0.04, v) * (c === "vidocx" ? phase : 1); const x = cx + Math.cos(a) * r, y = cy + Math.sin(a) * r; i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
        ctx.closePath();
        ctx.globalAlpha = c === "vidocx" ? .22 : .12; ctx.fillStyle = col; ctx.fill(); ctx.globalAlpha = 1;
        if (c === "vidocx") glow(ctx, col, 14);
        ctx.strokeStyle = col; ctx.lineWidth = c === "vidocx" ? 2.4 : 1.4; ctx.stroke(); noGlow(ctx); ctx.lineWidth = 1;
      });
      // legend: four coloured dots
      order.forEach((c, k) => {
        const x = 10, y = 14 + k * 15;
        ctx.fillStyle = COND[c][1]; ctx.beginPath(); ctx.arc(x, y - 3, 4, 0, 7); ctx.fill();
        ctx.fillStyle = c === "vidocx" ? "#22d3ee" : "#93a3bd"; ctx.font = "10px Consolas, monospace"; ctx.fillText(COND[c][0], x + 8, y);
      });
    }
  }

  window.VidocxViz = { LiveGraph, ConditionLoop, NoveltyRadar, studyChart, KIND_COLOUR, REL_COLOUR, COND };
})();
