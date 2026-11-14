// The teacher console's planning side: the tabs, the class's subject and grade, lesson plans, the marks book with its
// cognitive progress calculator and charts, and each student's use of ViDocX. Starts when teacher.js signs in.
(function () {
  const $ = (id) => document.getElementById(id);
  const esc = (s) => { const d = document.createElement("div"); d.textContent = s == null ? "" : String(s); return d.innerHTML; };
  const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let api, tell, marks = null, lessons = [], progress = null, books = [], profile = {};

  // ---------- tabs ----------
  const tabs = [...document.querySelectorAll(".tabs [role=tab]")];
  function showTab(name) {
    tabs.forEach((t) => { t.setAttribute("aria-selected", String(t.dataset.tab === name)); t.tabIndex = t.dataset.tab === name ? 0 : -1; });
    document.querySelectorAll("[data-panel]").forEach((p) => { p.hidden = p.dataset.panel !== name; });
    window.dispatchEvent(new Event("resize"));
  }
  tabs.forEach((t, i) => {
    t.addEventListener("click", () => { showTab(t.dataset.tab); if (api && ["overview", "plan", "marks", "students"].includes(t.dataset.tab)) refreshAll(); });
    t.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      const next = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
      next.focus(); next.click();
    });
  });
  const gradeOptions = $("newGrade");
  if (gradeOptions) for (let g = 1; g <= 13; g++) gradeOptions.insertAdjacentHTML("beforeend", `<option value="${g}">Grade ${g}</option>`);

  window.addEventListener("vidocx-teacher", async (e) => {
    ({ api, tell } = e.detail);
    profile = { name: e.detail.data.name, subject: e.detail.data.subject, grade: e.detail.data.grade };
    renderProfile();
    clearLesson();                      // a new lesson starts with the class's subject and grade
    showTab("overview");
    await refreshAll();
  });

  async function refreshAll() {
    try {
      const [m, l, p, a] = await Promise.all([api("GET", "/api/v1/teacher/marks"), api("GET", "/api/v1/teacher/lessons"),
                                              api("GET", "/api/v1/teacher/progress"), api("GET", "/api/v1/teacher/assignments")]);
      marks = m; lessons = l.lessons; progress = p; books = a.library || [];
      renderBooks(); renderLessons(); renderMarks(); renderProgress(); renderKpis();
    } catch (err) { tell(err.message); }
  }

  // ---------- profile ----------
  function renderProfile() {
    $("classTag").textContent = `${profile.name}${profile.subject ? " · " + profile.subject : ""}${profile.grade ? " · Grade " + profile.grade : ""}`;
    $("profSubject").value = profile.subject || "";
    $("profGrade").value = profile.grade || "";
  }
  $("profileForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const r = await api("POST", "/api/v1/teacher/profile", { subject: $("profSubject").value, grade: $("profGrade").value });
      profile = { ...profile, subject: r.subject, grade: r.grade };
      renderProfile(); if (!$("lessonId").value) { $("lSubject").value = profile.subject || ""; $("lGrade").value = profile.grade || ""; } tell(r.spoken);
    } catch (err) { tell(err.message); }
  });

  function renderKpis() {
    const s = progress.students, active = s.filter((x) => x.turns).length;
    const planned = lessons.filter((l) => l.status === "planned").length;
    const tasksDone = s.reduce((a, x) => a + x.tasks_done, 0), tasksTried = s.reduce((a, x) => a + x.tasks_tried, 0);
    const k = [["students", s.length], ["active on ViDocX", active], ["lessons to teach", planned], ["lessons taught", lessons.length - planned],
               ["class average", marks.class_average == null ? "–" : marks.class_average + "%"], ["tasks done", tasksTried ? `${tasksDone}/${tasksTried}` : "–"]];
    $("kpis").innerHTML = k.map(([name, v]) => `<div class="kpi"><div class="v">${esc(v)}</div><div class="k">${esc(name)}</div></div>`).join("");
    const next = lessons.filter((l) => l.status === "planned").slice(0, 4);
    $("nextLessons").innerHTML = next.length ? next.map((l) => `<div class="lesson"><div class="when">${esc(l.day || "no day set")} · ${l.minutes} min</div>
      <h4>${esc(l.title)}</h4><div class="muted">${esc(l.subject)}${l.grade ? " · Grade " + esc(l.grade) : ""}</div></div>`).join("") : "No lessons planned yet.";
    classChart.set(marks.assessments.map((a) => ({ label: a.title, value: a.class_mean_pct, skill: a.skill })));
  }

  // ---------- lessons ----------
  function renderBooks() {
    $("lBook").innerHTML = `<option value="">No book</option>` + books.map((b) => `<option value="${esc(b.doc_id)}">${esc(b.title || b.doc_id)}</option>`).join("");
  }
  const titleOf = (id) => (books.find((b) => b.doc_id === id) || {}).title || id;

  function renderLessons() {
    $("lessonList").innerHTML = lessons.map((l) => {
      const share = l.students && l.tasks ? Math.round(100 * l.students_finished / l.students) : null;
      return `<article class="lesson ${l.status}" aria-label="${esc(l.title)}">
        <div class="when">${esc(l.day || "no day set")} · ${l.minutes} min · ${l.status === "taught" ? "taught ✓" : "planned"}</div>
        <h4>${esc(l.title)}</h4>
        <div class="muted">${esc(l.subject || "")}${l.grade ? " · Grade " + esc(l.grade) : ""}${l.doc_id ? " · " + esc(titleOf(l.doc_id)) + (l.pages ? ", pages " + esc(l.pages) : "") : ""}</div>
        ${l.objectives_list.length ? `<ul>${l.objectives_list.map((o) => `<li>${esc(o)}</li>`).join("")}</ul>` : ""}
        ${l.activities ? `<p class="muted" style="font-size:.9rem;margin:.3rem 0">${esc(l.activities)}</p>` : ""}
        ${share !== null ? `<div class="muted" style="font-size:.85rem">${l.students_finished} of ${l.students} students finished all ${l.tasks} tasks</div><div class="meter"><i style="width:${share}%"></i></div>` : ""}
        <button type="button" class="secondary" data-edit="${l.lesson_id}">Edit</button>
        <button type="button" class="secondary" data-status="${l.lesson_id}">${l.status === "taught" ? "Mark as planned" : "Mark as taught"}</button>
        ${l.doc_id ? `<button type="button" class="secondary" data-open="${esc(l.doc_id)}">Prepare the book</button>` : ""}
        <button type="button" class="danger" data-delete="${l.lesson_id}">Delete</button></article>`;
    }).join("") || `<p class="muted">No lessons yet. Plan the first one above.</p>`;
  }

  function lessonFields() {
    return { title: $("lTitle").value, subject: $("lSubject").value, grade: $("lGrade").value, day: $("lDay").value, minutes: $("lMinutes").value,
             doc_id: $("lBook").value, pages: $("lPages").value, objectives: $("lObjectives").value, activities: $("lActivities").value };
  }
  function clearLesson() {
    ["lessonId", "lTitle", "lDay", "lPages", "lObjectives", "lActivities"].forEach((id) => { $(id).value = ""; });
    $("lSubject").value = profile.subject || ""; $("lGrade").value = profile.grade || ""; $("lMinutes").value = 40; $("lBook").value = "";
    $("lessonSave").textContent = "Save lesson";
  }
  $("lessonClear").addEventListener("click", clearLesson);
  $("lessonForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const id = $("lessonId").value;
      const r = await api(id ? "PUT" : "POST", id ? `/api/v1/teacher/lessons/${id}` : "/api/v1/teacher/lessons", lessonFields());
      tell(r.spoken); clearLesson(); await refreshAll();
    } catch (err) { tell(err.message); }
  });
  $("lessonList").addEventListener("click", async (e) => {
    const b = e.target.closest("button"); if (!b) return;
    try {
      if (b.dataset.edit) {
        const l = lessons.find((x) => x.lesson_id === b.dataset.edit);
        $("lessonId").value = l.lesson_id; $("lTitle").value = l.title; $("lSubject").value = l.subject; $("lGrade").value = l.grade;
        $("lDay").value = l.day; $("lMinutes").value = l.minutes; $("lBook").value = l.doc_id; $("lPages").value = l.pages;
        $("lObjectives").value = l.objectives; $("lActivities").value = l.activities; $("lessonSave").textContent = "Save changes";
        $("lTitle").focus(); tell(`Editing ${l.title}.`);
      } else if (b.dataset.status) {
        const l = lessons.find((x) => x.lesson_id === b.dataset.status);
        tell((await api("PUT", `/api/v1/teacher/lessons/${l.lesson_id}`, { status: l.status === "taught" ? "planned" : "taught" })).spoken);
        await refreshAll();
      } else if (b.dataset.open) {
        showTab("books");
        const btn = document.querySelector(`[data-review="${CSS.escape(b.dataset.open)}"]`);
        if (btn) btn.click(); else tell("Assign this book on the Books tab first, then prepare it.");
      } else if (b.dataset.delete && confirm("Delete this lesson plan?")) {
        await api("DELETE", `/api/v1/teacher/lessons/${b.dataset.delete}`); tell("Lesson deleted."); await refreshAll();
      }
    } catch (err) { tell(err.message); }
  });

  // ---------- marks ----------
  const SKILL_NAMES = { remember: "Remember", understand: "Understand", apply: "Apply", analyse: "Analyse", evaluate: "Evaluate", create: "Create" };
  $("assessForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const r = await api("POST", "/api/v1/teacher/marks/assessments", { title: $("aTitle").value, max_mark: $("aMax").value, day: $("aDay").value, skill: $("aSkill").value });
      tell(r.spoken); $("aTitle").value = ""; await refreshAll();
    } catch (err) { tell(err.message); }
  });

  function renderMarks() {
    const A = marks.assessments, S = marks.students;
    if (!S.length) { $("marksTable").innerHTML = `<tr><td class="muted">Add student codes on the Students tab first.</td></tr>`; }
    else {
      const head = `<thead><tr><th>Student</th>${A.map((a) => `<th>${esc(a.title)}<small>/${a.max_mark} · ${esc(SKILL_NAMES[a.skill])} · ${esc(a.day)}</small>
        <button type="button" class="danger" style="padding:.05rem .4rem;font-size:.75rem" data-drop="${a.assess_id}" aria-label="Delete ${esc(a.title)}">✕</button></th>`).join("")}
        <th>Average</th></tr></thead>`;
      const body = S.map((s) => `<tr><td>${esc(s.label || s.code)}</td>${A.map((a) => {
        const v = a.marks[s.code];
        return `<td><input type="number" min="0" max="${a.max_mark}" step="0.5" value="${v == null ? "" : v}" data-a="${a.assess_id}" data-c="${esc(s.code)}"
          aria-label="${esc(s.label || s.code)}, ${esc(a.title)}, out of ${a.max_mark}"></td>`;
      }).join("")}<td class="mono">${s.average == null ? "–" : s.average + "%"}</td></tr>`).join("");
      const foot = `<tr><td class="muted">Class mean</td>${A.map((a) => `<td class="mono muted">${a.class_mean_pct == null ? "–" : a.class_mean_pct + "%"}</td>`).join("")}<td class="mono">${marks.class_average ?? "–"}${marks.class_average != null ? "%" : ""}</td></tr>`;
      $("marksTable").innerHTML = head + `<tbody>${body}${foot}</tbody>`;
    }
    const cur = $("cogStudent").value;
    $("cogStudent").innerHTML = S.map((s) => `<option value="${esc(s.code)}">${esc(s.label || s.code)}</option>`).join("");
    if (cur && S.some((s) => s.code === cur)) $("cogStudent").value = cur;
    $("calcRows").innerHTML = S.map((s) => {
      const sk = Object.entries(s.skills).sort((a, b) => b[1] - a[1]);
      const band = s.band ? `<span class="band ${s.band === "needs support" ? "needs" : s.band}">${esc(s.band)}</span>` : "–";
      const arrow = s.trend == null ? "–" : `${s.trend > 0 ? "▲" : s.trend < 0 ? "▼" : "▶"} ${s.trend > 0 ? "+" : ""}${s.trend}`;
      return `<tr><td>${esc(s.label || s.code)}</td><td>${s.marked}</td><td class="mono">${s.average ?? "–"}</td><td class="mono">${s.recent ?? "–"}</td>
        <td class="mono">${arrow}</td><td class="mono">${s.progress == null ? "–" : (s.progress > 0 ? "+" : "") + s.progress}</td>
        <td>${sk.length ? esc(SKILL_NAMES[sk[0][0]]) : "–"}</td><td>${sk.length > 1 ? esc(SKILL_NAMES[sk[sk.length - 1][0]]) : "–"}</td><td>${band}</td></tr>`;
    }).join("");
    drawStudent();
  }

  $("marksTable").addEventListener("change", async (e) => {
    const i = e.target; if (!i.dataset.a) return;
    try {
      await api("POST", `/api/v1/teacher/marks/assessments/${i.dataset.a}`, { marks: JSON.stringify({ [i.dataset.c]: i.value }) });
      const keep = i.dataset.a + i.dataset.c;
      await refreshAll();
      const again = [...document.querySelectorAll("#marksTable input")].find((x) => x.dataset.a + x.dataset.c === keep);
      tell("Saved.");
      if (again) again.closest("td").nextElementSibling?.querySelector("input")?.focus();
    } catch (err) { tell(err.message); }
  });
  $("marksTable").addEventListener("click", async (e) => {
    const b = e.target.closest("[data-drop]"); if (!b || !confirm("Delete this assignment and its marks?")) return;
    try { await api("DELETE", `/api/v1/teacher/marks/assessments/${b.dataset.drop}`); tell("Assignment deleted."); await refreshAll(); } catch (err) { tell(err.message); }
  });
  $("cogStudent").addEventListener("change", drawStudent);

  function drawStudent() {
    const s = marks.students.find((x) => x.code === $("cogStudent").value);
    cogChart.set(s, marks);
    skillChart.set(s, marks);
  }

  // ---------- each student's use of ViDocX ----------
  function spark(daily) {
    if (!daily.length) return "–";
    const max = Math.max(...daily.map((d) => d.turns), 1), n = daily.length;
    const pts = daily.map((d, i) => `${n === 1 ? 55 : (i / (n - 1)) * 106 + 2},${24 - (d.turns / max) * 20}`).join(" ");
    return `<svg class="spark" viewBox="0 0 110 26" role="img" aria-label="${n} active days"><polyline points="${pts}" fill="none" stroke="#22d3ee" stroke-width="1.6"/>
      ${daily.map((d, i) => d.tasks_done ? `<circle cx="${n === 1 ? 55 : (i / (n - 1)) * 106 + 2}" cy="${24 - (d.turns / max) * 20}" r="2.4" fill="#a3e635"/>` : "").join("")}</svg>`;
  }
  function renderProgress() {
    $("progressRows").innerHTML = progress.students.map((s) => `<tr><td>${esc(s.label || s.code)}</td><td>${s.turns}</td><td>${s.active_minutes}</td>
      <td>${s.places}</td><td>${s.books}</td><td>${s.tasks_tried ? `${s.tasks_done}/${s.tasks_tried}` : "–"}</td>
      <td>${s.quiz_asked ? `${s.quiz_right}/${s.quiz_asked}` : "–"}</td><td>${s.lost}</td>
      <td>${s.last_seen ? new Date(s.last_seen * 1000).toLocaleDateString() : "never"}</td><td>${spark(s.daily)}</td></tr>`).join("")
      || `<tr><td colspan="10" class="muted">No students yet.</td></tr>`;
  }
  $("refreshProgress").addEventListener("click", refreshAll);
  $("speakProgress").addEventListener("click", () => progress && tell(progress.spoken));

  // ---------- charts (canvas, animated on a loop) ----------
  function fit(canvas) {
    const r = canvas.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(10, Math.round(r.width)), h = Math.max(10, Math.round(r.height));
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) { canvas.width = w * dpr; canvas.height = h * dpr; }
    const ctx = canvas.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }
  function animate(canvas, draw) {
    const t0 = performance.now();
    const loop = (now) => { if (canvas.offsetParent) { const { ctx, w, h } = fit(canvas); ctx.clearRect(0, 0, w, h); draw(ctx, w, h, reduced ? 1 : ((now - t0) % 6000) / 6000, now); } requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  }
  function axes(ctx, w, h, L, T, B, R) {
    ctx.font = "10px Consolas, monospace"; ctx.textAlign = "right";
    for (let v = 0; v <= 100; v += 25) {
      const y = T + (h - T - B) * (1 - v / 100);
      ctx.strokeStyle = "rgba(120,170,255,.12)"; ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(w - R, y); ctx.stroke();
      ctx.fillStyle = "#93a3bd"; ctx.fillText(`${v}%`, L - 4, y + 3);
    }
    ctx.textAlign = "left";
  }
  const empty = (ctx, w, h, text) => { ctx.fillStyle = "#93a3bd"; ctx.font = "12px Segoe UI, sans-serif"; ctx.textAlign = "center"; ctx.fillText(text, w / 2, h / 2); ctx.textAlign = "left"; };

  const classChart = { data: [], set(d) { this.data = d; } };
  animate($("classChart"), (ctx, w, h, t) => {
    const d = classChart.data.filter((x) => x.value != null);
    if (!d.length) return empty(ctx, w, h, "Marks will appear here");
    const L = 38, T = 14, B = 26, R = 10, bw = (w - L - R) / d.length;
    axes(ctx, w, h, L, T, B, R);
    const grow = Math.min(1, t * 3);
    d.forEach((x, i) => {
      const bh = (h - T - B) * x.value / 100 * grow, xx = L + i * bw + bw * .2;
      const g = ctx.createLinearGradient(0, h - B - bh, 0, h - B); g.addColorStop(0, "#22d3ee"); g.addColorStop(1, "rgba(124,92,255,.5)");
      ctx.fillStyle = g; ctx.fillRect(xx, h - B - bh, bw * .6, bh);
      ctx.fillStyle = "#93a3bd"; ctx.font = "9px Consolas, monospace"; ctx.fillText(x.label.slice(0, Math.max(4, Math.floor(bw / 6))), xx, h - B + 12);
    });
    // the line through the bar tops, drawn on a loop with a glowing head
    const pts = d.map((x, i) => [L + i * bw + bw / 2, h - B - (h - T - B) * x.value / 100]);
    const upto = Math.min(pts.length - 1, t * 1.4 * (pts.length - 1));
    ctx.strokeStyle = "#fbbf24"; ctx.lineWidth = 2; ctx.beginPath();
    pts.forEach(([x, y], i) => { if (i <= Math.ceil(upto)) i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke(); ctx.lineWidth = 1;
  });

  const cogChart = { s: null, m: null, set(s, m) { this.s = s; this.m = m; } };
  animate($("cogChart"), (ctx, w, h, t, now) => {
    const s = cogChart.s, m = cogChart.m;
    if (!s || !s.series.length) return empty(ctx, w, h, s ? "No marks for this student yet" : "Choose a student");
    const A = m.assessments, L = 38, T = 22, B = 30, R = 12, n = Math.max(2, A.length);
    const X = (i) => L + (w - L - R) * (A.length === 1 ? .5 : i / (n - 1)), Y = (v) => T + (h - T - B) * (1 - v / 100);
    axes(ctx, w, h, L, T, B, R);
    // the class mean, dashed
    ctx.setLineDash([4, 4]); ctx.strokeStyle = "rgba(147,163,189,.7)"; ctx.beginPath();
    A.forEach((a, i) => { if (a.class_mean_pct != null) { const x = X(i), y = Y(a.class_mean_pct); ctx.lineTo(x, y); } }); ctx.stroke(); ctx.setLineDash([]);
    // the student's marks, drawn progressively
    const pts = s.series.map((p) => [X(p.index), Y(p.pct), p]);
    const upto = t * 1.5 * (pts.length - 1);
    ctx.strokeStyle = "#22d3ee"; ctx.lineWidth = 2.4; ctx.shadowColor = "#22d3ee"; ctx.shadowBlur = 10; ctx.beginPath();
    pts.forEach(([x, y], i) => { if (i <= upto + 1) { if (i > upto && i > 0) { const [px, py] = pts[i - 1], f = upto - (i - 1); ctx.lineTo(px + (x - px) * f, py + (y - py) * f); } else i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); } });
    ctx.stroke(); ctx.shadowBlur = 0; ctx.lineWidth = 1;
    const SC = { remember: "#60a5fa", understand: "#22d3ee", apply: "#a3e635", analyse: "#fbbf24", evaluate: "#fb923c", create: "#fb7185" };
    pts.forEach(([x, y, p]) => { ctx.fillStyle = SC[p.skill] || "#22d3ee"; ctx.beginPath(); ctx.arc(x, y, 4, 0, 7); ctx.fill(); });
    // the trend: least-squares line over the student's marks
    if (s.trend != null && pts.length > 1) {
      const xs = s.series.map((p) => p.index), ys = s.series.map((p) => p.pct), mx = xs.reduce((a, b) => a + b) / xs.length, my = ys.reduce((a, b) => a + b) / ys.length;
      const at = (i) => my + s.trend * (i - mx);
      ctx.strokeStyle = s.band === "needs support" ? "#fb7185" : s.band === "improving" ? "#a3e635" : "#93a3bd"; ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.moveTo(X(xs[0]), Y(Math.max(0, Math.min(100, at(xs[0]))))); ctx.lineTo(X(xs[xs.length - 1]), Y(Math.max(0, Math.min(100, at(xs[xs.length - 1]))))); ctx.stroke(); ctx.lineWidth = 1;
    }
    ctx.fillStyle = "#93a3bd"; ctx.font = "10px Consolas, monospace";
    A.forEach((a, i) => ctx.fillText(a.title.slice(0, 10), X(i) - 14, h - B + 14));
    ctx.fillStyle = "#e6edf7"; ctx.font = "11px Consolas, monospace";
    ctx.fillText(`avg ${s.average}%  recent ${s.recent}%  trend ${s.trend == null ? "–" : (s.trend > 0 ? "+" : "") + s.trend + " pts/assignment"}`, L, 12);
  });

  const skillChart = { s: null, m: null, set(s, m) { this.s = s; this.m = m; } };
  animate($("skillChart"), (ctx, w, h, t) => {
    const s = skillChart.s, m = skillChart.m;
    if (!s || !s.marked) return empty(ctx, w, h, "The thinking profile appears with marks");
    const levels = m.skills, L = 86, T = 16, R = 40, rowH = (h - T - 10) / levels.length;
    const classBy = {};
    m.students.forEach((x) => Object.entries(x.skills).forEach(([k, v]) => (classBy[k] = classBy[k] || []).push(v)));
    levels.forEach((k, i) => {
      const y = T + i * rowH, v = s.skills[k], cm = classBy[k] ? classBy[k].reduce((a, b) => a + b) / classBy[k].length : null;
      ctx.fillStyle = "#93a3bd"; ctx.font = "11px Segoe UI, sans-serif"; ctx.fillText(SKILL_NAMES[k], 6, y + rowH / 2 + 4);
      ctx.fillStyle = "rgba(120,170,255,.1)"; ctx.fillRect(L, y + rowH * .2, w - L - R, rowH * .6);
      if (v != null) {
        const f = Math.min(1, t * 2.5 - i * .12);
        const g = ctx.createLinearGradient(L, 0, w - R, 0); g.addColorStop(0, "#7c5cff"); g.addColorStop(1, "#22d3ee");
        ctx.fillStyle = g; ctx.fillRect(L, y + rowH * .2, Math.max(0, (w - L - R) * v / 100 * f), rowH * .6);
        ctx.fillStyle = "#e6edf7"; ctx.font = "10px Consolas, monospace"; ctx.fillText(`${v}%`, w - R + 4, y + rowH / 2 + 4);
      } else { ctx.fillStyle = "#56637b"; ctx.font = "10px Consolas, monospace"; ctx.fillText("not tested", L + 6, y + rowH / 2 + 4); }
      if (cm != null) { const x = L + (w - L - R) * cm / 100; ctx.strokeStyle = "#fbbf24"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x, y + rowH * .1); ctx.lineTo(x, y + rowH * .9); ctx.stroke(); ctx.lineWidth = 1; }
    });
  });
})();
