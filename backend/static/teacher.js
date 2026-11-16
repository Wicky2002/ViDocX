// The teacher console: one page, usable by sight (page map) or by ear (every action answers in the live region,
// read aloud when "Read every message aloud" is on). Talks only to /api/v1/classes, /api/v1/teacher/* and the
// public document endpoints.
(function () {
  const $ = (id) => document.getElementById(id);
  const live = $("live");
  let token = null;
  let classId = null;
  let docId = null;
  let review = null;          // the last /review response
  let selected = null;        // node id of the selected element
  let heat = {};              // node id -> students who reached it

  try { $("readAloud").checked = localStorage.getItem("vidocx_teacher_speech") === "1"; } catch (e) { /* default off */ }
  $("readAloud").addEventListener("change", () => {
    try { localStorage.setItem("vidocx_teacher_speech", $("readAloud").checked ? "1" : "0"); } catch (e) { /* best effort */ }
    tell($("readAloud").checked ? "Messages will be read aloud." : "Messages will not be read aloud.");
  });

  function tell(text) {
    live.textContent = text;
    if ($("readAloud").checked && window.speechSynthesis) {
      window.speechSynthesis.cancel();
      window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));
    }
  }

  async function api(method, path, fields) {
    const options = { method, headers: token ? { "X-Teacher-Token": token } : {} };
    if (fields) {
      const form = new FormData();
      Object.entries(fields).forEach(([k, v]) => form.append(k, v));
      options.body = form;
    }
    const r = await fetch(path, options);
    const data = r.headers.get("content-type")?.includes("json") ? await r.json() : {};
    if (!r.ok) throw new Error((data.detail && data.detail.error) || `Request failed (${r.status})`);
    return data;
  }

  function esc(s) { const d = document.createElement("div"); d.textContent = s == null ? "" : String(s); return d.innerHTML; }

  // ---------- sign in ----------

  async function loadClasses() {
    const { classes } = await api("GET", "/api/v1/classes");
    $("classSelect").innerHTML = classes.length ? classes.map((c) => `<option value="${esc(c.class_id)}">${esc(c.name)}</option>`).join("")
      : `<option value="">No classes yet: create one</option>`;
    try {                            // start on the class this teacher signed in to last time
      const last = localStorage.getItem("vidocx_teacher_class");
      if (last && classes.some((c) => c.class_id === last)) $("classSelect").value = last;
    } catch (e) { /* first visit */ }
  }

  $("loginForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const data = await api("POST", "/api/v1/teacher/login", { class_id: $("classSelect").value, pin: $("pin").value });
      token = data.token; classId = data.class_id;
      try { localStorage.setItem("vidocx_teacher_class", data.class_id); } catch (e) { /* best effort */ }
      $("pin").value = "";
      $("signin").classList.add("hidden");
      $("console").classList.remove("hidden");
      tell(`${data.spoken} Students and books are below.`);
      window.dispatchEvent(new CustomEvent("vidocx-teacher", { detail: { api, tell, data, openReview: (id) => openReview(id) } }));
      await Promise.all([loadStudents(), loadBooks(), loadConnect()]);
      $("studentsHeading").focus?.();
    } catch (err) { tell(err.message); }
  });

  $("createForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const r = await fetch("/api/v1/classes", { method: "POST", headers: { "X-Admin-Key": $("adminKey").value },
        body: (() => { const f = new FormData(); f.append("name", $("newName").value); f.append("pin", $("newPin").value);
          f.append("subject", $("newSubject").value); f.append("grade", $("newGrade").value); return f; })() });
      const data = await r.json();
      if (!r.ok) throw new Error((data.detail && data.detail.error) || "Could not create the class.");
      await loadClasses();
      $("classSelect").value = data.class_id;
      $("pin").value = $("newPin").value;
      $("newPin").value = ""; $("adminKey").value = "";
      tell(`Class ${data.name} created. Signing in.`);
      $("loginForm").requestSubmit();
    } catch (err) { tell(err.message); }
  });

  // ---------- connecting devices ----------

  async function loadConnect() {
    try {
      const info = await api("GET", "/api/v1/classroom/info");
      $("joinUrl").textContent = info.join_url;
      if (info.qr) { $("joinQr").src = info.qr + "?t=" + Date.now(); $("joinQr").classList.remove("hidden"); }
      if (!info.ca) $("caLink").replaceWith(document.createTextNode("the classroom certificate (not set up yet: run python tools/classroom.py setup)"));
      const names = { en: "English", si: "Sinhala", ta: "Tamil" };
      const ready = Object.entries(info.voices).map(([k, v]) => `${names[k]} ${v ? "ready" : "not installed (online voice used)"}`);
      $("voices").textContent = `Offline voices: ${ready.join(", ")}.`;
    } catch (e) { $("joinUrl").textContent = location.origin + "/demo/"; }
  }

  // ---------- students ----------

  async function loadStudents() {
    const { students } = await api("GET", "/api/v1/teacher/students");
    $("studentRows").innerHTML = students.map((s) => `<tr><td>${esc(s.label)}</td><td class="codes">${esc(s.code)}</td>
      <td class="noprint"><button type="button" class="danger" data-remove="${esc(s.code)}" aria-label="Remove ${esc(s.label)}">Remove</button></td></tr>`).join("")
      || `<tr><td colspan="3" class="muted">No students yet.</td></tr>`;
  }

  $("studentRows").addEventListener("click", async (e) => {
    const code = e.target.dataset.remove;
    if (!code || !confirm("Remove this code? The student will not be able to join with it.")) return;
    if (confirm("Also delete everything recorded about this student (their progress and saved places)? Books are not affected.")) {
      await api("DELETE", `/api/v1/teacher/students/${code}/data`);
    }
    await api("DELETE", `/api/v1/teacher/students/${code}`);
    tell("Code removed."); loadStudents();
  });

  // ---------- the lesson: start and end, who is here, messages, the report, how long records are kept ----------
  $("startLesson").addEventListener("click", () => guarded(async () => tell((await api("POST", "/api/v1/teacher/session/start")).spoken)));
  $("endLesson").addEventListener("click", () => guarded(async () => tell((await api("POST", "/api/v1/teacher/session/end")).spoken)));
  $("whoIsHere").addEventListener("click", () => guarded(async () => {
    const data = await api("GET", "/api/v1/teacher/session");
    tell(data.spoken + (data.connected.length ? " Codes: " + data.connected.map((c) => c.code).join(", ") + "." : ""));
  }));
  $("howIsItRunning").addEventListener("click", () => guarded(async () => {
    const r = await fetch("/api/v1/health/metrics");
    const m = await r.json();
    const q = m.gpu_queue ? ` Waiting for the answer model: ${m.gpu_queue.waiting}.` : "";
    $("metricsLine").textContent = `Turns: ${m.turns}; median ${m.median_seconds ?? "-"} s; 90% under ${m.p90_seconds ?? "-"} s; errors: ${m.errors_since_start}.` +
      (m.gpu_free_gb !== undefined ? ` Graphics memory free: ${m.gpu_free_gb} GB.` : "") + q;
    tell(m.spoken + q);
  }));
  $("announceForm").addEventListener("submit", (e) => guarded(async () => {
    e.preventDefault();
    if (!$("announceText").value.trim()) return;
    tell((await api("POST", "/api/v1/teacher/announcements", { text: $("announceText").value })).spoken);
    $("announceText").value = "";
  }));
  $("reportLink").addEventListener("click", (e) => guarded(async () => {
    e.preventDefault();
    const r = await fetch("/api/v1/teacher/report.html", { headers: { "X-Teacher-Token": token } });
    if (!r.ok) throw new Error("The report could not be made.");
    const url = URL.createObjectURL(new Blob([await r.text()], { type: "text/html" }));
    window.open(url, "_blank");
    tell("The report has opened in a new tab.");
  }));
  $("adaptiveTasks").addEventListener("change", () => guarded(async () =>
    tell((await api("POST", "/api/v1/teacher/settings/adaptive", { on: $("adaptiveTasks").checked })).spoken)));
  $("packageForm").addEventListener("submit", (e) => guarded(async () => {
    e.preventDefault();
    const f = $("packageFile").files[0];
    if (!f) { tell("Choose a package file first."); return; }
    tell((await api("POST", "/api/v1/teacher/package", { file: f })).spoken);
    loadBooks();
  }));
  $("addObjective").addEventListener("click", () => guarded(async () => {
    const el = current();
    if (!el || !$("objectiveText").value.trim()) return;
    tell((await api("POST", `/api/v1/teacher/document/${encodeURIComponent(docId)}/objectives`, { node_id: el.node_id, text: $("objectiveText").value })).spoken);
    $("objectiveText").value = "";
  }));
  $("retentionForm").addEventListener("submit", (e) => guarded(async () => {
    e.preventDefault();
    tell((await api("POST", "/api/v1/teacher/settings/retention", { days: $("retentionDays").value })).spoken);
  }));

  $("addStudents").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const data = await api("POST", "/api/v1/teacher/students", { count: $("studentCount").value, labels: $("studentLabels").value });
      $("studentLabels").value = "";
      tell(data.spoken);
      loadStudents();
    } catch (err) { tell(err.message); }
  });

  // ---------- books ----------

  async function loadBooks() {
    const { assignments, library } = await api("GET", "/api/v1/teacher/assignments");
    const assigned = new Set(assignments.map((a) => a.doc_id));
    $("bookRows").innerHTML = library.map((d) => `<tr><td>${esc(d.title)}</td><td>${d.pages}</td><td>${assigned.has(d.doc_id) ? "Yes" : "No"}</td><td>
        <button type="button" data-review="${esc(d.doc_id)}">Review</button>
        <button type="button" class="secondary" data-${assigned.has(d.doc_id) ? "unassign" : "assign"}="${esc(d.doc_id)}" data-title="${esc(d.title)}">${assigned.has(d.doc_id) ? "Unassign" : "Assign to class"}</button>
        <a href="/api/v1/document/${encodeURIComponent(d.doc_id)}/export.html" target="_blank" rel="noopener">Accessible copy</a>
        <button type="button" class="secondary" data-package="${esc(d.doc_id)}">Save as package</button></td></tr>`).join("")
      || `<tr><td colspan="4" class="muted">No books processed yet.</td></tr>`;
  }

  $("bookRows").addEventListener("click", async (e) => {
    const t = e.target;
    try {
      if (t.dataset.review) await openReview(t.dataset.review);
      if (t.dataset.package) {
        tell("Making the package…");
        const r = await fetch(`/api/v1/teacher/document/${encodeURIComponent(t.dataset.package)}/package`, { headers: { "X-Teacher-Token": token } });
        if (!r.ok) throw new Error("The package could not be made.");
        const a = document.createElement("a");
        a.href = URL.createObjectURL(await r.blob());
        a.download = `${t.dataset.package}.vidocx.zip`;
        a.click();
        tell("The package has been saved to your downloads.");
      }
      if (t.dataset.assign) { const d = await api("POST", "/api/v1/teacher/assignments", { doc_id: t.dataset.assign, title: t.dataset.title }); tell(d.spoken); loadBooks(); }
      if (t.dataset.unassign) { await api("DELETE", `/api/v1/teacher/assignments/${encodeURIComponent(t.dataset.unassign)}`); tell("Unassigned."); loadBooks(); }
    } catch (err) { tell(err.message); }
  });

  // ---------- review ----------

  let proposals = [];                 // corrections proposed by helpers or reported by students, waiting for approval
  async function loadProposals() {
    try {
      const data = await api("GET", `/api/v1/teacher/document/${encodeURIComponent(docId)}/corrections`);
      proposals = data.proposed;
      if (proposals.length) tell(data.spoken);
    } catch (e) { proposals = []; }
  }
  async function reviewProposal(approve) {
    const el = current();
    if (!el) return;
    const data = await api("POST", `/api/v1/teacher/document/${encodeURIComponent(docId)}/corrections/${el.node_id}/review`, { field: "text", approve });
    tell(data.spoken);
    await openReview(docId);
  }
  $("approveProposal").addEventListener("click", () => guarded(() => reviewProposal(true)));
  $("rejectProposal").addEventListener("click", () => guarded(() => reviewProposal(false)));

  async function openReview(id) {
    docId = id;
    selected = null;
    await loadProposals();
    review = await api("GET", `/api/v1/teacher/document/${encodeURIComponent(id)}/review`);
    ["review", "worksheet", "insights"].forEach((s) => $(s).classList.remove("hidden"));
    $("reviewHeading").textContent = `Review: ${review.filename || id}`;
    renderReadiness();
    renderPages();
    renderEditor();
    loadTasks();
    loadInsights(false);
    tell(review.spoken);
    $("reviewHeading").setAttribute("tabindex", "-1");
    $("reviewHeading").focus();
  }

  function renderReadiness() {
    const r = review.readiness;
    $("score").textContent = r.score;
    $("issues").innerHTML = r.issues.map((i) => `<li><span class="sev-${i.severity}">${i.severity === "blocker" ? "Blocks students" : i.severity === "major" ? "Check" : "Minor"}</span>
      — page ${i.page}${i.region ? `, ${esc(i.region)}` : ""}: ${esc(i.problem)} <span class="muted">${esc(i.action)}</span>
      ${i.node_id ? `<button type="button" class="secondary" data-select="${esc(i.node_id)}">Fix</button>` : ""}</li>`).join("")
      || "<li>Nothing needs checking.</li>";
  }

  $("issues").addEventListener("click", (e) => { if (e.target.dataset.select) select(e.target.dataset.select, true); });
  $("speakReadiness").addEventListener("click", () => tell(review.spoken));

  function renderPages() {
    const byPage = {};
    review.elements.forEach((el) => (byPage[el.page] = byPage[el.page] || []).push(el));
    const issueNodes = new Set(review.readiness.issues.filter((i) => i.severity !== "minor").map((i) => i.node_id));
    const maxHeat = Math.max(1, ...Object.values(heat));
    const showHeat = $("showHeat").checked;
    $("pages").innerHTML = Object.entries(byPage).map(([page, els]) => `<div class="pagemap" role="group" aria-label="Page ${page}">
      <span class="label" aria-hidden="true">Page ${page}</span>
      ${els.map((el) => {
        const [x0, y0, x1, y1] = el.bbox || [0, 0, 0, 0];
        const share = showHeat ? (heat[el.node_id] || 0) / maxHeat : 0;
        const label = `${{ header: "Heading", body: "Paragraph", figure: "Picture", table: "Table", equation: "Equation" }[el.type] || el.type}, ${el.region || ""}: ${(el.text || "").slice(0, 80)}${issueNodes.has(el.node_id) ? ". Needs attention" : ""}${el.teacher_checked ? ". Checked" : ""}${showHeat ? `. Reached by ${heat[el.node_id] || 0} students` : ""}`;
        return `<div class="box ${esc(el.type)} ${issueNodes.has(el.node_id) ? "issue" : ""} ${el.teacher_checked ? "checked" : ""} ${selected === el.node_id ? "selected" : ""}"
          role="button" tabindex="0" data-node="${esc(el.node_id)}" aria-label="${esc(label)}"
          style="left:${x0 / 10}%;top:${y0 / 10}%;width:${Math.max(1, (x1 - x0) / 10)}%;height:${Math.max(1, (y1 - y0) / 10)}%;${share ? `background:rgba(15,157,143,${0.15 + 0.6 * share})` : ""}">
          ${esc((el.text || "").slice(0, 60))}</div>`;
      }).join("")}</div>`).join("");
  }

  $("pages").addEventListener("click", (e) => { const n = e.target.closest(".box"); if (n) select(n.dataset.node, true); });
  $("pages").addEventListener("keydown", (e) => {
    const n = e.target.closest(".box");
    if (n && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); select(n.dataset.node, true); }
  });
  $("showHeat").addEventListener("change", async () => { if ($("showHeat").checked) await loadInsights(false); renderPages(); });

  function current() { return review.elements.find((e) => e.node_id === selected); }

  function select(nodeId, announce) {
    selected = nodeId;
    renderPages();
    renderEditor();
    const el = current();
    if (announce && el) {
      tell(`Selected the ${({ header: "heading", body: "paragraph", figure: "picture", table: "table", equation: "equation" }[el.type] || el.type)} on page ${el.page}, ${el.region || ""}. ` +
           `Students hear: ${(el.text || "").slice(0, 200)}${el.teacher_checked ? ". You have checked this." : ""}`);
      $("elText").focus();
    }
  }

  function renderEditor() {
    const el = selected && current();
    $("elForm").classList.toggle("hidden", !el);
    if (!el) { $("elInfo").textContent = "Choose an element on the page map or from the list of issues."; return; }
    $("elInfo").textContent = `${el.node_id} · page ${el.page} · ${el.region || ""} · written by: ${el.teacher_checked ? "you" : el.source === "native" ? "the book itself" : "the computer (" + el.source + ")"}`;
    $("elType").value = el.type;
    $("elText").value = el.text || "";
    $("elMachine").textContent = (el.machine_text && el.machine_text !== el.text ? `The computer's version: ${el.machine_text} ` : "") +
      (el.uncertain_words && el.uncertain_words.length ? `Words the reader was unsure of: ${el.uncertain_words.join(", ")}.` : "");
    const prop = proposals.find((p) => p.node_id === el.node_id && p.field === "text");
    $("elProposal").classList.toggle("hidden", !prop);
    if (prop) {
      $("elProposalText").textContent = prop.value;
      $("elProposalWho").textContent = `(from ${String(prop.author).startsWith("student:") ? "student " + prop.author.slice(8) : "a teacher"})`;
    }
    $("elNotes").innerHTML = el.notes.map((n) => `<li>${esc(n.text)} <button type="button" class="danger" data-note="${esc(n.note_id)}">Delete</button></li>`).join("");
  }

  async function refreshReview(message) {
    const keep = selected;
    review = await api("GET", `/api/v1/teacher/document/${encodeURIComponent(docId)}/review`);
    selected = keep;
    renderReadiness(); renderPages(); renderEditor();
    tell(`${message} Readiness is now ${review.readiness.score}.`);
  }

  async function guarded(fn) { try { await fn(); } catch (err) { tell(err.message); } }

  // Before class: models, voices, memory, disk, certificate (GET /api/v1/health/ready), spoken and listed.
  $("checkReady").addEventListener("click", () => guarded(async () => {
    tell("Checking…");
    const r = await fetch("/api/v1/health/ready");
    if (!r.ok) throw new Error("The check could not be run.");
    const report = await r.json();
    const list = $("readyList");
    list.innerHTML = "";
    report.checks.filter((c) => !c.ok || c.needed).forEach((c) => {
      const li = document.createElement("li");
      li.textContent = `${c.ok ? "Ready" : (c.needed ? "Problem" : "Note")}: ${c.name}: ${c.detail}`;
      list.appendChild(li);
    });
    tell(report.spoken);
  }));

  $("saveText").addEventListener("click", () => guarded(async () => {
    tell("Saving…");                 // the re-indexing behind a correction takes a few seconds: say something at once
    const el = current();
    if ($("elType").value !== el.type) await api("POST", `/api/v1/teacher/document/${encodeURIComponent(docId)}/corrections`, { node_id: selected, field: "type", value: $("elType").value });
    const d = await api("POST", `/api/v1/teacher/document/${encodeURIComponent(docId)}/corrections`, { node_id: selected, field: "text", value: $("elText").value });
    await refreshReview(d.spoken);
  }));
  $("markChecked").addEventListener("click", () => guarded(async () => {
    const d = await api("POST", `/api/v1/teacher/document/${encodeURIComponent(docId)}/checked`, { node_id: selected });
    await refreshReview(d.spoken);
  }));
  $("restoreEl").addEventListener("click", () => guarded(async () => {
    const d = await api("DELETE", `/api/v1/teacher/document/${encodeURIComponent(docId)}/corrections/${selected}`);
    await refreshReview(d.spoken);
  }));
  $("listenEl").addEventListener("click", () => {
    const el = current();
    if (el && el.audio_url) new Audio(el.audio_url).play().catch(() => tell("The recording could not be played."));
    else if (window.speechSynthesis) window.speechSynthesis.speak(new SpeechSynthesisUtterance(el ? el.text : ""));
  });
  $("addNote").addEventListener("click", () => guarded(async () => {
    const d = await api("POST", `/api/v1/teacher/document/${encodeURIComponent(docId)}/notes`, { node_id: selected, text: $("noteText").value });
    $("noteText").value = "";
    await refreshReview(d.spoken);
  }));
  $("elNotes").addEventListener("click", (e) => guarded(async () => {
    if (!e.target.dataset.note) return;
    await api("DELETE", `/api/v1/teacher/document/${encodeURIComponent(docId)}/notes/${e.target.dataset.note}`);
    await refreshReview("Note deleted.");
  }));

  // ---------- tasks ----------

  async function loadTasks() {
    const { tasks } = await api("GET", `/api/v1/teacher/document/${encodeURIComponent(docId)}/tasks`);
    $("taskList").innerHTML = tasks.map((t) => `<li>${esc(t.prompt)} <span class="pill">${t.generated ? "made from layout" : "yours"}</span>
      <button type="button" class="secondary" data-target="${esc(t.target_node)}">Show target</button>
      <button type="button" class="danger" data-task="${esc(t.task_id)}">Delete</button></li>`).join("") || `<li class="muted">No tasks yet.</li>`;
  }

  $("generateTasks").addEventListener("click", () => guarded(async () => {
    const d = await api("POST", `/api/v1/teacher/document/${encodeURIComponent(docId)}/tasks/generate`, { max_tasks: 6 });
    tell(d.spoken); loadTasks();
  }));
  $("useAsTarget").addEventListener("click", () => {
    $("taskForm").classList.remove("hidden");
    $("taskTarget").textContent = selected;
    $("taskPrompt").focus();
    tell("Type what the student should do, then Add task.");
  });
  $("taskForm").addEventListener("submit", (e) => { e.preventDefault(); guarded(async () => {
    await api("POST", `/api/v1/teacher/document/${encodeURIComponent(docId)}/tasks`, { prompt: $("taskPrompt").value, target_node: selected });
    $("taskPrompt").value = ""; $("taskForm").classList.add("hidden");
    tell("Task added."); loadTasks();
  }); });
  $("taskList").addEventListener("click", (e) => guarded(async () => {
    if (e.target.dataset.target) select(e.target.dataset.target, true);
    if (e.target.dataset.task) { await api("DELETE", `/api/v1/teacher/document/${encodeURIComponent(docId)}/tasks/${e.target.dataset.task}`); tell("Task deleted."); loadTasks(); }
  }));

  // ---------- insights ----------

  let lastInsights = null;
  async function loadInsights(speakIt) {
    const a = await api("GET", `/api/v1/teacher/document/${encodeURIComponent(docId)}/analytics`);
    lastInsights = a;
    heat = Object.fromEntries(a.heat.map((h) => [h.node_id, h.students]));
    $("insightSummary").textContent = a.spoken;
    $("insightRows").innerHTML = a.students.map((s) => `<tr><td class="codes">${esc(s.code)}</td><td>${s.turns}</td><td>${s.active_minutes}</td>
      <td>${s.coverage == null ? "–" : Math.round(100 * s.coverage) + "%"}</td><td>${s.lost_signals}</td><td>${s.failed_moves}</td><td>${s.unanswered_questions}</td>
      <td>${s.tasks_done}/${s.tasks_tried}</td></tr>`).join("") || `<tr><td colspan="8" class="muted">No student has opened this book yet.</td></tr>`;
    $("neverReached").innerHTML = a.never_reached.map((n) => `<li><button type="button" class="secondary" data-select="${esc(n.node_id)}">${esc(n.kind)} on page ${n.page}: ${esc(n.label)}</button></li>`).join("")
      || `<li class="muted">Every heading, picture and table was reached by someone (or nobody has started yet).</li>`;
    if (speakIt) tell(a.spoken);
  }
  $("neverReached").addEventListener("click", (e) => { if (e.target.dataset.select) select(e.target.dataset.select, true); });
  $("refreshInsights").addEventListener("click", () => guarded(() => loadInsights(true).then(renderPages)));
  $("speakInsights").addEventListener("click", () => lastInsights && tell(lastInsights.spoken));

  loadClasses().catch(() => tell("The server could not be reached."));
})();
