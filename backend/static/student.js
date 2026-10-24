// A student in a class: join with the six-digit code, open an assigned book, and work through the teacher's
// exploration tasks by keyboard (T hears the task, D says "I am there", N moves to the next task).
// Everything is spoken; nothing needs the screen.
(function () {
  const joinForm = document.getElementById("joinForm");
  if (!joinForm) return;
  const codeInput = document.getElementById("classCode");
  const joinStatus = document.getElementById("joinStatus");
  const assignmentList = document.getElementById("assignmentList");

  const student = { session: null, docId: null, tasks: [], taskIndex: 0, taskStarted: 0, turnsAtStart: 0 };
  window.vidocxStudent = student;
  try { student.session = sessionStorage.getItem("vidocx_session"); } catch (e) { /* not remembered */ }

  function say(text) {
    joinStatus.textContent = text;
    if (window.speechSynthesis) {
      window.speechSynthesis.cancel();
      window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));
    }
  }

  function showAssignments(assignments) {
    assignmentList.innerHTML = "";
    assignments.forEach((a) => {
      const li = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = `Open: ${a.title || a.doc_id}`;
      button.addEventListener("click", async () => {
        const r = await fetch(`/api/v1/document/${encodeURIComponent(a.doc_id)}`);
        const data = await r.json();
        if (r.ok) showDocument(data); else say("That book could not be opened.");
      });
      li.appendChild(button);
      assignmentList.appendChild(li);
    });
  }

  joinForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const form = new FormData();
    form.append("code", codeInput.value);
    try {
      const r = await fetch("/api/v1/student/join", { method: "POST", body: form });
      const data = await r.json();
      if (!r.ok) { say((data.detail && data.detail.spoken) || "That code was not found."); return; }
      student.session = data.session;
      try { sessionStorage.setItem("vidocx_session", data.session); } catch (e) { /* best effort */ }
      codeInput.value = "";
      showAssignments(data.assignments);
      try {                                            // the student's own display and speed settings, from any device
        const pr = await fetch(`/api/v1/student/prefs?session=${encodeURIComponent(data.session)}`);
        if (pr.ok && window.vidocxApplyPrefs) window.vidocxApplyPrefs((await pr.json()).prefs);
      } catch (e) { /* settings are optional */ }
      say(data.spoken + (data.assignments.length ? " Press Tab to reach the first book." : ""));
    } catch (e) {
      say("Sorry, joining did not work. Please try again.");
    }
  });

  // The teacher's announcements: asked for every few seconds while signed in, spoken as soon as they arrive.
  async function pollAnnouncements() {
    if (!student.session) return;
    try {
      const r = await fetch(`/api/v1/student/announcements?session=${encodeURIComponent(student.session)}`);
      if (!r.ok) return;
      const { announcements } = await r.json();
      announcements.forEach((a) => say(`Message from your teacher: ${a.text}`));
    } catch (e) { /* the next poll will try again */ }
  }
  setInterval(pollAnnouncements, 8000);

  student.documentOpened = async function (docId) {
    student.docId = docId;
    student.tasks = [];
    student.taskIndex = 0;
    if (!student.session) return;
    try {
      const r = await fetch(`/api/v1/document/${encodeURIComponent(docId)}/tasks?session=${encodeURIComponent(student.session)}`);
      if (!r.ok) return;
      student.tasks = (await r.json()).tasks;
      student.taskStarted = Date.now();
      if (student.tasks.length) {
        setTimeout(() => say(`You have ${student.tasks.length} task${student.tasks.length === 1 ? "" : "s"}. Press T to hear the first.`), 3500);
      }
    } catch (e) { /* tasks are optional */ }
  };

  async function checkTask() {
    const task = student.tasks[student.taskIndex];
    if (!task) { say("There are no tasks for this book."); return; }
    const form = new FormData();
    form.append("session", student.session);
    form.append("seconds", String((Date.now() - student.taskStarted) / 1000));
    form.append("ui_lang", document.documentElement.getAttribute("data-ui-lang") || "en");
    const r = await fetch(`/api/v1/document/${encodeURIComponent(student.docId)}/tasks/${task.task_id}/check`, { method: "POST", body: form });
    const data = await r.json();
    if (!r.ok) { say("That task could not be checked."); return; }
    if (data.done) {
      student.taskIndex += 1;
      student.taskStarted = Date.now();
      const next = student.tasks[student.taskIndex];
      say(data.answer + (next ? ` Next task: ${next.prompt}` : " That was the last task."));
    } else {
      say(data.answer);
    }
  }

  document.addEventListener("keydown", (event) => {
    if (!student.docId || !student.session) return;
    if (["INPUT", "TEXTAREA"].includes(document.activeElement.tagName) || event.ctrlKey || event.altKey || event.metaKey) return;
    const key = event.key.toLowerCase();
    if (key === "t") {
      const task = student.tasks[student.taskIndex];
      say(task ? `Task ${student.taskIndex + 1}: ${task.prompt}` : "There are no more tasks.");
    } else if (key === "d") {
      checkTask();
    } else if (key === "n") {
      if (student.taskIndex < student.tasks.length - 1) {
        student.taskIndex += 1;
        student.taskStarted = Date.now();
        say(`Task ${student.taskIndex + 1}: ${student.tasks[student.taskIndex].prompt}`);
      } else {
        say("That was the last task.");
      }
    }
  });
})();
