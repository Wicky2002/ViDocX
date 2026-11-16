const form = document.getElementById("uploadForm");
const statusEl = document.getElementById("status");
const languageWarningEl = document.getElementById("languageWarning");
const resultsEl = document.getElementById("results");
const playAllBtn = document.getElementById("playAllBtn");

const askSection = document.getElementById("askSection");
const askForm = document.getElementById("askForm");
const questionText = document.getElementById("questionText");
const recordBtn = document.getElementById("recordBtn");
const recordStatus = document.getElementById("recordStatus");
const answerBox = document.getElementById("answerBox");

let allElements = []; // [{ text, audioUrl }] in document order
let currentDocId = null;
let lastPlayedText = ""; // whatever paragraph was most recently heard -- the implicit subject of "simplify this"
let currentAudio = null; // the Audio object currently playing, if any -- lets voice commands act on "whatever is playing"
let currentPlaybackIndex = -1;
let mediaRecorder = null;
let recordedChunks = [];
let spaceHeld = false;

// The language the person speaks and hears, chosen by voice (or the keys 1, 2, 3) and remembered on this device.
// It is separate from the document's own language: a Sinhala-speaking child can read an English book and still
// be spoken to in Sinhala.
let uiLang = null;
try { uiLang = localStorage.getItem("vidocx_ui_lang"); } catch (e) { /* storage may be blocked: the choice just is not remembered */ }

// Speaking speed, set by voice ("slower", "faster", "normal speed") or the - and + keys, remembered on this device.
// It applies to every sound the page plays and to the browser's own voice.
let speechRate = 1;
try { speechRate = parseFloat(localStorage.getItem("vidocx_rate")) || 1; } catch (e) { /* not remembered */ }

function makeAudio(url) {
  const audio = new Audio(url);
  audio.playbackRate = speechRate;
  return audio;
}

function setSpeechRate(rate, fromServer) {
  speechRate = Math.min(1.8, Math.max(0.6, Math.round(rate * 100) / 100));
  if (currentAudio) currentAudio.playbackRate = speechRate;
  try { localStorage.setItem("vidocx_rate", String(speechRate)); } catch (e) { /* best effort */ }
  if (!fromServer && typeof savePrefs === "function") savePrefs();
}

// Display settings for students with some sight, remembered on this device and (for a signed-in student) on the
// server, so they follow the student to another device: high contrast, text size, and speech rate.
const TEXT_SIZES = ["", "text-large", "text-huge"];
let display = { contrast: false, size: 0 };
try { display = { ...display, ...JSON.parse(localStorage.getItem("vidocx_display") || "{}") }; } catch (e) { /* defaults */ }

function applyDisplay() {
  document.body.classList.toggle("high-contrast", !!display.contrast);
  TEXT_SIZES.forEach((c) => c && document.body.classList.remove(c));
  if (TEXT_SIZES[display.size]) document.body.classList.add(TEXT_SIZES[display.size]);
  const b = document.getElementById("toggleContrast");
  if (b) b.setAttribute("aria-pressed", String(!!display.contrast));
}

function saveDisplay() {
  applyDisplay();
  try { localStorage.setItem("vidocx_display", JSON.stringify(display)); } catch (e) { /* best effort */ }
  savePrefs();
}

async function savePrefs() {
  const s = window.vidocxStudent && window.vidocxStudent.session;
  if (!s) return;
  const form = new FormData();
  form.append("session", s);
  form.append("prefs", JSON.stringify({ rate: speechRate, contrast: !!display.contrast, size: display.size }));
  fetch("/api/v1/student/prefs", { method: "POST", body: form }).catch(() => {});
}

window.vidocxApplyPrefs = function (prefs) {
  if (!prefs) return;
  if (typeof prefs.rate === "number") setSpeechRate(prefs.rate, true);
  display = { contrast: !!prefs.contrast, size: Math.max(0, Math.min(2, prefs.size || 0)) };
  applyDisplay();
};

document.addEventListener("DOMContentLoaded", () => {
  applyDisplay();
  const c = document.getElementById("toggleContrast");
  if (c) c.addEventListener("click", () => { display.contrast = !display.contrast; saveDisplay(); });
  const smaller = document.getElementById("textSmaller");
  if (smaller) smaller.addEventListener("click", () => { display.size = Math.max(0, display.size - 1); saveDisplay(); });
  const bigger = document.getElementById("textBigger");
  if (bigger) bigger.addEventListener("click", () => { display.size = Math.min(2, display.size + 1); saveDisplay(); });
});

// The part under the finger (or being read aloud) is outlined on screen and scrolled into view.
function showAtFinger(index) {
  document.querySelectorAll(".element.at-finger").forEach((e) => e.classList.remove("at-finger"));
  if (window.vidocxGraphPanel && index !== null && index !== undefined && index >= 0) window.vidocxGraphPanel.finger(index);
  if (index === null || index === undefined || index < 0) return;
  const el = document.querySelector(`.element[data-audio-index="${index}"]`);
  if (el) {
    el.classList.add("at-finger");
    el.scrollIntoView({ block: "center", behavior: "smooth" });
  }
}

function setUiLang(lang) {
  uiLang = lang;
  try { localStorage.setItem("vidocx_ui_lang", lang); } catch (e) { /* best effort */ }
  document.documentElement.setAttribute("data-ui-lang", lang);
}

async function playLanguagePrompt() {
  // Spoken at the start, in all three languages one after another, until a language has been chosen.
  try {
    const response = await fetch("/api/v1/ui/language-prompt");
    const { prompts } = await response.json();
    for (const lang of ["en", "si", "ta"]) {
      if (!prompts[lang]) continue;
      await new Promise((resolve) => {
        const audio = makeAudio(prompts[lang]);
        audio.onended = resolve; audio.onerror = resolve;
        audio.play().catch(resolve);          // browsers may block sound before the first key press: then it simply stays silent
      });
      if (uiLang) return;
    }
  } catch (e) { /* the written prompt on the page is the fallback */ }
}

async function chooseLanguage(formData) {
  // Used before any document is open; /ask handles a language change once one is.
  try {
    const response = await fetch("/api/v1/ui/language", { method: "POST", body: formData });
    const data = await response.json();
    answerBox.textContent = data.answer;
    if (data.ok) setUiLang(data.lang);
    if (data.audio_url) makeAudio(data.audio_url).play().catch(() => {});
    else speak(data.answer);
  } catch (e) {
    speak("Sorry, I didn't catch that. Please try again.");
  }
}

document.addEventListener("keydown", (event) => {
  // 1, 2, 3 choose English, Sinhala, Tamil without speaking, for anyone who prefers a key.
  const keys = { "1": "en", "2": "si", "3": "ta" };
  if (!currentDocId && keys[event.key] && !["INPUT", "TEXTAREA"].includes(document.activeElement.tagName)) {
    const form = new FormData();
    form.append("utterance", { en: "English", si: "සිංහල", ta: "தமிழ்" }[keys[event.key]]);
    chooseLanguage(form);
  }
});

window.addEventListener("load", () => { if (!uiLang) playLanguagePrompt(); });

// Study logging (see modules/interaction_log.py): fire-and-forget, metadata
// only, and it must NEVER interfere with playback -- every failure is swallowed.
function logEvent(event, extra) {
  if (!currentDocId) return;
  try {
    fetch(`/api/v1/document/${currentDocId}/event`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ event, ...(extra || {}) }),
      keepalive: true,
    }).catch(() => {});
  } catch (e) { /* logging is best-effort */ }
}

function speak(text, onEnd) {
  // Browser-native speech synthesis for instant system feedback (readiness,
  // playback confirmations) -- deliberately NOT routed through the
  // gTTS/spatial-audio pipeline: these are UI status messages, not document
  // content, and shouldn't cost a network round-trip or depend on internet
  // at exactly the moment we're telling the user the system is ready.
  if (!window.speechSynthesis) return;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.rate = speechRate;
  if (onEnd) { utterance.onend = onEnd; utterance.onerror = onEnd; }
  window.speechSynthesis.speak(utterance);
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const fileInput = document.getElementById("pdfFile");
  if (!fileInput.files.length) return;

  const formData = new FormData();
  formData.append("file", fileInput.files[0]);
  // Study/ablation condition, e.g. /demo/?channels=no_spatial -- see
  // modules/virtual_display/channel_config.py. Absent means the server default.
  const channelsParam = new URLSearchParams(window.location.search).get("channels");
  if (channelsParam) formData.append("channels", channelsParam);
  // Opaque participant code for the study log, e.g. /demo/?participant=P07
  const participantParam = new URLSearchParams(window.location.search).get("participant");
  if (participantParam) formData.append("participant_id", participantParam);

  resultsEl.innerHTML = "";
  playAllBtn.disabled = true;
  allElements = [];
  lastPlayedText = "";
  currentPlaybackIndex = -1;
  if (currentAudio) { currentAudio.pause(); currentAudio = null; }
  statusEl.setAttribute("aria-busy", "true");
  statusEl.textContent = "Processing document";
  languageWarningEl.textContent = "";

  try {
    // The upload is queued as a background job so a long document never holds one request open;
    // this page then polls the job and shows what it is doing.
    const queued = await fetch("/api/v1/jobs", { method: "POST", body: formData });
    const job = await queued.json();
    if (!queued.ok) {
      throw new Error(job?.detail?.message || job?.detail?.error || "Upload failed");
    }
    if (window.vidocxGraphPanel) window.vidocxGraphPanel.watch(job.doc_id);   // draw the graph as it is built
    await waitForJob(job.job_id);
    const response = await fetch(`/api/v1/document/${encodeURIComponent(job.doc_id)}`);
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data?.detail?.error || "Could not load the processed document");
    }
    showDocument(data);
    loadLibrary();
  } catch (err) {
    statusEl.removeAttribute("aria-busy");
    statusEl.textContent = `Error: ${err.message}`;
  }
});

// Polls a processing job until it finishes, showing its stage and speaking each new stage once.
async function waitForJob(jobId) {
  let lastStage = "";
  for (;;) {
    const response = await fetch(`/api/v1/jobs/${jobId}`);
    const job = await response.json();
    if (!response.ok) throw new Error(job?.detail?.error || "Lost track of the job");
    if (job.status === "failed") throw new Error(job.error || "Processing failed");
    if (job.status === "done") return job;

    let text;
    if (job.status === "queued") {
      text = job.queue_position > 0 ? `Waiting — ${job.queue_position} document(s) ahead` : "Waiting to start";
    } else if (job.stage === "narrating" && job.total) {
      text = `Reading page ${Math.min(job.done + 1, job.total)} of ${job.total}`;
    } else {
      text = job.stage.charAt(0).toUpperCase() + job.stage.slice(1);
    }
    statusEl.textContent = text;
    if (job.stage !== lastStage && job.status === "running") { speak(text); lastStage = job.stage; }
    await new Promise((resolve) => setTimeout(resolve, 1500));
  }
}

// Everything that happens once a processed document is in hand -- fresh from a job or opened from the library.
function showDocument(data) {
  try {
    statusEl.removeAttribute("aria-busy");
    statusEl.textContent = `Done — ${data.elements_narrated} elements narrated across ${data.pages.length} page(s). Document language: ${data.document_language}.`;

    // Surfaced here, not spoken -- this upload step is already disclosed as
    // the one sighted-operator step in the workflow (see the teacher guide),
    // and this specific warning (legacy pre-Unicode Sinhala font) is exactly
    // the kind of thing a teacher should notice and judge before handing off
    // to a student, rather than the student silently hearing garbled audio.
    languageWarningEl.textContent = data.document_language_warning
      ? `⚠️ ${data.document_language_warning}`
      : "";

    currentDocId = data.doc_id;
    askSection.classList.remove("hidden");
    answerBox.textContent = "";

    renderResults(data);
    if (window.vidocxGraphPanel) window.vidocxGraphPanel.show(data.doc_id);
    if (window.vidocxPointer) window.vidocxPointer.setDocument(data);
    speak("Document ready. Press and hold spacebar and say start to begin.");
    if (window.vidocxStudent) window.vidocxStudent.documentOpened(data.doc_id);
  } catch (err) {
    statusEl.removeAttribute("aria-busy");
    statusEl.textContent = `Error: ${err.message}`;
  }
}

// The library: documents already processed (they survive a server restart), opened with no waiting.
const libraryList = document.getElementById("libraryList");

async function loadLibrary() {
  if (!libraryList) return;
  try {
    const response = await fetch("/api/v1/library");
    const { documents } = await response.json();
    libraryList.innerHTML = "";
    if (!documents.length) {
      libraryList.textContent = "No documents have been processed yet.";
      return;
    }
    documents.forEach((d) => {
      const li = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      const languageName = { en: "English", si: "Sinhala", ta: "Tamil" }[d.language] || d.language;
      const when = new Date(d.created_at * 1000).toLocaleString();
      button.textContent = `${d.title} — ${languageName}, ${d.pages} page${d.pages === 1 ? "" : "s"}, processed ${when}`;
      button.addEventListener("click", async () => {
        statusEl.textContent = "Opening document";
        try {
          const r = await fetch(`/api/v1/document/${encodeURIComponent(d.doc_id)}`);
          const data = await r.json();
          if (!r.ok) throw new Error(data?.detail?.error || "Could not open the document");
          if (currentAudio) { currentAudio.pause(); currentAudio = null; }
          lastPlayedText = "";
          currentPlaybackIndex = -1;
          showDocument(data);
        } catch (err) {
          statusEl.textContent = `Error: ${err.message}`;
        }
      });
      li.appendChild(button);
      libraryList.appendChild(li);
    });
  } catch (e) {
    libraryList.textContent = "The library could not be loaded.";
  }
}
loadLibrary();

function renderResults(data) {
  // Shows the extracted text visually (useful for sighted testers and for
  // NVDA users navigating the page structure), but deliberately does NOT
  // create a play button per element -- a blind user can't see or
  // precisely target a control next to specific invisible text. Playback
  // is entirely programmatic now, driven by voice/keyboard, not by finding
  // and clicking N separate buttons.
  resultsEl.innerHTML = "";
  allElements = [];

  data.pages.forEach((page) => {
    const pageHeading = document.createElement("h2");
    pageHeading.textContent = `Page ${page.page_number + 1}`;
    resultsEl.appendChild(pageHeading);

    page.elements.forEach((el) => {
      const div = document.createElement("div");
      div.className = `element ${el.type}`;

      const badge = document.createElement("span");
      badge.className = "badge";
      badge.textContent = el.type;
      div.appendChild(badge);

      const text = document.createElement("p");
      text.textContent = el.text;
      div.appendChild(text);

      if (el.audio_url) {
        div.dataset.audioIndex = String(allElements.length);   // ties the on-screen part to its place in the narration
        // originalText backs "read that exactly" -- el.text is now a gist
        // by default for body paragraphs (the "semantic retina" layer),
        // so context sent to /ask must be the ORIGINAL wording, not the
        // gist, or "simplify this"/"read that exactly" would operate on
        // an already-simplified version instead of the true source.
        allElements.push({ text: el.text, originalText: el.original_text || el.text, audioUrl: el.audio_url, type: el.type, region: el.region });
      }

      resultsEl.appendChild(div);
    });
  });

  playAllBtn.disabled = allElements.length === 0;
}

// --- Playback: driven by voice commands (start/pause/next/previous) or
// the one "Play Document in Order" button -- never a per-paragraph control.

function pausePlayback() {
  if (currentAudio && !currentAudio.paused) {
    currentAudio.pause();
    logEvent("pause", { index: currentPlaybackIndex });
  }
}

function playElementAt(index) {
  if (index >= allElements.length) {
    statusEl.textContent = "Finished playing document.";
    offerQuestions();
    return;
  }
  if (index < 0) index = 0;

  currentPlaybackIndex = index;
  showAtFinger(index);
  statusEl.textContent = `Playing element ${index + 1} of ${allElements.length}`;
  lastPlayedText = allElements[index].originalText;
  currentAudio = makeAudio(allElements[index].audioUrl);
  logEvent("play_start", { index, element_type: allElements[index].type, region: allElements[index].region });
  currentAudio.onended = () => { logEvent("play_end", { index }); playElementAt(index + 1); };
  currentAudio.onerror = () => playElementAt(index + 1);
  currentAudio.play();
}

// End of the lesson: offer a few questions by voice. The student's next turn ("yes" / "no", then the answers) goes
// through askQuestion as usual; the server keeps track of the question session.
let questionsOffered = null;
async function offerQuestions() {
  if (!currentDocId || questionsOffered === currentDocId) return;
  questionsOffered = currentDocId;
  const form = new FormData();
  if (uiLang) form.append("ui_lang", uiLang);
  const studentSession = window.vidocxStudent && window.vidocxStudent.session;
  if (studentSession) form.append("session", studentSession);
  try {
    const r = await fetch(`/api/v1/document/${currentDocId}/quiz/offer`, { method: "POST", body: form });
    if (!r.ok) return;
    const data = await r.json();
    answerBox.textContent = data.answer;
    if (data.audio_url) makeAudio(data.audio_url).play().catch(() => {}); else speak(data.answer);
  } catch (e) { /* the questions are optional */ }
}

function handlePlaybackCommand(command) {
  switch (command) {
    case "start":
      if (currentAudio && currentAudio.paused && currentPlaybackIndex >= 0) {
        currentAudio.play(); // resume where we left off, not from the top
        logEvent("resume", { index: currentPlaybackIndex });
      } else {
        playElementAt(0);
      }
      break;
    case "pause":
      pausePlayback();
      break;
    case "next":
      playElementAt(currentPlaybackIndex + 1);
      break;
    case "previous":
      playElementAt(Math.max(0, currentPlaybackIndex - 1));
      break;
    case "replay":
      playElementAt(Math.max(0, currentPlaybackIndex));      // the part being read, from its start
      break;
    case "rate_slower":
      setSpeechRate(speechRate - 0.15);
      break;
    case "rate_faster":
      setSpeechRate(speechRate + 0.15);
      break;
    case "rate_normal":
      setSpeechRate(1);
      break;
  }
}

playAllBtn.addEventListener("click", () => {
  if (!allElements.length) return;
  playElementAt(0);
});

// --- Ask a question, or say "simplify this"/"explain that"/"start"/"pause"/
// "next"/"previous" -- ONE control does all of it, since a blind user can't
// see or precisely target separate buttons for each of these.

async function askQuestion(formData) {
  if (!currentDocId) return;

  formData.append("context_text", lastPlayedText);
  if (uiLang) formData.append("ui_lang", uiLang);
  // A signed-in student has their own place in the book (and their turns count for their teacher's view).
  const studentSession = window.vidocxStudent && window.vidocxStudent.session;
  if (studentSession) formData.append("session", studentSession);

  answerBox.textContent = "";
  answerBox.setAttribute("aria-busy", "true");

  try {
    const response = await fetch(`/api/v1/document/${currentDocId}/ask`, {
      method: "POST",
      body: formData,
    });
    const data = await response.json();

    if (!response.ok) {
      if (data?.detail?.spoken) {            // e.g. "One moment please" when this device is asking faster than answers come
        answerBox.removeAttribute("aria-busy");
        answerBox.textContent = data.detail.spoken;
        speak(data.detail.spoken);
        return;
      }
      throw new Error(data?.detail?.error || "Could not get an answer");
    }

    answerBox.removeAttribute("aria-busy");
    // Speaking or typing in another language switches to it: keep answering in that language from now on.
    if (data.language_switched && data.ui_lang) setUiLang(data.ui_lang);

    if (data.mode === "language_switch") {
      setUiLang(data.ui_lang);
      answerBox.textContent = data.answer;
      if (data.audio_url) makeAudio(data.audio_url).play().catch(() => {});
      return;
    }

    if (["spatial", "picture", "help", "smalltalk", "clarify", "repeat", "spell", "passage", "quiz"].includes(data.mode)) {
      // Moving around the page by voice: say what is there (the sound comes from where it is), and make
      // "next" / "previous" carry on from this spot.
      answerBox.textContent = data.answer;
      if (data.node_id && window.vidocxGraphPanel) window.vidocxGraphPanel.fingerNode(data.node_id);
      if (data.jump_to_index !== null && data.jump_to_index !== undefined) {
        currentPlaybackIndex = data.jump_to_index - 1;
        showAtFinger(data.jump_to_index);
      }
      if (data.audio_url) {
        const audio = makeAudio(data.audio_url);
        audio.addEventListener("play", () => { lastPlayedText = data.answer; });
        audio.play().catch(() => {});
      } else {
        speak(data.answer);
      }
      return;
    }

    if (data.mode === "playback_control") {
      answerBox.textContent = data.answer;
      handlePlaybackCommand(data.command);     // a speed change first, so its confirmation is heard at the new speed
      speak(data.answer);
      return;
    }

    if (data.mode === "outline_jump") {
      // Voice navigation by section: announce it, then start playing from that heading.
      answerBox.textContent = data.answer;
      if (currentAudio) { currentAudio.pause(); }
      const target = data.jump_to_index;
      speak(data.answer, () => { if (target !== null && target !== undefined) playElementAt(target); });
      return;
    }

    answerBox.innerHTML = "";

    const questionLabels = { simplify: "Simplify", verbatim: "Read exactly", explain_visual: "Explain", spatial_jump: "Go to", outline_list: "Sections" };
    const answerLabels = { simplify: "Simplified", verbatim: "Verbatim", explain_visual: "Explanation", spatial_jump: "Found", outline_list: "Outline" };

    const questionLine = document.createElement("p");
    questionLine.innerHTML = `<strong>${questionLabels[data.mode] || "Q"}:</strong> ${data.question}`;
    answerBox.appendChild(questionLine);

    const answerLine = document.createElement("p");
    answerLine.innerHTML = `<strong>${answerLabels[data.mode] || "A"}:</strong> ${data.answer}`;
    answerBox.appendChild(answerLine);

    if (data.audio_url) {
      const audio = makeAudio(data.audio_url);
      audio.addEventListener("play", () => { lastPlayedText = data.answer; });
      audio.play();
    }
  } catch (err) {
    answerBox.removeAttribute("aria-busy");
    answerBox.textContent = `Error: ${err.message}`;
    // A blind user relying on this app for all feedback gets nothing at all
    // from a visual-only error message -- confirmed as a real gap live
    // during the viva (a failed voice question was completely silent).
    // Spoken feedback here matters more than the exact wording, so keep it
    // short and always actionable ("try again") rather than echoing the
    // raw technical error message.
    speak("Sorry, I didn't catch that. Please try again.");
  }
}

askForm.addEventListener("submit", (event) => {
  event.preventDefault();
  if (!questionText.value.trim()) return;

  const formData = new FormData();
  formData.append("question", questionText.value.trim());
  askQuestion(formData);
  questionText.value = "";
});

// --- Voice input: push-to-talk on the Record button (click to toggle) or
// the Spacebar (press and hold) -- either way, the same recording flow.

async function startRecording() {
  if (mediaRecorder && mediaRecorder.state === "recording") return;

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    recordStatus.textContent = "Voice recording isn't supported in this browser -- use the text field instead.";
    return;
  }

  // Pause whatever's playing so the mic isn't competing with narration audio.
  pausePlayback();

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recordedChunks = [];
    mediaRecorder = new MediaRecorder(stream);

    mediaRecorder.ondataavailable = (event) => {
      if (event.data.size > 0) recordedChunks.push(event.data);
    };

    const startedAt = Date.now();
    mediaRecorder.onstop = () => {
      logEvent("record_stop");
      recordBtn.classList.remove("recording");
      recordBtn.textContent = "🎤 Record";
      stream.getTracks().forEach((track) => track.stop());
      if (Date.now() - startedAt < 400) {
        // a tap, not speech: nothing to send
        recordStatus.textContent = "Too short. Hold Space (or Record) while you speak.";
        return;
      }
      recordStatus.textContent = "Processing...";

      const blob = new Blob(recordedChunks, { type: "audio/webm" });
      const formData = new FormData();
      formData.append("audio", blob, "question.webm");
      (currentDocId ? askQuestion(formData) : chooseLanguage(formData)).then(() => {
        recordStatus.textContent = "";
      });
    };

    mediaRecorder.start();
    logEvent("record_start");
    recordBtn.classList.add("recording");
    recordBtn.textContent = "⏹ Listening...";
    recordStatus.textContent = "Listening...";
  } catch (err) {
    recordStatus.textContent = `Microphone access failed: ${err.message}. Use the text field instead.`;
  }
}

function stopRecording() {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
  }
}

recordBtn.addEventListener("click", () => {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    stopRecording();
  } else {
    startRecording();
  }
});

// Push-to-talk: press and hold Spacebar anywhere on the page (except while
// actually typing in the text field) to record, release to send. This is
// the primary way a blind user is expected to interact with the whole
// system -- large, needs no visual targeting, and pausing playback on
// keydown is what makes "interrupt mid-audio to ask a question" work
// without needing echo-cancelled always-on listening.
document.addEventListener("keydown", (event) => {
  if (event.code !== "Space") return;
  const activeTag = document.activeElement ? document.activeElement.tagName : "";
  if (activeTag === "INPUT" || activeTag === "TEXTAREA") return; // don't hijack typing
  if (spaceHeld) return; // ignore key-repeat while held
  spaceHeld = true;
  event.preventDefault();
  startRecording();
});

document.addEventListener("keyup", (event) => {
  if (event.code !== "Space") return;
  if (!spaceHeld) return;
  spaceHeld = false;
  event.preventDefault();
  stopRecording();
});

// Keyboard control: everything the finger does by voice also has a key, so nothing depends on the microphone
// (backlog item 16). Each key sends the same words a person would say, so it is handled exactly like speech.
// Space is talk; 1 to 3 choose the language; T, D and N are the student's task keys (student.js).
const KEY_COMMANDS = {
  ArrowLeft: "move left", ArrowRight: "move right", ArrowUp: "move up", ArrowDown: "move down",
  Enter: "what is around", Backspace: "go back to where I was", PageDown: "next page", PageUp: "previous page",
  w: "where am I", r: "repeat that", h: "help", o: "give me a short overview", m: "give me a detailed overview",
  b: "bookmark this", g: "go to my bookmark", l: "list my bookmarks", e: "where is that in the book",
  "-": "speak slower", "+": "speak faster", "=": "speak faster", "0": "normal speed", p: "play that part again",
};

document.addEventListener("keydown", (event) => {
  if (!currentDocId || event.ctrlKey || event.altKey || event.metaKey) return;
  const tag = document.activeElement ? document.activeElement.tagName : "";
  if (["INPUT", "TEXTAREA", "SELECT", "BUTTON", "A"].includes(tag) && !event.key.startsWith("Arrow")) return;
  if (["INPUT", "TEXTAREA", "SELECT"].includes(tag)) return;
  if (event.key === "c" || event.key === "C") { display.contrast = !display.contrast; saveDisplay(); speak(display.contrast ? "High contrast on." : "High contrast off."); return; }
  if (event.key === "]") { display.size = Math.min(2, display.size + 1); saveDisplay(); speak("Bigger text."); return; }
  if (event.key === "[") { display.size = Math.max(0, display.size - 1); saveDisplay(); speak("Smaller text."); return; }
  const words = KEY_COMMANDS[event.key] || KEY_COMMANDS[event.key.toLowerCase()];
  if (!words) return;
  event.preventDefault();
  const formData = new FormData();
  formData.append("question", words);
  askQuestion(formData);
});
