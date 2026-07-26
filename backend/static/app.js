const form = document.getElementById("uploadForm");
const statusEl = document.getElementById("status");
const resultsEl = document.getElementById("results");
const playAllBtn = document.getElementById("playAllBtn");

const askSection = document.getElementById("askSection");
const askForm = document.getElementById("askForm");
const questionText = document.getElementById("questionText");
const recordBtn = document.getElementById("recordBtn");
const recordStatus = document.getElementById("recordStatus");
const answerBox = document.getElementById("answerBox");

let allElements = []; // [{ text, audioUrl }] in document order -- backs both "Play in Order" and "last played" tracking
let currentDocId = null;
let lastPlayedText = ""; // whatever paragraph was most recently heard -- the implicit subject of "simplify this"
let mediaRecorder = null;
let recordedChunks = [];

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const fileInput = document.getElementById("pdfFile");
  if (!fileInput.files.length) return;

  const formData = new FormData();
  formData.append("file", fileInput.files[0]);

  resultsEl.innerHTML = "";
  playAllBtn.disabled = true;
  allElements = [];
  lastPlayedText = "";
  statusEl.setAttribute("aria-busy", "true");
  statusEl.textContent = "Processing document";

  try {
    const response = await fetch("/api/v1/document/process", {
      method: "POST",
      body: formData,
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data?.detail?.message || data?.detail?.error || "Processing failed");
    }

    statusEl.removeAttribute("aria-busy");
    statusEl.textContent = `Done — ${data.elements_narrated} elements narrated across ${data.pages.length} page(s). Document language: ${data.document_language}.`;

    currentDocId = data.doc_id;
    askSection.classList.remove("hidden");
    answerBox.textContent = "";

    renderResults(data);
  } catch (err) {
    statusEl.removeAttribute("aria-busy");
    statusEl.textContent = `Error: ${err.message}`;
  }
});

function renderResults(data) {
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
        const audio = document.createElement("audio");
        audio.controls = true;
        audio.src = el.audio_url;
        // Tracks "what was just heard" automatically as narration plays --
        // no button to find or click. This is what makes "simplify this"
        // (spoken through the same mic control used for questions) work
        // without any visual, per-paragraph affordance a blind user would
        // have no way to locate on screen.
        audio.addEventListener("play", () => { lastPlayedText = el.text; });
        div.appendChild(audio);
        allElements.push({ text: el.text, audioUrl: el.audio_url });
      }

      resultsEl.appendChild(div);
    });
  });

  playAllBtn.disabled = allElements.length === 0;
}

playAllBtn.addEventListener("click", () => {
  if (!allElements.length) return;
  playSequence(0);
});

function playSequence(index) {
  if (index >= allElements.length) {
    statusEl.textContent = "Finished playing document.";
    return;
  }
  statusEl.textContent = `Playing element ${index + 1} of ${allElements.length}`;
  lastPlayedText = allElements[index].text;
  const audio = new Audio(allElements[index].audioUrl);
  audio.onended = () => playSequence(index + 1);
  audio.onerror = () => playSequence(index + 1);
  audio.play();
}

// --- Ask a question, or say "simplify this"/"explain that" about
// whatever was last played -- ONE control does both, since a blind user
// can't see or precisely target a separate button next to specific text.

async function askQuestion(formData) {
  if (!currentDocId) return;

  formData.append("context_text", lastPlayedText);

  answerBox.textContent = "";
  answerBox.setAttribute("aria-busy", "true");

  try {
    const response = await fetch(`/api/v1/document/${currentDocId}/ask`, {
      method: "POST",
      body: formData,
    });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data?.detail?.error || "Could not get an answer");
    }

    answerBox.removeAttribute("aria-busy");
    answerBox.innerHTML = "";

    const questionLine = document.createElement("p");
    questionLine.innerHTML = `<strong>${data.mode === "simplify" ? "Simplify" : "Q"}:</strong> ${data.question}`;
    answerBox.appendChild(questionLine);

    const answerLine = document.createElement("p");
    answerLine.innerHTML = `<strong>${data.mode === "simplify" ? "Simplified" : "A"}:</strong> ${data.answer}`;
    answerBox.appendChild(answerLine);

    if (data.audio_url) {
      const audio = document.createElement("audio");
      audio.controls = true;
      audio.autoplay = true;
      audio.src = data.audio_url;
      audio.addEventListener("play", () => { lastPlayedText = data.answer; });
      answerBox.appendChild(audio);
    }
  } catch (err) {
    answerBox.removeAttribute("aria-busy");
    answerBox.textContent = `Error: ${err.message}`;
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

recordBtn.addEventListener("click", async () => {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    return;
  }

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    recordStatus.textContent = "Voice recording isn't supported in this browser -- use the text field instead.";
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recordedChunks = [];
    mediaRecorder = new MediaRecorder(stream);

    mediaRecorder.ondataavailable = (event) => {
      if (event.data.size > 0) recordedChunks.push(event.data);
    };

    mediaRecorder.onstop = () => {
      recordBtn.classList.remove("recording");
      recordBtn.textContent = "🎤 Record question";
      recordStatus.textContent = "Processing...";
      stream.getTracks().forEach((track) => track.stop());

      const blob = new Blob(recordedChunks, { type: "audio/webm" });
      const formData = new FormData();
      formData.append("audio", blob, "question.webm");
      askQuestion(formData).then(() => {
        recordStatus.textContent = "";
      });
    };

    mediaRecorder.start();
    recordBtn.classList.add("recording");
    recordBtn.textContent = "⏹ Stop recording";
    recordStatus.textContent = "Recording... click again to stop.";
  } catch (err) {
    recordStatus.textContent = `Microphone access failed: ${err.message}. Use the text field instead.`;
  }
});
