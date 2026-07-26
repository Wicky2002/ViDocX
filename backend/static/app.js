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

let allAudioUrls = [];
let currentDocId = null;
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
  allAudioUrls = [];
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
  allAudioUrls = [];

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
        div.appendChild(audio);
        allAudioUrls.push(el.audio_url);
      }

      // Verbatim reading stays the default for headers/body text -- this
      // button is the opt-in path to an AI-simplified rewrite, not
      // something forced on every paragraph automatically.
      if (el.type === "header" || el.type === "body") {
        const simplifyBtn = document.createElement("button");
        simplifyBtn.type = "button";
        simplifyBtn.className = "simplify-btn";
        simplifyBtn.textContent = "Simplify this";
        simplifyBtn.addEventListener("click", () => simplifyElement(el.text, div, simplifyBtn));
        div.appendChild(simplifyBtn);
      }

      resultsEl.appendChild(div);
    });
  });

  playAllBtn.disabled = allAudioUrls.length === 0;
}

playAllBtn.addEventListener("click", () => {
  if (!allAudioUrls.length) return;
  playSequence(0);
});

function playSequence(index) {
  if (index >= allAudioUrls.length) {
    statusEl.textContent = "Finished playing document.";
    return;
  }
  statusEl.textContent = `Playing element ${index + 1} of ${allAudioUrls.length}`;
  const audio = new Audio(allAudioUrls[index]);
  audio.onended = () => playSequence(index + 1);
  audio.onerror = () => playSequence(index + 1);
  audio.play();
}

// --- Simplify: on-demand plain-language rewrite of a single paragraph ---
// Opt-in, per-paragraph -- verbatim narration above is still the default.

async function simplifyElement(originalText, containerDiv, button) {
  if (!currentDocId) return;

  button.disabled = true;
  button.textContent = "Simplifying...";

  try {
    const formData = new FormData();
    formData.append("text", originalText);

    const response = await fetch(`/api/v1/document/${currentDocId}/simplify`, {
      method: "POST",
      body: formData,
    });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data?.detail?.error || "Could not simplify this text");
    }

    const existing = containerDiv.querySelector(".simplified-result");
    if (existing) existing.remove();

    const result = document.createElement("div");
    result.className = "simplified-result";

    const label = document.createElement("p");
    label.innerHTML = data.was_simplified
      ? "<strong>Simplified:</strong>"
      : "<em>Could not simplify -- showing original text.</em>";
    result.appendChild(label);

    const simplifiedText = document.createElement("p");
    simplifiedText.textContent = data.simplified;
    result.appendChild(simplifiedText);

    if (data.audio_url) {
      const audio = document.createElement("audio");
      audio.controls = true;
      audio.autoplay = true;
      audio.src = data.audio_url;
      result.appendChild(audio);
    }

    containerDiv.appendChild(result);
  } catch (err) {
    const errorMsg = document.createElement("p");
    errorMsg.textContent = `Error: ${err.message}`;
    containerDiv.appendChild(errorMsg);
  } finally {
    button.disabled = false;
    button.textContent = "Simplify this";
  }
}

// --- Q&A: ask a question about the processed document, by voice or by typing ---

async function askQuestion(formData) {
  if (!currentDocId) return;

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
    questionLine.innerHTML = `<strong>Q:</strong> ${data.question}`;
    answerBox.appendChild(questionLine);

    const answerLine = document.createElement("p");
    answerLine.innerHTML = `<strong>A:</strong> ${data.answer}`;
    answerBox.appendChild(answerLine);

    if (data.audio_url) {
      const audio = document.createElement("audio");
      audio.controls = true;
      audio.autoplay = true;
      audio.src = data.audio_url;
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
      recordStatus.textContent = "Processing your question...";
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
