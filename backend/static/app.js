const form = document.getElementById("uploadForm");
const statusEl = document.getElementById("status");
const resultsEl = document.getElementById("results");
const playAllBtn = document.getElementById("playAllBtn");

let allAudioUrls = [];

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
    statusEl.textContent = `Done — ${data.elements_narrated} elements narrated across ${data.pages.length} page(s).`;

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
