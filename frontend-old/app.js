const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const browseBtn = document.getElementById("browseBtn");
const previewSection = document.getElementById("previewSection");
const previewImg = document.getElementById("previewImg");
const classifyBtn = document.getElementById("classifyBtn");
const clearBtn = document.getElementById("clearBtn");
const resultsSection = document.getElementById("resultsSection");
const resultMain = document.getElementById("resultMain");
const geminiBody = document.getElementById("geminiBody");
const toast = document.getElementById("toast");
const loadingOverlay = document.getElementById("loadingOverlay");
const loadingText = document.getElementById("loadingText");

let currentFilename = null;
let objectUrl = null;

function showToast(msg) {
  if (!toast) return;
  toast.textContent = msg;
  toast.hidden = false;
  toast.classList.add("show");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => {
    toast.classList.remove("show");
    setTimeout(() => {
      toast.hidden = true;
    }, 400);
  }, 4200);
}

function setLoading(on, text = "Working…") {
  if (loadingText) loadingText.textContent = text;
  if (loadingOverlay) loadingOverlay.hidden = !on;
  if (classifyBtn) classifyBtn.disabled = on;
}

function revokePreview() {
  if (objectUrl) {
    URL.revokeObjectURL(objectUrl);
    objectUrl = null;
  }
}

async function readJsonResponse(res) {
  const text = await res.text();
  try {
    return JSON.parse(text);
  } catch {
    const hint = res.ok
      ? "Unexpected response from server."
      : `HTTP ${res.status}. Start the backend: cd backend && python app.py`;
    throw new Error(hint);
  }
}

function networkMessage(err) {
  if (err instanceof TypeError && String(err.message).toLowerCase().includes("fetch")) {
    return "Cannot reach the server. Run: cd backend && python app.py then open http://127.0.0.1:5000";
  }
  return err.message || "Request failed";
}

(async function checkEnvironment() {
  if (window.location.protocol === "file:") {
    const el = document.getElementById("fileBanner");
    if (el) el.hidden = false;
    return;
  }
  try {
    const res = await fetch("/api/health", { method: "GET" });
    if (!res.ok) throw new Error();
  } catch {
    const el = document.getElementById("serverBanner");
    if (el) el.hidden = false;
  }
})();

(async function refreshModelFooter() {
  if (window.location.protocol === "file:") return;
  try {
    const res = await fetch("/api/model");
    const data = await readJsonResponse(res);
    const line = document.getElementById("modelFooterLine");
    const hint = document.getElementById("modelFooterHint");
    if (!line || !hint) return;
    if (data.loaded && data.weights_path) {
      line.innerHTML = `Model loaded · <code>${escapeHtml(data.weights_path)}</code> · 224×224, ImageNet normalization`;
      hint.hidden = true;
    } else {
      line.textContent = "Classifier weights not loaded yet.";
      hint.hidden = false;
      hint.textContent = data.message || "Add best_hlmmat.pth or set MODEL_PATH in .env";
    }
  } catch {
    /* ignore */
  }
})();

async function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    showToast("Please choose an image file.");
    return;
  }
  setLoading(true, "Uploading…");
  if (resultsSection) resultsSection.hidden = true;
  const fd = new FormData();
  fd.append("image", file);
  try {
    const res = await fetch("/api/upload", { method: "POST", body: fd });
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(data.error || "Upload failed");
    currentFilename = data.filename;
    revokePreview();
    objectUrl = URL.createObjectURL(file);
    if (previewImg) previewImg.src = objectUrl;
    if (previewSection) previewSection.hidden = false;
    showToast("Image saved. Ready to classify.");
  } catch (e) {
    showToast(networkMessage(e));
    currentFilename = null;
  } finally {
    setLoading(false);
  }
}

if (browseBtn && fileInput) {
  browseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });
}

if (fileInput) {
  fileInput.addEventListener("change", () => {
    const f = fileInput.files && fileInput.files[0];
    if (f) handleFile(f);
    fileInput.value = "";
  });
}

if (dropZone && fileInput) {
  dropZone.addEventListener("click", () => fileInput.click());

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });

  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));

  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) handleFile(f);
  });
}

if (clearBtn) {
  clearBtn.addEventListener("click", () => {
    currentFilename = null;
    revokePreview();
    if (previewImg) previewImg.removeAttribute("src");
    if (previewSection) previewSection.hidden = true;
    if (resultsSection) resultsSection.hidden = true;
  });
}

function formatPct(x) {
  return `${(x * 100).toFixed(1)}%`;
}

if (classifyBtn) {
  classifyBtn.addEventListener("click", async () => {
    if (!currentFilename) {
      showToast("Upload an image first.");
      return;
    }
    setLoading(true, "Classifying & fetching info…");
    try {
      const res = await fetch("/api/classify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: currentFilename }),
      });
      const data = await readJsonResponse(res);
      if (!res.ok) throw new Error(data.error || "Classification failed");

      if (resultMain) {
        resultMain.innerHTML = `
      <p class="prediction-title">Predicted class</p>
      <p class="prediction-class">${escapeHtml(data.predicted_class)}</p>
      <div class="confidence-row">
        <div class="confidence-label">
          <span>Confidence</span>
          <span>${formatPct(data.confidence)}</span>
        </div>
        <div class="confidence-bar">
          <div class="confidence-fill" style="width:0%"></div>
        </div>
      </div>
      <ul class="top-list">
        ${data.top_predictions
          .map(
            (p) => `
          <li>
            <span class="name">${escapeHtml(p.class)}</span>
            <span class="pct">${formatPct(p.confidence)}</span>
          </li>`
          )
          .join("")}
      </ul>
    `;
        requestAnimationFrame(() => {
          const fill = resultMain.querySelector(".confidence-fill");
          if (fill) fill.style.width = `${Math.min(100, data.confidence * 100)}%`;
        });
      }

      if (geminiBody) {
        if (data.gemini_info) {
          geminiBody.innerHTML = escapeHtml(data.gemini_info).replace(/\n/g, "<br/>");
        } else if (data.gemini_error) {
          geminiBody.innerHTML = `<p class="gemini-error">${escapeHtml(data.gemini_error)}</p>`;
        } else {
          geminiBody.textContent = "";
        }
      }

      if (resultsSection) resultsSection.hidden = false;
    } catch (e) {
      showToast(networkMessage(e));
    } finally {
      setLoading(false);
    }
  });
}

function escapeHtml(s) {
  const d = document.createElement("div");
  d.textContent = s;
  return d.innerHTML;
}
