(() => {
  "use strict";

  /* ── DOM refs ──────────────────────────────────────────────────── */
  const $ = (sel) => document.querySelector(sel);
  const dropZone        = $("#drop-zone");
  const fileInput       = $("#file-input");
  const uploadPlaceholder = $("#upload-placeholder");
  const previewContainer  = $("#preview-container");
  const previewImg      = $("#preview-img");
  const btnClassify     = $("#btn-classify");
  const btnReset        = $("#btn-reset");
  const spinner         = $("#spinner");
  const errorBanner     = $("#error-banner");
  const resultsSection  = $("#results");
  const notWeedCard     = $("#not-weed-card");
  const weedResultCard  = $("#weed-result-card");
  const resultClass     = $("#result-class");
  const resultConf      = $("#result-confidence");
  const btnDescription  = $("#btn-description");
  const descSpinner     = $("#desc-spinner");
  const descBtnWrap     = $("#desc-btn-wrap");
  const aiInfoCard      = $("#ai-info-card");
  const aiInfoBody      = $("#ai-info-body");
  const themeToggle     = $("#theme-toggle");
  const iconSun         = $("#icon-sun");
  const iconMoon        = $("#icon-moon");

  let uploadedFilename = null;
  let uploadedUrl = null;
  let currentWeedClass = null;

  const HISTORY_KEY = "weed_classifier_history";

  /* ── Theme ─────────────────────────────────────────────────────── */
  function applyTheme(dark) {
    const html = document.documentElement;
    html.classList.add("transitioning");
    html.classList.toggle("dark", dark);
    localStorage.setItem("theme", dark ? "dark" : "light");
    iconSun.classList.toggle("hidden", dark);
    iconMoon.classList.toggle("hidden", !dark);
    requestAnimationFrame(() => {
      setTimeout(() => html.classList.remove("transitioning"), 350);
    });
  }

  (function initTheme() {
    const stored = localStorage.getItem("theme");
    const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    const dark = stored ? stored === "dark" : prefersDark;
    applyTheme(dark);
  })();

  themeToggle.addEventListener("click", () => {
    applyTheme(!document.documentElement.classList.contains("dark"));
  });

  /* ── Helpers ───────────────────────────────────────────────────── */
  function showError(msg) {
    errorBanner.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function hideError() {
    errorBanner.classList.add("hidden");
    errorBanner.textContent = "";
  }

  function setLoading(on) {
    spinner.classList.toggle("hidden", !on);
    btnClassify.disabled = on || !uploadedFilename;
  }

  function formatClassName(name) {
    return name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
  }

  function confidenceColor(pct) {
    if (pct >= 80) return "text-green-500 dark:text-green-400";
    if (pct >= 50) return "text-yellow-500 dark:text-yellow-400";
    return "text-red-500 dark:text-red-400";
  }

  function markdownToHtml(text) {
    return text
      .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
      .replace(/\*(.*?)\*/g, "<em>$1</em>")
      .replace(/^[-•]\s+/gm, "<li>")
      .replace(/(<li>.*)/g, "$1</li>")
      .replace(/(<li>.*<\/li>\n?)+/g, (m) => `<ul>${m}</ul>`)
      .replace(/\n{2,}/g, "<br/><br/>")
      .replace(/\n/g, "<br/>");
  }

  /* ── History (localStorage) ────────────────────────────────────── */
  function addToHistory(entry) {
    try {
      const history = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
      history.unshift(entry);
      if (history.length > 50) history.length = 50;
      localStorage.setItem(HISTORY_KEY, JSON.stringify(history));
    } catch { /* ignore */ }
  }

  /* ── File handling ─────────────────────────────────────────────── */
  function handleFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      showError("Please select a valid image file.");
      return;
    }
    hideError();
    resetResults();

    const reader = new FileReader();
    reader.onload = (e) => {
      previewImg.src = e.target.result;
      uploadPlaceholder.classList.add("hidden");
      previewContainer.classList.remove("hidden");
    };
    reader.readAsDataURL(file);

    uploadImage(file);
  }

  async function uploadImage(file) {
    setLoading(true);
    const form = new FormData();
    form.append("image", file);
    try {
      const res = await fetch("/api/upload", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Upload failed");
      uploadedFilename = data.filename;
      uploadedUrl = data.url;
      btnClassify.disabled = false;
    } catch (err) {
      showError(err.message);
      uploadedFilename = null;
      uploadedUrl = null;
    } finally {
      setLoading(false);
    }
  }

  /* ── Classify ──────────────────────────────────────────────────── */
  async function classify() {
    if (!uploadedFilename) return;
    hideError();
    resetResults();
    setLoading(true);

    try {
      const res = await fetch("/api/classify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: uploadedFilename }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Classification failed");

      renderResults(data);

      addToHistory({
        image_url: uploadedUrl,
        is_weed: data.is_weed,
        predicted_class: data.predicted_class || null,
        confidence: data.confidence || 0,
        timestamp: Date.now(),
      });
    } catch (err) {
      showError(err.message);
    } finally {
      setLoading(false);
    }
  }

  /* ── Fetch description on demand ───────────────────────────────── */
  async function fetchDescription() {
    if (!currentWeedClass) return;
    btnDescription.disabled = true;
    descSpinner.classList.remove("hidden");

    try {
      const res = await fetch("/api/description", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ weed_class: currentWeedClass }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "বিবরণ পাওয়া যায়নি।");
      aiInfoBody.innerHTML = markdownToHtml(data.description);
      aiInfoCard.classList.remove("hidden");
      aiInfoCard.classList.add("animate-fade-up");
      descBtnWrap.classList.add("hidden");
    } catch (err) {
      showError(err.message);
    } finally {
      btnDescription.disabled = false;
      descSpinner.classList.add("hidden");
    }
  }

  /* ── Render results ────────────────────────────────────────────── */
  function renderResults(data) {
    if (!data.is_weed) {
      notWeedCard.classList.remove("hidden");
      weedResultCard.classList.add("hidden");
      descBtnWrap.classList.add("hidden");
      aiInfoCard.classList.add("hidden");
      currentWeedClass = null;
    } else {
      const pct = (data.confidence * 100).toFixed(1);
      currentWeedClass = data.predicted_class;

      resultClass.textContent = formatClassName(data.predicted_class);
      resultConf.textContent = `${pct}%`;
      resultConf.className = `rounded-full bg-primary/10 px-3 py-0.5 text-sm font-medium ${confidenceColor(parseFloat(pct))}`;

      notWeedCard.classList.add("hidden");
      weedResultCard.classList.remove("hidden");
      descBtnWrap.classList.remove("hidden");
      aiInfoCard.classList.add("hidden");
    }

    resultsSection.classList.remove("hidden");
    resultsSection.classList.add("animate-fade-up");
  }

  /* ── Reset ─────────────────────────────────────────────────────── */
  function resetResults() {
    resultsSection.classList.add("hidden");
    notWeedCard.classList.add("hidden");
    weedResultCard.classList.add("hidden");
    aiInfoCard.classList.add("hidden");
    descBtnWrap.classList.add("hidden");
    currentWeedClass = null;
  }

  function fullReset() {
    hideError();
    resetResults();
    uploadedFilename = null;
    uploadedUrl = null;
    previewContainer.classList.add("hidden");
    uploadPlaceholder.classList.remove("hidden");
    previewImg.src = "";
    fileInput.value = "";
    btnClassify.disabled = true;
  }

  /* ── Events ────────────────────────────────────────────────────── */
  fileInput.addEventListener("change", (e) => {
    if (e.target.files[0]) handleFile(e.target.files[0]);
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });

  dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("drag-over");
  });

  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
  });

  btnClassify.addEventListener("click", classify);
  btnReset.addEventListener("click", fullReset);
  btnDescription.addEventListener("click", fetchDescription);
})();
