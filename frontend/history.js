(() => {
  "use strict";

  const $ = (sel) => document.querySelector(sel);

  const themeToggle     = $("#theme-toggle");
  const iconSun         = $("#icon-sun");
  const iconMoon        = $("#icon-moon");
  const historyContent  = $("#history-content");
  const emptyState      = $("#empty-state");
  const historyGrid     = $("#history-grid");
  const historyCount    = $("#history-count");
  const btnClear        = $("#btn-clear-history");
  const chartCanvas     = $("#history-chart");

  let chartInstance = null;

  const HISTORY_KEY = "weed_classifier_history";

  const CHART_COLORS = [
    "#22c55e", "#3b82f6", "#f59e0b", "#ef4444", "#8b5cf6",
    "#06b6d4", "#ec4899", "#f97316", "#14b8a6", "#a855f7",
    "#6366f1", "#84cc16",
  ];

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
    if (chartInstance) updateChartColors();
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
  function formatClassName(name) {
    return name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
  }

  function timeAgo(ts) {
    const diff = Date.now() - ts;
    const mins = Math.floor(diff / 60000);
    if (mins < 1) return "Just now";
    if (mins < 60) return `${mins}m ago`;
    const hrs = Math.floor(mins / 60);
    if (hrs < 24) return `${hrs}h ago`;
    const days = Math.floor(hrs / 24);
    return `${days}d ago`;
  }

  /* ── History ───────────────────────────────────────────────────── */
  function loadHistory() {
    try {
      return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    } catch {
      return [];
    }
  }

  function clearHistory() {
    localStorage.setItem(HISTORY_KEY, "[]");
    render();
  }

  function render() {
    const history = loadHistory();

    if (history.length === 0) {
      historyContent.classList.add("hidden");
      emptyState.classList.remove("hidden");
      historyCount.textContent = "";
      return;
    }

    emptyState.classList.add("hidden");
    historyContent.classList.remove("hidden");
    historyCount.textContent = `${history.length} result${history.length > 1 ? "s" : ""}`;

    renderGrid(history);
    renderChart(history);
  }

  function renderGrid(history) {
    historyGrid.innerHTML = "";
    history.forEach((item, i) => {
      const card = document.createElement("div");
      card.className = "animate-fade-up rounded-lg border border-border bg-card shadow-sm overflow-hidden";
      card.style.animationDelay = `${Math.min(i, 12) * 40}ms`;

      const isWeed = item.is_weed !== false;
      const label = isWeed ? formatClassName(item.predicted_class) : "Not a Weed";
      const badge = isWeed
        ? `<span class="rounded-full bg-primary/10 px-2 py-0.5 text-xs font-medium text-primary">${(item.confidence * 100).toFixed(0)}%</span>`
        : `<span class="rounded-full bg-yellow-500/10 px-2 py-0.5 text-xs font-medium text-yellow-600 dark:text-yellow-400">N/A</span>`;
      const time = item.timestamp ? `<span class="text-[10px] text-muted-foreground">${timeAgo(item.timestamp)}</span>` : "";

      card.innerHTML = `
        <div class="aspect-square overflow-hidden bg-muted">
          <img src="${item.image_url}" alt="${label}" class="h-full w-full object-cover" loading="lazy" />
        </div>
        <div class="px-3 py-2.5">
          <p class="truncate text-sm font-medium">${label}</p>
          <div class="mt-1 flex items-center justify-between">${badge}${time}</div>
        </div>`;
      historyGrid.appendChild(card);
    });
  }

  /* ── Chart ─────────────────────────────────────────────────────── */
  function isDark() {
    return document.documentElement.classList.contains("dark");
  }

  function getChartTextColor() {
    return isDark() ? "rgba(255,255,255,0.7)" : "rgba(0,0,0,0.7)";
  }

  function getChartGridColor() {
    return isDark() ? "rgba(255,255,255,0.08)" : "rgba(0,0,0,0.06)";
  }

  function updateChartColors() {
    if (!chartInstance) return;
    const textColor = getChartTextColor();
    const gridColor = getChartGridColor();
    chartInstance.options.scales.x.ticks.color = textColor;
    chartInstance.options.scales.y.ticks.color = textColor;
    chartInstance.options.scales.x.grid.color = gridColor;
    chartInstance.options.scales.y.grid.color = gridColor;
    chartInstance.update("none");
  }

  function renderChart(history) {
    const counts = {};
    let notWeedCount = 0;

    history.forEach((item) => {
      if (item.is_weed === false) {
        notWeedCount++;
      } else if (item.predicted_class) {
        const name = formatClassName(item.predicted_class);
        counts[name] = (counts[name] || 0) + 1;
      }
    });

    if (notWeedCount > 0) counts["Not a Weed"] = notWeedCount;

    const labels = Object.keys(counts).sort((a, b) => counts[b] - counts[a]);
    const data = labels.map((l) => counts[l]);
    const colors = labels.map((_, i) => CHART_COLORS[i % CHART_COLORS.length]);
    const textColor = getChartTextColor();
    const gridColor = getChartGridColor();

    if (chartInstance) {
      chartInstance.data.labels = labels;
      chartInstance.data.datasets[0].data = data;
      chartInstance.data.datasets[0].backgroundColor = colors;
      chartInstance.data.datasets[0].borderColor = colors.map((c) => c + "cc");
      chartInstance.update();
      return;
    }

    chartInstance = new Chart(chartCanvas, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: "Predictions",
            data,
            backgroundColor: colors,
            borderColor: colors.map((c) => c + "cc"),
            borderWidth: 1,
            borderRadius: 6,
            maxBarThickness: 52,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: true,
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: isDark() ? "#1e1e2e" : "#fff",
            titleColor: isDark() ? "#fff" : "#000",
            bodyColor: isDark() ? "#ccc" : "#333",
            borderColor: isDark() ? "#333" : "#ddd",
            borderWidth: 1,
            cornerRadius: 8,
            padding: 10,
          },
        },
        scales: {
          x: {
            ticks: { color: textColor, font: { size: 11 } },
            grid: { color: gridColor },
          },
          y: {
            beginAtZero: true,
            ticks: { color: textColor, stepSize: 1, font: { size: 11 } },
            grid: { color: gridColor },
          },
        },
      },
    });
  }

  /* ── Events ────────────────────────────────────────────────────── */
  btnClear.addEventListener("click", () => {
    if (confirm("Clear all classification history?")) clearHistory();
  });

  /* ── Init ──────────────────────────────────────────────────────── */
  render();
})();
