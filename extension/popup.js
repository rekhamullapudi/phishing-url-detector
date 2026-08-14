/*
 * popup.js
 * --------
 * Shows the current tab's URL risk score, lets the user pick a model /
 * threshold / API URL (persisted in chrome.storage.local), and can force a
 * re-scan. Works in two modes:
 *   1. As a real extension popup (uses chrome.tabs + background verdict).
 *   2. Standalone (open popup.html directly / via demo.html) where chrome.tabs
 *      is unavailable -- then it queries the API directly for a typed URL.
 */

const DEFAULTS = {
  apiUrl: "http://127.0.0.1:8000",
  model: "auto",
  threshold: 0.7,
  enabled: true,
};

const $ = (id) => document.getElementById(id);
const hasChromeTabs =
  typeof chrome !== "undefined" && chrome.tabs && chrome.runtime;

async function loadCfg() {
  if (hasChromeTabs && chrome.storage) {
    const c = await chrome.storage.local.get(DEFAULTS);
    return { ...DEFAULTS, ...c };
  }
  // standalone fallback: localStorage
  try {
    return { ...DEFAULTS, ...JSON.parse(localStorage.getItem("pud") || "{}") };
  } catch {
    return { ...DEFAULTS };
  }
}

async function saveCfg(cfg) {
  if (hasChromeTabs && chrome.storage) {
    await chrome.storage.local.set(cfg);
  } else {
    localStorage.setItem("pud", JSON.stringify(cfg));
  }
}

function paintVerdict(v, threshold) {
  const gauge = $("gauge");
  gauge.className = "gauge";
  if (!v) {
    $("score").textContent = "—";
    $("verdict").textContent = "no data";
    return;
  }
  if (v.error) {
    $("score").textContent = "?";
    $("verdict").innerHTML = '<span class="err">API unreachable</span>';
    $("status").innerHTML = `<span class="err">${v.error}</span> — is the API running?`;
    return;
  }
  const p = v.probability ?? 0;
  const pct = Math.round(p * 100);
  $("score").textContent = pct + "%";
  const danger = v.phishing || p >= threshold;
  if (danger) {
    gauge.classList.add("danger");
    $("verdict").textContent = "⚠ likely phishing";
  } else if (p >= 0.4) {
    gauge.classList.add("warn");
    $("verdict").textContent = "suspicious";
  } else {
    gauge.classList.add("safe");
    $("verdict").textContent = "looks safe";
  }
  $("modelMeta").textContent = "model: " + (v.model || "—");
  $("latMeta").textContent =
    "latency: " + (v.latency_ms != null ? v.latency_ms + " ms" : "—");
}

async function apiPredict(apiUrl, url, model) {
  const resp = await fetch(`${apiUrl}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url, model }),
  });
  if (!resp.ok) throw new Error(`API ${resp.status}`);
  return resp.json();
}

async function getCurrentTab() {
  if (!hasChromeTabs) return null;
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  return tab || null;
}

async function refresh() {
  const cfg = await loadCfg();
  $("modelSel").value = cfg.model;
  $("thresh").value = cfg.threshold;
  $("apiUrl").value = cfg.apiUrl;

  // In standalone mode we look for a ?url= param (used by demo.html)
  const params = new URLSearchParams(location.search);
  const typedUrl = params.get("url");

  const tab = await getCurrentTab();
  const url = typedUrl || (tab && tab.url) || "";
  $("currentUrl").textContent = url || "(no URL — open demo.html to test)";

  if (!url || !/^https?:\/\//i.test(url)) {
    $("verdict").textContent = "not a web page";
    return;
  }

  // Prefer the cached background verdict; else query API directly.
  if (tab && hasChromeTabs && !typedUrl) {
    chrome.runtime.sendMessage(
      { type: "GET_VERDICT", tabId: tab.id },
      (v) => {
        if (chrome.runtime.lastError || !v) {
          directQuery(cfg, url);
        } else {
          paintVerdict(v, cfg.threshold);
        }
      }
    );
  } else {
    directQuery(cfg, url);
  }
}

async function directQuery(cfg, url) {
  try {
    const v = await apiPredict(cfg.apiUrl, url, cfg.model);
    paintVerdict(v, cfg.threshold);
    $("status").textContent = "Scanned via API directly.";
  } catch (e) {
    paintVerdict({ error: String(e.message || e) }, cfg.threshold);
  }
}

$("saveCfg").addEventListener("click", async () => {
  const cfg = {
    apiUrl: $("apiUrl").value.trim().replace(/\/+$/, ""),
    model: $("modelSel").value,
    threshold: parseFloat($("thresh").value) || 0.7,
    enabled: true,
  };
  await saveCfg(cfg);
  $("status").textContent = "Settings saved.";
  refresh();
});

$("modelSel").addEventListener("change", () => $("saveCfg").click());

$("rescan").addEventListener("click", async () => {
  const cfg = await loadCfg();
  const tab = await getCurrentTab();
  const params = new URLSearchParams(location.search);
  const typedUrl = params.get("url");
  const url = typedUrl || (tab && tab.url);
  if (!url) return;
  $("verdict").textContent = "scanning…";
  if (tab && hasChromeTabs && !typedUrl) {
    chrome.runtime.sendMessage(
      { type: "RESCAN", tabId: tab.id, url },
      (v) => paintVerdict(v, cfg.threshold)
    );
  } else {
    directQuery(cfg, url);
  }
});

document.addEventListener("DOMContentLoaded", refresh);
