/*
 * background.js  -- MV3 service worker
 * ------------------------------------
 * On tab navigation / update, sends the tab's URL to the local inference API
 * (POST /predict). If the phishing probability crosses the configured
 * threshold it:
 *   - sets a red badge ("!") with the risk score on the toolbar icon, and
 *   - asks the content script to inject a top warning banner.
 *
 * Results are cached per-tab so the popup can read the latest verdict without
 * re-querying. The API URL, model and threshold are read from chrome.storage
 * (configurable in the popup).
 *
 * NOTE (proposal risk): we only classify the URL string -- no page DOM is read
 * here. DOM access happens solely in content.js to inject the banner. Keeping
 * classification URL-only limits the extension's exposure to page content.
 */

const DEFAULTS = {
  apiUrl: "http://127.0.0.1:8000",
  model: "auto",
  threshold: 0.7,
  enabled: true,
};

// per-tab latest verdict: { url, phishing, probability, model, latency_ms, error? }
const tabVerdicts = {};

async function getConfig() {
  const stored = await chrome.storage.local.get(DEFAULTS);
  return { ...DEFAULTS, ...stored };
}

function isScannable(url) {
  return typeof url === "string" && /^https?:\/\//i.test(url);
}

async function classify(url) {
  const cfg = await getConfig();
  const resp = await fetch(`${cfg.apiUrl}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url, model: cfg.model }),
  });
  if (!resp.ok) throw new Error(`API ${resp.status}`);
  return { verdict: await resp.json(), cfg };
}

async function setBadge(tabId, verdict, threshold) {
  if (verdict.error) {
    await chrome.action.setBadgeText({ tabId, text: "?" });
    await chrome.action.setBadgeBackgroundColor({ tabId, color: "#7f8c8d" });
    return;
  }
  const p = verdict.probability ?? 0;
  const high = verdict.phishing || p >= threshold;
  await chrome.action.setBadgeBackgroundColor({
    tabId,
    color: high ? "#c0392b" : "#27ae60",
  });
  await chrome.action.setBadgeText({
    tabId,
    text: high ? "!" : String(Math.round(p * 100)),
  });
}

async function handleUrl(tabId, url) {
  const cfg = await getConfig();
  if (!cfg.enabled || !isScannable(url)) return;

  try {
    const { verdict } = await classify(url);
    tabVerdicts[tabId] = verdict;
    await setBadge(tabId, verdict, cfg.threshold);

    const high = !verdict.error &&
      (verdict.phishing || (verdict.probability ?? 0) >= cfg.threshold);
    if (high) {
      // ask the content script to show the banner (best-effort)
      chrome.tabs.sendMessage(
        tabId,
        { type: "PHISHING_WARNING", verdict },
        () => void chrome.runtime.lastError // swallow "no receiver" errors
      );
    }
  } catch (e) {
    tabVerdicts[tabId] = { url, error: String(e.message || e) };
    await chrome.action.setBadgeText({ tabId, text: "?" });
    await chrome.action.setBadgeBackgroundColor({ tabId, color: "#7f8c8d" });
  }
}

// Earliest available signal: fires BEFORE the network request for a top-level
// navigation, i.e. before the user actually enters the site. MV3 service
// workers cannot *block* a navigation synchronously (that needs
// declarativeNetRequest), so we pre-classify here and set the toolbar badge as
// early as feasible -- the user is warned before the page paints. The
// content-script banner is then (re)applied at onCommitted, once the tab has a
// DOM for the content script to inject into.
chrome.webNavigation.onBeforeNavigate.addListener((details) => {
  if (details.frameId !== 0) return; // top frame only
  handleUrl(details.tabId, details.url);
});

// Fires when a tab commits a top-level navigation (DOM now exists for the
// content script). Re-run so the warning banner can be injected on high risk.
chrome.webNavigation.onCommitted.addListener((details) => {
  if (details.frameId !== 0) return; // top frame only
  handleUrl(details.tabId, details.url);
});

// Also handle SPA-style updates / reloads.
chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  if (changeInfo.url) handleUrl(tabId, changeInfo.url);
  else if (changeInfo.status === "complete" && tab.url) handleUrl(tabId, tab.url);
});

chrome.tabs.onRemoved.addListener((tabId) => {
  delete tabVerdicts[tabId];
});

// Popup / content script requests the cached verdict, or forces a re-scan.
chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (msg.type === "GET_VERDICT") {
    const tabId = msg.tabId;
    if (tabVerdicts[tabId]) {
      sendResponse(tabVerdicts[tabId]);
    } else {
      sendResponse(null);
    }
    return true;
  }
  if (msg.type === "RESCAN") {
    handleUrl(msg.tabId, msg.url).then(() =>
      sendResponse(tabVerdicts[msg.tabId] || null)
    );
    return true; // async
  }
});
