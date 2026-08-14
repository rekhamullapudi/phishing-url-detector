/*
 * content.js  -- injected into every http(s) page
 * -----------------------------------------------
 * Listens for a PHISHING_WARNING message from the background service worker and
 * injects a fixed banner at the top of the page warning the user.
 *
 * PROPOSAL / DOM RISK NOTE:
 * This is the ONLY component that touches the page DOM. It uses a single,
 * highly-specific injected node with a unique id (#pud-warning-banner) and does
 * NOT read or modify existing page content -- it only prepends its own element.
 * Because arbitrary sites control their own DOM/CSS, an injected banner can in
 * theory be visually overridden by hostile CSS; we therefore use very high
 * z-index, !important styles (in warning.css) and inline critical styles as a
 * fallback. We never trust page scripts and never expose the API response to
 * the page's JS context (content scripts run in an isolated world).
 */

const BANNER_ID = "pud-warning-banner";

function buildBanner(verdict) {
  const pct =
    verdict && typeof verdict.probability === "number"
      ? Math.round(verdict.probability * 100)
      : "?";
  const model = (verdict && verdict.model) || "model";

  const banner = document.createElement("div");
  banner.id = BANNER_ID;
  // inline critical styles as a fallback in case page CSS blocks the stylesheet
  banner.setAttribute(
    "style",
    [
      "position:fixed",
      "top:0",
      "left:0",
      "right:0",
      "z-index:2147483647",
      "background:#c0392b",
      "color:#fff",
      "font:600 14px/1.4 -apple-system,Segoe UI,Roboto,sans-serif",
      "padding:12px 16px",
      "box-shadow:0 2px 8px rgba(0,0,0,.35)",
      "display:flex",
      "align-items:center",
      "gap:12px",
    ].join(";")
  );

  const text = document.createElement("span");
  text.textContent =
    `⚠ Warning: this page's URL was flagged as a possible PHISHING site ` +
    `(risk ${pct}%, ${model}). Do not enter passwords or payment details.`;
  text.style.flex = "1";

  const close = document.createElement("button");
  close.textContent = "Dismiss";
  close.setAttribute(
    "style",
    "background:#fff;color:#c0392b;border:0;border-radius:4px;" +
      "padding:6px 12px;font-weight:700;cursor:pointer;"
  );
  close.addEventListener("click", () => banner.remove());

  banner.appendChild(text);
  banner.appendChild(close);
  return banner;
}

function showBanner(verdict) {
  if (document.getElementById(BANNER_ID)) return; // already shown
  const banner = buildBanner(verdict);
  // push the page down a little so the banner doesn't cover fixed headers
  document.documentElement.style.setProperty("scroll-padding-top", "56px");
  (document.body || document.documentElement).prepend(banner);
}

chrome.runtime.onMessage.addListener((msg) => {
  if (msg && msg.type === "PHISHING_WARNING") {
    showBanner(msg.verdict);
  }
});
