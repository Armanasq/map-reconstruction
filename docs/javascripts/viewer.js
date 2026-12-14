// Load the 3D model viewer (Apache-2.0) only on pages that contain one. Pinned like MathJax.
// Elements already on the page when the module arrives keep a null src after the upgrade (seen with 4.4.0 in
// Chrome), so their src is set again once the element is defined.
document$.subscribe(() => {
  if (!document.querySelector("model-viewer")) return;
  const reset = () => document.querySelectorAll("model-viewer").forEach(m => { if (!m.src) m.src = m.getAttribute("src"); });
  if (customElements.get("model-viewer")) return reset();
  import("https://unpkg.com/@google/model-viewer@4.4.0/dist/model-viewer.min.js").then(() => customElements.whenDefined("model-viewer")).then(reset);
});
