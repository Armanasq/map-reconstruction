// Back-to-top button: appears after the reader has scrolled more than one and a half screens down.
(function () {
  function setup() {
    if (document.querySelector(".to-top")) return;
    var b = document.createElement("button");
    b.className = "to-top"; b.type = "button"; b.title = "Back to top"; b.setAttribute("aria-label", "Back to top");
    b.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 19V5M5.5 11.5 12 5l6.5 6.5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>';
    b.addEventListener("click", function () {
      var still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      window.scrollTo({ top: 0, behavior: still ? "auto" : "smooth" });
      var h = document.querySelector(".md-content h1"); if (h) { h.setAttribute("tabindex", "-1"); h.focus({ preventScroll: true }); }
    });
    document.body.appendChild(b);
    var shown = false;
    function update() {
      var s = window.scrollY > 1.5 * window.innerHeight;
      if (s !== shown) { shown = s; b.classList.toggle("shown", s); }
    }
    window.addEventListener("scroll", update, { passive: true }); update();
  }
  if (window.document$) { window.document$.subscribe(setup); } else { document.addEventListener("DOMContentLoaded", setup); }
})();
