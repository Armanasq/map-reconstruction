// Behaviour of the course navigator (tools/nav.py writes its HTML). Everything it remembers stays in this browser.
(function () {
  var nav = document.getElementById("cn"), head = document.querySelector(".cb-head"), main = document.querySelector("main"); if (!nav || !main) return;
  var root = new URL(document.currentScript.dataset.root || "./", location.href);
  var id = function (u) { return new URL(u, location.href).pathname.replace(root.pathname, "").replace(/(^|\/)$/, "$1index.html"); };
  var here = id(location.href), inChapter = /^\d\d-/.test(here);
  function get(k, s) { try { return JSON.parse((s || localStorage).getItem("cn-" + k)); } catch (e) { return null; } }
  function set(k, v, s) { try { (s || localStorage).setItem("cn-" + k, JSON.stringify(v)); } catch (e) { /* storage refused: nothing is remembered */ } }

  // what the template leaves out: folded boxes work from the keyboard, and scrolling tables can be reached
  document.querySelectorAll(".callout-header[data-bs-toggle]").forEach(function (b) {
    b.setAttribute("role", "button"); b.tabIndex = 0;
    b.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); b.click(); } });
  });

  // a wide drawing keeps its size on a phone and scrolls inside its own box
  main.querySelectorAll("svg.chart").forEach(function (g) { var b = document.createElement("div"); b.className = "chart-scroll"; g.before(b); b.appendChild(g); });
  // whatever scrolls sideways can be reached by keyboard; measured again when fonts, contents or the window change its width
  function reach() {
    main.querySelectorAll("table, .chart-scroll").forEach(function (x) {
      var wide = x.scrollWidth > x.clientWidth + 1, table = x.tagName === "TABLE"; if (wide === x.hasAttribute("tabindex")) return;
      if (wide) { x.tabIndex = 0; if (!table) x.setAttribute("role", "group"); if (!(table && x.caption)) x.setAttribute("aria-label", (table ? "Table" : "Chart") + ", scrolls sideways"); }
      else { x.removeAttribute("tabindex"); x.removeAttribute("aria-label"); x.removeAttribute("role"); }
    });
  }
  reach(); addEventListener("load", reach); addEventListener("resize", reach); if (document.fonts) document.fonts.ready.then(reach);
  if ("ResizeObserver" in window) { var seenBy = new ResizeObserver(reach); main.querySelectorAll("table, .chart-scroll").forEach(function (x) { seenBy.observe(x.tBodies && x.tBodies[0] || x); }); }

  // small screens: the navigator is a panel opened from the page head
  var open = document.createElement("button"); open.className = "cn-open"; open.type = "button"; open.textContent = "Contents";
  open.setAttribute("aria-expanded", "false"); open.setAttribute("aria-controls", "cn"); if (head) head.prepend(open);
  if (head) head.after(nav);                                       // the panel follows its button in reading and tab order
  function show(on) { nav.classList.toggle("open", on); open.setAttribute("aria-expanded", on); if (on) { var c = nav.querySelector("[aria-current]"); if (c) { c.focus({ preventScroll: true }); c.scrollIntoView({ block: "center" }); } } }
  open.addEventListener("click", function () { show(!nav.classList.contains("open")); });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape" && nav.classList.contains("open")) { show(false); open.focus(); } });
  document.addEventListener("click", function (e) { if (nav.classList.contains("open") && !open.contains(e.target) && (!nav.contains(e.target) || e.target.closest("a"))) show(false); });
  nav.addEventListener("focusout", function (e) { if (nav.classList.contains("open") && e.relatedTarget && !nav.contains(e.relatedTarget) && e.relatedTarget !== open) show(false); });

  // the chapter list stays open or closed as the reader left it, for this visit
  var all = nav.querySelector(".cn-all");
  if (all && inChapter) { if (get("all", sessionStorage)) all.open = true; all.addEventListener("toggle", function () { set("all", all.open, sessionStorage); }); }

  // what has been read: a page counts once its end has been on screen
  var read = get("read") || {};
  function marks() {
    nav.querySelectorAll(".cn-pages a, .cn-minor a").forEach(function (a) {
      if (a.closest("#TOC") || !read[id(a.href)] || a.hasAttribute("data-read")) return;
      a.setAttribute("data-read", ""); var s = document.createElement("span"); s.className = "visually-hidden"; s.textContent = " (read)"; a.appendChild(s);
    });
    var per = {}; Object.keys(read).forEach(function (p) { var c = p.split("/")[0]; per[c] = (per[c] || 0) + 1; });
    nav.querySelectorAll("[data-ch]").forEach(function (li) {
      var n = per[li.dataset.ch], a = li.querySelector("a"), s = a.querySelector(".cn-prog"); if (!n) return;
      if (!s) { s = document.createElement("span"); s.className = "cn-prog"; a.appendChild(s); } s.textContent = n + (n === 1 ? " page read" : " pages read");
    });
  }
  marks();
  var end = document.querySelector(".page-navigation");
  if (inChapter && end && "IntersectionObserver" in window) new IntersectionObserver(function (es, ob) {
    if (es.some(function (e) { return e.isIntersecting; }) && !read[here]) { read = get("read") || {}; read[here] = 1; set("read", read); marks(); ob.disconnect(); }
  }).observe(end);

  // where the reader stopped, kept as the block at the top of the screen so that it survives another window size
  var blocks = Array.prototype.slice.call(main.querySelectorAll("h2, h3, p, .cell, figure, table, div.sourceCode, li"));
  function topBlock() {                                             // block number plus how far into it, 0 to 1
    for (var i = 0; i < blocks.length; i++) { var r = blocks[i].getBoundingClientRect(); if (r.height && r.bottom > 60) return i + Math.min(.999, Math.max(0, (60 - r.top) / r.height)); }
    return 0;
  }
  function go(x) { var b = blocks[Math.floor(x)]; if (b) { var r = b.getBoundingClientRect(); window.scrollTo(0, r.top + scrollY - 60 + (x % 1) * r.height); } }
  var moved = false; ["wheel", "touchstart", "keydown", "mousedown"].forEach(function (k) { addEventListener(k, function () { moved = true; }, { passive: true, once: true }); });
  var name = (document.querySelector("h1.title") || {}).textContent || document.title, timer;
  if (inChapter) addEventListener("scroll", function () { clearTimeout(timer); timer = setTimeout(function () { set("last", { p: here, i: topBlock(), n: name }); }, 400); }, { passive: true });
  if (location.hash === "#resume") { var L = get("resume", sessionStorage) || get("last"); if (L && L.p === here) addEventListener("load", function () { [60, 700, 1800].forEach(function (ms) { setTimeout(function () { if (!moved) go(L.i); }, ms); }); }); }
  var last = get("last"), actions = document.querySelector(".cb-actions");
  if (!inChapter && last && last.p) {
    var r = document.createElement("a"); r.href = new URL(last.p, root).href + "#resume"; r.textContent = "Continue: " + last.n;
    r.addEventListener("click", function () { set("resume", null, sessionStorage); });
    if (actions) actions.prepend(r); else { r.className = "cn-resume"; var h = main.querySelector("#title-block-header"); if (h) h.after(r); }
  }

  // following a link in the text to another page leaves a way back to the exact place
  main.addEventListener("click", function (e) {
    var a = e.target.closest("a[href]"); if (!a || a.closest(".page-navigation") || !inChapter) return;
    var u = new URL(a.href, location.href); if (u.origin !== location.origin || u.pathname.indexOf(root.pathname) || id(u) === here) return;
    set("from", { p: here, i: topBlock(), n: name, to: id(u) }, sessionStorage);
  });
  var from = get("from", sessionStorage), back = nav.querySelector(".cn-back");
  if (from && back && from.p !== here && from.to.split("/")[0] === here.split("/")[0]) {
    back.hidden = false; back.href = new URL(from.p, root).href + "#resume"; back.textContent = "← Back to " + from.n + ", where you were";
    back.addEventListener("click", function () { set("resume", from, sessionStorage); try { sessionStorage.removeItem("cn-from"); } catch (e) {} });
  }
})();
