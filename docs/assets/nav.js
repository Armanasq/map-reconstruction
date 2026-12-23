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

  // a flowchart on a phone runs downwards, with narrow boxes; Quarto draws it after this script
  var small = matchMedia("(max-width: 44em)").matches; if (small) main.querySelectorAll("pre.mermaid-js").forEach(function (p) {
    p.textContent = '%%{init: {"flowchart": {"nodeSpacing": 6, "rankSpacing": 28, "padding": 6, "wrappingWidth": 130}}}%%\n' + p.textContent.replace(/^(\s*(?:flowchart|graph)\s+)(?:LR|RL)\b/m, "$1TB").replace(/^(\s*direction\s+)(?:LR|RL)\b/gm, "$1TB");
  });
  // the labels of a diagram stay at 12 px or more, on a phone at 11; it is drawn late, so each one is met when it appears
  function diagrams() {
    main.querySelectorAll(".mermaid svg, svg.flowchart, svg.mermaid-js").forEach(function (g) {
      var v = g.viewBox && g.viewBox.baseVal; if (!v || !v.width || g.dataset.kept) return; g.dataset.kept = 1; g.style.minWidth = Math.floor(v.width * (small ? .69 : .75)) + "px";
      var b = document.createElement("div"); b.className = "cn-scroll"; g.before(b); b.appendChild(g); if (seenBy) seenBy.observe(b); reach();
    });
  }
  // what goes on beyond its box says so: a fade on each side that hides something (the marks are drawn by nav.css)
  function edges(x) {
    var w = x.scrollWidth - x.clientWidth, h = x.scrollHeight - x.clientHeight, c = x.classList, s = getComputedStyle(x), can = /auto|scroll/; if (!can.test(s.overflowX)) w = 0; if (!can.test(s.overflowY)) h = 0;
    var on = { "cn-more": w > 1 || h > 1, "more-l": w > 1 && x.scrollLeft > 1, "more-r": w > 1 && x.scrollLeft < w - 1, "more-u": h > 1 && x.scrollTop > 1, "more-d": h > 1 && x.scrollTop < h - 1 };
    Object.keys(on).forEach(function (k) { if (c.contains(k) !== on[k]) c.toggle(k, on[k]); });
  }
  main.addEventListener("scroll", function (e) { if (e.target.classList && e.target.classList.contains("cn-more")) edges(e.target); }, { capture: true, passive: true });
  // the first column of a table that scrolls stays, if it leaves room for the others
  function stay(x) {
    var c = x.rows[0] && x.rows[0].cells[0], w = c ? c.getBoundingClientRect().width : 0, on = x.scrollWidth > x.clientWidth + 1 && w < .42 * x.clientWidth && x.rows[0].cells.length > 2;
    x.classList.toggle("cn-stick", on); if (on) x.style.setProperty("--first", Math.round(w) + "px");
  }
  // whatever scrolls sideways can be reached by keyboard; measured again when fonts, contents or the window change its width
  function reach() {
    main.querySelectorAll("table, pre, div.sourceCode, .cn-scroll").forEach(function (x) {
      if (x.closest(".bench")) return;                              // a bench sees to its own boxes, and tells nav.js when they change
      var table = x.tagName === "TABLE"; if (table) { x.classList.remove("cn-wide"); if (x.getBoundingClientRect().right > main.getBoundingClientRect().right + 1) x.classList.add("cn-wide"); }
      var s = getComputedStyle(x), can = /auto|scroll/, side = x.scrollWidth > x.clientWidth && can.test(s.overflowX), down = x.scrollHeight > x.clientHeight && can.test(s.overflowY);
      if (table) stay(x); edges(x);
      if ((side || down) === x.hasAttribute("tabindex")) return;
      if (side || down) { x.tabIndex = 0; x.dataset.reach = 1; if (!table) x.setAttribute("role", "group");
        if (!(table && x.caption)) x.setAttribute("aria-label", (table ? "Table" : x.classList.contains("cn-scroll") ? "Diagram" : x.closest(".cell-output") ? "Printed output" : "Code") + (side ? ", scrolls sideways" : ", scrolls")); }
      else if (x.dataset.reach) { delete x.dataset.reach; x.removeAttribute("tabindex"); x.removeAttribute("aria-label"); x.removeAttribute("role"); }
    });
  }
  // "shown.bs.collapse": what stands in a folded callout has no width until it opens
  window.cnEdges = edges; reach(); addEventListener("load", reach); main.addEventListener("shown.bs.collapse", reach); addEventListener("resize", reach); if (document.fonts) { document.fonts.ready.then(reach); document.fonts.addEventListener("loadingdone", reach); }
  var seenBy; if ("ResizeObserver" in window) { seenBy = new ResizeObserver(reach); main.querySelectorAll("table").forEach(function (x) { seenBy.observe(x.tBodies && x.tBodies[0] || x); }); }

  diagrams(); addEventListener("load", diagrams);
  new MutationObserver(diagrams).observe(main, { childList: true, subtree: true });

  // small screens: the navigator is a panel opened from the page head
  var open = document.createElement("button"); open.className = "cn-open"; open.type = "button"; open.innerHTML = "<span>Contents</span>";
  open.setAttribute("aria-expanded", "false"); open.setAttribute("aria-controls", "cn"); if (head) head.prepend(open);
  if (head) head.after(nav);                                       // the panel follows its button in reading and tab order
  function show(on) { nav.classList.toggle("open", on); open.setAttribute("aria-expanded", on); open.firstChild.textContent = on ? "Close" : "Contents"; if (on) { var c = nav.querySelector("[aria-current]"); if (c) { c.focus({ preventScroll: true }); c.scrollIntoView({ block: "center" }); } } }
  open.addEventListener("click", function () { show(!nav.classList.contains("open")); });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape" && nav.classList.contains("open")) { show(false); open.focus(); } });
  document.addEventListener("click", function (e) { if (nav.classList.contains("open") && !open.contains(e.target) && (!nav.contains(e.target) || e.target.closest("a"))) show(false); });
  nav.addEventListener("focusout", function (e) { if (nav.classList.contains("open") && e.relatedTarget && !nav.contains(e.relatedTarget) && e.relatedTarget !== open) show(false); });

  // the chapter list stays open or closed as the reader left it, for this visit
  var all = nav.querySelector(".cn-all");
  if (all && inChapter) { if (get("all", sessionStorage)) all.open = true; all.addEventListener("toggle", function () { set("all", all.open, sessionStorage); }); }

  // what the reader has marked as done, and nothing else: scrolling past a page is not reading it
  var done = get("done") || {}, counts = !/(references|state-of-this-chapter)\.html$/.test(here);
  function marks() {
    nav.querySelectorAll(".cn-pages:not(.cn-near) > li > a, a.cn-title").forEach(function (a) {
      var on = !!done[id(a.href)], box = a.parentNode, s = a.querySelector(".visually-hidden"); if (a.classList.contains("cn-title")) return;
      if (on) box.setAttribute("data-done", ""); else box.removeAttribute("data-done");
      if (on && !s) { s = document.createElement("span"); s.className = "visually-hidden"; s.textContent = " (done)"; a.appendChild(s); } else if (!on && s) s.remove();
    });
    var per = {}; Object.keys(done).forEach(function (p) { var c = p.split("/")[0]; per[c] = (per[c] || 0) + 1; });
    nav.querySelectorAll("[data-ch]").forEach(function (li) {
      var n = per[li.dataset.ch] || 0, a = li.querySelector("a"), s = a.querySelector(".cn-prog"), words = n + " of " + li.dataset.n;
      if (n && !s) { s = document.createElement("span"); s.className = "cn-prog"; a.appendChild(s); } if (s) { if (n) s.textContent = words + " done"; else s.remove(); }
      if (li.dataset.ch === here.split("/")[0]) { var c = nav.querySelector(".cn-count"); if (c) { c.hidden = !n; c.textContent = words + " pages done"; } }
    });
  }
  marks();
  var end = document.querySelector(".page-navigation");
  if (inChapter && end && counts) {
    var box = document.createElement("p"), b = document.createElement("button"); box.className = "cn-done"; b.type = "button"; box.appendChild(b);
    var say = function () { b.setAttribute("aria-pressed", !!done[here]); b.textContent = done[here] ? "\u2713 Done" : "Mark as done"; b.title = done[here] ? "Undo" : "Saved in this browser"; }; say();
    b.addEventListener("click", function () { done = get("done") || {}; if (done[here]) delete done[here]; else done[here] = 1; set("done", done); say(); marks(); });
    main.appendChild(box);
  }

  // small screens: the headings of this page, folded, under its title
  var toc = nav.querySelector("#TOC > ul"), title = document.getElementById("title-block-header");
  if (toc && title && toc.querySelectorAll("li").length > 1) {
    var d = document.createElement("details"), sum = document.createElement("summary"), copy = toc.cloneNode(true); d.className = "cn-here"; sum.textContent = "On this page";
    copy.querySelectorAll("[id]").forEach(function (x) { x.removeAttribute("id"); }); copy.querySelectorAll("a").forEach(function (x) { x.className = ""; x.addEventListener("click", function () { d.open = false; }); });
    d.append(sum, copy); title.after(d);
  }

  // where the reader is: the last heading or bench whose top has passed the head of the page, and none before the first.
  // At the end of the page the last one counts, or the one just asked for if the page is too short to bring it up
  var links = Array.prototype.slice.call(nav.querySelectorAll("#TOC a[data-scroll-target]")), spots = links.map(function (a) { return document.getElementById(decodeURIComponent(a.hash.slice(1))); }), asked = -1;
  links.forEach(function (a, i) { a.addEventListener("click", function () { asked = i; }); });
  function reached(list) {
    var at = -1; list.forEach(function (e, i) { if (e && e.getClientRects().length && e.getBoundingClientRect().top <= 120) at = i; }); return at;
  }
  var ended = function () { return innerHeight + scrollY >= document.documentElement.scrollHeight - 2 && scrollY > 0; };
  function current() {
    var at = reached(spots); if (ended() && spots.length) { var r = asked >= 0 && spots[asked] ? spots[asked].getBoundingClientRect() : null; at = r && r.top >= 0 && r.top < innerHeight ? asked : spots.length - 1; }
    links.forEach(function (a, i) { if (i === at) { a.classList.add("active"); a.setAttribute("aria-current", "location"); } else if (a.classList.contains("active")) { a.classList.remove("active"); a.removeAttribute("aria-current"); } });
    return at;
  }

  // a page of more than 10,000 px: a bar with the step reached, the ones before and after, and the way back to where the reader stopped.
  // Steps are the headings that call themselves so ("Step 4. Fuse"), or else all headings of the page
  var numbered = links.map(function (a, i) { return i; }).filter(function (i) { return /^Step \d/.test(links[i].textContent); }), steps = (numbered.length > 2 ? numbered : links.map(function (a, i) { return i; }).filter(function (i) { return !links[i].closest("#TOC ul ul"); })).filter(function (i) { return spots[i]; });
  var word = numbered.length > 2 ? "Step" : links.some(function (l) { return /^Part [A-Z]\b/.test(l.textContent); }) ? "Section" : "Part", bar = null, saved = get("steps") || {}, was = saved[here];
  function names(i) { return links[steps[i]].textContent.replace(/^Step \d+[.:]?\s*/, "").replace(/^(\d+)[.:]\s+/, ""); }
  function goStep(i) { asked = steps[i]; var e = spots[steps[i]], h = /^H\d$/.test(e.tagName) ? e : e.querySelector("h2, h3") || e; e.scrollIntoView(); h.tabIndex = -1; h.focus({ preventScroll: true }); }
  function stepbar() {
    if (steps.length < 3 || !main.clientHeight) return; var long = main.scrollHeight > 10000;
    if (!bar && long) {
      bar = document.createElement("nav"); bar.className = "cn-steps"; bar.setAttribute("aria-label", "Steps of this page");
      var make = function (t, say, f) { var b = document.createElement("button"); b.type = "button"; b.textContent = t; if (say) b.setAttribute("aria-label", say); b.addEventListener("click", f); return b; };
      bar.back = make("\u2190", "Previous " + word.toLowerCase(), function () { var i = bar.at, e = spots[steps[i]]; goStep(i > 0 && e.getBoundingClientRect().top > 0 || i === 0 ? Math.max(0, i - 1) : i); });       // from the middle of a step, first to its beginning
      bar.next = make("\u2192", "Next " + word.toLowerCase(), function () { goStep(Math.min(steps.length - 1, bar.at + 1)); });
      bar.jump = make("", "", function () { goStep(was); bar.jump.hidden = true; }); bar.jump.className = "cn-jump"; bar.jump.hidden = !(was > 0 && was < steps.length); if (!bar.jump.hidden) bar.jump.textContent = "Continue at " + (was + 1);
      bar.say = document.createElement("p"); bar.append(bar.back, bar.say, bar.jump, bar.next); main.appendChild(bar);
    }
    if (!bar) return; bar.hidden = !long; if (!long) return;
    var at = reached(steps.map(function (i) { return spots[i]; })); if (ended()) at = steps.length - 1; if (asked >= 0 && ended() && steps.indexOf(asked) >= 0) at = steps.indexOf(asked);
    if (bar.at === at) return; bar.at = at; bar.back.disabled = at < 0; bar.next.disabled = at === steps.length - 1;
    var b = document.createElement("b"), s = document.createElement("span"); b.textContent = at < 0 ? steps.length + " " + word.toLowerCase() + "s" : word + " " + (at + 1) + " of " + steps.length; s.textContent = at < 0 ? "" : names(at); bar.say.replaceChildren(b, s);
    if (at > 0) { if (was !== undefined && at >= was) bar.jump.hidden = true; if (scrolled) { saved = get("steps") || {}; saved[here] = at; set("steps", saved); } }
  }
  var scrolled = false, frame = 0; function place() { frame = 0; current(); stepbar(); }
  addEventListener("scroll", function () { scrolled = true; if (!frame) frame = requestAnimationFrame(place); }, { passive: true }); addEventListener("resize", place); addEventListener("load", place); if (document.fonts) document.fonts.ready.then(place);
  if ("ResizeObserver" in window) new ResizeObserver(function () { if (!frame) frame = requestAnimationFrame(place); }).observe(main); place();

  // the navigator keeps the current place in view while a long page scrolls
  function follow() {
    if (getComputedStyle(nav).position !== "fixed" || nav.matches(":hover")) return;
    var a = nav.querySelector("#TOC a.active") || nav.querySelector('.cn-pages [aria-current]'); if (!a) return;
    var r = a.getBoundingClientRect(), n = nav.getBoundingClientRect(); if (r.top < n.top + 40 || r.bottom > n.bottom - 60) nav.scrollTop += r.top - n.top - n.height / 3;
  }
  // the letters of the page arrive after its script and change the heights, so the place is found again then
  follow(); addEventListener("load", follow); if (document.fonts) document.fonts.ready.then(follow);
  var wait; addEventListener("scroll", function () { clearTimeout(wait); wait = setTimeout(follow, 120); }, { passive: true });

  // where the reader stopped, kept as the block at the top of the screen so that it survives another window size
  var blocks = Array.prototype.slice.call(main.querySelectorAll("h2, h3, p, .cell, figure, table, div.sourceCode, li"));
  function topBlock() {                                             // block number plus how far into it, 0 to 1
    for (var i = 0; i < blocks.length; i++) { var r = blocks[i].getBoundingClientRect(); if (r.height && r.bottom > 60) return i + Math.min(.999, Math.max(0, (60 - r.top) / r.height)); }
    return 0;
  }
  function go(x) { var b = blocks[Math.floor(x)]; if (b) { var r = b.getBoundingClientRect(); window.scrollTo(0, r.top + scrollY - 60 + (x % 1) * r.height); } }
  var moved = false; ["wheel", "touchstart", "keydown", "mousedown"].forEach(function (k) { addEventListener(k, function () { moved = true; }, { passive: true, once: true }); });
  var name = document.title.split(" | ")[0], timer, next = document.querySelector(".page-navigation .cn-next");
  function keep() { set("last", { p: here, i: topBlock(), n: name + (bar && !bar.hidden && bar.at > 0 ? ", " + word.toLowerCase() + " " + (bar.at + 1) + " of " + steps.length : ""), q: next && id(next.href), m: next && next.querySelector(".cn-to").textContent }); }
  if (inChapter && counts) { if (location.hash !== "#resume") keep(); addEventListener("scroll", function () { clearTimeout(timer); timer = setTimeout(keep, 400); }, { passive: true }); }
  if (location.hash === "#resume") { var L = get("resume", sessionStorage) || get("last"); if (L && L.p === here) addEventListener("load", function () { [60, 700, 1800].forEach(function (ms) { setTimeout(function () { if (!moved) go(L.i); }, ms); }); }); }
  var last = get("last"), actions = document.querySelector(".cb-actions");
  if (!inChapter && last && last.p) {
    var over = done[last.p] && last.q, r = document.createElement("a"); r.href = new URL(over ? last.q : last.p, root).href + (over ? "" : "#resume");
    r.textContent = "Continue: " + (over ? last.m : last.n); r.addEventListener("click", function () { set("resume", null, sessionStorage); });
    if (actions) { var s0 = actions.querySelector(".cb-start"); if (s0) s0.classList.remove("cb-start"); r.className = "cb-start"; actions.prepend(r); }
    else { r.className = "cn-resume"; var h = main.querySelector("#title-block-header"); if (h) h.after(r); }
  }

  // following a link in the text to another page leaves a way back to the exact place
  main.addEventListener("click", function (e) {
    var a = e.target.closest("a[href]"); if (!a || a.closest(".page-navigation") || !inChapter) return;
    var u = new URL(a.href, location.href); if (u.origin !== location.origin || u.pathname.indexOf(root.pathname) || id(u) === here) return;
    set("from", { p: here, i: topBlock(), n: name, to: id(u) }, sessionStorage);
  });
  var from = get("from", sessionStorage), back = nav.querySelector(".cn-back");
  if (from && back && from.p !== here && from.to.split("/")[0] === here.split("/")[0]) {
    var top = back.cloneNode(true); main.prepend(top);                // in the navigator, and above the title where the navigator is folded away
    [back, top].forEach(function (x) {
      x.hidden = false; x.href = new URL(from.p, root).href + "#resume"; x.textContent = "\u2190 Back to " + from.n;
      x.addEventListener("click", function () { set("resume", from, sessionStorage); try { sessionStorage.removeItem("cn-from"); } catch (e) {} });
    });
  }

  // formulas are not controls: only one that scrolls sideways needs the keyboard
  // a wide displayed one first takes the width that code and tables have
  // a short one in a line of text stays on one line ("(1 - q)" was cut after the 1); a long one may still break
  function formulas() { main.querySelectorAll("mjx-container:not([display])").forEach(function (m) { var w = 0; Array.prototype.forEach.call(m.getClientRects(), function (r) { w += r.width; }); m.classList.toggle("cn-keep", w < Math.min(260, .7 * main.clientWidth));
      m.classList.remove("cn-long"); var b = m.closest("p, li, dd, td, figcaption"); if (b && !b.closest("table") && m.getBoundingClientRect().width > b.clientWidth + 1) m.classList.add("cn-long"); });      // with very large letters one formula can be wider than the page
    main.querySelectorAll('mjx-container[display="true"]').forEach(function (m) { var p = m.closest("p"); if (p && m.scrollWidth > m.clientWidth + 1) p.classList.add("cn-widemath"); });
    main.querySelectorAll("mjx-container").forEach(function (m) { if (m.scrollWidth > m.clientWidth + 1 && m.getAttribute("display") === "true") m.tabIndex = 0; else m.removeAttribute("tabindex"); edges(m); }); }
  addEventListener("resize", function () { main.querySelectorAll('mjx-container[display="true"]').forEach(edges); });
  formulas(); addEventListener("load", function () { [0, 400, 1500].forEach(function (ms) { setTimeout(formulas, ms); });      // formulas may stand before this script runs, and the promise below may stay open long after they do
    if (window.MathJax && MathJax.startup && MathJax.startup.promise) MathJax.startup.promise.then(function () { formulas(); setTimeout(formulas, 800); }); });
  // on a slow machine they are set long after loading: look again whenever new ones have appeared
  var later; new MutationObserver(function (ms) {
    if (ms.some(function (m) { return Array.prototype.some.call(m.addedNodes, function (n) { return n.nodeType === 1 && (n.tagName === "MJX-CONTAINER" || n.querySelector("mjx-container")); }); })) { clearTimeout(later); later = setTimeout(formulas, 120); }
  }).observe(main, { childList: true, subtree: true });
  // the search puts the section that teaches a thing before the hands-on pages that use it: numbered titles get the better score.
  // The search page of Quarto makes its index with window.Fuse when it is first used, and offers no setting for the order
  if (window.Fuse) {
    var Plain = window.Fuse, better = function (r) { var f = r.item && r.item[0], t = (f && f.v) || ""; return Math.log(Math.max(r.score, 1e-300)) * (/^\d+\.\d+ /.test(t) ? 1.6 : /^(Results and open|References)/.test(t) ? .6 : 1); };
    window.Fuse = class extends Plain { constructor(docs, o, index) { super(docs, Object.assign({ sortFn: function (a, b) { return better(a) - better(b) || a.idx - b.idx; } }, o), index); } };
  }
  var submit = function () { document.querySelectorAll(".cb-head .aa-SubmitButton").forEach(function (x) { x.tabIndex = -1; }); }; submit(); addEventListener("load", submit);
})();
