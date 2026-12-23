// The build bench: one small step at a time, run in the page. Content and expected results come from docs/tools/walk.py.
(function () {
  var BASE = new URL(".", document.currentScript.src).href;
  var h = function (tag, attrs, kids) {
    var e = document.createElement(tag); Object.keys(attrs || {}).forEach(function (k) { if (k === "html") e.innerHTML = attrs[k]; else if (k.slice(0, 2) === "on") e.addEventListener(k.slice(2), attrs[k]); else if (attrs[k] !== false && attrs[k] != null) e.setAttribute(k, attrs[k] === true ? "" : attrs[k]); });
    [].concat(kids || []).forEach(function (c) { if (c != null) e.append(c); }); return e;
  };
  var maths = function (el) {                                          // now, or as soon as MathJax is there; a page without formulas of its own does not load it
    if (!/\\\(/.test(el.textContent)) return;
    var M = window.MathJax, set = function () { if (el.isConnected) MathJax.typesetPromise([el]).catch(function () {}); };
    if (M && M.typesetPromise) return set(); if (M && M.startup && M.startup.promise) return void M.startup.promise.then(set);
    var s = document.querySelector('script[src*="mathjax"]'); if (!s) document.head.append(s = h("script", { src: "https://cdn.jsdelivr.net/npm/mathjax@4/tex-chtml.js" }));
    s.addEventListener("load", function () { MathJax.startup.promise.then(set); });
  };
  function store(id, v) { try { if (v) localStorage.setItem("cn-bench-" + id, JSON.stringify(v)); else return JSON.parse(localStorage.getItem("cn-bench-" + id)); } catch (e) { return null; } }

  function arrays(look) {                                              // each variable as a small grid; rows and columns carry their positions
    return h("div", { class: "b-arrays" }, look.map(function (v) {
      var cap = h("figcaption", {}, [h("code", {}, v.name), v.shape ? " " + (v.shape.length ? v.shape.join(" × ") : "single number") + ", " + v.kind : ""]);
      if (!v.rows) return h("figure", {}, [cap, h("span", { class: "b-num" }, v.text || "")]);
      var two = v.shape.length === 2, gap = v.cols.findIndex(function (c, i) { return i && typeof c === "number" && c !== v.cols[i - 1] + 1; });
      var split = function (cells, tag) { if (gap > 0) cells.splice(gap, 0, h(tag, { class: "gap", "aria-label": "left out" }, "…")); return cells; };
      return h("figure", {}, [cap, h("div", { class: "b-wide" }, h("table", {}, [
        h("thead", {}, h("tr", {}, (two ? [h("td", { class: "gap" })] : []).concat(split(v.cols.map(function (c) { return h("th", { scope: "col" }, String(c)); }), "th")))),
        h("tbody", {}, v.rows.map(function (r, k) { return h("tr", {}, (two ? [h("th", { scope: "row" }, String(k))] : []).concat(split(r.map(function (x) { var n = parseFloat(x); return h("td", { class: n > 1e-9 ? "pos" : n < -1e-9 ? "neg" : "" }, x); }), "td"))); }))])),
        v.more ? h("small", {}, "the first " + v.rows.length + " rows" + (v.cols.length < v.shape[1] ? " and " + v.cols.length + " columns" : "")) : null]);
    }));
  }
  // D: { layers: [{ xy, name, colour, line, closed, stems, labels }], marks: [{ xy, colour }], x, y: names of the axes (y null: no scale), equal: one scale for both }
  function picture(D) {
    if (!D) return null;
    var say = { source: "orange", target: "grey", ink: "dark" }, S = "http://www.w3.org/2000/svg", all = [];
    D.layers.forEach(function (l) { all = all.concat(l.xy); }); (D.marks || []).forEach(function (m) { all.push(m.xy); }); if (!all.length || !all.every(function (p) { return p.length > 1 && isFinite(p[0]) && isFinite(p[1]); })) return null;      // an answer of the wrong shape
    var range = function (a) { var v = all.map(function (p) { return p[a]; }), lo = Math.min.apply(0, v), hi = Math.max.apply(0, v), m = (hi - lo || 1) * (D.equal ? .1 : a && !D.y ? .22 : .06); return [lo - m, hi + m]; };
    var x = range(0), y = range(1), L = D.y ? 48 : 12, T = 10, W = 320 - L - 10, H = 170;
    if (D.equal) {                                                      // the same length for a metre in both directions
      var k = Math.min(W / (x[1] - x[0]), 270 / (y[1] - y[0])), w = W / k - (x[1] - x[0]); x = [x[0] - w / 2, x[1] + w / 2]; H = k * (y[1] - y[0]);
    } else if (D.y == null) H = 110;
    var X = function (p) { return L + (p[0] - x[0]) / (x[1] - x[0]) * W; }, Y = function (p) { return T + (y[1] - p[1]) / (y[1] - y[0]) * H; };
    var s = document.createElementNS(S, "svg"); s.setAttribute("viewBox", "0 0 320 " + (T + H + 38)); s.setAttribute("role", "img"); s.setAttribute("class", "b-pic");
    s.setAttribute("aria-label", "Picture of " + D.layers.map(function (l) { return l.name + " (" + say[l.colour] + ")"; }).join(" and ") + (D.x ? ". Across: " + D.x + (D.y ? ", up: " + D.y : "") : ""));
    var add = function (t, a, txt) { var e = document.createElementNS(S, t); Object.keys(a).forEach(function (q) { e.setAttribute(q, a[q]); }); if (txt != null) e.textContent = txt; s.appendChild(e); };
    var ticks = function (r, most) { var d = Math.pow(10, Math.floor(Math.log10((r[1] - r[0]) / most))), n = (r[1] - r[0]) / most / d; d *= n > 5 ? 10 : n > 2 ? 5 : n > 1 ? 2 : 1; var o = [], q = Math.max(0, -Math.floor(Math.log10(d) + 1e-9)); for (var i = Math.ceil(r[0] / d); i * d <= r[1]; i++) o.push([i * d, (i * d).toFixed(q).replace("-", "−")]); return o; };
    ticks(x, 6).forEach(function (q) { add("line", { x1: X([q[0], 0]), x2: X([q[0], 0]), y1: T, y2: T + H, class: Math.abs(q[0]) < 1e-9 ? "g0" : "g" }); add("text", { x: X([q[0], 0]), y: T + H + 14, "text-anchor": "middle", class: "t" }, q[1]); });
    if (D.y) ticks(y, 5).forEach(function (q) { add("line", { y1: Y([0, q[0]]), y2: Y([0, q[0]]), x1: L, x2: L + W, class: Math.abs(q[0]) < 1e-9 ? "g0" : "g" }); add("text", { x: L - 5, y: Y([0, q[0]]) + 4, "text-anchor": "end", class: "t" }, q[1]); });
    if (D.x) add("text", { x: L + W / 2, y: T + H + 31, "text-anchor": "middle" }, D.x);
    if (D.y) add("text", { transform: "translate(14 " + (T + H / 2) + ") rotate(-90)", "text-anchor": "middle" }, D.y);
    D.layers.forEach(function (l) {
      var c = "c-" + l.colour, path = l.xy.map(function (p) { return X(p).toFixed(1) + "," + Y(p).toFixed(1); }).join(" ");
      if (l.stems) return l.xy.forEach(function (p) { add("line", { x1: X(p), x2: X(p), y1: Y([0, 0]), y2: Y(p), class: "stem " + c }); });
      if (l.closed || l.line) add(l.closed ? "polygon" : "polyline", { points: path, class: c });
      if (!l.line || l.xy.length <= 40 && l.xy.length > 2) l.xy.forEach(function (p) { add("circle", { cx: X(p).toFixed(1), cy: Y(p).toFixed(1), r: l.closed ? 3.5 : l.line ? 2 : 1.3, class: c }); });
    });
    D.layers.forEach(function (l) { if (l.closed) l.xy.forEach(function (p, i) { add("text", { x: X(p) + 6, y: Y(p) - 6, class: "n" }, String(l.labels ? l.labels[i] : i)); }); });
    (D.marks || []).forEach(function (m) { add("circle", { cx: X(m.xy), cy: Y(m.xy), r: 6, class: "m c-" + m.colour }); });
    return h("div", {}, [s, h("p", { class: "b-key" }, D.layers.map(function (l) { return h("span", { class: "k-" + l.colour }, l.name); }))]);
  }
  function results(r, title) { if (!r.out && !r.look.length && !r.draw) return ""; return h("div", { class: "b-result" }, [h("h5", {}, title), r.out ? h("pre", { class: "b-out" }, r.out.replace(/\n$/, "")) : null, r.look.length ? arrays(r.look) : null, picture(r.draw)]); }

  document.querySelectorAll(".bench").forEach(function (box) {
    var D = JSON.parse(box.querySelector("script").textContent), S = D.steps, me = store(D.id) || { at: 0, done: {}, code: {}, asked: {} }, worker = null, state = "off", timer, runs = 0, job = null, fit = function () {};
    var needs = box.dataset.needs.split(" "), size = needs.indexOf("scipy") >= 0 ? 35 : 11;
    var reach = function () { if (window.cnEdges) box.querySelectorAll(".b-code").forEach(window.cnEdges); box.querySelectorAll("pre, .b-wide").forEach(function (x) { if (window.cnEdges) window.cnEdges(x); if (x.scrollWidth > x.clientWidth + 1 || x.scrollHeight > x.clientHeight + 1) { x.tabIndex = 0; x.setAttribute("role", "group"); x.setAttribute("aria-label", x.tagName === "PRE" ? "Code or output, scrolls" : "Table, scrolls sideways"); } else { x.removeAttribute("tabindex"); x.removeAttribute("role"); x.removeAttribute("aria-label"); } }); };
    if (window.ResizeObserver) new ResizeObserver(reach).observe(box);     // what scrolls can be reached by keyboard
    if (document.fonts) { document.fonts.ready.then(reach); document.fonts.addEventListener("loadingdone", reach); }   // a late font widens the lines, not the box
    if (!S[me.at]) me.at = 0;                                          // saved by an earlier edition with more steps
    box.classList.add("live"); addEventListener("resize", function () { fit(); });
    var rail = h("ol", { class: "b-rail", "aria-label": "Steps" }), left = h("div", { class: "b-left" }), right = h("div", { class: "b-right" }), after = h("div", { class: "b-left b-after" }), below = h("div", { class: "b-file" }), live = h("p", { class: "b-say", role: "status" });
    box.append(rail, h("div", { class: "b-body" }, [left, right, after, below]));
    var save = function () { store(D.id, me); };
    function say(t, kind) { live.className = "b-say " + (kind || ""); live.innerHTML = t; if (/\\\(/.test(t)) maths(live); }
    function drawRail() {
      rail.replaceChildren.apply(rail, S.map(function (s, i) {
        var n = i + 1, d = me.done[i]; return h("li", {}, h("button", { type: "button", class: d ? "done" : "", "aria-current": i === me.at ? "step" : null, "aria-label": "Step " + n + ": " + s.title + (d ? ", done" : ""), title: s.title, onclick: function () { me.at = i; save(); show(true); } }, d ? "✓" : String(n)));
      }));
    }
    function end() { if (worker) worker.terminate(); worker = null; state = "off"; job = null; clearTimeout(timer); busy(false); }
    function start() {
      state = "loading"; say("Starting Python in this page. The first time downloads about " + size + " MB.");
      worker = new Worker(BASE + "worker.js");
      worker.onerror = function () { end(); say("Python could not start here. You can still write the step in your own Python and open the expected result.", "bad"); };
      worker.onmessage = function (e) {
        var m = e.data; if (m.type === "note" && job) say(m.text); if (m.type === "ready") { state = "on"; if (job) send(); }
        if (m.type === "running") wait();
        if (m.type === "result" && job && m.id === job.id) finish(m.result);
        if (m.type === "fail") {
          var loading = state !== "on"; end();
          say(loading ? "Python could not be loaded. It comes from cdn.jsdelivr.net, so check the connection and press Run again. You can also write the step in your own Python and open the expected result." : "Python stopped: " + m.text.replace(/&/g, "&amp;").replace(/</g, "&lt;") + ". Run starts it again.", "bad");
        }
      };
      worker.postMessage({ type: "start", needs: needs, base: BASE, setup: D.setup, steps: S.map(function (s) { return { solution: s.solution, checks: s.checks, hints: s.hints, show: s.show, look: s.look, draw: s.draw, done: s.done }; }), data: box.dataset.data ? new URL(box.dataset.data, location.href).href : null });
    }
    var runBtn;
    function busy(on) { runBtn.textContent = on ? "Stop" : "Run"; runBtn.dataset.busy = on ? "1" : ""; }
    function wait() { clearTimeout(timer); say("Running…"); timer = setTimeout(function () { say("Still running. If this is an endless loop, press Stop."); }, 15000); }
    function send() { worker.postMessage({ type: "run", id: job.id, step: job.step, code: job.code }); }
    function run() {
      if (job) { end(); return say("Stopped. Run starts Python again."); }
      job = { id: ++runs, step: me.at, code: me.code[me.at] == null ? S[me.at].start : me.code[me.at] }; busy(true);
      if (state === "off") start(); else if (state === "on") send(); else say("Python is still starting.");
    }
    function finish(r) {
      var i = job.step; job = null; clearTimeout(timer); busy(false); right.querySelector(".b-slot").replaceChildren(results(r, r.ok ? "Your result" : "Your result so far"));
      if (r.ok) { me.done[i] = 1; save(); drawRail(); say("<strong>Works.</strong> " + (r.say || ""), "good"); file(); next(); } else say(r.say, "bad");
      reach();
    }
    function next() { var b = after.querySelector(".b-next"); if (b) b.hidden = !me.done[me.at]; }
    function file() {                                                  // the file so far; lines this step added are marked
      var last = -1; S.forEach(function (s, i) { if (s.file && me.done[i] && i <= me.at) last = i; }); var slot = below; if (last < 0) { slot.replaceChildren(); return; }
      var before = ""; S.forEach(function (s, i) { if (s.file && i < last) before = s.file; }); var old = before.split("\n"), text = S[last].file;
      slot.replaceChildren(h("h5", {}, [h("code", {}, D.file), " so far"]), h("pre", { class: /\.md$/.test(D.file) ? "text" : "" }, text.replace(/\n$/, "").split("\n").map(function (l) { return h("span", { class: l.trim() && old.indexOf(l) < 0 ? "new" : "" }, l + "\n"); })),
        h("button", { type: "button", class: "b-link", onclick: function () { var a = h("a", { href: URL.createObjectURL(new Blob([text], { type: "text/x-python" })), download: D.file.split("/").pop() }); a.click(); } }, "Download " + D.file.split("/").pop()));
    }
    function ask(s, i) {
      if (!s.ask) return null; var q = s.ask, out = h("p", { class: "b-why", role: "status" });
      var f = h("fieldset", { class: "b-ask" }, [h("legend", {}, "Predict first: " + q[0])].concat(q[1].map(function (o, j) { return h("button", { type: "button", "aria-pressed": "false", onclick: function (e) { me.asked[i] = j; save(); tell(); } }, o); }), out));
      function tell() { if (me.asked[i] == null) return; f.querySelectorAll("button").forEach(function (b, j) { b.setAttribute("aria-pressed", j === me.asked[i]); b.className = j !== me.asked[i] ? "" : j === q[2] ? "right" : "wrong"; }); out.textContent = (me.asked[i] === q[2] ? "Yes. " : "Not this time. ") + q[3]; }
      tell(); return f;
    }
    function show(focus) {
      if (job && state === "on") end();                                  // a run belongs to its step; leaving the step ends it
      job = null; clearTimeout(timer);
      var i = me.at, s = S[i], ed = h("textarea", { class: "b-code", spellcheck: "false", autocapitalize: "off", autocomplete: "off", "aria-label": "Your code for step " + (i + 1) });
      fit = function () { ed.style.height = "auto"; ed.style.height = ed.scrollHeight + ed.offsetHeight - ed.clientHeight + "px"; };
      var put = function (text, a, b) { ed.focus(); ed.setSelectionRange(a, b); if (!document.execCommand("insertText", false, text)) { ed.setRangeText(text, a, b, "end"); ed.dispatchEvent(new Event("input")); } };      // as if typed, so that Ctrl+Z brings the old code back
      ed.value = me.code[i] == null ? s.start : me.code[i]; ed.addEventListener("input", function () { me.code[i] = ed.value; save(); fit(); if (window.cnEdges) window.cnEdges(ed); });
      ed.addEventListener("keydown", function (e) {
        if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); run(); }
        else if (e.key === "Enter") { var a = ed.selectionStart, line = ed.value.slice(0, a).split("\n").pop(), ind = line.match(/^ */)[0] + (/:\s*(#.*)?$/.test(line) ? "    " : ""); if (ind) { e.preventDefault(); put("\n" + ind, a, ed.selectionEnd); } }
      });
      runBtn = h("button", { type: "button", class: "b-run", onclick: run }, "Run");
      var sol = h("details", { class: "b-sol" }, [h("summary", {}, "Show one solution"), h("pre", {}, s.solution), h("button", { type: "button", class: "b-link", onclick: function () { put(s.solution, 0, ed.value.length); } }, "Put it in the editor")]);
      var title = h("h4", { tabindex: "-1" }, "Step " + (i + 1) + " of " + S.length + ". " + s.title);
      left.replaceChildren.apply(left, [title, h("div", { class: "say", html: s.say }), ask(s, i), ed,
        h("div", { class: "b-bar" }, [runBtn, h("button", { type: "button", class: "b-link", onclick: function () { put(s.start, 0, ed.value.length); delete me.code[i]; save(); ed.setSelectionRange(0, 0); ed.scrollLeft = 0; if (!job) say(""); } }, "Reset"), h("small", { class: "b-keys" }, "Ctrl+Enter runs")]), live].filter(Boolean));
      // below the result, on a phone too: what the code returned comes before the way on and the way out
      after.replaceChildren(h("div", { class: "b-bar" }, [i ? h("button", { type: "button", class: "b-link", onclick: function () { me.at--; save(); show(true); } }, "← Back") : null, i < S.length - 1 ? h("button", { type: "button", class: "b-next", onclick: function () { me.at++; save(); show(true); } }, "Next: " + S[i + 1].title + " →") : h("span", { class: "b-next" }, "That was the last step.")]), sol);
      right.replaceChildren(h("div", { class: "b-slot" }), h("details", { class: "b-exp" }, [h("summary", {}, "Expected result, for comparing with your own Python"), results(s.expect, "Recorded on the course machine")]));
      if (!me.done[i]) say(""); else say("Done earlier. " + (s.done || ""), "good"); fit(); drawRail(); next(); file(); reach(); maths(left); maths(after); if (focus) { title.focus({ preventScroll: true }); var t = box.getBoundingClientRect(); if (t.top < 0 || t.top > innerHeight / 2) window.scrollTo(0, t.top + scrollY - 60); }
    }
    show(false);
  });
})();
