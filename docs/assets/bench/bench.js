// The build bench: one small step at a time, run in the page. Content and expected results come from docs/tools/walk.py.
(function () {
  var BASE = new URL(".", document.currentScript.src).href;
  var h = function (tag, attrs, kids) {
    var e = document.createElement(tag); Object.keys(attrs || {}).forEach(function (k) { if (k === "html") e.innerHTML = attrs[k]; else if (k.slice(0, 2) === "on") e.addEventListener(k.slice(2), attrs[k]); else if (attrs[k] !== false && attrs[k] != null) e.setAttribute(k, attrs[k] === true ? "" : attrs[k]); });
    [].concat(kids || []).forEach(function (c) { if (c != null) e.append(c); }); return e;
  };
  var maths = function (el) { if (window.MathJax && MathJax.typesetPromise) MathJax.typesetPromise([el]).catch(function () {}); };
  function store(id, v) { try { if (v) localStorage.setItem("cn-bench-" + id, JSON.stringify(v)); else return JSON.parse(localStorage.getItem("cn-bench-" + id)); } catch (e) { return null; } }

  function arrays(look) {                                              // each variable as a small labelled grid
    return h("div", { class: "b-arrays" }, look.map(function (v) {
      var cap = h("figcaption", {}, [h("code", {}, v.name), v.shape ? " " + (v.shape.length ? v.shape.join(" × ") : "single number") + ", " + v.kind : ""]);
      if (!v.rows) return h("figure", {}, [cap, h("span", { class: "b-num" }, v.text || "")]);
      return h("figure", {}, [cap, h("table", {}, h("tbody", {}, v.rows.map(function (r) { return h("tr", {}, r.map(function (x) { var n = parseFloat(x); return h("td", { class: n > 1e-9 ? "pos" : n < -1e-9 ? "neg" : "" }, x); })); }))), v.more ? h("small", {}, "first rows and columns") : null]);
    }));
  }
  function picture(D) {
    if (!D) return null;
    var pts = [].concat.apply([], D.layers.map(function (l) { return l.xy; })).concat((D.marks || []).map(function (m) { return m.xy; }));
    var lo = [0, 1].map(function (a) { return Math.min.apply(0, pts.map(function (p) { return p[a]; })); }), hi = [0, 1].map(function (a) { return Math.max.apply(0, pts.map(function (p) { return p[a]; })); });
    var pad = D.pad == null ? .7 : D.pad, W = hi[0] - lo[0] + 2 * pad, H = hi[1] - lo[1] + 2 * pad, S = "http://www.w3.org/2000/svg", k = 300 / Math.max(W, H * 1.25);
    var X = function (p) { return (p[0] - lo[0] + pad) * k; }, Y = function (p) { return (hi[1] + pad - p[1]) * k; };
    var s = document.createElementNS(S, "svg"); s.setAttribute("viewBox", "0 0 " + W * k + " " + H * k); s.setAttribute("role", "img"); s.setAttribute("class", "b-pic");
    s.setAttribute("aria-label", "Picture of " + D.layers.map(function (l) { return l.name + " (" + l.colour + ")"; }).join(" and "));
    var add = function (t, a, txt) { var e = document.createElementNS(S, t); Object.keys(a).forEach(function (q) { e.setAttribute(q, a[q]); }); if (txt) e.textContent = txt; s.appendChild(e); };
    if (D.grid !== false) for (var g = Math.ceil(lo[0] - pad); g <= hi[0] + pad; g++) add("line", { x1: X([g, 0]), x2: X([g, 0]), y1: 0, y2: H * k, class: g ? "g" : "g0" });
    if (D.grid !== false) for (g = Math.ceil(lo[1] - pad); g <= hi[1] + pad; g++) add("line", { y1: Y([0, g]), y2: Y([0, g]), x1: 0, x2: W * k, class: g ? "g" : "g0" });
    D.layers.forEach(function (l) {
      if (l.closed) add("polygon", { points: l.xy.map(function (p) { return X(p) + "," + Y(p); }).join(" "), class: "c-" + l.colour });
      l.xy.forEach(function (p, i) { add("circle", { cx: X(p), cy: Y(p), r: l.closed ? 3.5 : 1.3, class: "c-" + l.colour }); if (l.closed) add("text", { x: X(p) + 6, y: Y(p) - 6, class: "c-" + l.colour }, String(i)); });
    });
    (D.marks || []).forEach(function (m) { add("circle", { cx: X(m.xy), cy: Y(m.xy), r: 6, class: "m c-" + m.colour }); });
    var key = h("p", { class: "b-key" }, D.layers.map(function (l) { return h("span", { class: "k-" + l.colour }, l.name); })); return h("div", {}, [s, key]);
  }
  function results(r, title) { return h("div", { class: "b-result" }, [h("h5", {}, title), r.out ? h("pre", { class: "b-out" }, r.out.replace(/\n$/, "")) : null, r.look.length ? arrays(r.look) : null, picture(r.draw)]); }

  document.querySelectorAll(".bench").forEach(function (box) {
    var D = JSON.parse(box.querySelector("script").textContent), S = D.steps, me = store(D.id) || { at: 0, done: {}, code: {}, asked: {} }, worker = null, state = "off", timer, runs = 0;
    var needs = box.dataset.needs.split(" "), size = needs.indexOf("scipy") >= 0 ? 35 : 11;
    box.classList.add("live");
    var rail = h("ol", { class: "b-rail", "aria-label": "Steps" }), left = h("div", { class: "b-left" }), right = h("div", { class: "b-right" }), live = h("p", { class: "b-say", role: "status" });
    box.append(rail, h("div", { class: "b-body" }, [left, right]));
    var save = function () { store(D.id, me); };
    function say(t, kind) { live.className = "b-say " + (kind || ""); live.innerHTML = t; if (/\\\(/.test(t)) maths(live); }
    function drawRail() {
      rail.replaceChildren.apply(rail, S.map(function (s, i) {
        var n = i + 1, d = me.done[i]; return h("li", {}, h("button", { type: "button", class: d ? "done" : "", "aria-current": i === me.at ? "step" : null, "aria-label": "Step " + n + ": " + s.title + (d ? ", done" : ""), title: s.title, onclick: function () { me.at = i; save(); show(true); } }, d ? "✓" : String(n)));
      }));
    }
    function start(then) {
      if (state === "on") return then(); state = "loading"; say("Starting Python in this page. The first time downloads about " + size + " MB.");
      worker = new Worker(BASE + "worker.js");
      worker.onerror = function () { state = "off"; say("Python could not start here. You can still write the step in your own Python and open the expected result.", "bad"); };
      worker.onmessage = function (e) {
        var m = e.data; if (m.type === "note") say(m.text); if (m.type === "ready") { state = "on"; then(); }
        if (m.type === "result" && m.id === runs) finish(m.result);
        if (m.type === "fail") { clearTimeout(timer); busy(false); if (state !== "on") { state = "off"; worker.terminate(); } say("Python stopped: " + m.text.replace(/</g, "&lt;") + " You can still open the expected result.", "bad"); }
      };
      worker.postMessage({ type: "start", needs: needs, base: BASE, setup: D.setup, steps: S.map(function (s) { return { solution: s.solution, checks: s.checks, hints: s.hints, show: s.show, look: s.look, draw: s.draw, done: s.done }; }), data: box.dataset.data ? new URL(box.dataset.data, location.href).href : null });
    }
    var runBtn;
    function busy(on) { runBtn.textContent = on ? "Stop" : "Run"; runBtn.dataset.busy = on ? "1" : ""; }
    function run() {
      if (runBtn.dataset.busy) { worker.terminate(); state = "off"; busy(false); clearTimeout(timer); return say("Stopped. Run starts Python again."); }
      busy(true); start(function () { say("Running…"); runs++; worker.postMessage({ type: "run", id: runs, step: me.at, code: me.code[me.at] == null ? S[me.at].start : me.code[me.at] }); clearTimeout(timer); timer = setTimeout(function () { say("Still running. If this is an endless loop, press Stop."); }, 20000); });
    }
    function finish(r) {
      clearTimeout(timer); busy(false); var i = me.at; right.querySelector(".b-slot").replaceChildren(results(r, r.ok ? "Your result" : "Your result so far"));
      if (r.ok) { me.done[i] = 1; save(); drawRail(); say("<strong>Works.</strong> " + (r.say || ""), "good"); file(); next(); } else say(r.say, "bad");
    }
    function next() { var b = left.querySelector(".b-next"); if (b) b.hidden = !me.done[me.at]; }
    function file() {                                                  // the file so far; lines this step added are marked
      var last = -1; S.forEach(function (s, i) { if (s.file && me.done[i] && i <= me.at) last = i; }); var slot = right.querySelector(".b-file"); if (last < 0) { slot.replaceChildren(); return; }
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
      var i = me.at, s = S[i], ed = h("textarea", { class: "b-code", spellcheck: "false", autocapitalize: "off", autocomplete: "off", "aria-label": "Your code for step " + (i + 1) });
      var fit = function () { ed.style.height = "auto"; ed.style.height = ed.scrollHeight + ed.offsetHeight - ed.clientHeight + "px"; }; addEventListener("resize", fit);
      ed.value = me.code[i] == null ? s.start : me.code[i]; ed.addEventListener("input", function () { me.code[i] = ed.value; save(); fit(); });
      ed.addEventListener("keydown", function (e) {
        if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); run(); }
        else if (e.key === "Enter") { var a = ed.selectionStart, line = ed.value.slice(0, a).split("\n").pop(), ind = line.match(/^ */)[0] + (/:\s*(#.*)?$/.test(line) ? "    " : ""); if (ind) { e.preventDefault(); ed.setRangeText("\n" + ind, a, ed.selectionEnd, "end"); ed.dispatchEvent(new Event("input")); } }
      });
      runBtn = h("button", { type: "button", class: "b-run", onclick: run }, "Run");
      var sol = h("details", { class: "b-sol" }, [h("summary", {}, "Show one solution"), h("pre", {}, s.solution), h("button", { type: "button", class: "b-link", onclick: function () { ed.value = s.solution; me.code[i] = ed.value; save(); fit(); } }, "Put it in the editor")]);
      var title = h("h4", { tabindex: "-1" }, "Step " + (i + 1) + " of " + S.length + ". " + s.title);
      left.replaceChildren.apply(left, [title, h("div", { class: "say", html: s.say }), ask(s, i), ed,
        h("div", { class: "b-bar" }, [runBtn, h("button", { type: "button", class: "b-link", onclick: function () { delete me.code[i]; ed.value = s.start; save(); fit(); } }, "Reset"), h("small", {}, "Ctrl+Enter runs")]), live, sol,
        h("div", { class: "b-bar" }, [i ? h("button", { type: "button", class: "b-link", onclick: function () { me.at--; save(); show(true); } }, "← Back") : null, i < S.length - 1 ? h("button", { type: "button", class: "b-next", onclick: function () { me.at++; save(); show(true); } }, "Next: " + S[i + 1].title + " →") : h("span", { class: "b-next" }, "That was the last step.")])].filter(Boolean));
      right.replaceChildren(h("div", { class: "b-slot" }), h("details", { class: "b-exp" }, [h("summary", {}, "Expected result, for comparing with your own Python"), results(s.expect, "Recorded on the course machine")]), h("div", { class: "b-file" }));
      if (!me.done[i]) say(""); else say("Done earlier. " + (s.done || ""), "good"); fit(); drawRail(); next(); file(); maths(left); if (focus) { title.focus({ preventScroll: true }); var t = box.getBoundingClientRect(); if (t.top < 0 || t.top > innerHeight / 2) window.scrollTo(0, t.top + scrollY - 60); }
    }
    show(false);
  });
})();
