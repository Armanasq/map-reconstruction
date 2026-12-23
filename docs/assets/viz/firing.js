// The probabilities of no echo, one and two for an element in front of a wall, by going through all hidden cases (Section 22.7).
document.querySelectorAll(".viz-firing").forEach(function (box) {
  var NS = "http://www.w3.org/2000/svg", ready = false, ui = document.createElement("div"); ui.className = "viz-ui"; box.style.textAlign = "left";
  function slider(name, min, max, step, value, text) {
    var l = document.createElement("label"), s = document.createElement("input"), o = document.createElement("output");
    s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = value; l.append(name + " ", s, " ", o); ui.appendChild(l);
    function t() { o.textContent = text(+s.value); s.setAttribute("aria-valuetext", text(+s.value)); if (ready) draw(); } s.addEventListener("input", t); t(); return s;
  }
  var pc = function (v) { return Math.round(100 * v) + " %"; };
  var E = slider("Existence e", 0, 1, .05, .8, pc), T = slider("Transmittance t", 0, 1, .02, .3, pc), B = slider("Backscatter β", -3, 0, .1, -2, function (v) { return Math.pow(10, v).toPrecision(2); }),
    G = slider("Gap to the wall", .2, 4, .1, 2, function (v) { return v.toFixed(1) + " m"; }), P = slider("Pulse σ", .1, .8, .05, .5, function (v) { return v.toFixed(2) + " m"; });
  var svg = document.createElementNS(NS, "svg"); svg.setAttribute("class", "chart"); svg.setAttribute("role", "img"); svg.style.minWidth = "0";
  var say = document.createElement("p"); say.className = "viz-say"; say.setAttribute("aria-live", "polite"); box.append(ui, svg, say);
  function add(t, a, text) { var e = document.createElementNS(NS, t); for (var k in a) e.setAttribute(k, a[k]); if (text) e.textContent = text; svg.appendChild(e); return e; }
  function phi(x) { var t = 1 / (1 + .3275911 * Math.abs(x) / Math.SQRT2), y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - .284496736) * t + .254829592) * t * Math.exp(-x * x / 2); return x >= 0 ? .5 + y / 2 : .5 - y / 2; }
  var LIMIT = 1e-4, seen = function (S) { return S > 0 ? phi((Math.log(S) - Math.log(LIMIT)) / .5) : 0; };
  // The axes are fixed and hold every setting of the sliders: signals from 1e-5 to 3e-2, ranges from 4 to 15 m.
  var LO = 4, HI = 15, FLOOR = 1e-5, TOP = 3e-2, L = 38, Y0 = 268, Y1 = 48, BARS = 326;
  function draw() {
    var r1 = 8, r2 = 8 + +G.value, s = +P.value, e = +E.value, f = Math.pow(10, B.value) * .9 / 64, free = .3 * .9 / (r2 * r2), dim = free * Math.pow(T.value, 2), Q = [0, 0, 0];
    var wave = function (a, b, x) { return a * Math.exp(-.5 * Math.pow((x - r1) / s, 2)) + b * Math.exp(-.5 * Math.pow((x - r2) / s, 2)); };
    function tops(a, b) { var n = 0, x, h = .01; for (x = r1 - .05; x < r2 + .05; x += h) if (wave(a, b, x) > wave(a, b, x - h) && wave(a, b, x) >= wave(a, b, x + h)) n++; return n; }
    [[e, f, dim], [1 - e, 0, free]].forEach(function (c) { [[1, 1], [1, 0], [0, 1], [0, 0]].forEach(function (d) {
      var p1 = seen(c[1]), p2 = seen(c[2]), p = c[0] * (d[0] ? p1 : 1 - p1) * (d[1] ? p2 : 1 - p2); if (p > 0) Q[Math.min(d[0] && d[1] ? tops(c[1], c[2]) : d[0] + d[1], 2)] += p; }); });
    var U = Math.max(300, Math.min(828, box.clientWidth || 640)), i, R = U - 8;
    svg.setAttribute("viewBox", "0 0 " + U + " " + (BARS + 82)); svg.replaceChildren();
    var X = function (x) { return L + (R - L) * (x - LO) / (HI - LO); }, Y = function (y) { return Y0 - (Y0 - Y1) * Math.log(y / FLOOR) / Math.log(TOP / FLOOR); };
    ["⁻⁵", "⁻⁴", "⁻³", "⁻²"].forEach(function (n, k) { var y = Y(Math.pow(10, k - 5)); add("line", { class: "grid", x1: L, x2: R, y1: y, y2: y }); add("text", { class: "tick", x: L - 6, y: y + 4, "text-anchor": "end" }, "10" + n); });
    add("text", { x: 0, y: 12 }, "signal");
    for (i = LO; i <= HI; i += 2) add("text", { class: "tick", x: X(i), y: Y0 + 17, "text-anchor": "middle" }, String(i));
    add("text", { class: "tick", x: (L + R) / 2, y: Y0 + 34, "text-anchor": "middle" }, "range (m)");
    var weight = function (p) { return .55 + .45 * p; };                               // a case that is rare is drawn fainter, one that never occurs not at all
    function place(r, name, anchor, p) { add("line", { class: "ref dotted", x1: X(r), x2: X(r), y1: 36, y2: Y0, opacity: weight(p) }); add("text", { class: "tick", x: X(r) + (anchor === "end" ? -3 : 3), y: 29, "text-anchor": anchor }, name); }
    if (e > 0) place(r1, "element", "end", e); place(r2, "wall", "start", 1);
    add("line", { x1: L, x2: R, y1: Y(LIMIT), y2: Y(LIMIT), stroke: "var(--cb-mute)", "stroke-width": 1.5 });
    function curve(a, b, css, dash, p) {
      var pts = [], x, y; if (!(p > 0)) return;
      for (i = 0; i <= 550; i++) { x = LO + (HI - LO) * i / 550; y = wave(a, b, x); if (y >= FLOOR) pts.push(X(x).toFixed(1) + "," + Y(y).toFixed(1)); else if (pts.length) pts.push(""); }
      pts.join(" ").split(/ {2,}/).forEach(function (part) { part = part.trim(); if (part) add("polyline", { class: "line " + css, points: part, opacity: weight(p) }).style.strokeDasharray = dash; });
    }
    curve(0, free, "s2", "7 5", 1 - e); curve(f, dim, "s1", "none", e);
    var kx = 62; [["line s1", "none", "with element"], ["line s2", "7 5", "without"], ["", "none", "threshold"]].forEach(function (k) {
      var l = add("line", { class: k[0], x1: kx, x2: kx + 18, y1: 8, y2: 8 }); if (!k[0]) { l.setAttribute("stroke", "var(--cb-mute)"); l.setAttribute("stroke-width", 1.5); } l.style.strokeDasharray = k[1] === "none" ? "none" : "5 4";
      add("text", { class: "tick", x: kx + 23, y: 12 }, k[2]); kx += k[2].length * 5.9 + 40; });
    ["no echo", "one echo", "two echoes"].forEach(function (n, k) { var y = BARS + 25 * k, w = (R - 76 - 48) * Q[k];
      add("text", { class: "tick", x: 68, y: y + 13, "text-anchor": "end" }, n); add("rect", { x: 76, y: y, width: w, height: 17, fill: "var(--s3)" }); add("text", { class: "tick", x: 82 + w, y: y + 13 }, (100 * Q[k]).toFixed(1) + " %"); });
    var n = tops(f, dim);
    say.textContent = (e > 0 ? "When the element exists, " + pc(Math.pow(T.value, 2)) + " of the wall's light comes back, and the waveform has " + (n === 1 ? "one maximum. " : "two maxima. ") : "") + "The firing reports nothing in " + (100 * Q[0]).toFixed(1) + " % of cases, one echo in " + (100 * Q[1]).toFixed(1) + " % and two in " + (100 * Q[2]).toFixed(1) + " %.";
    svg.setAttribute("aria-label", "Signal against range for " + (e > 0 ? "an element at 8 m and " : "") + "a wall at " + r2.toFixed(1) + " m, above bars for the probabilities of no, one and two echoes. " + say.textContent);
  }
  addEventListener("resize", draw); ready = true; draw();
});
