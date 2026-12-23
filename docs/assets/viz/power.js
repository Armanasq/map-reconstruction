// How often would a study notice? The results a study can give without an effect and with one, and the limit that calls a result significant.
document.querySelectorAll(".viz-power").forEach(function (box) {
  var NS = "http://www.w3.org/2000/svg", ui = document.createElement("div"); ui.className = "viz-ui";
  function slider(name, min, max, step, value, text) {
    var l = document.createElement("label"), s = document.createElement("input"), o = document.createElement("output");
    s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = value; l.append(name + " ", s, " ", o); ui.appendChild(l);
    function t() { o.textContent = text(+s.value); s.setAttribute("aria-valuetext", text(+s.value)); } s.addEventListener("input", function () { t(); draw(); }); t(); return s;
  }
  var points = function (v) { return v.toFixed(1) + " points"; };
  var effect = slider("True difference", 0, 5, .1, 1, points), units = slider("Blocks", 5, 200, 5, 25, String), spread = slider("Scatter from block to block", 1, 8, .1, 3.6, points);
  var svg = document.createElementNS(NS, "svg"); svg.setAttribute("viewBox", "0 0 640 260"); svg.setAttribute("class", "chart"); svg.setAttribute("role", "img");
  var say = document.createElement("p"); say.className = "viz-say"; say.setAttribute("aria-live", "polite"); box.append(ui, svg, say);
  function add(t, a, text) { var e = document.createElementNS(NS, t); for (var k in a) e.setAttribute(k, a[k]); if (text) e.textContent = text; svg.appendChild(e); return e; }
  function below(z) {                                                                     // standard normal distribution function, Abramowitz and Stegun 26.2.17
    var t = 1 / (1 + .2316419 * Math.abs(z)), p = Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI) * t * (.31938153 + t * (-.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    return z > 0 ? 1 - p : p;
  }
  var lo = -5, hi = 9, X = function (v) { return 20 + (v - lo) / (hi - lo) * 600; }, base = 215;
  function draw() {
    var d = +effect.value, se = +spread.value / Math.sqrt(+units.value), limit = 1.96 * se, high = 150 * Math.min(1, .9 / se), i, v;
    svg.replaceChildren();
    function bell(mid, from, to) { var p = []; for (i = 0; i <= 240; i++) { v = from + (to - from) * i / 240; p.push(X(v).toFixed(1) + "," + (base - high * Math.exp(-(v - mid) * (v - mid) / 2 / se / se)).toFixed(1)); } return p; }
    var from = Math.min(limit, hi);
    add("polygon", { points: [X(from) + "," + base].concat(bell(d, from, hi), [X(hi) + "," + base]).join(" "), fill: "var(--s2)", "fill-opacity": .3 });
    add("polyline", { class: "line s1", points: bell(0, lo, hi).join(" ") }); add("polyline", { class: "line s2", points: bell(d, lo, hi).join(" ") });
    for (i = lo + 1; i <= hi; i += 2) add("text", { class: "tick", x: X(i), y: 234, "text-anchor": "middle" }, String(i));
    add("text", { class: "tick", x: 320, y: 254, "text-anchor": "middle" }, "measured difference (points)"); add("line", { class: "grid", x1: X(lo), x2: X(hi), y1: base, y2: base });
    [-limit, limit].forEach(function (v) { if (v > lo && v < hi) add("line", { class: "ref", x1: X(v), x2: X(v), y1: 30, y2: base }); });
    add("text", { class: "lab", x: X(0) - 8, y: 22, "text-anchor": "end" }, "no difference"); add("text", { class: "lab", x: X(Math.max(d, .2)) + 8, y: 22 }, "the true difference");
    var found = 1 - below((limit - d) / se) + below((-limit - d) / se);
    var t = "Standard error " + se.toFixed(2) + " points. " + (d ? "A study like this finds the difference in " + Math.round(100 * found) + " of 100 tries." : "Without any difference it still reports one in " + Math.round(100 * found) + " of 100 tries.") + " It needs " + (2.8 * se).toFixed(1) + " points to succeed in 80.";
    say.textContent = t; svg.setAttribute("aria-label", "Two bell curves of possible results, one around zero and one around the true difference, with the limits of significance. " + t);
  }
  draw();
});
