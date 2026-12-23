// How often would a study notice? The results a study can give without an effect and with one, and the limit that calls a result significant.
document.querySelectorAll(".viz-power").forEach(function (box) {
  var NS = "http://www.w3.org/2000/svg", ui = document.createElement("div"); ui.className = "viz-ui";
  function slider(name, min, max, step, value, text) {
    var l = document.createElement("label"), s = document.createElement("input"), o = document.createElement("output");
    s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = value; o.style.whiteSpace = "nowrap"; l.append(name + " ", s, " ", o); ui.appendChild(l);
    function t() { o.textContent = text(+s.value); s.setAttribute("aria-valuetext", text(+s.value)); } s.addEventListener("input", function () { t(); draw(); }); t(); return s;
  }
  var points = function (v) { return v.toFixed(1); };
  var effect = slider("True difference (points)", 0, 5, .1, 1, points), units = slider("Blocks", 5, 200, 5, 25, String), spread = slider("Scatter between blocks (points)", 1, 8, .1, 3.6, points);
  var svg = document.createElementNS(NS, "svg"); svg.setAttribute("class", "chart"); svg.setAttribute("role", "img"); var phone = matchMedia("(max-width: 44em)"), U; phone.addEventListener("change", function () { size(); draw(); });
  function size() { U = phone.matches ? 350 : 640; svg.setAttribute("viewBox", "0 0 " + U + " 260"); }
  var say = document.createElement("p"); say.className = "viz-say"; say.setAttribute("aria-live", "polite"); box.append(ui, svg, say);
  function add(t, a, text) { var e = document.createElementNS(NS, t); for (var k in a) e.setAttribute(k, a[k]); if (text) e.textContent = text; svg.appendChild(e); return e; }
  function below(z) {                                                                     // standard normal distribution function, Abramowitz and Stegun 26.2.17
    var t = 1 / (1 + .2316419 * Math.abs(z)), p = Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI) * t * (.31938153 + t * (-.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    return z > 0 ? 1 - p : p;
  }
  var lo = -5, hi = 9, X = function (v) { return 12 + (v - lo) / (hi - lo) * (U - 24); }, base = 215;
  function draw() {
    var d = +effect.value, se = +spread.value / Math.sqrt(+units.value), limit = 1.96 * se, high = 150 * Math.min(1, .9 / se), i, v;
    svg.replaceChildren();
    function bell(mid, from, to) { var p = []; from = Math.max(from, mid - 4.5 * se); to = Math.min(to, mid + 4.5 * se); if (to <= from) return p; for (i = 0; i <= 240; i++) { v = from + (to - from) * i / 240; p.push(X(v).toFixed(1) + "," + (base - high * Math.exp(-(v - mid) * (v - mid) / 2 / se / se)).toFixed(1)); } return p; }
    [[lo, Math.max(-limit, lo)], [Math.min(limit, hi), hi]].forEach(function (r) {        // what counts as a finding, on both sides
      var p = bell(d, r[0], r[1]); if (p.length) add("polygon", { points: [p[0].split(",")[0] + "," + base].concat(p, [p[p.length - 1].split(",")[0] + "," + base]).join(" "), fill: d ? "var(--s2)" : "var(--s1)", "fill-opacity": .3 });
    });
    add("polyline", { class: "line s1", points: bell(0, lo, hi).join(" ") }); if (d) add("polyline", { class: "line s2", points: bell(d, lo, hi).join(" ") });
    for (i = lo + 1; i <= hi; i += 2) add("text", { class: "tick", x: X(i), y: 234, "text-anchor": "middle" }, String(i));
    add("text", { class: "tick", x: U / 2, y: 254, "text-anchor": "middle" }, "measured difference (points)"); add("line", { class: "grid", x1: X(lo), x2: X(hi), y1: base, y2: base });
    [-limit, limit].forEach(function (v) { if (v > lo && v < hi) add("line", { class: "ref", x1: X(v), x2: X(v), y1: 30, y2: base }); });
    add("text", -limit > lo ? { class: "lab", x: X(0), y: 20, "text-anchor": "middle" } : { class: "lab", x: X(limit) + 40, y: 20, "text-anchor": "end" }, -limit > lo ? "limits of a finding" : "limit of a finding");
    var top = Math.max(base - high + 6, 44), side = X(.5 * se) - X(0) + 6;                  // each curve is named beside its peak
    var left = X(0) - side, right = Math.min(X(d) + side, U - 106), wide = 106;            // and moves off a limit it would cross
    if (X(-limit) > left - wide && X(-limit) < left && X(-limit) > 84) left = X(-limit) - 6;
    if (X(limit) > right && X(limit) < right + wide) right = Math.min(X(limit) + 6, U - 106);
    add("text", { class: "lab", x: left, y: top, "text-anchor": "end" }, "no difference"); if (d) add("text", { class: "lab", x: right, y: top }, "true difference");
    var found = 1 - below((limit - d) / se) + below((-limit - d) / se);
    var t = "Standard error " + se.toFixed(2) + " points. " + (d ? "A study like this finds the difference in " + Math.round(100 * found) + " of 100 tries." : "Without any difference it still reports one in " + Math.round(100 * found) + " of 100 tries.") + " It needs " + (2.8 * se).toFixed(2) + " points to succeed in 80.";
    say.textContent = t; svg.setAttribute("aria-label", "Two bell curves of possible results, one around zero and one around the true difference, with the limits of significance. " + t);
  }
  size(); draw();
});
