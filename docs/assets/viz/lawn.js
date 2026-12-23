// A point on flat ground between the real rings of one sweep: which ring answers for it, where that ring lands, and what one beam and two beams conclude.
document.querySelectorAll(".viz-lawn").forEach(function (box) {
  var NS = "http://www.w3.org/2000/svg", D = JSON.parse(box.querySelector("script").textContent), ui = document.createElement("div"); ui.className = "viz-ui";
  function slider(name, min, max, step, value, text) {
    var l = document.createElement("label"), s = document.createElement("input"), o = document.createElement("output");
    s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = value; l.append(name + " ", s, " ", o); ui.appendChild(l);
    function t() { o.textContent = text(+s.value); s.setAttribute("aria-valuetext", text(+s.value)); } s.addEventListener("input", function () { t(); draw(); }); t(); return s;
  }
  var R = slider("Range of the point", 3, 20, .1, 15.2, function (v) { return v.toFixed(1) + " m"; }), H = slider("Height of the sensor", 1, 3, .1, 1.9, function (v) { return v.toFixed(1) + " m"; });
  var svg = document.createElementNS(NS, "svg"); svg.setAttribute("class", "chart"); svg.setAttribute("role", "img"); var phone = matchMedia("(max-width: 44em)"), Q, X0, Y0; phone.addEventListener("change", function () { size(); draw(); });
  function size() { Q = phone.matches ? 12.8 : 23.5; X0 = phone.matches ? 14 : 30; Y0 = phone.matches ? 98 : 190; svg.setAttribute("viewBox", phone.matches ? "0 0 350 126" : "0 0 640 230"); }
  var say = document.createElement("p"); say.className = "viz-say"; say.setAttribute("aria-live", "polite"); box.append(ui, svg, say);
  function add(t, a, text) { var e = document.createElementNS(NS, t); for (var k in a) e.setAttribute(k, a[k]); if (text) e.textContent = text; svg.appendChild(e); return e; }
  var X = function (x) { return X0 + Q * x; }, Y = function (z) { return Y0 - 45 / 23.5 * Q * z; }, deg = Math.PI / 180;
  function draw() {
    var r = +R.value, h = +H.value, el = -Math.asin(h / r) / deg, tau = Math.max(.15, .02 * r), tol = Math.atan(.05 / r) / deg + .1; svg.replaceChildren();
    var k = 0; D.el.forEach(function (e, i) { if (Math.abs(e - el) < Math.abs(D.el[k] - el)) k = i; });
    var j = D.el[k] > el ? k - 1 : k + 1; if (D.el[0] > D.el[D.el.length - 1]) j = D.el[k] > el ? k + 1 : k - 1;
    function land(e) { return e < -.5 ? h / Math.sin(-e * deg) : Infinity; }
    function beam(e, c, w) { var L = land(e), t = Math.min(L, 26 / Math.cos(e * deg)); add("line", { x1: X(0), y1: Y(h), x2: X(t * Math.cos(e * deg)), y2: Y(h + t * Math.sin(e * deg)), stroke: c, "stroke-width": w }); return L; }
    add("line", { x1: X(0), x2: X(25.5), y1: Y(0), y2: Y(0), stroke: "var(--cb-mute)" });
    for (var m = 0; m <= 25; m += 5) add("text", { class: "tick", x: X(m), y: Y0 + 22, "text-anchor": "middle" }, m + " m");
    var a = beam(D.el[k], "var(--s2)", 2.5), b = beam(D.el[j], "var(--s1)", 1.5);
    add("circle", { cx: X(r * Math.cos(el * deg)), cy: Y(0), r: 5, fill: "var(--s3)" }); add("rect", { x: X(0) - 5, y: Y(h) - 5, width: 10, height: 10, fill: "var(--cb-ink)" });
    var miss = Math.abs(D.el[k] - el), one = miss > tol ? "no answer" : a > r + tau ? "through" : a < r - tau ? "hidden" : "confirmed", two = one === "through" && b <= r + tau ? "confirmed" : one;
    var f = function (v) { return isFinite(v) ? v.toFixed(1) + " m" : "nowhere on this ground"; };
    var s = "The nearest ring misses the point by " + miss.toFixed(2) + "\u00b0 (allowed: " + tol.toFixed(2) + "\u00b0) and lands at " + f(a) + "; the ring on the other side lands at " + f(b) + ". Margin " + tau.toFixed(2) + " m. One beam says: " + one + ". Both sides say: " + two + ".";
    say.textContent = s; svg.setAttribute("aria-label", "Side view of a sensor above flat ground with two beams and a point between them. " + s);
  }
  size(); draw();
});
