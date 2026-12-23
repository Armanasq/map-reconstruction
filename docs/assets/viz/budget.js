// Median size of the error of a fused surface against the number of sweeps: bias, pose error with a memory, noise, all three together, and a measured curve on top.
document.querySelectorAll(".viz-budget").forEach(function (box) {
  var NS = "http://www.w3.org/2000/svg", ui = document.createElement("div"); ui.className = "viz-ui";
  var dots = JSON.parse(box.dataset.dots), walk = +box.dataset.walk;
  function slider(name, min, max, step, value, text) {
    var l = document.createElement("label"), s = document.createElement("input"), o = document.createElement("output");
    s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = value; l.append(name + " ", s, " ", o); ui.appendChild(l);
    l.style.gridTemplateColumns = "minmax(7rem, 11rem) minmax(5rem, 16rem) 6.5rem"; o.style.whiteSpace = "nowrap";     // "10,000 sweeps" on one line: the drawing below stays where it is
    function t() { o.textContent = text(+s.value); s.setAttribute("aria-valuetext", text(+s.value)); } s.addEventListener("input", function () { t(); draw(); }); t(); return s;
  }
  var mm = function (v) { return v + " mm"; }, long = function (v) { return v ? Math.round(Math.pow(10, v)).toLocaleString("en") + " sweeps" : "none"; };
  var noise = slider("Noise of a reading", 0, 60, 2, 20, mm), per = slider("Readings per sweep at one place", -2, 1, .1, -1, function (v) { v = Math.pow(10, v); return v.toFixed(v < .095 ? 3 : v < .95 ? 2 : 1); }),
      pose = slider("Pose error of a sweep", 0, 60, 2, 20, mm), mem = slider("Memory of the pose error", 0, 4, .1, 0, long), bias = slider("Bias", 0, 30, 1, 0, mm);
  var svg = document.createElementNS(NS, "svg"); svg.setAttribute("class", "chart"); svg.setAttribute("role", "img"); svg.style.minWidth = "0";
  var say = document.createElement("p"); say.className = "viz-say"; say.setAttribute("aria-live", "polite"); box.style.textAlign = "left"; box.append(ui, svg, say);
  function add(t, a, text) { var e = document.createElementNS(NS, t); for (var k in a) e.setAttribute(k, a[k]); if (text) e.textContent = text; svg.appendChild(e); return e; }
  var U = 640, x0 = 10, y0 = .3, y1 = 100, X = function (n) { return 60 + (U - 80) * Math.log(n / x0) / Math.log(walk / x0); }, Y = function (e) { return 296 - 270 * Math.log(e / y0) / Math.log(y1 / y0); };
  function phi(z) { var t = 1 / (1 + .2316419 * Math.abs(z)), p = .3989423 * Math.exp(-z * z / 2) * t * (.3193815 + t * (-.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274)))); return z > 0 ? 1 - p : p; }
  function median(b, s) { if (s < 1e-6) return b; var lo = 0, hi = b + 5 * s, i, m; for (i = 0; i < 40; i++) { m = (lo + hi) / 2; if (phi((m - b) / s) - phi((-m - b) / s) < .5) lo = m; else hi = m; } return (lo + hi) / 2; }   // of |N(b, s^2)|
  function terms(S) {
    var L = mem.value > 0 ? Math.pow(10, mem.value) : 0, r = L ? Math.exp(-walk / S / L) : 0, g = 1;
    if (r > 1 - 1e-9) g = S; else if (r > 0) g = (1 + r) / (1 - r) - 2 * r * (1 - Math.pow(r, S)) / (S * (1 - r) * (1 - r));
    return { noise: noise.value / Math.sqrt(S * Math.pow(10, per.value)), pose: pose.value * Math.sqrt(g / S), bias: +bias.value };
  }
  function draw() {
    U = Math.max(300, Math.min(640, box.clientWidth || 640)); svg.setAttribute("viewBox", "0 0 " + U + " 340"); svg.replaceChildren();
    [.3, 1, 3, 10, 30, 100].forEach(function (e) { add("line", { class: "grid", x1: 60, x2: U - 20, y1: Y(e), y2: Y(e) }); add("text", { class: "tick", x: 52, y: Y(e) + 4, "text-anchor": "end" }, e + " mm"); });
    [10, 100, 1000, walk].forEach(function (n) { add("text", { class: "tick", x: X(n), y: 316, "text-anchor": n === walk ? "end" : "middle" }, n.toLocaleString("en")); }); add("text", { class: "tick", x: U / 2 + 20, y: 334, "text-anchor": "middle" }, "sweeps fused, spread evenly over the walk");
    var part = { noise: [], pose: [], bias: [] }, sum = [], far = 0, i, S, t, k, m;
    for (i = 0; i <= 80; i++) {
      S = x0 * Math.pow(walk / x0, i / 80); t = terms(S); m = median(t.bias, Math.hypot(t.noise, t.pose)); if (m > y0 && m < y1) sum.push([X(S), Y(m)]);
      for (k in part) { m = k === "bias" ? t[k] : .6745 * t[k]; if (m > y0 && m < y1) part[k].push([X(S), Y(m)]); }
    }
    var line = function (p) { return p.map(function (a) { return a[0].toFixed(1) + "," + a[1].toFixed(1); }).join(" "); }, at = dots.map(function (d) { return [X(d[0]), Y(d[1])]; }), names = [["measured", at], ["all together", sum]];
    [["noise", "s3"], ["pose", "s2"], ["bias", "s1"]].forEach(function (q) {
      var p = part[q[0]]; if (p.length < 2) return;
      add("polyline", { class: "line " + q[1], points: line(p), style: "stroke-dasharray:5 4;stroke-width:1.6" }); names.push([q[0], p]);
    });
    add("polyline", { points: line(sum), fill: "none", stroke: "var(--cb-ink)", "stroke-width": 2.4 });
    dots.forEach(function (d) { t = terms(d[0]); m = median(t.bias, Math.hypot(t.noise, t.pose)); far = Math.max(far, Math.abs(m / d[1] - 1)); add("circle", { cx: X(d[0]), cy: Y(d[1]), r: 5, fill: "var(--cb-ink)", stroke: "var(--cb-paper, #fff)", "stroke-width": 1.5 }); });
    // Each name goes to the first place along its own line, from the left, that is 4 px clear of every line, dot and name; failing that, to the clearest.
    var full = [].concat(part.noise, part.pose, part.bias, sum, at.map(function (a) { return [a[0], a[1] - 5]; }), at.map(function (a) { return [a[0], a[1] + 5]; }));
    names.forEach(function (q) {
      var w = 3.6 * q[0].length, best = null, room = -1;
      q[1].forEach(function (a) { [-10, 19].forEach(function (up) {
        var x = Math.max(62 + w, Math.min(U - 20 - w, a[0])), y = a[1] + up; if (room >= 4 || y < 12 || y > 290) return;
        var c = Math.min.apply(null, full.map(function (b) { return Math.hypot(Math.max(0, Math.abs(b[0] - x) - w), Math.max(0, b[1] - y - 3, y - 10 - b[1])); })); if (c > room) { room = c; best = [x, y]; }
      }); });
      if (!best) return; add("text", { class: "tick", x: best[0], y: best[1], "text-anchor": "middle" }, q[0]); for (i = -w; i <= w; i += 6) full.push([best[0] + i, best[1] - 9], [best[0] + i, best[1] + 2]);
    });
    t = terms(walk); m = median(t.bias, Math.hypot(t.noise, t.pose));
    say.textContent = "With all " + walk.toLocaleString("en") + " sweeps the formula gives " + m.toFixed(1) + "\u00a0mm; measured " + dots[dots.length - 1][1].toFixed(1) + ". The line misses the worst of the six dots by " + Math.round(100 * far) + "\u00a0%.";
    svg.setAttribute("aria-label", "Median error against the number of sweeps, both on logarithmic axes: dashed lines for noise, pose error and bias, a full line for all three together, dots for the measured curve. " + say.textContent);
  }
  addEventListener("resize", draw); draw();
});
