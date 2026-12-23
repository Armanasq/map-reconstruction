// A straight edge undistorted with a wrong k1: how far its points move, and how much of that is a bend.
document.querySelectorAll(".viz-lens").forEach(function (box) {
  var NS = "http://www.w3.org/2000/svg", ui = document.createElement("div"); ui.className = "viz-ui"; box.style.textAlign = "left";      // a numbered figure centres its content
  function slider(name, min, max, step, value, text) {
    var l = document.createElement("label"), s = document.createElement("input"), o = document.createElement("output"), q = document.createElement("span");
    s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = value; q.textContent = name + " "; q.style.cssText = "display:inline-block;min-width:11.5rem"; l.append(q, s, " ", o); ui.appendChild(l);
    function t() { o.textContent = text(+s.value); s.setAttribute("aria-valuetext", text(+s.value)); } s.addEventListener("input", function () { t(); draw(); }); t(); return s;
  }
  var wrong = slider("k1 wrong by", -.05, .05, .005, .03, function (v) { return (v < 0 ? "−" : "+") + Math.abs(v).toFixed(3); }),
      off = slider("Edge passes the axis at", 0, 45, 1, 25, function (v) { return v + " deg"; });
  var svg = document.createElementNS(NS, "svg"); svg.setAttribute("class", "chart"); svg.setAttribute("role", "img"); svg.style.minWidth = "0";
  var say = document.createElement("p"); say.className = "viz-say"; say.setAttribute("aria-live", "polite"); box.append(ui, svg, say);
  function add(t, a, text) { var e = document.createElementNS(NS, t); for (var k in a) e.setAttribute(k, a[k]); if (text) e.textContent = text; svg.appendChild(e); return e; }
  var K = [-.04114, -.00242, .0034, -.00185], F = 698;                                                   // the front camera
  function td(t, d) { var s = t * t; return t * (1 + s * (K[0] + d + s * (K[1] + s * (K[2] + s * K[3])))); }
  function back(v, d) { var t = v, i, s; for (i = 0; i < 25; i++) { s = t * t; t -= (td(t, d) - v) / (1 + s * (3 * (K[0] + d) + s * (5 * K[1] + s * (7 * K[2] + s * 9 * K[3])))); } return t; }
  function draw() {
    var d = +wrong.value, y0 = Math.tan(off.value * Math.PI / 180), P = [], i, U = Math.max(300, Math.min(640, box.clientWidth || 640)), H = .52 * U, s = U / 3.9;          // 3.9: at k1 - 0.05 and 45 deg the ends lie 1.9 to each side
    svg.setAttribute("viewBox", "0 0 " + U + " " + (H + 34)); svg.replaceChildren();
    var X = function (x) { return .5 * U + s * x; }, Y = function (y) { return .72 * H - s * y; };
    for (i = -40; i <= 40; i++) {
      var x = 1.5 * i / 40, r = Math.hypot(x, y0), t = Math.atan(r), t2 = back(td(t, 0), d), q = r > 0 ? 1 / r : 0, c = Math.cos(t2), n = Math.sin(t2);
      P.push({ x: x, X: r ? x * q * Math.tan(t2) : 0, Y: r ? y0 * q * Math.tan(t2) : 0, moved: F * Math.abs(td(t2, 0) - td(t, 0)), ray: [r ? x * q * n : 0, r ? y0 * q * n : 0, c] });
    }
    // the plane through the centre that fits the rays best: by symmetry its normal is (0, cos a, -sin a)
    var a = 0, b = 0, m = 0; P.forEach(function (p) { a += p.ray[1] * p.ray[1]; b += p.ray[1] * p.ray[2]; m += p.ray[2] * p.ray[2]; });
    var lean = .5 * Math.atan2(2 * b, m - a), rms = F * Math.sqrt(P.reduce(function (z, p) { return z + Math.pow(p.ray[1] * Math.cos(lean) - p.ray[2] * Math.sin(lean), 2); }, 0) / P.length), far = Math.max.apply(null, P.map(function (p) { return p.moved; }));
    add("line", { class: "grid", x1: X(-1.9), x2: X(1.9), y1: Y(0), y2: Y(0) }); add("line", { class: "grid", x1: X(0), x2: X(0), y1: 8, y2: H });
    add("circle", { class: "dot s1", cx: X(0), cy: Y(0), r: 3 }); add("text", { class: "tick", x: X(0) + 7, y: Y(0) + 15 }, "optical axis");
    add("line", { class: "ref", x1: X(-1.5), x2: X(1.5), y1: Y(y0), y2: Y(y0) });
    add("polyline", { class: "line s2", fill: "none", points: P.map(function (p) { return X(p.X).toFixed(1) + "," + Y(p.Y).toFixed(1); }).join(" ") });
    P.forEach(function (p, i) { if (i % 10 === 0) { add("line", { class: "line s2", x1: X(p.x), y1: Y(y0), x2: X(p.X), y2: Y(p.Y), style: "stroke-width:1" }); add("circle", { class: "dot s2", cx: X(p.X), cy: Y(p.Y), r: 3.5 }); } });
    add("line", { class: "ref", x1: 0, x2: 18, y1: H + 22, y2: H + 22 }); add("text", { class: "tick", x: 23, y: H + 26 }, "the edge"); add("line", { class: "line s2", x1: 100, x2: 118, y1: H + 22, y2: H + 22 }); add("text", { class: "tick", x: 123, y: H + 26 }, "undistorted with the wrong k1");
    var text = "The points move by up to " + far.toFixed(1) + " px in the camera's image. The edge " + (rms < .005 ? "stays straight." : "bends by " + rms.toFixed(2) + " px RMS.");
    say.textContent = text; svg.setAttribute("aria-label", "A straight edge in a pinhole view, and the same edge undistorted with a wrong coefficient. " + text);
  }
  addEventListener("resize", draw); draw();
});
