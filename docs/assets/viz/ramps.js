// Averaging signed distances along one beam: readings of a wall, their ramps, the mean per voxel, and the surface at its zero.
document.querySelectorAll(".viz-ramps").forEach(function (box) {
  var NS = "http://www.w3.org/2000/svg", ui = document.createElement("div"); ui.className = "viz-ui"; box.style.textAlign = "left";      // a figure centres its content
  function slider(name, min, max, step, value, text) {
    var l = document.createElement("label"), s = document.createElement("input"), o = document.createElement("output");
    s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = value; var q = document.createElement("span"); q.textContent = name + " "; q.style.cssText = "display:inline-block;min-width:11.5rem"; s.named = q; l.append(q, s, " ", o); ui.appendChild(l);
    function t() { o.textContent = text(+s.value); s.setAttribute("aria-valuetext", text(+s.value)); } s.addEventListener("input", function () { t(); draw(); }); t(); return s;
  }
  var cm = function (v) { return v + " cm"; };
  var count = slider("Readings", 1, 40, 1, 3, String), noise = slider("Error of a reading", 0, 10, 1, 3, cm),
      band = slider("Band", 5, 30, 5, 15, cm), thick = slider("Thickness of the wall", 5, 60, 5, 40, cm);
  var lb = document.createElement("label"), sides = document.createElement("input"); sides.type = "checkbox"; lb.append(sides, " look from both sides"); sides.addEventListener("change", function () { count.named.textContent = sides.checked ? "Readings per side " : "Readings "; draw(); }); ui.appendChild(lb);
  var svg = document.createElementNS(NS, "svg"); svg.setAttribute("class", "chart"); svg.setAttribute("role", "img"); svg.style.minWidth = "0";
  var say = document.createElement("p"); say.className = "viz-say"; say.setAttribute("aria-live", "polite"); box.append(ui, svg, say);
  function add(t, a, text) { var e = document.createElementNS(NS, t); for (var k in a) e.setAttribute(k, a[k]); if (text) e.textContent = text; svg.appendChild(e); return e; }
  var seed = 7, G = []; function u() { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }        // the same draws every time, so that a slider changes one thing
  for (var i = 0; i < 80; i++) G.push(Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u()));
  var S = .05, N = 32, front = .61, U = 640, X = function (z) { return 46 + z * (U - 46 - 22) / 1.6; }, Y = function (d) { return 170 - d * 420; };
  function draw() {
    var n = +count.value, sd = noise.value / 100, tau = band.value / 100, back = front + thick.value / 100, far = N * S, D = new Array(N).fill(0), W = new Array(N).fill(0), i, k, z, d;
    U = Math.max(300, Math.min(640, box.clientWidth || 640)); svg.setAttribute("viewBox", "0 0 " + U + " 338"); svg.replaceChildren();
    add("rect", { x: X(front), y: 26, width: X(back) - X(front), height: 262, fill: "var(--cb-mute)", "fill-opacity": .22 }); add("text", { class: "tick", x: X((front + back) / 2), y: 20, "text-anchor": "middle" }, "the wall");
    for (i = 0; i <= 4; i++) add("text", { class: "tick", x: X(i * .4), y: 313, "text-anchor": "middle" }, (i * .4).toFixed(1) + " m");
    add("text", { x: X(far / 2), y: 332, "text-anchor": "middle" }, "depth along the beam");
    [-.3, -.15, 0, .15, .3].forEach(function (v) { if (v) add("line", { class: "grid", x1: X(0), x2: X(far), y1: Y(v), y2: Y(v) }); add("text", { class: "tick", x: X(0) - 6, y: Y(v) + 4, "text-anchor": "end" }, v ? (v > 0 ? "+" : "−") + Math.round(100 * Math.abs(v)) : "0"); });
    add("text", { x: 0, y: 12 }, "signed distance (cm)");
    add("line", { class: "ref", x1: X(0), x2: X(far), y1: Y(0), y2: Y(0) });
    function ramp(r, flip, show) {
      var pts = [];
      for (k = 0; k < N; k++) { z = (k + .5) * S; d = r - (flip ? far - z : z); if (d < -tau) continue; d = Math.min(d, tau); D[k] = (W[k] * D[k] + d) / (W[k] + 1); W[k]++; pts.push(X(z).toFixed(1) + "," + Y(d).toFixed(1)); }
      if (show) add("polyline", { class: "line s3", points: pts.join(" "), style: "stroke-width:1.5" });
    }
    for (i = 0; i < n; i++) { ramp(front + sd * G[i], false, i < 12); if (sides.checked) ramp(far - back + sd * G[40 + i], true, i < 12); }
    var hit = [];
    for (k = 0; k < N - 1; k++) if (W[k] && W[k + 1] && (D[k] > 0) !== (D[k + 1] > 0)) hit.push({ z: (k + .5) * S + S * D[k] / (D[k] - D[k + 1]), into: D[k] > 0 });
    for (k = 0; k < N; k++) if (W[k]) add("circle", { class: "dot s1", cx: X((k + .5) * S), cy: Y(D[k]), r: 4 });
    hit.forEach(function (h) { add("line", { class: "line s2", x1: X(h.z), x2: X(h.z), y1: 26, y2: 288 }); });
    var f = hit.filter(function (h) { return h.into; }), b = hit.filter(function (h) { return !h.into; }), t;
    if (!hit.length) t = "The mean never changes sign: the wall is lost.";
    else {
      t = f.length ? "Front found at " + f.map(function (h) { return h.z.toFixed(3); }).join(" and ") + " m; it is at " + front.toFixed(3) + "." : "No front found.";
      if (sides.checked) t += b.length ? " Back at " + b[b.length - 1].z.toFixed(3) + "; it is at " + back.toFixed(3) + "." + (f.length ? " The wall comes out " + Math.round(100 * (b[b.length - 1].z - f[0].z)) + " cm thick and is " + thick.value + "." : "") : " No back found.";
    }
    say.textContent = t; svg.setAttribute("aria-label", "Signed distance against depth: thin lines are single readings, at most 12 from each side, dots the mean in each voxel, the vertical line the surface. " + t);
  }
  addEventListener("resize", draw); draw();
});
