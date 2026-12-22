// One beam on the edge of a near surface, and what the detector sees. Pulse length, step and share of the light are the reader's.
document.querySelectorAll(".viz-echo").forEach(function (box, n) {
  var NS = "http://www.w3.org/2000/svg", ui = document.createElement("div"); ui.className = "viz-ui";
  function slider(name, min, max, step, value, text) {
    var l = document.createElement("label"), s = document.createElement("input"), o = document.createElement("output");
    s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = value; var q = document.createElement("span"); q.textContent = name + " "; q.style.cssText = "display:inline-block;min-width:11.5rem"; l.append(q, s, " ", o); ui.appendChild(l);
    function t() { o.textContent = text(+s.value); s.setAttribute("aria-valuetext", text(+s.value)); } s.addEventListener("input", function () { t(); draw(); }); t(); return s;
  }
  var gap = slider("Step between the surfaces", 0, 200, 5, +box.dataset.gap || 60, function (v) { return v + " cm"; }),
      share = slider("Light on the near one", 0, 100, 5, 50, function (v) { return v + " %"; }),
      width = slider("Length of the pulse", 5, 80, 5, +box.dataset.width || 15, function (v) { return v + " cm"; });
  var svg = document.createElementNS(NS, "svg"); svg.setAttribute("class", "chart"); svg.setAttribute("role", "img"); svg.style.minWidth = "0";
  var say = document.createElement("p"); say.className = "viz-say"; say.setAttribute("aria-live", "polite"); box.append(ui, svg, say);
  function add(t, a, text) { var e = document.createElementNS(NS, t); for (var k in a) e.setAttribute(k, a[k]); if (text) e.textContent = text; svg.appendChild(e); return e; }
  var U = 640, L = 24, X = function (r) { return L + (r - 5) * (U - L - 22) / 4; };          // 5 m to 9 m; as wide as the page allows, so that a phone shows all of it
  function draw() {
    var g = gap.value / 100, q = share.value / 100, w = width.value / 100, near = 6, far = near + g, R = [], s = [], i, r;
    for (r = 5; r <= 9; r += .005) { R.push(r); s.push(q * Math.exp(-.5 * Math.pow((r - near) / w, 2)) + (1 - q) * Math.exp(-.5 * Math.pow((r - far) / w, 2))); }
    var top = []; for (i = 1; i < s.length - 1; i++) if (s[i] > s[i - 1] && s[i] >= s[i + 1] && s[i] > .05) top.push(R[i]);
    var rep = top.length > 1 ? [top[0], top[top.length - 1]] : top;
    U = Math.max(300, Math.min(640, box.clientWidth || 640)); svg.setAttribute("viewBox", "0 0 " + U + " 330"); svg.replaceChildren();
    // the scene, seen from above: the beam is a band, the near surface covers `share` of it
    var y0 = 34, h = 60, cut = y0 + h * q;
    add("text", { class: "lab", x: L, y: 14 }, "the beam, from above");
    add("rect", { class: "bar s3", x: X(5), y: y0, width: X(near) - X(5), height: h, "fill-opacity": .16, fill: "var(--s3)" });
    if (q < 1) add("rect", { class: "bar s3", x: X(near), y: cut, width: X(far) - X(near), height: y0 + h - cut, "fill-opacity": .16, fill: "var(--s3)" });
    add("line", { x1: X(near), x2: X(near), y1: y0 - 12, y2: cut, stroke: "var(--cb-ink)", "stroke-width": 4 });
    add("line", { x1: X(far), x2: X(far), y1: Math.max(cut, y0 - 12), y2: y0 + h + 12, stroke: "var(--cb-ink)", "stroke-width": 4 });
    rep.forEach(function (m) { add("circle", { class: "dot s2", cx: X(m), cy: y0 + h / 2, r: 6 }); });
    // the samples
    var base = 290, H = 130; add("text", { class: "lab", x: L, y: 136 }, "light at the detector, against range");
    for (r = 5; r <= 9; r++) { add("line", { class: "grid", x1: X(r), x2: X(r), y1: 150, y2: base }); add("text", { class: "tick", x: X(r), y: base + 16, "text-anchor": "middle" }, r + " m"); }
    function curve(f, c) { add("polyline", { class: c, points: R.filter(function (_, k) { return k % 4 === 0; }).map(function (r) { return X(r).toFixed(1) + "," + (base - H * f(r)).toFixed(1); }).join(" ") }); }
    curve(function (r) { return q * Math.exp(-.5 * Math.pow((r - near) / w, 2)); }, "ref"); curve(function (r) { return (1 - q) * Math.exp(-.5 * Math.pow((r - far) / w, 2)); }, "ref dotted");
    add("polyline", { class: "line s1", points: R.map(function (r, k) { return X(r).toFixed(1) + "," + (base - H * s[k]).toFixed(1); }).filter(function (_, k) { return k % 2 === 0; }).join(" ") });
    rep.forEach(function (m) { add("line", { class: "line s2", x1: X(m), x2: X(m), y1: 150, y2: base }); });
    var t;
    if (!rep.length) t = "Nothing is reported.";
    else if (rep.length === 2) t = "Two echoes, at " + rep[0].toFixed(2) + " and " + rep[1].toFixed(2) + " m. The surfaces are at 6.00 and " + far.toFixed(2) + " m.";
    else { var a = Math.abs(rep[0] - near), b = Math.abs(rep[0] - far); t = "One echo, at " + rep[0].toFixed(2) + " m. " + (Math.min(a, b) < .02 ? "A surface is there." : "Nothing is there: the surfaces are at 6.00 and " + far.toFixed(2) + " m."); }
    say.textContent = t; svg.setAttribute("aria-label", "A beam on the edge of a surface at 6 m with another " + gap.value + " cm behind it, and the light at the detector against range. " + t);
  }
  addEventListener("resize", draw); draw();
});
