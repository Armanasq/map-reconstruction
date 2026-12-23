// A walk drawn by an odometry whose heading error per sweep, and the number of sweeps in its map, the reader chooses.
document.querySelectorAll(".viz-chain").forEach(function (box) {
  var NS = "http://www.w3.org/2000/svg", path = JSON.parse(box.querySelector("script").textContent), ui = document.createElement("div"); ui.className = "viz-ui";
  function slider(name, min, max, step, value, text) {
    var l = document.createElement("label"), s = document.createElement("input"), o = document.createElement("output");
    s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = value; l.append(name + " ", s, " ", o); ui.appendChild(l);
    function t() { o.textContent = text(+s.value); s.setAttribute("aria-valuetext", text(+s.value)); } s.addEventListener("input", function () { t(); draw(); }); t(); return s;
  }
  var error = slider("Heading error of one registration", 0, .3, .01, .05, function (v) { return v.toFixed(2) + "°"; }),
      sweeps = slider("Sweeps in the map", 1, 50, 1, 1, String), again = document.createElement("button"), seed = 11, G;
  again.type = "button"; again.style.cssText = "font:inherit;color:var(--cb-ink);background:none;border:1px solid var(--cb-rule-strong);border-radius:3px;padding:.25rem .8rem;min-height:2rem"; again.textContent = "Other random errors"; again.addEventListener("click", function () { seed += 1000; toss(); draw(); }); ui.appendChild(again);
  var svg = document.createElementNS(NS, "svg"); svg.setAttribute("class", "chart"); svg.setAttribute("role", "img"); var phone = matchMedia("(max-width: 44em)"), U, V; phone.addEventListener("change", function () { size(); draw(); });
  function size() { U = phone.matches ? 350 : 640; V = phone.matches ? 300 : 400; svg.setAttribute("viewBox", "0 0 " + U + " " + V); }
  var say = document.createElement("p"); say.className = "viz-say"; say.setAttribute("aria-live", "polite"); box.append(ui, svg, say);
  function add(t, a, text) { var e = document.createElementNS(NS, t); for (var k in a) e.setAttribute(k, a[k]); if (text) e.textContent = text; svg.appendChild(e); return e; }
  var PER = 5, n = (path.length - 1) * PER;                                             // the path has a point every half second, five sweeps
  function toss() { var s = seed; function u() { s = (s * 16807) % 2147483647; return s / 2147483647; } u(); G = []; for (var i = 0; i < n; i++) G.push(Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u())); }
  var xs = path.map(function (p) { return p[0]; }), ys = path.map(function (p) { return p[1]; }), x0 = Math.min.apply(0, xs), x1 = Math.max.apply(0, xs), y0 = Math.min.apply(0, ys), y1 = Math.max.apply(0, ys);
  function draw() {
    var m = +sweeps.value, sd = error.value * Math.PI / 180, e = [], sum = 0, i, k, q = [path[0].slice()], worst = 0;
    for (k = 0; k < n; k++) { e.push((k ? sum / Math.min(k, m) : 0) + (k ? sd * G[k] : 0)); sum += e[k]; if (k >= m) sum -= e[k - m]; }
    for (i = 1; i < path.length; i++) {
      var h = e[(i - 1) * PER + 2], c = Math.cos(h), s = Math.sin(h), dx = path[i][0] - path[i - 1][0], dy = path[i][1] - path[i - 1][1];
      q.push([q[i - 1][0] + c * dx - s * dy, q[i - 1][1] + s * dx + c * dy]); worst = Math.max(worst, Math.hypot(q[i][0] - path[i][0], q[i][1] - path[i][1]));
    }
    var pad = 25, f = Math.min((U - 40) / (x1 - x0 + 2 * pad), (V - 30) / (y1 - y0 + 2 * pad)), X = function (x) { return U / 2 + f * (x - (x0 + x1) / 2); }, Y = function (y) { return V / 2 - 4 - f * (y - (y0 + y1) / 2); };
    var line = function (p) { return p.map(function (a) { return X(a[0]).toFixed(1) + "," + Y(a[1]).toFixed(1); }).join(" "); };
    svg.replaceChildren();
    add("polyline", { points: line(path), fill: "none", stroke: "var(--cb-mute)", "stroke-width": 5, "stroke-opacity": .35, "stroke-linejoin": "round" });
    add("polyline", { points: line(q), fill: "none", stroke: "var(--s2)", "stroke-width": 1.8, "stroke-linejoin": "round" });
    add("circle", { cx: X(path[0][0]), cy: Y(path[0][1]), r: 5, fill: "var(--cb-ink)" }); add("text", { class: "lab", x: X(path[0][0]) + 9, y: Y(path[0][1]) + 4 }, "start");
    add("line", { class: "ref", x1: 24, x2: 24 + 20 * f, y1: V - 14, y2: V - 14 }); add("text", { class: "tick", x: 30 + 20 * f, y: V - 10 }, "20 m");
    var end = q[q.length - 1], z = path[path.length - 1], t = "At the end the heading is off by " + Math.abs(e[n - 1] * 180 / Math.PI).toFixed(1) + "° and the position by " + Math.hypot(end[0] - z[0], end[1] - z[1]).toFixed(1) + " m; at its worst the position is off by " + worst.toFixed(1) + " m.";
    say.textContent = t; svg.setAttribute("aria-label", "The walk from above, reference in grey, odometry in colour. " + t);
  }
  toss(); size(); draw();
});
