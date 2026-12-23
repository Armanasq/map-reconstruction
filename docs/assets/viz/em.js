// EM on the readings of one voxel: the log-likelihood over the wall's position, and the bound that touches it at the current position.
// <div class="viz-em" data-readings="[mm, ...]">. One button does the E-step (new bound) and the M-step (go to its top) in turn.
document.querySelectorAll(".viz-em").forEach(function (box) {
  var NS = "http://www.w3.org/2000/svg", D = JSON.parse(box.dataset.readings), ui = document.createElement("div"); ui.className = "viz-ui";
  var T = 150, mu, r = null, rounds = 0, tail = [], seen, curve, peak;
  function slider(name, min, max, step, value, text) {
    var l = document.createElement("label"), s = document.createElement("input"), o = document.createElement("output");
    s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = value; l.append(name + " ", s, " ", o); ui.appendChild(l);
    function t() { o.textContent = text(+s.value); s.setAttribute("aria-valuetext", text(+s.value)); } s.addEventListener("input", function () { t(); restart(); }); t(); return s;
  }
  var minus = function (v) { return String(v).replace("-", "−"); }, mm = function (v) { return minus(v) + " mm"; }, start = slider("Start", -100, 140, 5, -40, mm), sig = slider("Width σ", 5, 40, 1, 20, mm), share = slider("Share of the wall", 0.3, 0.98, 0.01, 0.85, function (v) { return Math.round(100 * v) + " %"; });
  var row = document.createElement("div"), go = document.createElement("button"), back = document.createElement("button"); go.type = back.type = "button"; back.textContent = "Start again"; row.append(go, back); ui.appendChild(row); row.style.cssText = "display:flex;flex-wrap:wrap;gap:.5rem;margin-top:.4rem";
  [go, back].forEach(function (b) { b.style.cssText = "font:inherit;color:var(--cb-ink);background:none;border:1px solid var(--cb-rule-strong);border-radius:4px;padding:.35rem .8rem;min-height:2.4rem"; });
  var svg = document.createElementNS(NS, "svg"); svg.style.minWidth = 0; svg.setAttribute("class", "chart"); svg.setAttribute("role", "img");
  var key = document.createElement("div"); key.className = "viz-em-key"; key.style.cssText = "display:flex;flex-wrap:wrap;gap:.2rem 1.2rem;font:var(--t3)/1.4 var(--cb-ui);margin:.6rem 0 .3rem";
  [['<path d="M0 7h24" fill="none" stroke="var(--cb-ink)" stroke-width="2.2"/>', "log-likelihood"], ['<path d="M0 7h24" fill="none" stroke="var(--s2)" stroke-width="2" stroke-dasharray="6 3"/>', "bound"], ['<circle cx="12" cy="7" r="5.5" fill="var(--s1)"/>', "current position"],
   ['<path d="M12 1l6 11h-12z" fill="var(--s2)"/>', "top of the bound"], ['<path d="M4 1v12M20 1v12" stroke="var(--s1)" stroke-width="2"/><path d="M12 1v12" stroke="var(--s1)" stroke-width="2" stroke-opacity=".3"/>', "readings, faint if not the wall’s"]].forEach(function (k) {
    var s = document.createElement("span"); s.style.cssText = "display:inline-flex;align-items:center;gap:.4rem"; s.innerHTML = '<svg width="24" height="14" viewBox="0 0 24 14" aria-hidden="true">' + k[0] + "</svg>" + k[1]; key.appendChild(s);
  });
  var say = document.createElement("p"); say.className = "viz-say"; say.style.margin = ".5rem 0 0"; say.setAttribute("aria-live", "polite"); box.style.textAlign = "left"; box.append(ui, key, svg, say);
  function add(t, a, text) { var e = document.createElementNS(NS, t); for (var k in a) e.setAttribute(k, a[k]); if (text) e.textContent = text; svg.appendChild(e); return e; }
  function wall(d, m) { return Math.log(+share.value) - Math.log(Math.sqrt(2 * Math.PI) * sig.value / 1000) - .5 * Math.pow((d - m) / sig.value, 2); }
  var rest = function () { return Math.log(1 - share.value) - Math.log(2 * T / 1000); };
  function ll(m) { return D.reduce(function (s, d) { var a = wall(d, m), b = rest(), h = Math.max(a, b); return s + h + Math.log(Math.exp(a - h) + Math.exp(b - h)); }, 0); }
  function bound(m) { return D.reduce(function (s, d, i) { var q = r[i]; return s + (q > 0 ? q * (wall(d, m) - Math.log(q)) : 0) + (q < 1 ? (1 - q) * (rest() - Math.log(1 - q)) : 0); }, 0); }
  // The highest value of the curve: every top that the 2 mm grid v shows, narrowed down to a thousandth of a millimetre.
  function highest(v) {
    var best = -1e9, i;
    for (i = 1; i < v.length - 1; i++) if (v[i][1] >= v[i - 1][1] && v[i][1] >= v[i + 1][1]) {
      var a = v[i - 1][0], b = v[i + 1][0]; while (b - a > .001) { var c = a + (b - a) / 3, e = b - (b - a) / 3; if (ll(c) < ll(e)) a = c; else b = e; } best = Math.max(best, ll((a + b) / 2));
    }
    return best;
  }
  function restart() { mu = +start.value; r = null; rounds = 0; tail = [mu]; draw(); }
  go.addEventListener("click", function () {
    if (!r) r = D.map(function (d) { return 1 / (1 + Math.exp(rest() - wall(d, mu))); });
    else { var a = 0, b = 0; r.forEach(function (q, i) { a += q * D[i]; b += q; }); mu = a / b; tail.push(mu); r = null; rounds++; }
    draw();
  });
  back.addEventListener("click", restart);
  function draw() {
    svg.replaceChildren(); var W = Math.max(300, Math.min(640, box.clientWidth || 640)), wide = W > 480, gap = wide ? 50 : 100; svg.setAttribute("viewBox", "0 0 " + W + " 330"); var i, top, low, v, X = function (m) { return 58 + (W - 72) * (m + T) / (2 * T); };
    if (seen !== sig.value + " " + share.value) {   // the curve changes with two of the sliders only
      seen = sig.value + " " + share.value; curve = []; for (i = 0; i <= 150; i++) curve.push([-T + 2 * i, ll(-T + 2 * i)]); peak = highest(curve);
    }
    v = curve; top = peak;
    low = Math.min.apply(null, v.map(function (p) { return p[1]; })); var span = Math.max(top - low, 20) * 1.12, Y = function (l) { return 18 + 236 * (top - l) / span; };
    function path(f) { return f.filter(function (p) { return Y(p[1]) < 256; }).map(function (p) { return X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1); }).join(" "); }
    for (i = wide ? -150 : -100; i <= 150; i += gap) { add("line", { class: "grid", x1: X(i), x2: X(i), y1: 14, y2: 256 }); add("text", { class: "tick", x: X(i), y: 302, "text-anchor": "middle" }, minus(i)); }
    var step = [5, 10, 20, 50, 100, 200, 500].find(function (s) { return span / s <= 6; }) || 1000;
    for (i = Math.ceil((top - span) / step) * step; i <= top; i += step) { add("line", { class: "grid", x1: X(-T), x2: X(T), y1: Y(i), y2: Y(i) }); add("text", { class: "tick", x: X(-T) - 7, y: Y(i) + 4, "text-anchor": "end" }, minus(i)); }
    add("text", { class: "tick", x: X(0), y: 322, "text-anchor": "middle" }, "wall at (mm)"); add("text", { class: "tick", x: 12, y: 136, "text-anchor": "middle", transform: "rotate(-90 12 136)" }, "log-likelihood");
    D.forEach(function (d, i) { add("line", { x1: X(d), x2: X(d), y1: 264, y2: 282, stroke: r ? "var(--s1)" : "var(--cb-mute)", "stroke-width": 2, "stroke-opacity": r ? (.12 + .88 * r[i]).toFixed(2) : .7 }); });
    add("polyline", { points: path(v), fill: "none", stroke: "var(--cb-ink)", "stroke-width": 2.2 });
    if (r) {
      add("polyline", { class: "line s2", points: path(v.map(function (p) { return [p[0], bound(p[0])]; })), style: "stroke-dasharray:6 4;stroke-width:2" });
      var a = 0, b = 0; r.forEach(function (q, i) { a += q * D[i]; b += q; }); a /= b;
      add("path", { d: "M" + X(a) + " " + (Y(bound(a)) - 7) + "l6.5 12h-13z", fill: "var(--s2)", stroke: "var(--cb-bg)", "stroke-width": 1 });
    }
    tail.forEach(function (m, i) { add("circle", { cx: X(m), cy: Y(ll(m)), r: i === tail.length - 1 ? 6 : 3, fill: "var(--s1)", stroke: "var(--cb-bg)", "stroke-width": 1.2 }); });
    go.textContent = r ? "M-step: go to the top of the bound" : "E-step: lay a bound through the point";
    var below = top - ll(mu); say.textContent = (rounds ? "After " + rounds + (rounds === 1 ? " round" : " rounds") : "At the start") + " the wall is at " + minus(mu.toFixed(1)) + " mm, " + (below < .001 ? "less than 0.001" : below.toFixed(below < 1 ? 3 : 1)) + " below the top of the curve." + (r ? " The dashed bound touches the curve there and lies below it everywhere else. The wall gets " + r.reduce(function (s, q) { return s + q; }, 0).toFixed(1) + " of the " + D.length + " readings." : "");
    svg.setAttribute("aria-label", "Log-likelihood of the wall's position, with the readings as ticks below it. " + say.textContent);
  }
  addEventListener("resize", draw); restart();
});
