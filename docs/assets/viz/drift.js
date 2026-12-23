// How the position error of an integrated IMU grows: one line per error, a slider for each, logarithmic axes.
document.querySelectorAll(".viz-drift").forEach(function (box) {
  var NS = "http://www.w3.org/2000/svg", ui = document.createElement("div"); ui.className = "viz-ui"; box.style.textAlign = "left";      // a numbered figure centres its content
  function slider(name, max, step, value, unit, digits) {
    var l = document.createElement("label"), s = document.createElement("input"), o = document.createElement("output"), q = document.createElement("span");
    s.type = "range"; s.min = 0; s.max = max; s.step = step; s.value = value; q.textContent = name + " "; q.style.cssText = "display:inline-block;min-width:11.5rem"; l.append(q, s, " ", o); ui.appendChild(l);
    l.style.gridTemplateColumns = "minmax(7rem, 11rem) minmax(4rem, 16rem) 5.5rem"; o.style.whiteSpace = "nowrap";      // "0.30 mrad/s" on one line
    function t() { o.textContent = (+s.value).toFixed(digits) + " " + unit; s.setAttribute("aria-valuetext", o.textContent); } s.addEventListener("input", function () { t(); draw(); }); t(); return s;
  }
  var dv = slider("Starting velocity off by", 10, .5, 5, "cm/s", 1), tilt = slider("Starting tilt off by", 1, .02, .1, "deg", 2),
      ba = slider("Accelerometer bias", .2, .005, .01, "m/s²", 3), bg = slider("Gyroscope bias", 5, .05, .3, "mrad/s", 2);
  var svg = document.createElementNS(NS, "svg"); svg.setAttribute("class", "chart"); svg.setAttribute("role", "img"); svg.style.minWidth = "0";
  var say = document.createElement("p"); say.className = "viz-say"; say.setAttribute("aria-live", "polite"); box.append(ui, svg, say);
  function add(t, a, text) { var e = document.createElementNS(NS, t); for (var k in a) e.setAttribute(k, a[k]); if (text) e.textContent = text; svg.appendChild(e); return e; }
  var g = 9.81, U = 640, lo = Math.log10(.3), hi = Math.log10(100), top = 3, low = -3;
  var X = function (t) { return 58 + (Math.log10(t) - lo) / (hi - lo) * (U - 58 - 16); }, Y = function (m) { return 26 + (top - Math.log10(m)) / (top - low) * 246; };
  function metres(m) { return m < .01 ? (1000 * m).toFixed(1) + " mm" : m < 1 ? (100 * m).toFixed(m < .1 ? 1 : 0) + " cm" : m < 1000 ? m.toFixed(m < 10 ? 1 : 0) + " m" : (m / 1000).toFixed(1) + " km"; }
  function draw() {
    var L = [["velocity", function (t) { return dv.value / 100 * t; }, "line s1", ""], ["tilt", function (t) { return g * tilt.value * Math.PI / 180 * t * t / 2; }, "line s2", ""],
      ["accelerometer bias", function (t) { return ba.value * t * t / 2; }, "line s2", "6 4"], ["gyroscope bias", function (t) { return g * bg.value / 1000 * t * t * t / 6; }, "line s3", ""],
      ["noise", function (t) { return Math.sqrt(Math.pow(1.1e-3, 2) * Math.pow(t, 3) / 3 + Math.pow(g * 2.26e-4, 2) * Math.pow(t, 5) / 20); }, "ref", ""]];
    U = Math.max(300, Math.min(640, box.clientWidth || 640)); svg.setAttribute("viewBox", "0 0 " + U + " 352"); svg.replaceChildren();
    [[-3, "1 mm"], [-2, "1 cm"], [-1, "10 cm"], [0, "1 m"], [1, "10 m"], [2, "100 m"], [3, "1 km"]].forEach(function (v) { add("line", { class: "grid", x1: 58, x2: U - 16, y1: Y(Math.pow(10, v[0])), y2: Y(Math.pow(10, v[0])) }); add("text", { class: "tick", x: 52, y: Y(Math.pow(10, v[0])) + 4, "text-anchor": "end" }, v[1]); });
    [1, 10, 100].forEach(function (t) { add("line", { class: "grid", x1: X(t), x2: X(t), y1: 26, y2: 272 }); add("text", { class: "tick", x: X(t), y: 290, "text-anchor": t === 100 ? "end" : "middle" }, t + " s"); });
    add("text", { x: 0, y: 12 }, "position error"); add("text", { x: X(6), y: 310, "text-anchor": "middle" }, "time since the start");
    L.forEach(function (l) {
      var pts = [], t, v;
      for (t = .3; t <= 100.01; t *= 1.0601) { v = l[1](t); if (v >= 1e-3 && v <= 1e3) pts.push(X(Math.min(t, 100)).toFixed(1) + "," + Y(v).toFixed(1)); }
      if (pts.length > 1) { var e = add("polyline", { class: l[2], points: pts.join(" "), fill: "none" }); if (l[3]) e.style.strokeDasharray = l[3]; }
    });
    var x = 0, y = 332; L.forEach(function (l) { var w = l[0].length * 6.6 + 34; if (x + w > U) { x = 0; y += 16; } var e = add("line", { class: l[2], x1: x, x2: x + 18, y1: y - 4, y2: y - 4 }); if (l[3]) e.style.strokeDasharray = l[3]; add("text", { class: "tick", x: x + 23, y: y }, l[0]); x += w; });
    var s = [1, 10, 60].map(function (t) { var b = L.map(function (l) { return [l[1](t), l[0]]; }).sort(function (a, c) { return c[0] - a[0]; }), q = Math.sqrt(b.reduce(function (a, c) { return a + c[0] * c[0]; }, 0)); return "After " + t + " s: " + metres(q) + ", the largest part from the " + b.filter(function (c) { return c[0] > .99 * b[0][0]; }).map(function (c) { return c[1]; }).join(" and the ") + "."; }).join(" ");
    say.textContent = s; svg.setAttribute("aria-label", "Position error against time on logarithmic axes, one line for each error. " + s);
  }
  addEventListener("resize", draw); draw();
});
