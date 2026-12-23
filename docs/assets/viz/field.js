// The density of a flat field fitted to 3, 5, 9 or 25 pictures, seen from above, and what one ray of a new picture meets on its way.
document.querySelectorAll(".viz-field").forEach(function (box) {
  var NS = "http://www.w3.org/2000/svg", data = JSON.parse(box.querySelector("script").textContent), ui = document.createElement("div"); ui.className = "viz-ui";
  function slider(name, min, max, step, value, text) {
    var l = document.createElement("label"), s = document.createElement("input"), o = document.createElement("output");
    s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = value; l.append(name + " ", s, " ", o); ui.appendChild(l);
    l.style.gridTemplateColumns = "minmax(7rem, 11rem) minmax(5rem, 16rem) 6.5rem"; o.style.whiteSpace = "nowrap";     // "1.5 m, plain" on one line
    function t() { o.textContent = text(+s.value); s.setAttribute("aria-valuetext", text(+s.value)); } s.addEventListener("input", function () { t(); draw(); }); t(); return s;
  }
  var which = slider("Pictures", 0, data.maps.length - 1, 1, 2, function (k) { return data.maps[k].n + " pictures"; }),
      aim = slider("Where the ray meets the wall", -3, 3, .1, 1.5, function (x) { return x.toFixed(1).replace("-", "−") + " m, " + (x < 0 ? "stripes" : "plain"); });
  var svg = document.createElementNS(NS, "svg"); var phone = matchMedia("(max-width: 44em)"), Q, X0, Y0; svg.setAttribute("class", "chart"); svg.setAttribute("role", "img");
  var say = document.createElement("p"); say.className = "viz-say"; say.setAttribute("aria-live", "polite"); box.append(ui, svg, say);
  function add(t, a, text) { var e = document.createElementNS(NS, t); for (var k in a) e.setAttribute(k, a[k]); if (text) e.textContent = text; svg.appendChild(e); return e; }
  var W = data.w, H = data.h, maps = data.maps.map(function (m) { var b = atob(m.m), v = new Float32Array(W * H); for (var i = 0; i < v.length; i++) v[i] = b.charCodeAt(i) / 255; return v; });
  var pics = maps.map(function (v) {
    var c = document.createElement("canvas"); c.width = W; c.height = H; var g = c.getContext("2d"), im = g.createImageData(W, H);
    for (var y = 0; y < H; y++) for (var x = 0; x < W; x++) { var s = Math.sqrt(v[y * W + x]), i = 4 * ((H - 1 - y) * W + x); im.data[i] = 20 + 235 * s; im.data[i + 1] = 20 + 180 * s * s; im.data[i + 2] = 60 + 60 * s; im.data[i + 3] = 255; }
    g.putImageData(im, 0, 0); return c.toDataURL();
  });
  var X = function (x) { return X0 + Q * (x + 4); }, Y = function (y) { return Y0 - Q * y; };
  function size() { Q = phone.matches ? 41 : 70; X0 = phone.matches ? 4 : 40; Y0 = phone.matches ? 222 : 385; svg.setAttribute("viewBox", phone.matches ? "0 0 336 256" : "0 0 640 420"); svg.style.minWidth = "0"; }
  phone.addEventListener("change", function () { size(); draw(); });
  function draw() {
    var k = +which.value, m = data.maps[k], v = maps[k], x1 = +aim.value, x0 = 0.13, L = Math.hypot(x1 - x0, 4), dx = (x1 - x0) / L, dy = 4 / L, T = 1, step = .02, half = null, pts = [];
    svg.replaceChildren();
    add("rect", { x: X(-4.05), y: Y(5.05), width: Q * 8.1, height: Q * 4.8, fill: "#14143c", "data-plate": "" });
    add("image", { href: pics[k], x: X(-4.05), y: Y(5.05), width: Q * 8.1, height: Q * 4.8, preserveAspectRatio: "none", style: "image-rendering:pixelated" });
    add("line", { x1: X(-4), x2: X(4), y1: Y(4), y2: Y(4), stroke: "#fff", "stroke-dasharray": "5 4", "stroke-width": 1 });
    for (var t = .3; t < 5.2; t += step) {
      var gx = (x0 + dx * t + 4) / .1, gy = (dy * t - .3) / .1, i = Math.round(gx), j = Math.round(gy); if (i < 0 || j < 0 || i >= W || j >= H) continue;
      T *= Math.pow(1 - Math.min(v[j * W + i], .996), step / .1); if (half === null && T < .5) half = t; pts.push([x0 + dx * t, dy * t, T]);
    }
    pts.forEach(function (p, i) { if (i) add("line", { x1: X(pts[i - 1][0]), y1: Y(pts[i - 1][1]), x2: X(p[0]), y2: Y(p[1]), stroke: "#7fd4ff", "stroke-width": 1 + 7 * p[2], "stroke-opacity": .85 }); });
    m.at.forEach(function (a) { add("path", { d: "M" + X(a) + " " + Y(.02) + "l-4 8h8z", fill: "var(--cb-ink)" }); });
    add("circle", { cx: X(x0), cy: Y(0), r: 4, fill: "var(--s1)" });
    if (half !== null) add("circle", { cx: X(x0 + dx * half), cy: Y(dy * half), r: 6, fill: "none", stroke: "#fff", "stroke-width": 2 });
    add("text", { class: "tick", x: X(-4), y: Y0 + 27 }, "4 m left"); add("text", { class: "tick", x: X(4), y: Y0 + 27, "text-anchor": "end" }, "4 m right");
    var s = m.n + " pictures: the field repeats its own pictures to " + m.own.toFixed(1) + " dB. The median depth error of new pictures is " + m.es.toFixed(2) + " m on the stripes and " + m.ep.toFixed(2) + " m on the plain half. " +
      (half === null ? "This ray is never half stopped." : "This ray has lost half of its light after " + half.toFixed(2) + " m; the wall is " + L.toFixed(2) + " m away.");
    s = s.replace(/(\d) (m|dB)(?!\w)/g, "$1\u00a0$2");     // a number and its unit on one line
    say.textContent = s; svg.setAttribute("aria-label", "Map of the field from above with one ray, whose width is the light left in it. " + s);
  }
  size(); draw();
});
