// The score of every depth for one pixel. Data: <script type="application/json"> inside .viz-zncc, written by the page's own code:
// {w, h, img: jpeg, z: [depths, near to far], p: [{name, uv: [u, v], s: [score per depth], lidar: m or null}]}
document.querySelectorAll(".viz-zncc").forEach(function (box, n) {
  var D = JSON.parse(box.querySelector("script").textContent), NS = "http://www.w3.org/2000/svg", ui = document.createElement("div"), cur = 0; ui.className = "viz-ui";
  var fs = document.createElement("fieldset"), lg = document.createElement("legend"); lg.textContent = "Pixel"; fs.style.flexWrap = "wrap"; fs.appendChild(lg);
  D.p.forEach(function (p, i) {
    var l = document.createElement("label"), r = document.createElement("input"); r.type = "radio"; r.name = "viz-zncc-" + n; r.checked = !i;
    r.addEventListener("change", function () { cur = i; draw(); }); l.append(r, " " + p.name); fs.appendChild(l);
  });
  ui.appendChild(fs);
  var im = document.createElementNS(NS, "svg"), ch = document.createElementNS(NS, "svg"), say = document.createElement("p"); say.className = "viz-say"; say.setAttribute("aria-live", "polite");
  im.setAttribute("viewBox", "0 0 " + D.w + " " + D.h); im.setAttribute("role", "img"); im.style.cssText = "width:100%;height:auto;display:block;margin-bottom:.6rem";
  ch.setAttribute("viewBox", "0 0 640 250"); ch.setAttribute("class", "chart"); ch.setAttribute("role", "img"); box.append(ui, im, ch, say);
  function add(s, t, a, text) { var e = document.createElementNS(NS, t); for (var k in a) e.setAttribute(k, a[k]); if (text) e.textContent = text; s.appendChild(e); return e; }
  var a = 1 / D.z[0], b = 1 / D.z[D.z.length - 1], X = function (z) { return 46 + (a - 1 / z) / (a - b) * 580; }, Y = function (s) { return 118 - s * 100; };
  function draw() {
    var p = D.p[cur], best = p.s.indexOf(Math.max.apply(null, p.s)); im.replaceChildren(); ch.replaceChildren();
    add(im, "image", { href: D.img, width: D.w, height: D.h });
    D.p.forEach(function (q, i) { var r = i === cur ? 11 : 6; add(im, "circle", { cx: q.uv[0], cy: q.uv[1], r: r + 1, fill: "none", stroke: "#000", "stroke-width": 5, "stroke-opacity": .5 }); add(im, "circle", { cx: q.uv[0], cy: q.uv[1], r: r, fill: "none", stroke: i === cur ? "#ffb000" : "#fff", "stroke-width": 2.5 }); });
    [-1, -.5, 0, .5, 1].forEach(function (s) { add(ch, "line", { class: "grid", x1: 46, x2: 626, y1: Y(s), y2: Y(s) }); add(ch, "text", { class: "tick", x: 40, y: Y(s) + 4, "text-anchor": "end" }, String(s)); });
    [1, 1.5, 2, 3, 5, 10, 100].forEach(function (z) { if (z >= D.z[0] - 1e-6 && z <= D.z[D.z.length - 1] + 1e-6) add(ch, "text", { class: "tick", x: X(z), y: 236, "text-anchor": "middle" }, z + (z === 100 ? " m" : "")); });
    if (p.lidar) { add(ch, "line", { class: "ref", x1: X(p.lidar), x2: X(p.lidar), y1: 14, y2: 222 }); add(ch, "text", { x: X(p.lidar), y: 10, "text-anchor": "middle" }, "LiDAR"); }
    add(ch, "polyline", { class: "line s1", points: p.s.map(function (s, i) { return X(D.z[i]).toFixed(1) + "," + Y(s).toFixed(1); }).join(" ") });
    add(ch, "circle", { class: "dot s2", cx: X(D.z[best]), cy: Y(p.s[best]), r: 5 });
    var t = "Best score " + p.s[best].toFixed(2) + " at " + D.z[best].toFixed(D.z[best] < 10 ? 1 : 0) + " m" + (p.lidar ? "; the LiDAR measures " + p.lidar.toFixed(1) + " m." : "; no LiDAR return near this pixel.");
    say.textContent = t; im.setAttribute("aria-label", "Reference image with the pixel " + p.name + " circled"); ch.setAttribute("aria-label", "Score against depth, evenly spaced in inverse depth, for " + p.name + ". " + t);
  }
  draw();
});
