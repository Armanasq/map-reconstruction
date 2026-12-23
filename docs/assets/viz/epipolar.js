// One feature, all its possible depths, and where each of them would appear in the second image. Data: <script type="application/json"> inside
// .viz-epipolar, written by the page's own code: {w, h, a: jpeg, b: jpeg, z: [depths in m], f: [{p: [u, v] in image 1, q: match in image 2, c: [[u, v] or null per depth], lidar: m or null}]}
document.querySelectorAll(".viz-epipolar").forEach(function (box) {
  var D = JSON.parse(box.querySelector("script").textContent), NS = "http://www.w3.org/2000/svg", ui = document.createElement("div"); ui.className = "viz-ui";
  function slider(name, n, value, text) {
    var l = document.createElement("label"), s = document.createElement("input"), o = document.createElement("output");
    s.type = "range"; s.min = 0; s.max = n - 1; s.step = 1; s.value = value; l.append(name + " ", s, " ", o); ui.appendChild(l);
    s.addEventListener("input", draw); s.say = function (t) { o.textContent = t; s.setAttribute("aria-valuetext", t); }; return s;
  }
  var pick = slider("Feature", D.f.length, 0), depth = slider("Assumed depth", D.z.length, Math.round(D.z.length * .8));
  var say = document.createElement("p"); say.className = "viz-say"; say.setAttribute("aria-live", "polite");
  function pane(src, name) {
    var fig = document.createElement("div"), svg = document.createElementNS(NS, "svg"), im = document.createElementNS(NS, "image"), g = document.createElementNS(NS, "g");
    svg.setAttribute("viewBox", "0 0 " + D.w + " " + D.h); svg.setAttribute("role", "img"); svg.style.cssText = "width:100%;height:auto;display:block";
    im.setAttribute("href", src); im.setAttribute("width", D.w); im.setAttribute("height", D.h); svg.append(im, g); fig.appendChild(svg);
    var t = document.createElement("p"); t.textContent = name; t.style.cssText = "margin:.2rem 0 .6rem;font-size:.84rem;color:var(--cb-mute)"; fig.appendChild(t); return { svg: svg, g: g, fig: fig };
  }
  var A = pane(D.a, "Image 1"), B = pane(D.b, "Image 2, half a second later"), two = document.createElement("div");
  two.style.cssText = "display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,17rem),1fr));gap:.8rem"; two.append(A.fig, B.fig); box.append(ui, two, say);
  function add(g, t, a) { var e = document.createElementNS(NS, t); for (var k in a) e.setAttribute(k, a[k]); g.appendChild(e); return e; }
  function ring(g, p, r, c) { add(g, "circle", { cx: p[0], cy: p[1], r: r + 1.5, fill: "none", stroke: "#000", "stroke-width": 6, "stroke-opacity": .55 }); add(g, "circle", { cx: p[0], cy: p[1], r: r, fill: "none", stroke: c, "stroke-width": 3.5 }); }
  function draw() {
    var f = D.f[+pick.value], i = +depth.value, z = D.z[i], c = f.c[i], run = [], d = "", open = false, near = null;
    f.c.forEach(function (p, k) { if (p) { d += (open ? "L" : "M") + p[0] + " " + p[1]; open = true; var e = Math.hypot(p[0] - f.q[0], p[1] - f.q[1]); if (!near || e < near.e) near = { e: e, k: k }; } else open = false; });
    A.g.replaceChildren(); B.g.replaceChildren(); ring(A.g, f.p, 11, "#ffb000");
    add(B.g, "path", { d: d, fill: "none", stroke: "#000", "stroke-width": 7, "stroke-opacity": .45 }); add(B.g, "path", { d: d, fill: "none", stroke: "#5fb3ff", "stroke-width": 3 });
    ring(B.g, f.q, 11, "#ffb000"); if (c) add(B.g, "circle", { cx: c[0], cy: c[1], r: 7, fill: "#5fb3ff", stroke: "#000", "stroke-width": 2 });
    var m = z < 10 ? z.toFixed(1) + " m" : Math.round(z) + " m", t; pick.say((+pick.value + 1) + " of " + D.f.length); depth.say(m);
    t = c ? "At " + m + " the feature would appear " + Math.round(D.s * Math.hypot(c[0] - f.q[0], c[1] - f.q[1])) + " px from its match." : "At " + m + " it would be outside image 2.";
    t += " The blue curve comes nearest the match at " + (D.z[near.k] < 10 ? D.z[near.k].toFixed(1) : Math.round(D.z[near.k])) + " m" + (f.lidar ? "; the LiDAR measures " + f.lidar.toFixed(1) + " m in that direction." : "; no LiDAR return lies in that direction.");
    say.textContent = t; A.svg.setAttribute("aria-label", "Image 1 with the chosen feature circled"); B.svg.setAttribute("aria-label", "Image 2 with the curve of all depths of that feature, the match circled. " + t);
  }
  draw();
});
