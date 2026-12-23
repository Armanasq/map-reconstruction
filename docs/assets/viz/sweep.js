// One turn of a LiDAR head on a rig that walks and turns, seen from above: where its returns land with one pose, and with a pose each.
document.querySelectorAll(".viz-sweep").forEach(function (box) {
  var NS = "http://www.w3.org/2000/svg", ui = document.createElement("div"); ui.className = "viz-ui";
  function slider(name, min, max, step, value, text) {
    var l = document.createElement("label"), s = document.createElement("input"), o = document.createElement("output");
    s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = value; l.append(name + " ", s, " ", o); ui.appendChild(l);
    function t() { o.textContent = text(+s.value); s.setAttribute("aria-valuetext", text(+s.value)); } s.addEventListener("input", function () { t(); draw(); }); t(); return s;
  }
  var ms = function (v) { return v + " ms"; };
  var turn = slider("Turning", -180, 180, 10, 120, function (v) { return v ? Math.abs(v) + "°/s to the " + (v > 0 ? "left" : "right") : "not at all"; }),
      walk = slider("Walking", 0, 2, .2, 1.2, function (v) { return v.toFixed(1) + " m/s"; }),
      time = slider("Time since the sweep began", 5, 100, 5, 100, ms), pose = slider("The one pose is taken at", 0, 100, 5, 50, ms);
  var lb = document.createElement("label"), own = document.createElement("input"); own.type = "checkbox"; lb.append(own, " give every return its own pose"); own.addEventListener("change", function () { draw(); }); ui.appendChild(lb);
  var svg = document.createElementNS(NS, "svg"); svg.setAttribute("class", "chart"); svg.setAttribute("role", "img");
  var say = document.createElement("p"); say.className = "viz-say"; say.setAttribute("aria-live", "polite"); box.append(ui, svg, say);
  function add(t, a, text) { var e = document.createElementNS(NS, t); for (var k in a) e.setAttribute(k, a[k]); if (text) e.textContent = text; svg.appendChild(e); return e; }
  var phone = matchMedia("(max-width: 44em)"), S, X0, Y0, B, X = function (x) { return X0 + S * x; }, Y = function (y) { return Y0 - S * y; };                    // metres to the picture; x forward, y left
  function size() { S = phone.matches ? 25 : 44; X0 = phone.matches ? 185 : 340; Y0 = phone.matches ? 104 : 175; B = phone.matches ? 226 : 340; svg.setAttribute("viewBox", phone.matches ? "0 0 350 234" : "0 0 640 350"); }
  phone.addEventListener("change", function () { size(); draw(); });
  var room = [[-7, -2.6], [-2, -2.6], [-2, -3.2], [-.6, -3.2], [-.6, -2.6], [6.2, -2.6], [6.2, 2.8], [2.4, 2.8], [2.4, 3.4], [1, 3.4], [1, 2.8], [-7, 2.8]];
  function at(t, v, w) {                                                                                             // the rig after t seconds at constant rates: position and heading
    var a = w * t; return Math.abs(w) < 1e-9 ? [v * t, 0, 0] : [v / w * Math.sin(a), v / w * (1 - Math.cos(a)), a];
  }
  function hit(o, a) {                                                                                               // range to the first wall from o in direction a
    var best = 1e9, dx = Math.cos(a), dy = Math.sin(a);
    room.forEach(function (p, i) {
      var q = room[(i + 1) % room.length], ex = q[0] - p[0], ey = q[1] - p[1], d = dx * ey - dy * ex; if (Math.abs(d) < 1e-12) return;
      var r = ((p[0] - o[0]) * ey - (p[1] - o[1]) * ex) / d, u = ((p[0] - o[0]) * dy - (p[1] - o[1]) * dx) / d; if (r > 0 && u >= 0 && u <= 1 && r < best) best = r;
    }); return best;
  }
  function draw() {
    var w = turn.value * Math.PI / 180, v = +walk.value, now = time.value / 1000, s = pose.value / 1000, P = at(s, v, w), N = 300, i, err = [];
    svg.replaceChildren();
    add("polygon", { points: room.map(function (p) { return X(p[0]) + "," + Y(p[1]); }).join(" "), fill: "none", stroke: "var(--cb-ink)", "stroke-width": 1.5 });
    for (i = 0; i <= N; i++) {
      var t = .1 * i / N; if (t > now + 1e-9) break;
      var o = at(t, v, w), az = -Math.PI / 2 - 2 * Math.PI * i / N, r = hit(o, o[2] + az), G = own.checked ? o : P,     // the head turns clockwise and starts on the right
          x = G[0] + r * Math.cos(G[2] + az), y = G[1] + r * Math.sin(G[2] + az), tx = o[0] + r * Math.cos(o[2] + az), ty = o[1] + r * Math.sin(o[2] + az);
      err.push(Math.hypot(x - tx, y - ty)); add("circle", { class: "dot " + (own.checked ? "s1" : "s2"), cx: X(x).toFixed(1), cy: Y(y).toFixed(1), r: phone.matches ? 1.8 : 2.6, style: "stroke:none" });
    }
    var o2 = at(now, v, w), a2 = o2[2] - Math.PI / 2 - 2 * Math.PI * now / .1, r2 = hit(o2, a2);
    add("line", { x1: X(o2[0]), y1: Y(o2[1]), x2: X(o2[0] + r2 * Math.cos(a2)), y2: Y(o2[1] + r2 * Math.sin(a2)), stroke: "var(--s3)", "stroke-width": 1.5 });
    add("circle", { cx: X(o2[0]), cy: Y(o2[1]), r: 6, fill: "var(--cb-ink)" });
    add("line", { x1: X(o2[0]), y1: Y(o2[1]), x2: X(o2[0] + .5 * Math.cos(o2[2])), y2: Y(o2[1] + .5 * Math.sin(o2[2])), stroke: "var(--cb-ink)", "stroke-width": 3 });
    if (!own.checked && Math.abs(w) > .2 && v / Math.abs(w) < 2.5) {
      var c = v / w, cx = P[0] - c * Math.sin(P[2]), cy = P[1] + c * Math.cos(P[2]);
      add("circle", { cx: X(cx), cy: Y(cy), r: 5, fill: "none", stroke: "var(--cb-mute)", "stroke-width": 2 }); add("text", { class: "tick", x: X(cx) + 9, y: Y(cy) + (c > 0 ? -8 : 16) }, "turning centre");
    }
    add("line", { x1: 10, x2: 10 + S, y1: B, y2: B, stroke: "var(--cb-ink)", "stroke-width": 2 }); add("text", { class: "tick", x: 18 + S, y: B + 4 }, "1 m");
    err.sort(function (a, b) { return a - b; });
    var seen = Math.round(3600 * now - turn.value * now), m = "The head has turned " + Math.round(3600 * now) + "° on the rig and " + seen + "° over the walls. ";
    m += own.checked ? "Every return lies on its wall." : "A return lies up to " + Math.round(100 * err[err.length - 1]) + " cm from the spot it hit, half of them more than " + Math.round(100 * err[err.length >> 1]) + " cm.";
    say.textContent = m; svg.setAttribute("aria-label", "A room from above with the returns of one sweep drawn over its walls. " + m);
  }
  size(); draw();
});
