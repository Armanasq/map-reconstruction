// Steps through the states of a pose graph. Data: <script type="application/json"> inside .viz-graph, written by the page's own code:
// {slider: "Round", grey: [[x,y]..] or null, loops: [[i,j,group]..], groups: ["..", ".."], runs: {name: {xy: [[[x,y]..]..], w: [[..]..] or null, say: ["..", ..]}}}
// One path per step; loop k joins points loops[k][0] and [1]; its weight w fades it out, 0 draws it dotted.
document.querySelectorAll(".viz-graph").forEach(function (box, n) {
  var D = JSON.parse(box.querySelector("script").textContent), names = Object.keys(D.runs), cur = names[0];
  var ui = document.createElement("div"); ui.className = "viz-ui";
  if (names.length > 1) {
    var fs = document.createElement("fieldset"), lg = document.createElement("legend"); lg.textContent = D.legend || "Case"; fs.appendChild(lg);
    names.forEach(function (k, i) {
      var l = document.createElement("label"), r = document.createElement("input"); r.type = "radio"; r.name = "viz-graph-" + n; r.checked = !i;
      r.addEventListener("change", function () { cur = k; range(); draw(); }); l.append(r, " " + k); fs.appendChild(l);
    }); ui.append(fs);
  }
  var lab = document.createElement("label"), s = document.createElement("input"); s.type = "range"; s.min = 0; s.step = 1; s.value = D.start || 0; lab.append(D.slider + " ", s);
  var out = document.createElement("output"); out.setAttribute("aria-live", "polite"); ui.append(lab, out);
  var c = document.createElement("canvas"); c.setAttribute("role", "img"); c.style.cssText = "width:100%;display:block;border:1px solid var(--cb-rule);margin-bottom:1rem"; box.append(ui, c);
  var lo = [1e9, 1e9], hi = [-1e9, -1e9], all = (D.grey || []).slice(); names.forEach(function (k) { D.runs[k].xy.forEach(function (p) { all = all.concat(p); }); });
  all.forEach(function (p) { for (var a = 0; a < 2; a++) { lo[a] = Math.min(lo[a], p[a]); hi[a] = Math.max(hi[a], p[a]); } });
  function range() { s.max = D.runs[cur].xy.length - 1; if (+s.value > +s.max) s.value = s.max; }
  function draw() {
    var w = c.clientWidth || 640, m = 14, foot = 26,   // foot: room for the scale below the path
         span = [hi[0] - lo[0], hi[1] - lo[1]], h = Math.round(Math.min(w * .75, (w - 2 * m) * span[1] / span[0] + 2 * m)) + foot, q = window.devicePixelRatio || 1;
    c.width = w * q; c.height = h * q; c.style.height = h + "px";
    var g = c.getContext("2d"), st = getComputedStyle(document.body), R = D.runs[cur], i = +s.value, k = Math.min((w - 2 * m) / span[0], (h - foot - 2 * m) / span[1]);
    var col = function (v, d) { return st.getPropertyValue(v).trim() || d; }, two = [col("--s3", "#00b894"), col("--s2", "#e0561c")];
    var X = function (p) { return w / 2 + (p[0] - (lo[0] + hi[0]) / 2) * k; }, Y = function (p) { return (h - foot) / 2 - (p[1] - (lo[1] + hi[1]) / 2) * k; };
    g.scale(q, q); g.clearRect(0, 0, w, h);
    function path(P, stroke, width) { g.beginPath(); P.forEach(function (p, j) { j ? g.lineTo(X(p), Y(p)) : g.moveTo(X(p), Y(p)); }); g.strokeStyle = stroke; g.lineWidth = width; g.stroke(); }
    if (D.grey) path(D.grey, col("--cb-mute", "#777"), 3);
    path(R.xy[i], col("--s1", "#257de0"), 1.6);
    D.loops.forEach(function (l, j) {
      var a = R.xy[i][l[0]], b = R.xy[i][l[1]], v = R.w ? R.w[i][j] : 1; g.globalAlpha = v > 0 ? .35 + .65 * v : .55; g.setLineDash(v > 0 ? [] : [2, 4]);
      g.beginPath(); g.moveTo(X(a), Y(a)); g.lineTo(X(b), Y(b)); g.strokeStyle = two[l[2]]; g.lineWidth = v > 0 ? 1.6 : 1; g.stroke();
      if (v > 0) [a, b].forEach(function (p) { g.beginPath(); g.arc(X(p), Y(p), 2.2, 0, 7); g.fillStyle = two[l[2]]; g.fill(); });
    });
    g.globalAlpha = 1; g.setLineDash([]); g.fillStyle = st.color; g.fillRect(12, h - 12, 10 * k, 2); g.font = "13px " + st.fontFamily; g.fillText("10 m", 18 + 10 * k, h - 7);
    out.textContent = R.say[i]; c.setAttribute("aria-label", D.alt + " " + (names.length > 1 ? cur + ". " : "") + R.say[i]);
  }
  s.addEventListener("input", draw); window.addEventListener("resize", draw); new MutationObserver(draw).observe(document.body, { attributes: true, attributeFilter: ["class"] }); range(); draw();
});
