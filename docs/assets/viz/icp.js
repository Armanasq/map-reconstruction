// Steps through the iterations of a registration. Data: <script type="application/json"> inside .viz-icp, written by the page's own code:
// {target: [[x,y]..], source: [[x,y,z]..], runs: {name: {T: [[12 numbers]..], rms: [..], overlap: [..], err: [..]}}}
document.querySelectorAll(".viz-icp").forEach(function (box, n) {
  var D = JSON.parse(box.querySelector("script").textContent), names = Object.keys(D.runs), cur = names[0];
  var ui = document.createElement("div"); ui.className = "viz-ui";
  var fs = document.createElement("fieldset"), lg = document.createElement("legend"); lg.textContent = "Cost"; fs.appendChild(lg);
  names.forEach(function (k, i) {
    var l = document.createElement("label"), r = document.createElement("input"); r.type = "radio"; r.name = "viz-icp-" + n; r.checked = !i;
    r.addEventListener("change", function () { cur = k; range(); draw(); }); l.append(r, " " + k); fs.appendChild(l);
  });
  var lab = document.createElement("label"), s = document.createElement("input"); s.type = "range"; s.min = 0; s.value = 0; s.step = 1; lab.append("Iteration ", s);
  var out = document.createElement("output"); out.setAttribute("aria-live", "polite"); ui.append(fs, lab, out);
  var c = document.createElement("canvas"); c.setAttribute("role", "img"); box.append(ui, c);
  function range() { s.max = D.runs[cur].T.length - 1; if (+s.value > +s.max) s.value = s.max; }
  function draw() {
    var w = c.clientWidth || 640, h = Math.round(w * .62), q = window.devicePixelRatio || 1; c.width = w * q; c.height = h * q; c.style.height = h + "px";
    var g = c.getContext("2d"), st = getComputedStyle(document.body), R = D.runs[cur], i = +s.value, T = R.T[i], k = w / (2 * D.half);
    g.scale(q, q); g.clearRect(0, 0, w, h);
    function dot(x, y, col, r) { g.fillStyle = col; g.fillRect(w / 2 + x * k - r / 2, h / 2 - y * k - r / 2, r, r); }
    D.target.forEach(function (p) { dot(p[0], p[1], st.getPropertyValue("--cb-mute") || "#777", 2); });
    D.source.forEach(function (p) { dot(T[0] * p[0] + T[1] * p[1] + T[2] * p[2] + T[3], T[4] * p[0] + T[5] * p[1] + T[6] * p[2] + T[7], "#e0561c", 2); });
    g.fillStyle = st.color; g.fillRect(14, h - 16, 5 * k, 2); g.font = "13px " + st.fontFamily; g.fillText("5 m", 14, h - 22);
    var msg = "Iteration " + i + " of " + s.max + ": " + R.err[i].toFixed(R.err[i] < .1 ? 3 : 2) + " m from the reference pose, " + Math.round(100 * R.overlap[i]) + " % of points matched, residual " + (100 * R.rms[i]).toFixed(1) + " cm RMS";
    out.textContent = msg; s.setAttribute("aria-valuetext", i + " of " + s.max); c.setAttribute("aria-label", "Top view of the target (grey) and the moved source (orange), " + cur + ". " + msg);
  }
  s.addEventListener("input", draw); window.addEventListener("resize", draw); range(); draw();
  new MutationObserver(draw).observe(document.body, { attributes: true, attributeFilter: ["class"] });      // the canvas keeps its colours until it is drawn again
});
