// Keeps a number and its unit on one line ("5 cm", "0.5 m", "20 GB"), outside code and mathematics.
(function () {
  var RE = /(\d) (%|cm|mm|m|km|µm|um|nm|s|ms|min|h|Hz|kHz|GB|MB|deg|°)(?=[\s.,;:)\]]|$)/g;
  var SKIP = { CODE: 1, PRE: 1, SCRIPT: 1, STYLE: 1, KBD: 1, "MJX-CONTAINER": 1 };
  function run() {
    var root = document.querySelector(".md-content .md-typeset"); if (!root) return;
    var w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
      acceptNode: function (n) {
        for (var e = n.parentNode; e && e !== root; e = e.parentNode) {
          if (SKIP[e.nodeName] || (e.classList && e.classList.contains("arithmatex"))) return NodeFilter.FILTER_REJECT;
        }
        RE.lastIndex = 0;
        return RE.test(n.nodeValue) ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_SKIP;
      }
    });
    var nodes = []; while (w.nextNode()) nodes.push(w.currentNode);
    nodes.forEach(function (n) { RE.lastIndex = 0; n.nodeValue = n.nodeValue.replace(RE, "$1\u00a0$2"); });
  }
  if (window.document$) { window.document$.subscribe(run); } else { document.addEventListener("DOMContentLoaded", run); }
})();
