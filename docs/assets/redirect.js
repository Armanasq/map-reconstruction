// Before the course was split into one page per section, every section was an anchor on its chapter's page.
// Old links of the form /NN-chapter/#section-anchor land here; send them to the section's own page.
(function () {
  var h = decodeURIComponent(location.hash.slice(1)); if (!h || document.getElementById(h)) return;
  var m = location.pathname.match(/\/(\d\d-[a-z0-9-]+)\/(index\.html)?$/); if (!m) return;
  fetch(document.currentScript ? document.currentScript.src.replace(/redirect\.js.*$/, "redirects.json") : "../assets/redirects.json")
    .then(function (r) { return r.json(); })
    .then(function (map) { var to = (map[m[1]] || {})[h]; if (to) location.replace(to); });
})();
