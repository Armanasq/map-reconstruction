window.MathJax = {
  loader: { load: ["[tex]/boldsymbol"] },
  tex: {
    inlineMath: [["\\(", "\\)"]], displayMath: [["\\[", "\\]"]],
    processEscapes: true, processEnvironments: true,
    packages: { "[+]": ["boldsymbol"] }
  },
  options: { ignoreHtmlClass: ".*|", processHtmlClass: "arithmatex" }
};
document$.subscribe(() => {
  if (!MathJax.startup || !MathJax.startup.output) return;   // first page: MathJax typesets it itself once loaded
  MathJax.startup.output.clearCache(); MathJax.typesetClear(); MathJax.texReset(); MathJax.typesetPromise();
});
