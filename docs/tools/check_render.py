"""Look at every rendered page the way a reader does: in a browser, in both themes, on a laptop and on a phone.

    pip install playwright && playwright install chromium
    python docs/tools/check_render.py docs/_site [--axe axe.min.js] [--only TEXT] [--json OUT]

R1 no mark or label of an inline drawing is painted in the browser's default black (a missing style rule)
R2 text of inline drawings has 4.5:1 contrast with the page, marks 3:1 (grid lines are exempt)
R3 every image loads, and no picture with a transparent background is dark on the dark page
R4 nothing makes the page scroll sideways
R5 no script error
R7 a table that starts narrow and widens later (a late font does that) can still be reached by keyboard
G1 the article, the links at the page end and the footer have the same left and right edges, inside the window (320 to 2560 px)
G2 the navigator starts its words on at most three edges, and shows the current page
G3 code fits its box on a laptop: no line hides more than two characters
G4 no markup of the source is printed as text ({.class}, :::, [@key])
G6 running text, notes and works cited keep the measure of 38.5 rem, and start on the article's edge
G7 no words smaller than 11 px, drawings apart
G8 nothing in the page's flow touches what follows it, and the lines of the footer are set evenly
G9 a number and its unit are not parted at a line end, also below an interactive part
G10 the numbers of notes in code are inside the block's visible part, at the line they belong to
G11 whatever goes on beyond its box shows it: the side that hides something fades
G12 printed sentences wrap inside their box; printed rows of a table keep to one line
G13 the copy button covers no code, and stands only where code is shown
G14 every heading of the second order has the same room above it, the one under the title excepted
G15 in a line of steps each arrow leads to the next box
G16 no page uses more than seven sizes of letters, drawings and formulas apart
G17 links in the text have one look; only citations go without a line, and a named author belongs to the link
G18 a column of numbers is set to the right (rows that a phone sets as blocks have no columns)
G19 the head of the page on a phone cuts no name
G20 the navigator lists every bench, and marks no heading that is still below the reader
G21 a page of more than 10,000 px and three steps has the step bar, a shorter one has not
G22 every drawing, chart, colour key and flowchart fits a phone: nothing scrolls sideways or is cut, no letters under 11 px, also with each slider at its ends
G23 the headings of a table's columns stand in one row: none is pushed down over the first rows
G5 the search opened on a phone or tablet lies inside the window
R6 with --axe: no WCAG 2.2 A or AA violation that axe-core can find
Exit status 1 if any check fails.
"""
import argparse, functools, json, os, re, sys, threading
from concurrent.futures import ProcessPoolExecutor
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

a = argparse.ArgumentParser(); a.add_argument("site"); a.add_argument("--axe"); a.add_argument("--only", default=""); a.add_argument("--json")
a.add_argument("--shard", default="1/1", help="K/N: the K-th of N parts of the pages")
a.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 2))
VIEWS = [("light", 1366, 800), ("dark", 1366, 800), ("light", 390, 844), ("dark", 390, 844)]

LOOK = r"""async () => {
  const out = [], root = document.documentElement;
  const rgb = s => { const m = s.match(/[\d.]+/g); return m ? m.map(Number) : null; };
  const lum = c => { const f = c.slice(0, 3).map(v => { v /= 255; return v <= .03928 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4; }); return .2126 * f[0] + .7152 * f[1] + .0722 * f[2]; };
  const cr = (x, y) => { const a = lum(x), b = lum(y); return (Math.max(a, b) + .05) / (Math.min(a, b) + .05); };
  const bg = rgb(getComputedStyle(document.body).backgroundColor);
  document.querySelectorAll('main svg:is(.chart,.key)').forEach(svg => svg.querySelectorAll('text,rect,circle,line,polyline,polygon,path').forEach(e => {
    if (e.closest('defs')) return;
    const s = getComputedStyle(e), t = e.tagName, name = `${t}.${e.getAttribute('class')}`, stroked = t === 'line' || t === 'polyline';
    const paint = stroked ? s.stroke : s.fill, c = rgb(paint);
    if (paint.startsWith('url')) return;
    if (stroked && s.fill !== 'none' && t === 'polyline') out.push(['R1', name + ' is filled']);
    if (!c || paint === 'none') { if (stroked) out.push(['R1', name + ' has no stroke']); return; }
    if (c[0] + c[1] + c[2] === 0) { out.push(['R1', name + ' default black']); return; }
    if (e.classList.contains('grid') || e.hasAttribute('fill')) return;
    const r = e.getBoundingClientRect(), x = r.left + r.width / 2, y = r.top + r.height / 2;      // a drawing on a dark plate is judged against the plate
    const plate = [...svg.querySelectorAll('rect[data-plate]')].find(q => { const b = q.getBoundingClientRect(); return x >= b.left && x <= b.right && y >= b.top && y <= b.bottom; });
    const need = t === 'text' ? 4.5 : 3, k = cr(c, plate ? rgb(getComputedStyle(plate).fill) : bg); if (k < need) out.push(['R2', `${name} ${k.toFixed(2)}:1`]);
  }));
  const imgs = [...document.querySelectorAll('main img')].filter(i => getComputedStyle(i).display !== 'none');
  imgs.forEach(i => { i.loading = 'eager'; });
  await Promise.all(imgs.map(i => i.complete ? 0 : new Promise(r => { i.onload = i.onerror = r; setTimeout(r, 8000); })));
  for (const i of imgs) {
    const src = i.getAttribute('src') || ''; if (!i.offsetParent) continue;
    if (!i.naturalWidth) { out.push(['R3', 'does not load: ' + src.slice(0, 90)]); continue; }
    if (src.startsWith('http')) continue;
    const c = document.createElement('canvas'), w = c.width = Math.min(200, i.naturalWidth), h = c.height = Math.max(1, Math.round(w * i.naturalHeight / i.naturalWidth));
    const g = c.getContext('2d'); let d; try { g.drawImage(i, 0, 0, w, h); d = g.getImageData(0, 0, w, h).data; } catch (e) { continue; }
    let clear = 0, dark = 0, ink = 0; for (let k = 0; k < d.length; k += 4) { if (d[k + 3] < 32) clear++; else { ink++; if (cr([d[k], d[k + 1], d[k + 2]], bg) < 1.6) dark++; } }
    // drawn in two inks (figures.py, chart.py): the one shown must belong to the theme; pale grid lines make its share of dark ink useless as a test
    const night = document.body.classList.contains('quarto-dark'), pair = i.closest('figure, p, div')?.querySelectorAll('img[src*="-dark."]').length > 0;
    if (clear > .3 * w * h && pair) { if (/-dark\./.test(src) !== night) out.push(['R3', 'ink of the other theme: ' + src.slice(0, 90)]); continue; }
    if (clear > .3 * w * h && dark > .3 * ink) out.push(['R3', 'transparent picture close to the page colour: ' + src.slice(0, 90)]);
  }
  if (root.scrollWidth > innerWidth + 1) {
    const w = [...document.querySelectorAll('main *')].filter(e => { const r = e.getBoundingClientRect(); if (r.width === 0 || r.right <= innerWidth + 1) return false;
      for (let p = e.parentElement; p; p = p.parentElement) if (getComputedStyle(p).overflowX !== 'visible') return p === document.body || p === root; return true; }).pop();
    out.push(['R4', `${root.scrollWidth - innerWidth} px too wide` + (w ? `: <${w.tagName.toLowerCase()} class="${w.getAttribute('class') || ''}">` : '')]);
  }
  return out;
}"""
SMALL = "async () => (await axe.run(document, {runOnly: {type: 'rule', values: ['target-size']}})).violations.flatMap(v => v.nodes.map(n => n.target.join(' ')))"
AXE = "async () => (await axe.run(document, {runOnly: {type: 'tag', values: ['wcag2a','wcag2aa','wcag21a','wcag21aa','wcag22aa']}})).violations.map(v => ['R6', v.id + ' x' + v.nodes.length + ': ' + v.nodes[0].html.slice(0, 160)])"


# R7: tables are drawn at 4 px until the page has loaded; the script that makes them focusable must notice the change
NARROW = """new MutationObserver((m, o) => { if (!document.head) return; o.disconnect(); const s = document.createElement('style'); s.id = 'narrow';
  s.textContent = 'main table * { font-size: 4px !important }'; document.head.append(s); }).observe(document, {childList: true, subtree: true})"""
WIDEN = """async () => { document.querySelectorAll('#narrow').forEach(e => e.remove()); await new Promise(r => setTimeout(r, 400));
  return [...document.querySelectorAll('main table')].filter(x => x.scrollWidth > x.clientWidth + 1 && !x.hasAttribute('tabindex')).map(x => ['R7', 'a scrolling table without a tab stop']) }"""


FRAME = r"""frameOnly => {
  const out = [], vis = e => e && e.getClientRects().length && getComputedStyle(e).visibility !== 'hidden', W = document.documentElement.clientWidth;
  const m = document.querySelector('main.content'), box = e => { const r = e.getBoundingClientRect(); return [Math.round(r.left), Math.round(r.right)]; };
  if (!m || !document.getElementById('cn')) return out;
  const s = getComputedStyle(m), a = [Math.round(m.getBoundingClientRect().left + parseFloat(s.paddingLeft)), Math.round(m.getBoundingClientRect().right - parseFloat(s.paddingRight))];
  if (a[0] < 12 || a[1] > W - 12) out.push(['G1', `article ${a} touches the window (${W})`]);
  for (const [n, q] of [['page links', '.page-navigation'], ['footer', '.nav-footer']]) { const e = document.querySelector(q); if (!vis(e)) continue; const b = box(e);
    if (Math.abs(b[0] - a[0]) > 1 || Math.abs(b[1] - a[1]) > 1) out.push(['G1', `${n} ${b}, article ${a}, window ${W}`]); }
  const nav = document.getElementById('cn');
  if (vis(nav) && getComputedStyle(nav).position === 'fixed' && W >= 1180) {
    const edges = new Set(), n = nav.getBoundingClientRect();
    nav.querySelectorAll('a, summary, p').forEach(e => { if (!vis(e) || e.closest('#TOC ul ul')) return; const w = document.createTreeWalker(e, NodeFilter.SHOW_TEXT); let x;
      while (x = w.nextNode()) if (x.data.trim() && !x.parentElement.closest('.visually-hidden, .cn-prog, .cn-n')) { const g = document.createRange(); g.selectNodeContents(x); const q = g.getClientRects()[0]; if (q) edges.add(Math.round((q.left - n.left) / 2)); break; } });
    const list = [...edges].sort((x, y) => x - y).filter((x, i, l) => !i || x - l[i - 1] > 1); if (list.length > 3) out.push(['G2', `words start on ${list.length} edges: ${list.map(x => 2 * x)}`]);
    const c = nav.querySelector('[aria-current]'); if (c && vis(c)) { const q = c.getBoundingClientRect(); if (q.top < n.top - 1 || q.bottom > n.bottom + 1) out.push(['G2', 'the current page is outside the navigator']); }
  }
  if (W >= 1300) m.querySelectorAll('pre.sourceCode').forEach(p => { const h = p.scrollWidth - p.clientWidth; if (h > 16) out.push(['G3', `${h} px hidden: ${p.textContent.split('\\n').sort((x, y) => y.length - x.length)[0].trim().slice(0, 80)}`]); });
  const px = parseFloat(getComputedStyle(document.documentElement).fontSize), name = e => e.tagName.toLowerCase() + '.' + (e.getAttribute('class') || '') + ': ' + e.textContent.trim().slice(0, 50), L = Math.round(m.getBoundingClientRect().left);
  m.querySelectorAll('p, li, dd, figcaption, .csl-entry').forEach(e => { if (!vis(e) || e.closest('table, .bench, .cb-roadmap') || e.classList.contains('cn-widemath') || e.textContent.trim().length < 100) return;
    const r = e.getBoundingClientRect(); if (r.width > 38.5 * px + 2) out.push(['G6', `${Math.round(r.width)} px wide, ${name(e)}`]); });
  m.querySelectorAll('.csl-entry, section > p, section > h2, section > h3, .cb-landing > *').forEach(e => { if (!vis(e) || e.closest('li, details, .bench, .callout, .tippy-box, .panel-tabset, .column-margin, aside')) return;
    const s = getComputedStyle(e), at = Math.round(e.getBoundingClientRect().left + parseFloat(s.paddingLeft) + parseFloat(s.textIndent)); if (Math.abs(at - L) > 1) out.push(['G6', `starts ${at - L} px from the edge, ${name(e)}`]); });
  const flat = []; (function go(p) { for (const c of p.children) { if (!vis(c) || /absolute|fixed|sticky/.test(getComputedStyle(c).position)) continue; if ((c.tagName === 'SECTION' && !c.classList.contains('bench')) || /(^| )cell/.test(c.className)) go(c); else flat.push(c); } })(m);
  flat.slice(1).forEach((e, i) => { const g = e.getBoundingClientRect().top - flat[i].getBoundingClientRect().bottom; if (g < 3 && !flat[i].contains(e)) out.push(['G8', `${Math.round(g)} px between ${name(flat[i])} | ${name(e)}`]); });
  const f = [...document.querySelectorAll('.nav-footer p')].pop(); if (f) { const g = document.createRange(); g.selectNodeContents(f); const l = [...new Set([...g.getClientRects()].map(r => Math.round(r.bottom)))].sort((x, y) => x - y), z = parseFloat(getComputedStyle(f).fontSize);
    if (l.some((v, i) => i && v - l[i - 1] > 1.9 * z)) out.push(['G8', 'lines of the footer are ' + l.map((v, i) => i ? v - l[i - 1] : 0).slice(1) + ' px apart']); }
  if (frameOnly) return out;
  const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT), seen = new Set(); let x;
  while (x = w.nextNode()) { const e = x.parentElement; if (x.data.trim() && !seen.has(e) && seen.add(e) && !(e.tagName === 'SPAN' && e.closest('pre')) && !e.closest('script, style, noscript, svg, mjx-container, .visually-hidden, option, sup, sub') && vis(e)) { const z = parseFloat(getComputedStyle(e).fontSize); if (z < 11) out.push(['G7', `${z.toFixed(1)} px, ${name(e)}`]); }
    if (m.contains(e) && !e.closest('pre, code, script, style, h1, h2, h3, h4, h5, a, svg, summary, label, button, .bench, mjx-container, output, [aria-live]')) { const q = x.data.match(/(?:^|[^\w.])[\d.,]*\d (?:mm|cm|km|m|ms|s|Hz|%|GB|MB)(?!\w)/); if (q) out.push(['G9', q[0].trim() + ' in: ' + x.data.trim().slice(0, 60)]); }
    if (e.closest('pre, code, script, style, textarea, svg, .bench, mjx-container, noscript')) continue; const k = x.data.match(/\{\.[a-z][\w-]*\}|^:::+|\[-?@\w+|\{#[a-z]+-/); if (k) out.push(['G4', k[0] + ' in: ' + x.data.trim().slice(0, 80)]); }
  return out;
}""".replace("\\\\", "\\")
READ = r"""frameOnly => {
  const out = [], m = document.querySelector('main.content'), W = innerWidth, vis = e => e && e.getClientRects().length && getComputedStyle(e).visibility !== 'hidden', R = e => e.getBoundingClientRect(), all = (q, e) => [...(e || m || document).querySelectorAll(q)]; if (!m || !document.getElementById('cn')) return out;
  const name = e => e.tagName.toLowerCase() + '.' + (e.getAttribute('class') || '') + ': ' + e.textContent.trim().replace(/\s+/g, ' ').slice(0, 60);
  all('.code-annotation-anchor').forEach(e => { if (!vis(e)) return; let b = e.closest('pre'), r = R(e); for (let p = b; p !== m; p = p.parentElement) if (/auto|scroll|hidden/.test(getComputedStyle(p).overflowX)) { const q = R(p); if (r.left < q.left - 1 || r.right > q.right + 1) { out.push(['G10', `number ${e.textContent} at ${Math.round(r.left)} to ${Math.round(r.right)}, the block ends at ${Math.round(q.right)}`]); return; } }
    const l = e.nextElementSibling, y = l && l.getClientRects()[0]; if (y && (r.top + r.bottom) / 2 - y.top > y.height + 4 || y && y.top > r.bottom) out.push(['G10', `number ${e.textContent} is off its line`]); });
  all('.cn-flow').forEach(f => { const c = [...f.children].map(R); c.slice(1).forEach((b, i) => { const a = c[i]; if (!(Math.abs(a.top - b.top) < 4 && b.left > a.right - 1) && !(Math.abs(a.left - b.left) < 4 && b.top > a.bottom - 1)) out.push(['G15', `no arrow from step ${i + 1} to ${i + 2} of ${f.children.length}`]); }); });
  if (W <= 700) all('.cn-short, .cn-crumb li, .cb-head-title', document).forEach(e => { if (!vis(e) || R(e).width < 2 || e.closest('ol') && R(e.closest('ol')).width < 2) return; const c = e.classList.contains('cn-short') ? e.firstElementChild : null; if (c ? R(c).right > R(e).right + 1 : e.scrollWidth > e.clientWidth + 1) out.push(['G19', name(e)]); });
  if (frameOnly) return out;
  const more = []; all('*').forEach(e => { if (e.scrollWidth <= e.clientWidth + 1 || !e.clientWidth || e.closest('details:not([open])') || e.closest('svg') || !vis(e)) return; const s = getComputedStyle(e); if (/auto|scroll/.test(s.overflowX) && s.maskImage === 'none') more.push(e); });
  more.forEach(e => out.push(['G11', `${e.scrollWidth - e.clientWidth} px hidden without a sign, ${name(e)}`]));
  // blanks at a line break hang over the edge and hide nothing: only a letter beyond it counts
  const inked = (e, x) => { const w = document.createTreeWalker(e, 4), g = document.createRange(); let n; while (n = w.nextNode()) for (let i = 0; i < n.length; i++) { if (!n.data[i].trim()) continue; g.setStart(n, i); g.setEnd(n, i + 1); if ([...g.getClientRects()].some(r => r.right > x)) return true; } return false; };
  all('.cell-output pre').forEach(p => { if (!vis(p)) return; const l = all('.cn-l', p); if (!l.length) { if (p.scrollWidth > p.clientWidth + 1) out.push(['G12', `runs over, ${name(p)}`]); return; }
    const h = parseFloat(getComputedStyle(p).lineHeight), end = R(p).left + p.clientWidth + p.clientLeft - p.scrollLeft; l.forEach(e => { const g = document.createRange(); g.selectNodeContents(e); if (e.classList.contains('cn-row')) { if (R(e).height > 1.6 * h) out.push(['G12', `a row on two lines, ${name(e)}`]); } else if (Math.max(...[...g.getClientRects()].map(r => r.right)) > end + 16 && inked(e, end + 16)) out.push(['G12', `runs over, ${name(e)}`]); }); });
  all('.code-copy-button').forEach(b => { if (!vis(b)) return; const c = b.parentElement.querySelector('code'), r = R(b); if (!c || !vis(c)) { out.push(['G13', 'a copy button without code']); return; } const v = R(c.closest('pre'));
    for (const l of [...c.querySelectorAll(':scope > span')].slice(0, 3)) for (const q of l.getClientRects()) if (q.width > 1 && Math.min(q.right, v.right) > r.left + 1 && q.left < r.right - 1 && q.bottom > r.top + 2 && q.top + 2 < r.bottom) { out.push(['G13', 'the copy button lies on: ' + l.textContent.trim().slice(0, 60)]); return; } });
  const px = parseFloat(getComputedStyle(document.documentElement).fontSize); all('h2').forEach(h => { if (!vis(h) || h.closest('.bench, .callout, .tippy-box, details, .cb-landing')) return; let a = h; while (a && a !== m) { let q = a.previousElementSibling; while (q && !vis(q)) q = q.previousElementSibling; if (q) { if (q.id === 'title-block-header' || q.classList.contains('cn-here')) return; break; } a = a.parentElement; } if (a === m) return;
    const g = parseFloat(getComputedStyle(h).marginTop); if (Math.abs(g - 3 * px) > 1) out.push(['G14', `${Math.round(g)} px above, ${name(h)}`]); });
  const sizes = {}, w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT), seen = new Set(); let x; while (x = w.nextNode()) { const e = x.parentElement; if (!x.data.trim() || seen.has(e)) continue; seen.add(e); if (e.closest('script, style, noscript, svg, mjx-container, .visually-hidden, .screen-reader-only, .quarto-title-breadcrumbs, option, sup, sub, textarea, .tippy-box') || !vis(e)) continue; const z = Math.round(2 * parseFloat(getComputedStyle(e).fontSize)) / 2; (sizes[z] = sizes[z] || []).push(e); }
  const z = Object.keys(sizes).map(Number).sort((a, b) => a - b); if (z.length > 7) { const rare = z.slice().sort((a, b) => sizes[a].length - sizes[b].length)[0]; out.push(['G16', `${z.length} sizes: ${z.join(' ')}; ${rare}: ${name(sizes[rare][0])}`]); }
  const looks = {}; all('p a[href], li a[href], td a[href], dd a[href], figcaption a[href]').forEach(a => { if (!vis(a) || !a.textContent.trim() || a.closest('nav, .cb-roadmap, .cn-map, .cn-over, .cn-pipe, .cn-here, .cn-back, .cb-actions, .bench, .csl-entry, .cn-full, pre, svg, .callout-header, .footnotes, h2, h3') || a.matches('.cn-full, .lightbox, .anchorjs-link, .footnote-ref, .footnote-back, .cn-back, .cn-resume')) return;
    const s = getComputedStyle(a), line = s.textDecorationLine.includes('underline'), cite = !!a.closest('.citation'); if (cite === line) out.push(['G17', (cite ? 'a citation with a line, ' : 'a link without a line, ') + name(a)]); (looks[s.color] = looks[s.color] || []).push(a); });
  const c = Object.keys(looks).sort((a, b) => looks[b].length - looks[a].length); if (c.length > 1) out.push(['G17', `${c.length} colours of links, ${c[1]}: ${name(looks[c[1]][0])}`]);
  all('span.citation').forEach(e => { if (/^[^(]+\([^()]*\)$/.test(e.textContent) && e.firstChild.nodeType === 3 && e.querySelectorAll('a').length === 1) out.push(['G17', 'only the year is linked: ' + e.textContent]); });
  const one = '[-\u2212+±<>≈~≤≥]?\\s*\\d[\\d,. \u00a0]*(?:%|°|cm|mm|m|s|ms|px|GB|MB)?', num = new RegExp(`^${one}(?:\\s*[,/±]\\s*${one})*$`);
  all('thead > tr').forEach(r => { if (!vis(r) || r.querySelector('[rowspan]')) return; const y = [...r.cells].filter(vis).map(q => Math.round(R(q).top)); if (Math.max(...y) - Math.min(...y) > 2) out.push(['G23', `${Math.max(...y) - Math.min(...y)} px apart, ${name(r)}`]); });
  all('table').forEach(t => { if (!vis(t) || t.closest('.bench') || t.querySelector('[colspan], [rowspan]')) return; const b = [...t.rows].filter(r => r.cells[0] && r.cells[0].tagName === 'TD'); if (!b.length || getComputedStyle(b[0].cells[0]).display === 'block') return; for (let k = 1; k < b[0].cells.length; k++) { const v = b.map(r => r.cells[k]).filter(q => q && !/^[-\u2013\u2014\u2212]?$/.test(q.textContent.trim())); if (v.length && v.every(q => num.test(q.textContent.trim())) && getComputedStyle(v[0]).textAlign !== 'right') out.push(['G18', `column ${k + 1} of ${name(t)}`]); } });
  const nav = document.getElementById('cn'); all('.bench [id].bench-title').forEach(b => { if (!nav.querySelector(`#TOC a[data-scroll-target="#${b.id}"]`)) out.push(['G20', 'not listed: ' + b.textContent.trim()]); });
  all('#TOC a.active, #TOC a[aria-current]', nav).forEach(a => { const h = document.getElementById(decodeURIComponent(a.hash.slice(1))); if (h && scrollY < 2 && R(h).top > 200) out.push(['G20', `at the top of the page "${a.textContent.trim().slice(0, 40)}" is marked, ${Math.round(R(h).top)} px below`]); });
  const s = document.querySelector('.cn-steps'), n = nav.querySelectorAll('#TOC > ul > li').length, tall = m.scrollHeight; if (Math.abs(tall - 10000) > 150 && (tall > 10000 && n > 2) !== !!vis(s)) out.push(['G21', `${tall} px, ${n} headings, step bar: ${!!vis(s)}`]);
  return out;
}"""
# G22: a drawing that scrolls hides a part of what it shows, and most readers never find that part
PHONE = r"""() => {
  const out = [], vis = e => e.getClientRects().length && getComputedStyle(e).visibility !== 'hidden', W = document.documentElement.clientWidth;
  const look = at => document.querySelectorAll('main :is(svg.chart, svg.key, svg.flowchart, svg.mermaid-js, .mermaid svg)').forEach(g => {
    if (!vis(g)) return; const b = g.getBoundingClientRect(), n = (g.getAttribute('class') || 'svg') + ' ' + (g.getAttribute('aria-label') || g.querySelector('title')?.textContent || g.closest('figure')?.querySelector('figcaption')?.textContent || g.textContent).trim().replace(/\s+/g, ' ').slice(0, 60) + at;
    if (b.left < -1 || b.right > W + 1) out.push(['G22', `from ${Math.round(b.left)} to ${Math.round(b.right)} in ${W} px, ${n}`]);
    for (let p = g.parentElement; p && p.tagName !== 'MAIN'; p = p.parentElement) if (p.scrollWidth > p.clientWidth + 1 && /auto|scroll|hidden/.test(getComputedStyle(p).overflowX)) { out.push(['G22', `scrolls sideways, ${p.scrollWidth - p.clientWidth} px hidden, ${n}`]); break; }
    let least = 99, word = ''; g.querySelectorAll('text, tspan, foreignObject :is(span, p, div)').forEach(e => { const t = [...e.childNodes].filter(c => c.nodeType === 3).map(c => c.data).join('').trim(); if (!t || !vis(e)) return;
      const m = (e.closest('foreignObject') || e.closest('text')).getScreenCTM(), px = parseFloat(getComputedStyle(e).fontSize) * Math.hypot(m.a, m.b), r = e.getBoundingClientRect(); if (px < least) { least = px; word = t; }
      if (r.left < -1 || r.right > W + 1) out.push(['G22', `"${t.slice(0, 30)}" is cut, ${n}`]); });
    if (least < 10.95) out.push(['G22', `letters of ${least.toFixed(1)} px ("${word.slice(0, 20)}"), ${n}`]); });
  look(''); document.querySelectorAll('main .viz-ui input[type=range]').forEach(s => { const was = s.value; for (const v of [s.min, s.max]) { s.value = v; s.dispatchEvent(new Event('input', { bubbles: true })); look(`, ${s.closest('label').textContent.trim().slice(0, 20)} at ${v}`); } s.value = was; s.dispatchEvent(new Event('input', { bubbles: true })); });
  return out.slice(0, 12); }"""
SEARCH = """() => { const e = document.querySelector('.aa-DetachedContainer'), q = document.querySelector('.aa-Panel'); if (!e && !q) return [['G5', 'the search did not open']];
  return [e, q].filter(Boolean).map(x => [x.className, x.getBoundingClientRect()]).filter(([n, r]) => r.left < -1 || r.right > innerWidth + 1).map(([n, r]) => ['G5', `${n.split(' ')[0]} from ${Math.round(r.left)} to ${Math.round(r.right)} in ${innerWidth} px`]); }"""


def look(job):
    base, pages, axe = job
    from playwright.sync_api import sync_playwright
    found = []
    with sync_playwright() as p:
        b = p.chromium.launch()
        for theme, w, h in VIEWS:
            cx = b.new_context(viewport={"width": w, "height": h}, color_scheme=theme)
            cx.add_init_script(f"try{{localStorage.setItem('quarto-color-scheme','{'alternate' if theme == 'dark' else 'default'}')}}catch(e){{}}")
            for u in pages:
                pg = cx.new_page(); errs = []; pg.on("pageerror", lambda e: errs.append(str(e)[:160]))
                tag = f"{theme}/{w}"
                try:
                    pg.goto(f"{base}/{u}", wait_until="load", timeout=60000); pg.wait_for_timeout(250)
                    if not pg.evaluate("t => document.body.classList.contains('quarto-' + t)", theme):
                        found.append((u, tag, "R0", "theme did not apply")) if pg.query_selector("main") else None
                    found += [(u, tag, *x) for x in pg.evaluate(LOOK) + pg.evaluate(FRAME) + pg.evaluate(READ)]
                    if w == 390:                                       # flowcharts are drawn after the page has loaded
                        pg.wait_for_function("() => !document.querySelector('main pre.mermaid-js')", timeout=20000); pg.wait_for_timeout(50)
                        found += [(u, tag, *x) for x in pg.evaluate(PHONE)]
                    if axe:
                        pg.evaluate(axe); bad = [x for x in pg.evaluate(AXE) if not x[1].startswith("target-size")]
                        # A button half under the bar at the foot of the screen is whole after a scroll: a target fails if it is too small at both places
                        small = pg.evaluate(SMALL)
                        if small:
                            pg.evaluate("() => scrollBy(0, innerHeight / 3)"); pg.wait_for_timeout(150); again = pg.evaluate(SMALL); pg.evaluate("() => scrollTo(0, 0)")
                            small = [x for x in small if x in again]
                        found += [(u, tag, *x) for x in bad] + ([(u, tag, "R6", f"target-size x{len(small)}: {small[0][:160]}")] if small else [])
                except Exception as e:
                    found.append((u, tag, "R0", repr(e)[:200]))
                if (theme, w) == ("light", 1366):
                    for wide in (320, 768, 1199, 1201, 1280, 1920, 2560):
                        pg.set_viewport_size({"width": wide, "height": 900}); pg.wait_for_timeout(60)
                        found += [(u, f"light/{wide}", *x) for x in pg.evaluate(FRAME, True) if x[0] in ("G1", "G2", "G6", "G8")]
                        if wide in (768, 1199): found += [(u, f"light/{wide}", *x) for x in pg.evaluate(READ, True)]
                found += [(u, tag, "R5", x) for x in errs]; pg.close()
            cx.close()
        cx = b.new_context(viewport={"width": 390, "height": 844}); cx.add_init_script(NARROW)
        for u in [x for x in pages if x.startswith(("toc/", "08-")) or "the-lab" in x]:                    # the pages with the widest tables
            pg = cx.new_page(); pg.goto(f"{base}/{u}", wait_until="load", timeout=60000); found += [(u, "light/390", *x) for x in pg.evaluate(WIDEN)]; pg.close()
        for u in [x for x in pages if x.startswith("18-") and "/18-03" in x]:
            for wide in (320, 390, 768, 1000):
                pg = cx.new_page(); pg.set_viewport_size({"width": wide, "height": 800}); pg.goto(f"{base}/{u}", wait_until="networkidle", timeout=60000)
                try:
                    pg.click(".cb-head .aa-DetachedSearchButton, .cb-head .aa-Input", timeout=5000); pg.keyboard.type("truncation"); pg.wait_for_selector(".aa-Panel .aa-Item, .aa-DetachedContainer .aa-Item", timeout=20000); pg.wait_for_timeout(300)
                    found += [(u, f"light/{wide}", *x) for x in pg.evaluate(SEARCH)]
                except Exception as e:
                    found.append((u, f"light/{wide}", "G5", repr(e)[:160]))
                pg.close()
        b.close()
    return found


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")                       # a title cut through a letter of two halves
    o = a.parse_args(); site = Path(o.site).resolve()

    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *x): pass

        def translate_path(self, path):                           # the page for missing addresses names its files from the site's root
            m = re.match(r"/map-reconstruction(?=/|$)", path); return super().translate_path((path[m.end():] or "/") if m else path)

        def copyfile(self, a, b):                                 # a browser that has moved on closes its connection
            try:
                super().copyfile(a, b)
            except (ConnectionResetError, BrokenPipeError):
                pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(site))); threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://localhost:{srv.server_port}"                  # Quarto's scripts treat 127.0.0.1 as another site
    pages = sorted(str(f.relative_to(site)) for f in site.rglob("*.html") if "site_libs" not in f.parts and o.only in str(f.relative_to(site)))
    pages = [p for p in pages if 'http-equiv="refresh"' not in (site / p).read_text(errors="replace")[:3000] and "window.location.replace" not in (site / p).read_text(errors="replace")[:3000]]
    if not pages:
        sys.exit(f"no page matches {o.only!r}")
    k, n = map(int, o.shard.split("/")); pages = pages[k - 1::n]
    axe = Path(o.axe).read_text() if o.axe else None
    with ProcessPoolExecutor(o.workers) as ex:
        found = [x for r in ex.map(look, [(base, pages[i::o.workers], axe) for i in range(o.workers) if pages[i::o.workers]]) for x in r]
    if o.json:
        Path(o.json).write_text(json.dumps(found, indent=0))
    print(f"{len(pages)} pages, {len(VIEWS)} views each")
    for r, what in [("R0", "page and theme load"), ("R1", "drawings are styled"), ("R2", "drawing contrast"), ("R3", "images"), ("R4", "no sideways scroll"), ("R5", "no script error"), ("R7", "late widening"),
                    ("G1", "one frame"), ("G2", "navigator edges"), ("G3", "code fits"), ("G4", "no source markup"), ("G5", "search on small screens"), ("G6", "measure and edge"), ("G7", "size of letters"), ("G8", "vertical spacing"), ("G9", "numbers keep their units"),
                    ("G10", "numbers in code are seen"), ("G11", "what goes on shows it"), ("G12", "printed lines"), ("G13", "copy button"), ("G14", "room above headings"), ("G15", "arrows between steps"), ("G16", "sizes of letters"), ("G17", "links"), ("G18", "columns of numbers"), ("G19", "head on a phone"), ("G20", "you are here"), ("G21", "step bar"), ("G22", "drawings fit a phone"), ("G23", "headings of a table")] + ([("R6", "axe-core")] if axe else []):
        f = [x for x in found if x[2] == r]; print(r, "FAIL" if f else "PASS", what, f"{len(f)} on {len({x[0] for x in f})} pages" if f else "")
        for x in sorted(set((x[0], x[1], x[3]) for x in f))[:12]: print("   ", *x)
    sys.exit(bool(found))
