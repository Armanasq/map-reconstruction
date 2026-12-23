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
    const need = t === 'text' ? 4.5 : 3, k = cr(c, bg); if (k < need) out.push(['R2', `${name} ${k.toFixed(2)}:1`]);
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
    if (clear > .3 * w * h && dark > .3 * ink) out.push(['R3', 'transparent picture close to the page colour: ' + src.slice(0, 90)]);
  }
  if (root.scrollWidth > innerWidth + 1) {
    const w = [...document.querySelectorAll('main *')].filter(e => { const r = e.getBoundingClientRect(); if (r.width === 0 || r.right <= innerWidth + 1) return false;
      for (let p = e.parentElement; p; p = p.parentElement) if (getComputedStyle(p).overflowX !== 'visible') return p === document.body || p === root; return true; }).pop();
    out.push(['R4', `${root.scrollWidth - innerWidth} px too wide` + (w ? `: <${w.tagName.toLowerCase()} class="${w.getAttribute('class') || ''}">` : '')]);
  }
  return out;
}"""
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
  const flat = []; (function go(p) { for (const c of p.children) { if (!vis(c) || /absolute|fixed/.test(getComputedStyle(c).position)) continue; if ((c.tagName === 'SECTION' && !c.classList.contains('bench')) || /(^| )cell/.test(c.className)) go(c); else flat.push(c); } })(m);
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
                    found += [(u, tag, *x) for x in pg.evaluate(LOOK) + pg.evaluate(FRAME)]
                    if axe:
                        pg.evaluate(axe); found += [(u, tag, *x) for x in pg.evaluate(AXE)]
                except Exception as e:
                    found.append((u, tag, "R0", repr(e)[:200]))
                if (theme, w) == ("light", 1366):
                    for wide in (320, 768, 1199, 1201, 1280, 1920, 2560):
                        pg.set_viewport_size({"width": wide, "height": 900}); pg.wait_for_timeout(60)
                        found += [(u, f"light/{wide}", *x) for x in pg.evaluate(FRAME, True) if x[0] in ("G1", "G2", "G6", "G8")]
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
                    ("G1", "one frame"), ("G2", "navigator edges"), ("G3", "code fits"), ("G4", "no source markup"), ("G5", "search on small screens"), ("G6", "measure and edge"), ("G7", "size of letters"), ("G8", "vertical spacing"), ("G9", "numbers keep their units")] + ([("R6", "axe-core")] if axe else []):
        f = [x for x in found if x[2] == r]; print(r, "FAIL" if f else "PASS", what, f"{len(f)} on {len({x[0] for x in f})} pages" if f else "")
        for x in sorted(set((x[0], x[1], x[3]) for x in f))[:12]: print("   ", *x)
    sys.exit(bool(found))
