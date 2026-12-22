"""Use the site the way readers do, in a browser: python docs/tools/check_behaviour.py docs/_site
H1 opening a page and scrolling to its end marks nothing as done; the button does, in the navigator and in the count, and takes it back
H2 the front page offers to continue: at the page last opened, or at the next one if that page is done; references do not count
H3 a link in the text leads away and "Back to" returns to the same height
H4 on a phone the menu opens, says Close, offers Home, and Escape returns the focus; "On this page" lists the headings
H5 on a long page the navigator keeps the current heading in view
H6 the search names the chapter of each result, and "chapter 27" finds Chapter 27
H7 no page shares its title with another
H8 the printed page is dark on light when it is printed from the dark theme
H9 the 3D model of Chapter 2 is drawn
H10 a missing address, however deep, shows the page for it with the course's look and a working way back
H12 with letters twice as large nothing is pushed out of the window, on a laptop and on a phone, and the head's controls do not overlap
H11 a short formula in a line of text is not cut at the line end
H13 the navigator shows the current page also when its letters arrive late and make the list longer
"""
import collections, functools, re, sys, threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from playwright.sync_api import sync_playwright

site = Path(sys.argv[1]).resolve(); bad = []
class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *x): pass

    def translate_path(self, path):                               # as on GitHub: the site stands below /map-reconstruction/, and a missing address gets 404.html
        m = re.match(r"/map-reconstruction(?=/|$)", path); f = super().translate_path((path[m.end():] or "/") if m else path)
        return f if not m or Path(f).exists() else str(site / "404.html")

    def copyfile(self, a, b):
        try:
            super().copyfile(a, b)
        except (ConnectionResetError, BrokenPipeError):
            pass
srv = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(site))); threading.Thread(target=srv.serve_forever, daemon=True).start()
B = f"http://localhost:{srv.server_port}/"
def say(k, ok, what):
    print(k, "PASS" if ok else "FAIL", what); bad.extend([] if ok else [k])
C1 = "01-what-3d-map-reconstruction-is/"; P = C1 + "01-03-what-a-map-is-for-decides-how-it-is-built.html"
LONG = "18-truncated-signed-distance-fusion/01-building-the-engine.html"
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"])
    c = b.new_context(viewport={"width": 1366, "height": 800}); g = c.new_page(); go = lambda u: (g.goto(B + u, wait_until="load"), g.wait_for_timeout(700))
    go(P); g.keyboard.press("End"); g.wait_for_timeout(900); a = g.locator("#cn [data-done]").count()
    g.click(".cn-done button"); n = g.locator("#cn .cn-pages [data-done]").count(); t = g.inner_text(".cn-count"); g.click(".cn-done button"); z = g.locator("#cn [data-done]").count()
    say("H1", (a, n, z) == (0, 1, 0) and re.match(r"1 of \d+ pages done", t), f"done marks before, after, taken back: {a}, {n}, {z}; {t}")
    go("index.html"); one = g.inner_text(".cb-actions a:first-child"); go(P); g.click(".cn-done button"); go("index.html"); two = g.inner_text(".cb-actions a:first-child")
    go(C1 + "references.html"); go("index.html"); three = g.inner_text(".cb-actions a:first-child")
    say("H2", one.startswith("Continue: 1.3") and two.startswith("Continue: 1.4") and three == two, f"{one} | {two} | after references: {three}")
    go(LONG); g.evaluate("scrollTo(0, 6000)"); g.wait_for_timeout(600); y0 = g.evaluate("scrollY")
    href = g.evaluate("""() => { const a = [...document.querySelectorAll('main p a[href]')].filter(a => a.origin === location.origin && a.pathname !== location.pathname); const e = a.sort((x, y) => Math.abs(x.getBoundingClientRect().top - 300) - Math.abs(y.getBoundingClientRect().top - 300))[0]; e.scrollIntoView({block: 'center'}); return e.href }""")
    g.wait_for_timeout(600); y0 = g.evaluate("scrollY"); g.evaluate("h => [...document.querySelectorAll('main p a[href]')].find(a => a.href === h && Math.abs(a.getBoundingClientRect().top) < innerHeight).click()", href); g.wait_for_load_state("load"); g.wait_for_timeout(900)
    back = g.locator("#cn .cn-back"); words = back.inner_text(); back.click(); g.wait_for_load_state("load"); g.wait_for_timeout(2500); y1 = g.evaluate("scrollY"); say("H3", abs(y1 - y0) < 80, f"{words}: left at {y0:.0f}, returned to {y1:.0f}")
    hid = []
    for f in (.3, .6, .95):
        g.evaluate("f => scrollTo(0, f * (document.body.scrollHeight - innerHeight))", f); g.wait_for_timeout(700)
        hid.append(g.evaluate("() => { const a = document.querySelector('#cn #TOC a.active'), n = document.getElementById('cn').getBoundingClientRect(); if (!a) return 'none'; const r = a.getBoundingClientRect(); return r.top >= n.top && r.bottom <= n.bottom }"))
    say("H5", all(h is True for h in hid), f"at 30, 60 and 95 %: {hid}")
    go("18-truncated-signed-distance-fusion/exercises.html"); g.keyboard.press("/"); g.keyboard.type("chapter 27", delay=40); g.wait_for_selector(".search-result-title", timeout=30000); g.wait_for_timeout(600); r = g.locator(".search-result-title").all_inner_texts()[:8]
    g.keyboard.press("Control+a"); g.keyboard.type("exercises", delay=40); g.wait_for_timeout(2500); r2 = g.locator(".search-result-title").all_inner_texts()[:8]
    say("H6", any("Chapter 27" in x for x in r) and len(set(r2)) == len(r2) > 2, f"{r[:3]} | {r2[:3]}")
    go("02-tools-and-environment/02-03-viewing-3d-data.html"); g.locator("model-viewer").scroll_into_view_if_needed(); g.wait_for_timeout(6000)
    m = g.evaluate("() => { const e = document.querySelector('model-viewer'); return [!!customElements.get('model-viewer'), e.loaded, e.clientWidth, e.clientHeight] }"); say("H9", m[0] and m[1] and m[3] > 200, f"registered, loaded, size: {m}")
    errs = []; g.on("pageerror", lambda e: errs.append(str(e))); go("map-reconstruction/an-old/deep/address.html")
    m = g.evaluate("() => { const a = document.querySelector('main a'), n = document.getElementById('cn'); return [getComputedStyle(n).position, getComputedStyle(document.body).fontFamily.slice(0, 14), document.querySelector('.cb-head-nav').getBoundingClientRect().height < 60, new URL(a.href).pathname] }")
    ok = g.request.get(B + m[3].lstrip("/")).ok; say("H10", m[0] == "fixed" and "Source Serif" in m[1] and m[2] and ok and not errs, f"navigator, letters, head in one line, link: {m}, script errors {errs}")
    cut = []
    for w in (1366, 390):
        g.set_viewport_size({"width": w, "height": 800})
        for u in ("18-truncated-signed-distance-fusion/18-04-the-weighted-running-average-as-a-least-squares.html", "27-point-cloud-registration/27-02-iterating-icp-and-its-variants.html"):
            go(u); g.wait_for_selector("main mjx-container", timeout=30000); g.wait_for_timeout(1500)
            seen = -1                                                  # wait until no more formulas are being set
            for _ in range(60):
                now = g.evaluate("document.querySelectorAll('main mjx-container').length")
                if now and now == seen: break
                seen = now; g.wait_for_timeout(700)
            cut += g.evaluate("""() => [...document.querySelectorAll('main p mjx-container:not([display])')].filter(e => { const r = [...e.getClientRects()], n = r.reduce((s, x) => s + x.width, 0); return n < 230 && Math.max(...r.map(x => x.top)) - Math.min(...r.map(x => x.top)) > 12 }).map(e => (e.querySelector('[data-latex]') || e).getAttribute('data-latex'))""")
    say("H11", not cut, f"cut: {cut[:5]}")
    c.close(); c = b.new_context(viewport={"width": 1366, "height": 800}); c.add_init_script("""new MutationObserver((m, o) => { if (!document.head) return; o.disconnect(); const s = document.createElement('style');
      s.textContent = '#cn a { font-size: 12px !important }'; document.head.append(s); document.addEventListener('DOMContentLoaded', () => s.remove()) }).observe(document, {childList: true, subtree: true})""")
    g = c.new_page(); go("18-truncated-signed-distance-fusion/state-of-this-chapter.html")
    room = g.evaluate("() => { const n = document.getElementById('cn'), a = n.querySelector('[aria-current]').getBoundingClientRect(), b = n.getBoundingClientRect(); return [a.top - b.top, b.bottom - a.bottom].map(Math.round) }")
    say("H13", min(room) >= 0, f"room above and below the current page: {room}")
    c.close(); c = b.new_context(viewport={"width": 390, "height": 844}, color_scheme="dark"); g = c.new_page(); go(LONG)
    g.click(".cn-open"); lab = g.inner_text(".cn-open"); home = g.locator(".cn-quick a").first.is_visible(); g.keyboard.press("Escape"); f = g.evaluate("document.activeElement.className"); g.click(".cn-here summary"); k = g.locator(".cn-here a").count()
    say("H4", lab == "Close" and home and "cn-open" in f and k > 5, f"label {lab}, home visible {home}, focus on {f}, {k} headings")
    g.emulate_media(media="print"); col = g.evaluate("() => ['main p', 'main h2', 'main .cell-output pre', 'main pre code span'].map(q => { const e = document.querySelector(q); return e ? getComputedStyle(e).color : null })")
    lum = [sum(map(float, re.findall(r"[\d.]+", x)[:3])) for x in col if x]; say("H8", max(lum) < 330, f"{col}")
    b.close(); b = p.chromium.launch(args=["--blink-settings=defaultFontSize=32"]); out = []
    for w in (1280, 390):
        g = b.new_page(viewport={"width": w, "height": 850})
        for u in (P, "18-truncated-signed-distance-fusion/the-lab.html"):
            go(u); out += g.evaluate("""() => { const o = [], W = document.documentElement; if (W.scrollWidth > innerWidth + 1) o.push(innerWidth + ': ' + (W.scrollWidth - innerWidth) + ' px too wide');
              const r = [...document.querySelectorAll('.cn-open, .cn-crumb li:last-child, .cb-head-nav > a, #quarto-search, .quarto-color-scheme-toggle')].map(e => e.getBoundingClientRect()).filter(x => x.width).sort((a, b) => a.left - b.left);
              r.forEach((x, i) => { if (i && x.left < r[i - 1].right - 1) o.push(innerWidth + ': controls overlap'); if (x.right > innerWidth + 1) o.push(innerWidth + ': control outside') }); return o }""")
        g.close()
    say("H12", not out, str(out)); b.close()
titles = collections.Counter(re.search(r"<title>(.*?)</title>", f.read_text(errors="replace"), re.S)[1].strip() for f in site.rglob("*.html") if "site_libs" not in f.parts and "refresh" not in f.read_text(errors="replace")[:3000] and "<title>Redirect" not in f.read_text(errors="replace") and "<title>" in f.read_text(errors="replace"))
two = [x for x in titles.items() if x[1] > 1]; say("H7", not two, f"{len(titles)} titles, shared: {two[:4]}")
sys.exit(bool(bad))
