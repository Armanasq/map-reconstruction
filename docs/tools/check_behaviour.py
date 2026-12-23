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
H19 code in a solution shows that it goes on as soon as the solution is opened
H20 in the dark theme an empty radio button is dark, so that only the chosen one is filled
H18 an exercise shows that its code goes on also when the letters arrive late
H13 the navigator shows the current page also when its letters arrive late and make the list longer
H14 the navigator marks a heading or a bench when its top has passed the head of the page, not before, at every height; at the end it marks the last
H15 a long page has a step bar: "next" leads to the next step, the step is remembered, offered on the next visit, and named on the front page; a short page has none
H16 on a phone an exercise answers in this order: Run, verdict, result, Next, solution, for the eye and for the Tab key; no keyboard hint under a finger
H17 the search shows no formula source and no heading twice, keeps titles and snippets 16 px from the edge, and puts the section that teaches a thing before hands-on pages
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
    g.set_viewport_size({"width": 1366, "height": 800}); wrong = []
    for u in ("06-lidar-as-a-measuring-instrument/06-04-multiple-returns.html", "27-point-cloud-registration/00-hands-on.html"):
        go(u); wrong += g.evaluate("""async () => { const o = [], w = ms => new Promise(r => setTimeout(r, ms)), l = [...document.querySelectorAll('#cn #TOC a[data-scroll-target]')], h = l.map(a => document.getElementById(decodeURIComponent(a.hash.slice(1)))), end = () => document.documentElement.scrollHeight - innerHeight;
          for (const y of [0, 300, 600, ...h.flatMap(e => [e.getBoundingClientRect().top + scrollY - 200, e.getBoundingClientRect().top + scrollY - 90]), end()].filter(y => y >= 0)) { scrollTo(0, y); await w(160); const at = scrollY >= end() - 2 ? h.length - 1 : h.reduce((s, e, i) => e.getBoundingClientRect().top <= 120 ? i : s, -1), a = l.findIndex(x => x.classList.contains('active'));
            if (a !== at) o.push(`at ${Math.round(scrollY)}: marked ${a < 0 ? 'none' : l[a].textContent}, reached ${at < 0 ? 'none' : l[at].textContent}`); } return o; }""")
    say("H14", not wrong, f"{len(wrong)} places: {wrong[:3]}")
    try:
        bars = []; go(P); bars.append(g.locator(".cn-steps:visible").count()); go(LONG); g.click(".cn-steps button[aria-label^=Next]"); g.wait_for_timeout(400); one = g.inner_text(".cn-steps b"); g.click(".cn-steps button[aria-label^=Next]"); g.wait_for_timeout(400); two = g.inner_text(".cn-steps b")
        top = g.evaluate("() => { const e = document.activeElement; return [e.tagName, Math.round(e.getBoundingClientRect().top)] }"); g.wait_for_timeout(600); go("index.html"); front = g.inner_text(".cb-actions a:first-child"); go(LONG); offer = g.inner_text(".cn-steps .cn-jump"); g.click(".cn-steps .cn-jump"); g.wait_for_timeout(400); again = g.inner_text(".cn-steps b")
        ok = bars == [0] and re.match(r"(Step|Part) 1 of", one) and re.match(r"(Step|Part) 2 of", two) and again == two and "2 of" in front and offer == "Continue at 2" and top[0] in ("H2", "H3") and 40 < top[1] < 125
        say("H15", bool(ok), f"{one} | {two}, focus on {top} | {front} | {offer} | {again}")
    except Exception as e:
        say("H15", False, repr(e)[:160])
    go("index.html"); g.keyboard.press("/"); order = []
    for q in ("Kabsch", "ICP", "truncation"):
        g.keyboard.press("Control+a"); g.keyboard.type(q, delay=40); g.wait_for_timeout(1800); order.append(g.locator(".search-result-title").all_inner_texts()[:6])
    m = g.evaluate("""() => { const p = document.querySelector('.aa-Panel').getBoundingClientRect(), left = e => { const g = document.createRange(); g.selectNodeContents(e); return Math.round(g.getBoundingClientRect().left - p.left) }; return [[...document.querySelectorAll('.aa-Panel .search-result-title')].slice(0, 5).map(left), [...document.querySelectorAll('.aa-Panel .search-result-text')].slice(0, 5).map(left)] }""")
    rows = __import__("json").loads((site / "search.json").read_text()); tex = [x["href"] for x in rows if re.search(r"\\(?:frac|mathbf|sum|sqrt|hat|sigma|Sigma|alpha|theta|top|text)\b", x["text"])]; twice = [x["href"] for x in rows if x["section"] and x["text"].startswith(x["section"] + "\n")]
    named = lambda x: re.match(r"\d+\.\d+ ", x) is not None
    say("H17", bool(named(order[0][0]) and order[0][0].startswith("27.1") and named(order[1][0]) and all(14 <= x <= 20 for y in m for x in y) and not tex and not twice), f"first for Kabsch: {order[0][:2]}, ICP: {order[1][:2]}; words start {m} px from the edge; {len(tex)} snippets with formula source {tex[:2]}, {len(twice)} with their heading twice")
    c.close(); c = b.new_context(viewport={"width": 1366, "height": 800}); c.add_init_script("""new MutationObserver((m, o) => { if (!document.head) return; o.disconnect(); const s = document.createElement('style');
      s.textContent = '#cn a { font-size: 12px !important }'; document.head.append(s); document.addEventListener('DOMContentLoaded', () => s.remove()) }).observe(document, {childList: true, subtree: true})""")
    g = c.new_page(); go("18-truncated-signed-distance-fusion/state-of-this-chapter.html")
    room = g.evaluate("() => { const n = document.getElementById('cn'), a = n.querySelector('[aria-current]').getBoundingClientRect(), b = n.getBoundingClientRect(); return [a.top - b.top, b.bottom - a.bottom].map(Math.round) }")
    say("H13", min(room) >= 0, f"room above and below the current page: {room}")
    c.close(); c = b.new_context(viewport={"width": 390, "height": 844}); c.add_init_script("""new MutationObserver((m, o) => { if (!document.head) return; o.disconnect(); const s = document.createElement('style');
      s.textContent = '.b-code { letter-spacing: -2px !important }'; document.head.append(s); addEventListener('load', () => setTimeout(() => { s.remove(); document.fonts.dispatchEvent(new Event('loadingdone')) }, 60)) }).observe(document, {childList: true, subtree: true})""")
    g = c.new_page(); go("12-evaluating-a-3d-reconstruction/12-02-the-metrics.html")
    late = g.evaluate("() => [...document.querySelectorAll('.b-code')].map(e => [e.scrollWidth - e.clientWidth, getComputedStyle(e).maskImage !== 'none'])")
    say("H18", late and all(w <= 1 or fade for w, fade in late), f"an editor whose letters arrive late, hidden px and fade: {late}")
    c.close(); c = b.new_context(viewport={"width": 390, "height": 844}, color_scheme="dark"); g = c.new_page(); go(LONG)
    g.click(".cn-open"); lab = g.inner_text(".cn-open"); home = g.locator(".cn-quick a").first.is_visible(); g.keyboard.press("Escape"); f = g.evaluate("document.activeElement.className"); g.click(".cn-here summary"); k = g.locator(".cn-here a").count()
    say("H4", lab == "Close" and home and "cn-open" in f and k > 5, f"label {lab}, home visible {home}, focus on {f}, {k} headings")
    go("24-range-error-and-identifiability/00-hands-on.html"); g.evaluate("() => document.querySelectorAll('main .callout-header[data-bs-toggle]').forEach(s => s.click())"); g.wait_for_timeout(1200)
    box = g.evaluate("() => [...document.querySelectorAll('main .callout-collapse pre')].map(e => [e.scrollWidth - e.clientWidth, getComputedStyle(e).maskImage !== 'none']).filter(x => x[0] > 1)")
    say("H19", bool(box) and all(f for w, f in box), f"{len(box)} boxes that scroll, without a sign: {[w for w, f in box if not f]}")
    go("27-point-cloud-registration/27-02-iterating-icp-and-its-variants.html"); g.wait_for_timeout(500); rad = g.evaluate("() => [...document.querySelectorAll('main input[type=radio]')].map(e => getComputedStyle(e).colorScheme)")
    say("H20", bool(rad) and set(rad) == {"dark"}, f"{len(rad)} buttons, colour scheme {sorted(set(rad))}"); go(LONG)
    g.emulate_media(media="print"); col = g.evaluate("() => ['main p', 'main h2', 'main .cell-output pre', 'main pre code span'].map(q => { const e = document.querySelector(q); return e ? getComputedStyle(e).color : null })")
    lum = [sum(map(float, re.findall(r"[\d.]+", x)[:3])) for x in col if x]; say("H8", max(lum) < 330, f"{col}")
    c.close(); c = b.new_context(viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True); g = c.new_page(); go("06-lidar-as-a-measuring-instrument/06-04-multiple-returns.html")
    m = g.evaluate("""() => { const B = document.querySelector('.bench'), q = ['.b-run', '.b-say', '.b-slot', '.b-next', '.b-sol'].map(s => B.querySelector(s)); q[3].hidden = false; const y = q.map(e => Math.round(e.getBoundingClientRect().top)), k = B.querySelector('.b-keys, .b-bar small');
      return [y, y.every((v, i) => !i || v >= y[i - 1]), q.every((e, i) => !i || q[i - 1].compareDocumentPosition(e) & 4), !k || !k.getClientRects().length] }"""); say("H16", bool(m[1] and m[2] and m[3]), f"Run, verdict, result, Next, solution at {m[0]} px; in this order for Tab: {bool(m[2])}; keyboard hint hidden: {m[3]}")
    b.close(); b = p.chromium.launch(args=["--blink-settings=defaultFontSize=32"]); out = []
    for w in (1280, 390):
        g = b.new_page(viewport={"width": w, "height": 850})
        for u in (P, "18-truncated-signed-distance-fusion/the-lab.html", LONG):
            go(u); out += g.evaluate("""() => { const o = [], W = document.documentElement; if (W.scrollWidth > innerWidth + 1) o.push(innerWidth + ': ' + (W.scrollWidth - innerWidth) + ' px too wide');
              const r = [...document.querySelectorAll('.cn-open, .cn-crumb li:last-child, .cb-head-nav > a, #quarto-search, .quarto-color-scheme-toggle')].map(e => e.getBoundingClientRect()).filter(x => x.width).sort((a, b) => a.left - b.left);
              const s = [...document.querySelectorAll('.cn-steps button:not([hidden]), .cn-steps b')].map(e => e.getBoundingClientRect()).sort((a, b) => a.left - b.left); s.forEach((x, i) => { if (i && x.left < s[i - 1].right - 1) o.push(innerWidth + ': the step bar overlaps'); });
              r.forEach((x, i) => { if (i && x.left < r[i - 1].right - 1) o.push(innerWidth + ': controls overlap'); if (x.right > innerWidth + 1) o.push(innerWidth + ': control outside') }); return o }""")
        g.close()
    say("H12", not out, str(out)); b.close()
titles = collections.Counter(re.search(r"<title>(.*?)</title>", f.read_text(errors="replace"), re.S)[1].strip() for f in site.rglob("*.html") if "site_libs" not in f.parts and "refresh" not in f.read_text(errors="replace")[:3000] and "<title>Redirect" not in f.read_text(errors="replace") and "<title>" in f.read_text(errors="replace"))
two = [x for x in titles.items() if x[1] > 1]; say("H7", not two, f"{len(titles)} titles, shared: {two[:4]}")
sys.exit(bool(bad))
