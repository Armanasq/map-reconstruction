"""A second drawing for phones beside every wide chart of the pages (called by nav.py; python docs/tools/phone.py runs its test).

A chart written as SVG is 640 units wide. On a phone the same drawing would have letters of 6 px. This tool lays each one out again
for 350 units: the plot is squeezed, letters and heights stay, the names at the right side move under the plot, and tick labels
that would touch are broken into two lines or every second one goes. The page shows one of the two (course.css, .on-wide and .on-phone).
A drawing without a grid has no axis to squeeze. Its author draws the phone version and gives the two the classes by hand."""
import re, xml.etree.ElementTree as ET

W = 350
SVG = "http://www.w3.org/2000/svg"
num = lambda e, k: float(e.get(k, 0))
fmt = lambda v: f"{v:.1f}".rstrip("0").rstrip(".")
size = lambda e: 11 if "tick" in e.get("class", "") else 12
wide = lambda s, px: .56 * px * len(s)                           # a fair guess: the pages' letters are close to this on average


def broken(words, px, room):
    """Words in as few lines as fit the room, of similar length."""
    n = max(1, -int(-wide(words, px) // room))
    while True:
        lines, w = [""], words.split()
        for x in w:
            if lines[-1] and (wide(lines[-1] + " " + x, px) > room or (len(lines) < n and len(lines[-1]) >= len(words) / n - 2)):
                lines.append(x)
            else:
                lines[-1] = (lines[-1] + " " + x).strip()
        if len(lines) <= n + 1:
            return lines
        n += 1


def key(root, H):
    """A colour key: the scale stays, what stands to its right goes under it."""
    right = [e for e in root if e.tag in ("text", "rect", "line") and num(e, "x") >= 325]
    d = 20 - min(num(e, "x") for e in right)
    for e in right:
        e.set("x", fmt(num(e, "x") + d)); e.set("y", fmt(num(e, "y") + 40))
    return H + 20


def names(root, plot_right):
    """The entries of the legend, each a swatch with its words, taken out of the drawing."""
    kids, out, k = list(root), [], 0
    while k < len(kids):
        e = kids[k]; q = kids[k + 1] if k + 1 < len(kids) else None
        x0, x1 = (num(e, "x1"), num(e, "x2")) if e.tag == "line" else (num(e, "x"), num(e, "x") + num(e, "width"))
        word = q is not None and q.tag == "text" and "lab" in q.get("class", "") and q.get("text-anchor", "start") == "start"
        if e.tag in ("line", "rect") and word and x1 - x0 <= 16 and 0 < num(q, "x") - x1 <= 16:
            words = [q.text]; used = [e, q]; k += 2
            while k < len(kids) and kids[k].tag == "text" and kids[k].get("x") == q.get("x") and "lab" in kids[k].get("class", ""):
                words.append(kids[k].text); used.append(kids[k]); k += 1
            out.append((e, " ".join(words))); [root.remove(u) for u in used]; continue
        if e.tag == "text" and e.get("text-anchor", "start") == "start" and num(e, "x") > plot_right:
            out.append((None, e.text)); root.remove(e)
        k += 1
    return out


def plot(root, H):
    grid = [e for e in root.iter("line") if e.get("class") == "grid"]
    level = [e for e in grid if e.get("y1") == e.get("y2")]
    if level:
        left, right, end = min(num(e, "x1") for e in level), max(num(e, "x2") for e in level), W - 14
        entries = names(root, right)
        last = [wide(e.text, 11) / 2 for e in root.iter("text") if e.get("text-anchor") == "middle" and abs(num(e, "x") - right) < 2]
        end = W - max([14] + [h + 3 for h in last])             # the last label of the axis ends inside the drawing
    else:                                                        # bars that lie: the grid stands, and numbers follow the bars
        left = min(num(e, "x1") for e in grid); entries = names(root, 1e9)
        right = max([num(e, "x") + num(e, "width") for e in root.iter("rect")] + [num(e, "x1") for e in grid]); end = W - 38
    k = (end - left) / (right - left); f = lambda x: left + (x - left) * k if x > left else x
    top = {e: num(e, "y") for e in root.iter("text")}
    dots = [e for e in root.iter("circle")]; near = k * (right - left) / max(1, len(dots))
    for e in root.iter():
        if e.tag == "line":
            e.set("x1", fmt(f(num(e, "x1")))); e.set("x2", fmt(f(num(e, "x2"))))
        elif e.tag == "rect":
            x = num(e, "x"); e.set("width", fmt(f(x + num(e, "width")) - f(x))); e.set("x", fmt(f(x)))
        elif e.tag == "circle":
            e.set("cx", fmt(f(num(e, "cx")))); r = num(e, "r"); e.set("r", fmt(min(r, max(2, near / 2)) if len(dots) > 30 and level else r))
        elif e.tag in ("polyline", "polygon"):
            e.set("points", " ".join(f"{fmt(f(float(a)))},{b}" for a, b in (p.split(",") for p in e.get("points").split())))
        elif e.tag == "text" and num(e, "x") > left:
            x = num(e, "x"); e.set("x", fmt(f(x - 5) + 5 if e.get("text-anchor", "start") == "start" else f(x)))
    ends = sorted((e for e in root.iter("text") if e.get("text-anchor") == "end"), key=lambda e: num(e, "y"))
    if len(ends) > 1 and num(ends[1], "y") - num(ends[0], "y") < 15 and not re.match(r"[-+\u2212]?\d", ends[0].text):      # the unit above the highest number
        ends[0].set("y", fmt(num(ends[1], "y") - 15)); root.set("top", fmt(min(0, num(ends[0], "y") - 11)))
    # labels in one row under the plot
    rows, extra = {}, 0
    for e in root.iter("text"):
        if e.get("text-anchor") == "middle":
            rows.setdefault(num(e, "y"), []).append(e)
    for y in sorted(rows):
        r = sorted(rows[y], key=lambda e: num(e, "x")); most = 1
        [e.set("y", fmt(num(e, "y") + extra)) for e in r]
        if len(r) == 1:
            lines = broken(r[0].text, size(r[0]), W - 12); half = max(wide(l, size(r[0])) for l in lines) / 2
            r[0].set("x", fmt(min(max(num(r[0], "x"), half + 4), W - half - 4))); stack(r[0], lines); extra += 14 * (len(lines) - 1); continue
        room = min(num(b, "x") - num(a, "x") for a, b in zip(r, r[1:])) - 4
        if all(wide(e.text, size(e)) <= room for e in r):
            continue
        if all(re.match(r"[-+\u2212]?[\d.,]+", e.text) for e in r):      # numbers: every second one, the last kept
            [root.remove(e) for e in r[-2::-2]]; continue
        for e in r:
            lines = broken(e.text, size(e), room) if wide(e.text, size(e)) > room else [e.text]; stack(e, lines); most = max(most, len(lines))
        extra += 13 * (most - 1)
    H += extra; x, y = 4, H + 14
    if not level and entries:                                    # the key of lying bars stood above them: its room goes
        root.set("top", fmt(max(0, min(num(e, "y1") for e in grid) - 6)))
    for mark, words in entries:
        need = (22 if mark is not None else 0) + wide(words, 12)
        if x > 4 and x + need > W:
            x, y = 4, y + 19
        if mark is not None:
            if mark.tag == "rect":
                mark.set("x", fmt(x)); mark.set("y", fmt(y - 9)); mark.set("width", "14")
            elif mark.get("x1") == mark.get("x2"):
                mark.set("x1", fmt(x + 7)); mark.set("x2", fmt(x + 7)); mark.set("y1", fmt(y - 11)); mark.set("y2", fmt(y + 3))
            else:
                mark.set("x1", fmt(x)); mark.set("x2", fmt(x + 14)); mark.set("y1", fmt(y - 4)); mark.set("y2", fmt(y - 4))
            root.append(mark)
        t = ET.SubElement(root, "text", {"class": "lab", "x": fmt(x + (20 if mark is not None else 0)), "y": fmt(y)}); t.text = words; x += need + 16
    return y + 6 if entries else H


def stack(e, lines):
    if len(lines) > 1:
        e.text = None
        for i, l in enumerate(lines):
            s = ET.SubElement(e, "tspan", {"x": e.get("x"), **({"dy": "13"} if i else {})}); s.text = l


def narrow(svg):
    """The phone's drawing of one chart, or None if it has no grid."""
    root = ET.fromstring(svg.replace("viewbox=", "viewBox=").replace("&nbsp;", "\u00a0")); H = float(root.get("viewBox").split()[3])
    if "key" in root.get("class").split():
        H = key(root, H)
    elif any(e.get("class") == "grid" for e in root.iter("line")):
        H = plot(root, H)
    else:
        return None
    top = float(root.attrib.pop("top", 0)); root.set("viewBox", f"0 {fmt(top)} {W} {fmt(H - top)}"); root.set("class", root.get("class") + " on-phone")
    out = ET.tostring(root, encoding="unicode")
    out = re.sub(r'\bid="([^"]+)"', r'id="\1-p"', out); out = re.sub(r"url\(#([^)]+)\)", r"url(#\1-p)", out)
    return re.sub(r'aria-labelledby="([^"]+)"', lambda m: 'aria-labelledby="' + " ".join(x + "-p" for x in m[1].split()) + '"', out)


def phones(t):
    def fix(m):
        head = re.match(r"<svg[^>]*>", m[0])[0]; box = re.search(r'viewBox="[\d.-]+ [\d.-]+ ([\d.]+)', head, re.I)     # Quarto writes viewbox
        if not box or float(box[1]) <= 360 or "on-wide" in head or "on-phone" in head:
            return m[0]
        two = narrow(m[0])
        if two is None:
            print("no phone version of a wide drawing:", " ".join(re.sub(r"<[^>]+>", " ", m[0]).split())[:90]); return m[0]
        return re.sub(r'class="([^"]*)"', r'class="\1 on-wide"', m[0], count=1) + "\n" + two
    return re.sub(r'<svg class="(?:chart|key)\b[^>]*>.*?</svg>', fix, t, flags=re.S)


if __name__ == "__main__":                                       # a chart with known places: 100 units of plot become 296, the name goes under it
    a = ('<svg class="chart" viewbox="0 0 640 100" aria-labelledby="t"><title id="t">T</title><line class="grid" x1="40" x2="440" y1="80" y2="80"/>'
         '<text class="tick" x="40" y="96" text-anchor="middle">0</text><text class="tick" x="440" y="96" text-anchor="middle">4</text>'
         '<circle class="dot s1" cx="240" cy="50" r="4"/><line class="line s1" x1="448" x2="462" y1="50" y2="50"/><text class="lab" x="468" y="54">map</text></svg>')
    b = phones(a); r = ET.fromstring(b[b.index("\n"):])
    ok = [("two drawings", b.count("<svg") == 2), ("middle of the plot", num(r.find("circle"), "cx") == 188), ("the name is under the plot", num(r.findall("text")[-1], "y") > 100),
          ("ids are its own", r.get("aria-labelledby") == "t-p" == r.find("title").get("id")), ("a second pass changes nothing", phones(b) == b)]
    [print("PASS" if x else "FAIL", n) for n, x in ok]; raise SystemExit(not all(x for _, x in ok))
