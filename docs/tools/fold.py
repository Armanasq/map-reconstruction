"""Printed tables on a phone. A table wider than the screen is cut at gaps that are empty in all its rows, the headings
included, and each piece keeps its characters where they were printed: a number stays under its own name. Under a heading,
the first column is repeated before each piece; without one, each row goes on below itself, set in. A table with headings
and no such gap is left as it is. The text of the page is not touched, nav.py puts the folded copy next to it."""
import re

WIDTH = 44                                      # characters of a printed line on a screen of 360 px
RULE = re.compile(r"[\s\-=\u2500-\u257f+|]+$")


def has_number(s):
    return bool(re.search(r"\d|\b(?:nan|inf)\b", s))


def heading_rows(rows):
    """How many rows at the top name the columns: what they say is built otherwise than the rows below, which are built alike."""
    def names(s):
        parts = re.split(r" {2,}", s.strip())
        return len(parts) > 1 and sum(bool(re.match(r"[-+]?\d[\d.,e+-]*( ?\S{1,3})?$", c)) for c in parts) * 2 < len(parts)
    def built(s):
        return re.sub(r"[-+]?\d[\d.,]*(e[-+]?\d+)?|\b(nan|inf)\b", "0", " ".join(s.split()))
    many = lambda s: len(re.findall(r"\d[\d.,]*", s)); n = 0
    while n < min(3, len(rows) - 1) and names(rows[n]) and not re.search(r"\d\.\d|^\s*[^ ]+( [^ ]+)*:  |[\[\]]", rows[n]) and not any(built(rows[n]) == built(r) for r in rows[n + 1:]):
        n += 1
    below = sorted(map(many, rows[n:]))
    return n if n and below[len(below) // 2] > max(1, *map(many, rows[:n])) - (len(below) > 2) else 0


def gaps(rows, least):
    """The runs of columns that are empty in every row, at least so wide."""
    size = max(map(len, rows)); empty = [all(c >= len(r) or r[c] == " " for r in rows) for c in range(size)]
    first = min(len(r) - len(r.lstrip()) for r in rows); out, c = [], first
    while c < size:
        if empty[c]:
            e = c
            while e < size and empty[e]:
                e += 1
            if e - c >= least and e < size:
                out.append((c, e))
            c = e
        else:
            c += 1
    return first, out, size


def cells(rows, room):
    """Columns as (start, end). Gaps of two spaces divide them; one that is still too wide is divided at single spaces."""
    first, wide, size = gaps(rows, 2); edge = [first] + [x for g in wide for x in g] + [size]; cols = list(zip(edge[::2], edge[1::2])); out = []
    for a, b in cols:
        part = [r[a:b].ljust(b - a) for r in rows]; _, fine, w = gaps(part, 1); start = 0
        while w - start > room:
            fit = [g for g in fine if start < g[0] <= start + room]
            if not fit:
                return None
            unit = lambda g: sum(bool(re.search(r"\d$", r[:g[0]].rstrip()) and re.match(r"[^\W\d]|[%\u00b0]", r[g[1]:].lstrip())) for r in part) * 2 > len(part)
            stop = [g for g in fit if g[0] - start > .4 * room and all(r[:g[0]].rstrip()[-1:] in ",;:" for r in part if r[g[0]:].strip())]
            g = (stop or [g for g in fit if not unit(g)] or fit)[-1]; out.append((a + start, a + g[0])); start = g[1]
        out.append((a + start, b))
    return out


def broken(s, room):
    """Words set in lines of at most `room` characters."""
    out = [""]
    for w in s.split():
        if out[-1] and len(out[-1]) + 1 + len(w) > room:
            out.append(w)
        else:
            out[-1] = (out[-1] + " " + w).strip()
    return out


def under_heading(rows, n, width):
    """The columns that tell the rows apart stand before every piece. None if a cut would part a name from its numbers."""
    size = max(map(len, rows)); rows = [r.ljust(size) for r in rows]; first, cut, _ = gaps(rows, 2)
    for a, b in reversed([g for g in cut if g[1] - g[0] > 2]):                    # what is empty in all rows needs no more than two spaces
        rows = [r[:a] + r[b - 2:] for r in rows]
    size = len(rows[0]); first, cut, _ = gaps(rows, 1)
    unit = lambda g: any(re.search(r"\d$", r[:g[0]]) and re.match(r"[^\W\d]|[%\u00b0]", r[g[1]:]) for r in rows[n:])
    cut = [g for g in cut if g[1] - g[0] > 1 or not unit(g) and all(not r[max(0, g[0] - 1):g[1] + 1].strip() or r[g[0] - 1] == " " or r[g[1]] == " " for r in rows[:n])]
    def named(g, least):
        """The columns on both sides of the gap, up to the next gap of this width, stand under a heading of their own."""
        near = gaps(rows[n:], least)[1]; left = max([e for s, e in near if e <= g[0]], default=first); right = min([s for s, e in near if s >= g[1]], default=size)
        return any(r[left:g[0]].strip() for r in rows[:n]) and any(r[g[1]:right].strip() for r in rows[:n])
    wide = [g for g in cut if g[1] - g[0] > 1]; starts = {g for g in cut if g[1] - first <= .65 * width}                          # the first column often has no name
    cut = [g for g in cut if [g] == wide[:1] or named(g, 2 if g in wide else 1) or g in wide and g in starts and not any(r[:g[0]].strip() for r in rows[:n])]
    keys = [g for g in cut if g[1] - first <= .65 * width and (g[1] - g[0] > 1 or all(re.match(r"[-+\[\d]", r[g[1]:]) for r in rows[n:]))]
    if not keys:
        return None
    key = next((g for g in keys if len({r[:g[0]] for r in rows[n:]}) == len(rows) - n and g[1] - first <= .55 * width), keys[0]); room = width - (key[0] - first) - 2
    def alone(a, b, limit):
        """Too wide only by its heading, and each heading row says one thing there: that may go on two lines."""
        return max(len(r[a:b].rstrip()) for r in rows[n:]) <= limit and all(len(re.split(r" {2,}", r[a:b].strip())) == 1 for r in rows[:n])
    def pieces(limit):
        out, start = [], key[1]
        while size - start > limit:
            fit = [g for g in cut if start < g[0] <= start + limit]; g = fit[-1] if fit else next((g for g in cut if g[0] > start), (size, size))
            if not fit and not (limit == room and alone(start, g[0], limit)):
                return None
            out.append((start, g[0])); start = g[1]
        return out + [(start, size)] * (start < size)
    few = pieces(room)
    if few is None:
        return None
    even = next(p for p in map(pieces, range(1, room + 1)) if p and len(p) == len(few)); out = []
    for a, b in even:
        out += [""] if out else []
        if b - a > room:
            for r in rows[:n]:
                for name, words in zip([r[first:key[0]]] + [""] * width, broken(r[a:b], room)):
                    out.append((name.ljust(key[0] - first) + "  " + words).rstrip())
            out += [(r[first:key[0]] + "  " + r[a:b]).rstrip() for r in rows[n:] if r[a:b].strip() or a == key[1]]
            continue
        if not any(r[a:b].strip() for r in rows[:n]):
            return None                                                                # numbers without a name
        out += [(r[first:key[0]] + "  " + r[a:b]).rstrip() for r in rows if r[a:b].strip() or a == key[1]]
    return out


def below_itself(body, cols, width):
    size = [max(len(r[c]) for r in body) for c in range(len(cols))]; groups, line = [], 0
    for c in range(len(cols)):
        if not groups or line + 2 + size[c] > width - (4 if len(groups) > 1 else 0):
            groups.append([]); line = -2
        groups[-1].append(c); line += 2 + size[c]
        if size[c] > width - (4 if len(groups) > 1 else 0):
            return None
    return [("    " if i else "") + "  ".join(r[c].ljust(size[c]) for c in g).rstrip() for r in body for i, g in enumerate(groups) if any(r[c].strip() for c in g)]


def one(rows, width):
    body = [r for r in rows if not RULE.match(r)]
    if not body or max(map(len, rows)) <= width:
        return rows
    n = heading_rows(body)
    if n:
        return under_heading(body, n, width)
    cols = cells(body, width - 4)
    return below_itself([[r[a:b].rstrip() for a, b in cols] for r in body], cols, width) if cols and len(cols) > 1 else None


def by_words(row, width):
    """The last resort: a row whose columns fit nothing goes on in a second line, at a gap or after a comma if there is one."""
    out, left, room = [], row.rstrip(), width
    while len(left) > room:
        at = [m.start() for m in re.finditer(r" +", left[:room + 1]) if left[:m.start()].strip()]
        if not at:                                                                          # a path is divided at its strokes
            at = [m.end() for m in re.finditer("/", left[:room])]
            if not at:
                return None
        good = [c for c in at if c > .4 * room and (left[c:c + 2] == "  " or left[c - 1] in ",;:")]; c = (good or at)[-1]
        out.append(left[:c].rstrip()); left = left[c:].strip(); room = width - 4
    return [("    " if i else "") + l for i, l in enumerate(out + [left])]


def fold(rows, width=WIDTH):
    """The rows of one printed table as lines of at most `width` characters, or None if it cannot be cut without doubt."""
    rows = [r.rstrip() for r in rows]; done = one(rows, width)
    if done is not None:
        return done
    for i in [i for i in range(1, len(rows) - 1) if heading_rows(rows[i:]) and not heading_rows(rows[i - 1:]) and not RULE.match(rows[i])]:      # a second table right below the first
        top, rest = fold(rows[:i], width), fold(rows[i:], width)
        if top is not None and rest is not None:
            return top + [""] + rest
    if heading_rows([r for r in rows if not RULE.match(r)]):
        return None
    for i in range(len(rows) - 1, 1, -1):
        top = one(rows[:i], width)
        if top is not None:
            rest = fold(rows[i:], width); return None if rest is None else top + rest
    if any(len(re.findall(r"[^\W\d_]{3,}", r)) < 3 and not re.search(r"/\S{4,}|\w/$", r) or re.match(r"\s*\[", r) for r in rows):               # numbers under each other are no sentences
        return None
    out = [by_words(r, width) for r in rows]
    return None if None in out else sum(out, [])
