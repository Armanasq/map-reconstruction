"""Plots that can be read on a laptop, on a phone and in both themes, from one ordinary matplotlib figure.

    figures.install()           in docs/_setup.py: every figure a page's cell shows goes through emit()
    figures.save(fig, "a/b")    in a lab's chart.py: writes a/b{,-dark,-narrow,-narrow-dark}.webp, returns the HTML

The figure is not drawn again. It is laid out twice (WIDE for the text column, NARROW for a phone, where the panels of a
row stand under each other), and each layout is saved with light and with dark ink on a transparent ground. One inch is
96 CSS pixels, so a font of 9 pt is 12 px on the screen: the width of the drawing is the width it is shown at.

    python docs/tools/figures.py    the smoke test: known sizes, colours and panel order on a few figures
"""
import html, re, sys, warnings
from pathlib import Path

WIDE, NARROW, PX = 828, 354, 96              # text column of a laptop, of a phone, and CSS pixels per inch
MIN_WIDE, MIN_NARROW = 8.6, 8.0              # smallest font in points: 11.5 px and 10.7 px
INK = dict(light=("#161616", "#ffffff"), dark=("#e4e2dd", "#161616"))
# the course's colours on the light and on the dark ground (assets/course.css: --s1, --s2, --s3)
DARK = {"#257de0": "#338ced", "#1f6fc9": "#338ced", "#f47230": "#e76624", "#d1551a": "#e76624", "#00b894": "#00a888",
        "#0a8f73": "#00a888", "#6a4ce2": "#9887ef", "#d23f40": "#eb6263", "#c93a78": "#e24d8b", "#e4e0d8": "#333333", "#d9d9d6": "#333333", "#4a4741": "#b9b5ac", "#636363": "#9d9a94"}


def night(c, ground=False):
    """The dark theme's colour for one RGBA colour: known pairs, greys turned over, dark hues lifted."""
    from matplotlib import colors
    import colorsys
    r, g, b, a = colors.to_rgba(c)
    if a == 0:
        return (r, g, b, a)
    known = DARK.get(colors.to_hex((r, g, b)))
    if known:
        return colors.to_rgba(known, a)
    if max(r, g, b) - min(r, g, b) < .06:                       # black -> ink, white -> ground, between them in order
        ink, bg = (colors.to_rgb(x) for x in INK["dark"]); t = (r + g + b) / 3
        return (*[i + (k - i) * t for i, k in zip(ink, bg)], a)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    return (*colorsys.hls_to_rgb(h, max(l, .58), min(s, .85)), a)


def _recolour(fig):
    """Dark ink on every artist whose colour is a style and not data. Returns the calls that undo it."""
    import numpy as np
    from matplotlib import collections, image, lines, patches, text
    undo = []

    def swap(o, name):
        old = getattr(o, "get_" + name)()
        if old is None or (isinstance(old, str) and old in ("none", "auto")):
            return
        put = getattr(o, "set_" + name); put(night(old)); undo.append((put, old))

    room = set()                                                # the walls and grid of a 3-D plot are drawn from settings of their own
    for ax in (a for a in fig.axes if a.name == "3d"):
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            room |= {id(axis.pane), id(axis.gridlines)}; grid, old, face, edge = axis._axinfo["grid"], axis._axinfo["grid"]["color"], axis.pane.get_facecolor(), axis.pane.get_edgecolor()
            undo += [(lambda c, g=grid: g.update(color=c), old), (axis.pane.set_facecolor, face), (axis.pane.set_edgecolor, edge)]
            grid["color"] = "#3a3f46"; axis.pane.set_facecolor("#1d2024"); axis.pane.set_edgecolor("#3a3f46")
            for bar in np.ravel(getattr(axis, "lines", None) or axis.line):
                room.add(id(bar)); undo.append((bar.set_color, bar.get_color())); bar.set_color(night(bar.get_color()))

    drawn = {id(q) for ax in fig.axes if ax.images for o in [*ax.lines, *ax.collections, *ax.patches, *ax.texts] for q in o.findobj()}
    found = [o for o in fig.findobj() if id(o) not in drawn | room]    # what lies on a picture was chosen for the picture
    for o in found + [o.arrow_patch for o in found if getattr(o, "arrow_patch", None)]:
        if isinstance(o, text.Text):
            swap(o, "color")
        elif isinstance(o, lines.Line2D):
            names = ("color", "markerfacecolor", "markeredgecolor"); old = [getattr(o, "get_" + n)() for n in names]
            for n, c in zip(names, old):                        # read all three first: a marker takes the line's colour
                if not (isinstance(c, str) and c in ("none", "auto")):
                    put = getattr(o, "set_" + n); put(night(c)); undo.append((put, c))
        elif isinstance(o, patches.Patch):
            face, edge = o.get_facecolor(), o.get_edgecolor(); old = o._original_facecolor, o._original_edgecolor   # as given: a colour read back has lost "no edge"
            o.set_facecolor(night(face)); o.set_edgecolor(night(edge) if edge[3] else "none")
            undo += [(o.set_facecolor, old[0]), (o.set_edgecolor, old[1])]
        elif isinstance(o, collections.Collection):
            given = o._original_facecolor, o._original_edgecolor; face, edge = o.get_facecolor(), o.get_edgecolor()      # read both first: an edge that follows its face
            follows = isinstance(given[1], str) and given[1] == "face"
            for put, was, c in ((o.set_facecolor, given[0], face), (o.set_edgecolor, given[1], edge)):
                if put == o.set_facecolor and o.get_array() is not None or put == o.set_edgecolor and follows:
                    continue                                    # coloured by a value through a colour map: data; or by its face, whatever that is
                if len(c) and len(np.unique(np.asarray(c), axis=0)) <= 12:      # more: the points' own colours
                    put([night(k) for k in c]); undo.append((put, was))         # put back as given: "face" read back is a colour
    return undo


def _free_bars(fig):
    """A colour bar that shares a small grid with its panel is tied to the panel instead, so that both can be moved."""
    for bar in fig.axes:
        s = bar.get_subplotspec()
        if hasattr(bar, "_colorbar") and s is not None:
            ax = bar._colorbar.mappable.axes; upright = bar._colorbar.orientation == "vertical"
            ax.set_subplotspec(ax.get_subplotspec().get_topmost_subplotspec()); bar._subplotspec = None
            bar._colorbar_info = dict(location="right" if upright else "bottom", parents=[ax], shrink=1.0, fraction=.15, pad=.03,
                                      anchor=(0, .5) if upright else (.5, 1), panchor=(1, .5) if upright else (.5, 0), aspect=20)
            if bar not in ax._colorbars:
                ax._colorbars.append(bar)


def _panels(fig):
    """The axes of each cell of the figure's grid, without colour bars; None if there is no single grid."""
    cells, grid = {}, None
    for ax in fig.axes:
        s = ax.get_subplotspec(); t = s and s.get_topmost_subplotspec()
        if not ax.get_visible() or hasattr(ax, "_colorbar"):
            continue
        if s is None:
            return None
        if grid is not None and t.get_gridspec() is not grid:
            return None
        grid = t.get_gridspec(); cells.setdefault((t.rowspan.start, t.colspan.start), (t, []))[1].append(ax)
    if grid is None:
        return None
    return grid, [cells[k] for k in sorted(cells)]


def _regrid(fig, grid, cells, cols, width):
    """Panels in reading order on a grid with fewer columns; what a shared axis had hidden is shown again."""
    from matplotlib.gridspec import GridSpec
    n = len(cells); rows = -(-n // cols); w = width / cols; H = []
    for spec, axes in cells:
        ax = axes[0]; b = ax.get_position(original=True); W, h = fig.get_size_inches()
        fixed = ax.get_aspect() != "auto" and ax.name != "3d"
        r = ax.name != "3d" and ax.get_box_aspect() or (abs(ax.get_ylim()[1] - ax.get_ylim()[0]) * ax.get_aspect() /
                                    max(abs(ax.get_xlim()[1] - ax.get_xlim()[0]), 1e-12) if fixed else b.height * h / (b.width * W))
        H.append(w * getattr(ax, "_phone_ratio", 0) if width < 600 / PX and hasattr(ax, "_phone_ratio") else w * ((.75 if ax._colorbars and width < 600 / PX else 1) * min(max(r, .3), 1.5) if fixed else min(max(r, .7), .85)))
    heights = [max(H[i * cols:(i + 1) * cols]) for i in range(rows)]
    new = GridSpec(rows, cols, figure=fig, height_ratios=heights)
    names = {}
    for (spec, axes) in cells:                                  # names that only the first panel of a row or the last row carried
        names.setdefault(("y", spec.rowspan.start), axes[0].get_ylabel() if spec.colspan.start == 0 else "")
        if spec.rowspan.stop == grid.nrows:
            names[("x", spec.colspan.start)] = axes[0].get_xlabel()
    for i, (spec, axes) in enumerate(cells):
        for ax in axes:
            ax.set_subplotspec(new[i // cols, i % cols])
        ax = axes[0]
        if len(ax.get_shared_y_axes().get_siblings(ax)) > 1 and i % cols == 0:
            ax.tick_params(labelleft=True)
            if not ax.get_ylabel():
                ax.set_ylabel(names.get(("y", spec.rowspan.start), ""))
        if len(ax.get_shared_x_axes().get_siblings(ax)) > 1 and (cols == 1 or i + cols >= n):
            ax.tick_params(labelbottom=True)
            if not ax.get_xlabel():
                ax.set_xlabel(names.get(("x", spec.colspan.start), ""))
    return sum(heights) + .55 * rows


def _wrap(t, room, r):
    """Break a line of text that is wider than its room (pixels) at spaces outside formulas."""
    s = t.get_text(); w = t.get_window_extent(r); w = max(w.width, w.height) if t.get_rotation() in (90, "vertical") else w.width
    if "\n" in s or w <= room or " " not in s:
        return
    n = max(int(len(s) * room / w), 8); out, line = [], ""
    for word in re.findall(r"(?:\$[^$]*\$|[^\s$])+", s):
        if line and len(line) + 1 + len(word) > n:
            out.append(line); line = word
        else:
            line = f"{line} {word}".strip()
    t.set_text("\n".join(out + [line]))


def _layout(fig, width, smallest):
    """Lay the figure out for `width` CSS pixels with no text under `smallest` points."""
    from matplotlib import text
    from matplotlib.layout_engine import ConstrainedLayoutEngine
    from matplotlib.transforms import ScaledTranslation
    fig.set_layout_engine("none")                                # an engine of the figure's own would run again when it is saved and cut names off
    w0, h0 = fig.get_size_inches(); w = width / PX; phone = width < 600; found = _panels(fig)
    new, high = min(w0, w), h0 * min(1, w / w0)
    if phone:
        new = w; high = min(h0 * w / w0, h0)
        if found and len(found[1]) == 1 and found[1][0][1][0].get_aspect() == "auto":
            high = max(high, w * .72)
    if found and len({s.colspan.start for s, _ in found[1]}) > 1:
        cols = len({s.colspan.start for s, _ in found[1]}); n = len(found[1])
        images = all(a[0].get_aspect() != "auto" for _, a in found[1])
        span = lambda lim: abs(lim[1] - lim[0])
        tall = images and all(span(a[0].get_ylim()) * float(a[0].get_aspect()) > 1.4 * span(a[0].get_xlim()) for _, a in found[1])
        want = (2 if images and (n > 4 or n > 1 and tall) else 1) if phone else (cols if cols <= 3 or images else 2)
        if want < cols:
            high = _regrid(fig, *found, want, new)
        elif w0 > w:
            high *= 1.12                                        # the letters did not shrink with the drawing
    fig.set_size_inches(new, high)
    for t in fig.findobj(text.Text):
        if t.get_fontsize() < smallest:
            t.set_fontsize(smallest)
        if phone and t.get_fontsize() > 10.5:
            t.set_fontsize(10.5)
    engine = ConstrainedLayoutEngine(w_pad=.05, h_pad=.06, hspace=.04, wspace=.03, compress=bool(found) and all(
        a.get_aspect() != "auto" and a.name != "3d" for _, c in found[1] for a in c))
    engine.execute(fig); fig.canvas.draw(); r = fig.canvas.get_renderer(); px = fig.dpi
    for ax in fig.axes:
        b = ax.get_window_extent(r)
        for t in (ax.title, ax._left_title, ax._right_title):
            _wrap(t, b.width, r)
        _wrap(ax.xaxis.label, max(b.width, .5 * new * px if phone else 0), r); _wrap(ax.yaxis.label, max(b.height, 1), r)
        L = ax.get_legend()
        if L and phone and not getattr(L, "_below", False):
            k = L.get_window_extent(r)
            if getattr(ax, "_key_below", False) or k.width > .62 * b.width or k.width * k.height > .3 * b.width * b.height:
                low = min([b.y0] + [t.get_window_extent(r).y0 for t in [ax.xaxis.label, *ax.get_xticklabels()] if t.get_text() and t.get_visible()])
                L.set_loc("upper left"); L._below = True; L.get_frame().set_alpha(0); L.get_frame().set_linewidth(0)
                L.set_bbox_to_anchor((0, 0), ax.transAxes + ScaledTranslation(0, (low - b.y0) / px - .02, fig.dpi_scale_trans))
    if fig._suptitle:
        _wrap(fig._suptitle, .95 * new * px, r)
    for ax in fig.axes:
        fig.canvas.draw(); _spread(ax, r, px)
    engine.execute(fig); fig.canvas.draw()
    for ax in fig.axes if phone else []:                        # numbers that touch: every second one stays
        for _ in range(2):
            ticks = [t.label1 for t in ax.xaxis.get_major_ticks() if t.label1.get_visible() and t.label1.get_text()]
            b = [t.get_window_extent(r) for t in ticks]
            if any(p.x1 + 3 > q.x0 > p.x0 for p, q in zip(b, b[1:])):
                for t in ticks[-2::-2]:
                    t.set_visible(False)
    engine.execute(fig); _fit_bars(fig)


def _fit_bars(fig):
    """A colour bar as long as its panel: a panel with a scale of its own (a map, a picture) is often smaller than its cell, and the bar filled the cell."""
    for bar in fig.axes:
        info = getattr(bar, "_colorbar_info", None) or {}; of = info.get("parents") or []
        if hasattr(bar, "_colorbar") and len(of) == 1 and of[0].get_aspect() != "auto" and of[0].name != "3d" and of[0].get_box_aspect() is None:
            of[0].apply_aspect(); p = of[0].get_position(); bar.apply_aspect(); now = bar.get_position()
            upright = bar._colorbar.orientation == "vertical"; long, room = (now.height, p.height) if upright else (now.width, p.width)
            if long > 1.02 * room:
                bar.set_box_aspect(None); bar.set_aspect("auto"); bar.set_position([now.x0, p.y0, now.width, p.height] if upright else [p.x0, now.y0, p.width, now.height])


def on_phone(ax, ratio=None, key_below=False):
    """What a crowded panel needs on a phone: its height as a share of its width, and its key under it."""
    if ratio:
        ax._phone_ratio = ratio
    ax._key_below = key_below


def label_ends(ax, gap=6):
    """Name every labelled line at its right end instead of in a legend; names that would touch are moved apart."""
    ax._ends = []
    for l in ax.lines:
        if not l.get_label().startswith("_"):
            x, y = l.get_xdata()[-1], l.get_ydata()[-1]
            ax._ends.append(ax.annotate(l.get_label(), (x, y), xytext=(gap, 0), textcoords="offset points", va="center", annotation_clip=False,
                                        arrowprops=dict(arrowstyle="-", lw=.8, color=l.get_color(), shrinkA=0, shrinkB=3)))


def _spread(ax, r, dpi):
    """End labels keep their order and get room for a line of text each."""
    ends = sorted(getattr(ax, "_ends", []), key=lambda t: ax.transData.transform(t.xy)[1])
    want = [ax.transData.transform(t.xy)[1] for t in ends]; got = []
    for t, y in zip(ends, want):
        h = t.get_fontsize() * dpi / 72 * 1.25 * (t.get_text().count("\n") + 1)
        got.append(y if not got else max(y, got[-1][0] + (got[-1][1] + h) / 2)); got[-1] = (got[-1], h)
    groups = []                                                 # names pushed off their line share the push
    for (y, h), w in zip(got, want):
        if groups and abs(y - w) > 1:
            groups[-1].append((y, w))
        else:
            groups.append([(y, w)])
    moved = [y - sum(a - b for a, b in g) / len(g) for g in groups for y, _ in g]
    for t, y, w in zip(ends, moved, want):
        t.set_position((12, (y - w) * 72 / dpi))


def complaints(fig, width, phone):
    """What a reader could not read: text outside the drawing, or two texts on each other. For the author, in the log."""
    from matplotlib import text
    fig.canvas.draw(); r = fig.canvas.get_renderer(); full = fig.bbox; seen, out = [], []
    for ax in fig.axes:
        if not ax.axison:
            continue
        for t in ax.findobj(text.Text):
            s = t.get_text().strip()
            if not s or not t.get_visible() or t.get_alpha() == 0:
                continue
            b = text.Text.get_window_extent(t, r)              # without the arrow of an annotation
            if t in ax.texts or t in (ax.title, ax.xaxis.label, ax.yaxis.label):
                if b.x0 < full.x0 - 2 or b.x1 > full.x1 + 2:
                    out.append(f"cut at the side: {s[:40]!r}")
                for s2, b2 in seen:
                    if b.x0 < b2.x1 - 1 and b2.x0 < b.x1 - 1 and b.y0 < b2.y1 - 1 and b2.y0 < b.y1 - 1:
                        out.append(f"{s[:30]!r} on {s2[:30]!r}")
                seen.append((s, b))
        ticks = [t.get_window_extent(r) for t in ax.get_xticklabels() if t.get_text() and t.get_visible() and full.x0 <= t.get_window_extent(r).x0 <= full.x1]
        if any(a.x1 > b.x0 + 1 for a, b in zip(ticks, ticks[1:]) if a.x0 < b.x0):
            out.append("tick labels of the horizontal axis touch")
    return [f"{'phone' if phone else 'laptop'}, {m}" for m in dict.fromkeys(out)]


def variants(fig):
    """Yields (suffix, bytes, width, height in CSS pixels), then the complaints as (None, list, 0, 0)."""
    import io
    fig.patch.set_alpha(0); bad = []; _free_bars(fig)
    for ax in fig.axes:
        ax.patch.set_alpha(0); ax.set_axisbelow(True)
        if ax.images:
            ax.grid(False)                                      # no lines across a picture
    # Photographs and dense point clouds are kept with a little loss; line drawings exactly.
    heavy = any(getattr(o, "get_array", lambda: None)() is not None and o.get_array().size > 20000 for ax in fig.axes for o in [*ax.images, *ax.collections])
    how = dict(quality=84, method=4) if heavy else dict(lossless=True, quality=60, method=4)
    for suffix, width, smallest in (("", WIDE, MIN_WIDE), ("-narrow", NARROW, MIN_NARROW)):
        _layout(fig, width, smallest); bad += complaints(fig, width, bool(suffix)); w, h = fig.get_size_inches()
        box = fig.get_tightbbox(fig.canvas.get_renderer()); y0, y1 = box.y0 - .04, box.y1 + .04
        from matplotlib.transforms import Bbox
        x0, x1 = min(0, box.x0 - .02), max(w, box.x1 + .02); trim = Bbox([[x0, y0], [x1, y1]])
        for theme in ("light", "dark"):
            undo = _recolour(fig) if theme == "dark" else []
            f = io.BytesIO(); fig.savefig(f, format="webp", dpi=2 * PX, bbox_inches=trim, transparent=True, pil_kwargs=how)
            for put, old in reversed(undo):
                put(old)
            yield suffix + ("-dark" if theme == "dark" else ""), f.getvalue(), round((x1 - x0) * PX), round((y1 - y0) * PX)
    yield None, bad, 0, 0


def save(fig, stem, src=None, alt=""):
    """Write the four pictures next to `stem` and return the HTML that shows the right one; src is the address of stem."""
    stem = Path(stem); stem.parent.mkdir(parents=True, exist_ok=True); src = src or stem.name; size = {}
    with warnings.catch_warnings(record=True) as told:          # a page turns warnings into errors; one from the layout is news for the author
        warnings.simplefilter("always"); found = list(variants(fig))
    for m in {str(m.message) for m in told}:
        print(f"figure {stem.name}: warning, {m}", file=sys.__stderr__)
    for suffix, data, w, h in found:
        if suffix is None:
            for m in data:
                print(f"figure {stem.name}: {m}", file=sys.__stderr__)
            continue
        Path(f"{stem}{suffix}.webp").write_bytes(data); size[suffix] = (w, h)
    alt = f' alt="{html.escape(alt)}"' if alt else ""; out = ""
    for theme, s in (("light", ""), ("dark", "-dark")):
        c = f"{theme}-content"; (w, h), (nw, nh) = size[s], size["-narrow" + s]
        out += (f'<a class="cn-full" href="{src}{s}.webp" title="Open at full size"><picture class="{c}">'
                f'<source media="(max-width: 44em)" srcset="{src}-narrow{s}.webp" width="{nw}" height="{nh}">'
                f'<img class="{c}" src="{src}{s}.webp" width="{w}" height="{h}" style="background: none" loading="lazy"{alt}></picture></a>\n')
    return out


_count = {}


def _options(cell):
    """The #| options of the page's cell with this code; Quarto takes them out before the code runs."""
    bare = lambda t: "\n".join(l.rstrip() for l in t.strip().split("\n") if not l.startswith("#|")).strip()
    for block in re.findall(r"^```\{python[^}]*\}\n(.*?)^```", Path(PAGE).read_text(encoding="utf-8"), re.S | re.M) if Path(PAGE).exists() else []:
        if bare(block) == bare(cell):
            return dict(re.findall(r'^#\|\s*([\w-]+):\s*"?(.*?)"?\s*$', block, re.M))
    return {}


def emit(fig):
    """The HTML of a figure shown by a cell. Name and text alternative come from the cell's own options."""
    from IPython import get_ipython
    cells = get_ipython().user_ns["In"]; opt = _options(cells[-1]); name = opt.get("label") or f"cell-{len(cells) - 1}"
    _count[name] = _count.get(name, 0) + 1; name += f"-{_count[name]}" if _count[name] > 1 else ""
    here = Path(PAGE); files = f"{here.stem}_files/figure-html"
    return save(fig, here.parent / files / name, f"{files}/{name}", opt.get("fig-alt", ""))


def install(page):
    """Figures shown by the cells of `page` (path of the .qmd) become the four pictures; nothing else changes."""
    global PAGE
    PAGE = page
    from IPython import get_ipython
    from matplotlib.figure import Figure
    import matplotlib_inline.backend_inline                                # noqa: F401  (sets its own formats when loaded)
    from matplotlib_inline.config import InlineBackend
    ip = get_ipython(); ip.run_line_magic("matplotlib", "inline")
    with warnings.catch_warnings():                             # traitlets warns about the backend's own code
        warnings.simplefilter("ignore"); InlineBackend.instance(parent=ip).figure_formats = set()
    ip.display_formatter.formatters["text/html"].for_type(Figure, emit)


def unchanged():
    """The light pictures, wide and phone, of a figure that was also drawn dark equal those of a twin that never was, and a second
    light picture equals the first: every kind of artist whose colour the dark theme changes."""
    import io
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image

    def draw():
        fig, ax = plt.subplots(2, 3, figsize=(8, 5)); x = np.arange(6.); a = ax.ravel()
        a[0].scatter(x, x, s=80, c="k"); a[0].scatter(x, x[::-1], s=80, c="#257de0", edgecolors="k"); a[0].scatter(x, x * 0, s=80, c=x)
        a[1].scatter(x, x, s=90, facecolors="none", edgecolors="#f47230"); a[1].plot(x, x, "o-", mfc="w", color="#00b894"); a[1].annotate("arrow", (1, 1), (3, 0), arrowprops=dict(arrowstyle="->"))
        a[2].hist(x, bins=3, alpha=.5); a[2].bar(x, x, width=.3, edgecolor="k"); a[2].fill_between(x, x, 1, alpha=.3, color="#6a4ce2")
        a[3].scatter(x, x, marker="x", c="k", label="a point"); a[3].legend(); a[3].text(1, 4, "boxed", bbox=dict(facecolor="w", edgecolor="k"))
        a[4].quiver(x, x, 1, 1, color="#4a4741"); a[4].errorbar(x, x, .5, fmt="o"); a[5].contourf(np.outer(x, x), cmap="viridis"); a[5].contour(np.outer(x, x), colors="k")
        return fig

    def light(fig):
        f = io.BytesIO(); fig.savefig(f, format="png", dpi=96); return np.asarray(Image.open(f))
    keep = _recolour; fig, twin = draw(), draw()
    try:
        both = {k: d for k, d, w, h in variants(fig)}; globals()["_recolour"] = lambda f: []; never = {k: d for k, d, w, h in variants(twin)}
    finally:
        globals()["_recolour"] = keep
    a = light(fig); [put(old) for put, old in reversed(_recolour(fig))]; same = np.array_equal(a, light(fig))
    plt.close(fig); plt.close(twin)
    return same and both[""] == never[""] and both["-narrow"] == never["-narrow"] and both["-dark"] != both[""]


def smoke():
    """Known answers: pixel widths, smallest letters, order of stacked panels, ink of both themes, colours put back."""
    import io, matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors, text
    from PIL import Image
    fig, ax = plt.subplots(1, 3, figsize=(12, 3), sharey=True)
    for i, a in enumerate(ax):
        a.plot([0, 1], [0, i], label="a"); a.axhline(.5, c="k"); a.set_title(str(i), fontsize=5); a.set_xlabel("x")
    ax[0].set_ylabel("y"); fig.colorbar(ax[2].scatter([0, 1], [0, 1], c=[0, 1]), ax=ax[2]); fig.tight_layout()
    line = ax[0].lines[0].get_color(); got = {k: (d, w) for k, d, w, h in variants(fig)}; ok = []
    size = {k: Image.open(io.BytesIO(d)).size[0] for k, (d, w) in got.items() if k is not None}
    ok.append(("drawn at twice the width shown", all(abs(size[k] - 2 * got[k][1]) <= 2 for k in size)))
    ok.append(("828 and 354 px", abs(got[""][1] - 828) <= 4 and abs(got["-narrow"][1] - 354) <= 4))
    y = [a.get_position().y0 for a in ax]
    ok.append(("panels under each other in reading order", y[0] > y[1] > y[2]))
    ok.append(("hidden numbers of a shared axis shown again", all(a.yaxis.get_tick_params()["labelleft"] for a in ax) and ax[2].get_ylabel() == "y"))
    ok.append(("no letters under 8 pt (10.7 px)", min(t.get_fontsize() for t in fig.findobj(text.Text)) >= MIN_NARROW))
    ok.append(("black becomes the dark theme's ink", colors.to_hex(night("k")) == INK["dark"][0]))
    ok.append(("colours put back after the dark drawing", ax[0].lines[0].get_color() == line and ax[0].lines[1].get_color() == "k"))
    im = Image.open(io.BytesIO(got["-dark"][0])).convert("RGBA"); px = im.getcolors(1 << 24)
    ok.append(("ground transparent, letters light in the dark drawing", im.getpixel((2, 2))[3] == 0 and max(px, key=lambda q: q[0] * (q[1][3] > 250 and q[1][:3] == (228, 226, 221)))[1][:3] == (228, 226, 221)))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), gridspec_kw=dict(width_ratios=[1.2, 1])); s = ax[0].scatter([0, 1], [0, 1], c=[0, 1]); ax[0].set(aspect="equal", xlim=(-1, 1), ylim=(-1, 1))
    bar = fig.colorbar(s, ax=ax[0], label="z (m)").ax; ax[1].plot([0, 1]); long = []
    for k, d, w, h in variants(fig):
        fig.canvas.draw(); long.append(bar.get_position().height / ax[0].get_position().height)
    ok.append(("a colour bar as long as its map, wide and phone", max(abs(q - 1) for q in long) < .03))
    ok.append(("the light drawing is the same before and after the dark ones, pixel for pixel", unchanged()))
    for name, good in ok:
        print("PASS" if good else "FAIL", name)
    return all(g for _, g in ok)


if __name__ == "__main__":
    sys.exit(not smoke())
