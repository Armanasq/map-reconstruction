"""What the small drawings of the section pages share: one look, four pictures (docs/tools/figures.py), one marked place in the page."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "docs/tools"))
import matplotlib; matplotlib.use("Agg")                                      # noqa: E402
import matplotlib.pyplot as plt                                               # noqa: E402
import figures                                                                # noqa: E402
from labs.ch01.chart import put                                               # noqa: E402
from recon3d.docpages import ChapterDoc                                       # noqa: E402

BLUE, ORANGE, VIOLET, GREEN, GREY, INK = "#1f6fc9", "#d1551a", "#6a4ce2", "#0a8f73", "#636363", "#161616"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#d9d9d6",
                     "axes.titlelocation": "left", "axes.titlesize": 10, "legend.frameon": False})


def plate(fig, chapter, name, alt):
    """Save the figure as docs/assets/chNN/name*.webp and show it between <!-- generated:name --> markers of its page."""
    n = f"ch{chapter[:2]}"; doc = ChapterDoc(chapter)
    html = figures.save(fig, ROOT / f"docs/assets/{n}/{name}", f"../assets/{n}/{name}", alt).rstrip()
    doc.write_text(put(doc.read_text(), name, html)); plt.close(fig); print("drawn", name)
