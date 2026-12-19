"""Figure 27.1: success rate against the size of the initial error, per method, at the smallest and largest separation.

    python labs/ch27/chart.py REGISTER_JSON

Writes docs/assets/ch27/basins.webp and basins-dark.webp, and the data of the interactive version of the figure,
docs/27-point-cloud-registration/data/basins.json (every separation, not only the two drawn). Colours: the course's three validated categorical slots in
fixed order, then the secondary ink; every method also has its own marker shape. The dotted line is the 0.9 rate that
defines a basin.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.ch01.chart import themed                                           # noqa: E402

NAMES = dict(p2l="point-to-plane", gicp="generalised ICP", p2p="point-to-point", ndt="NDT")


def main(src):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = json.loads(Path(src).read_text())["basins"]
    for T, out, rc in themed(ROOT / "docs/assets/ch27/basins.webp"):
        with plt.rc_context(rc):
            fig, ax = plt.subplots(2, 2, figsize=(11, 6.4), dpi=150, sharey=True)
            for row, (kind, unit) in enumerate((("t", "m"), ("r", "°"))):
                for col, k in enumerate((1, 20)):
                    a = ax[row, col]
                    for (m, lab), c, mk in zip(NAMES.items(), (T["s1"], T["s2"], T["s3"], T["ink2"]), "osD^"):
                        rates = r[f"{m}|{k}|{kind}"]["rates"]
                        a.plot(range(len(rates)), [x[1] for x in rates], "-", marker=mk, color=c, lw=2, ms=5, mec=T["bg"], mew=1, label=lab)
                    a.axhline(0.9, color=T["muted"], lw=1, ls=":")
                    a.set_xticks(range(len(rates))); a.set_xticklabels([f"{x[0]:g}" for x in rates])
                    a.set_xlabel(f"initial {'translation' if kind == 't' else 'rotation'} error ({unit})")
                    a.set_title(f"sweeps {k} apart ({'0.12' if k == 1 else '2.4'} m of travel)", fontsize=10, loc="left")
                    a.grid(color=T["rule"], lw=0.8); a.set_axisbelow(True); a.set_ylim(-0.03, 1.03)
                    for sp in ("top", "right"):
                        a.spines[sp].set_visible(False)
                ax[row, 0].set_ylabel("share returning to own optimum")
            ax[1, 0].legend(frameon=False, fontsize=8, loc="lower left")
            fig.tight_layout(); fig.savefig(out, format="webp", pil_kwargs=dict(quality=85)); plt.close(fig)
    rows = [dict(method=NAMES[m], sep=int(k), kind="translation" if kind == "t" else "rotation", step=i, level=lev, rate=round(rate, 4), n=n)
            for key, v in r.items() for m, k, kind in [key.split("|")] for i, (lev, rate, n) in enumerate(v["rates"])]
    out = ROOT / "docs/27-point-cloud-registration/data/basins.json"; out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, separators=(",", ":")))
    print("wrote docs/assets/ch27/basins.webp and", out.relative_to(ROOT), len(rows), "rows")


if __name__ == "__main__":
    main(sys.argv[1])
