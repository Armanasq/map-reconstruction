"""The data of the interactive figure in Section 27.6: success rate against the size of the initial error, per method and separation.

    python labs/ch27/chart.py REGISTER_JSON     # writes docs/27-point-cloud-registration/data/basins.json
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAMES = dict(p2l="point-to-plane", gicp="generalised ICP", p2p="point-to-point", ndt="NDT")


def main(src):
    r = json.loads(Path(src).read_text())["basins"]
    rows = [dict(method=NAMES[m], sep=int(k), kind="translation" if kind == "t" else "rotation", step=i, level=lev, rate=round(rate, 4), n=n)
            for key, v in r.items() for m, k, kind in [key.split("|")] for i, (lev, rate, n) in enumerate(v["rates"])]
    out = ROOT / "docs/27-point-cloud-registration/data/basins.json"; out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, separators=(",", ":")))
    print("wrote", out.relative_to(ROOT), len(rows), "rows")


if __name__ == "__main__":
    main(sys.argv[1])
