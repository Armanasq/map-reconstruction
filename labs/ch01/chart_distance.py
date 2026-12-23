"""Figure 1.1, bottom: the fused cells coloured by their distance to the survey, through the camera of the two pictures above it.

    python -m labs.ch01.chart_distance RUN_DIR

RUN_DIR is the output of build_data (accum.npz, stats.json) and fig_data site (fig/site.json). Evaluation only.
Every cell is drawn as its 5 cm square, the nearest one in front; the colours are those of Figure 1.5,
in the reverse order for the dark ground, so that the far cells stand out on both. The colour key goes into the page.
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap
from labs.ch01.chart import DOC, SEQ_BLUE, put
from labs.plate import ROOT

run = Path(sys.argv[1]); spec = json.loads((run / "fig/site.json").read_text()); cam = spec["camera"]; W, H = 1656, 1035; SS = 2
with np.load(run / "accum.npz") as z:
    x, d = z["xyz"], z["dist"]
assert abs((d <= .05).mean() - json.loads((run / "stats.json").read_text())["accum_dist_to_tls"]["share_le_5cm"]) < 1e-9
m = np.all((x[:, :2] >= spec["crop_lo"][:2]) & (x[:, :2] <= spec["crop_hi"][:2]), 1) & (x[:, 2] < spec["ground"] + 45); x, d = x[m], d[m]
assert len(x) == spec["n_fused"]                                               # the same cells as the picture above
loc, target = np.array(cam["loc"]), np.array(cam["target"]); f = target - loc; f /= np.linalg.norm(f)
r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r); u = np.cross(r, f); fx = cam["lens"] / 36 * W * SS
q = x - loc.astype(np.float32); z = q @ f.astype(np.float32); px = W * SS / 2 + fx * (q @ r) / z; py = H * SS / 2 - fx * (q @ u) / z
size = max(int(np.ceil(fx * .05 / np.median(z))), 1) + 1; print("pixels per cell", fx * .05 / np.median(z), "drawn", size)
depth = np.full((H * SS, W * SS), np.inf, np.float32); val = np.zeros((H * SS, W * SS), np.float32)
order = np.argsort(-z); px, py, d, z = px[order], py[order], d[order], z[order]        # far to near: the nearest cell is written last
for a in range(size):
    for b in range(size):
        i, j = np.floor(py).astype(int) + a - size // 2, np.floor(px).astype(int) + b - size // 2
        ok = (i >= 0) & (i < H * SS) & (j >= 0) & (j < W * SS); i, j, zz, dd = i[ok], j[ok], z[ok], d[ok]
        near = np.full_like(depth, np.inf); v = np.zeros_like(val); near[i, j] = zz; v[i, j] = dd
        take = near < depth; depth[take] = near[take]; val[take] = v[take]
seen = np.isfinite(depth); small = lambda a: a.reshape(H, SS, W, SS, -1).mean((1, 3)); alpha = small(seen.astype(float)); html = []
ALT = "The same view, every cell coloured by its distance to the survey. Lawns and paths are mostly under 10 cm; cells of 20 cm or more form the edges of the map, patches behind the arches and bands along the path."
for theme, ramp in (("light", SEQ_BLUE), ("dark", SEQ_BLUE[::-1])):
    cmap = LinearSegmentedColormap.from_list("d", ramp); rgb = small(cmap(np.clip(val / .20, 0, 1))[..., :3] * seen[..., None]) / np.maximum(alpha, 1e-6)
    out = ROOT / f"docs/assets/ch01/fig1-1-distance-{theme}.webp"
    Image.fromarray((np.dstack([rgb, alpha]) * 255 + .5).astype(np.uint8), "RGBA").save(out, quality=60, alpha_quality=60, method=6); print(out.name, out.stat().st_size // 1024, "KB")
    html.append(f'<img src="../assets/ch01/{out.name}" class="{theme}-content" width="{W}" height="{H}" loading="lazy" alt="{ALT}">')
for theme, ramp in (("light", SEQ_BLUE), ("dark", SEQ_BLUE[::-1])):
    stops = "".join(f'<stop offset="{i / 10}" stop-color="{c}"/>' for i, c in enumerate(ramp))
    ticks = "".join(f'<line class="grid" x1="{20 + 15 * v}" x2="{20 + 15 * v}" y1="30" y2="34"/><text class="tick" x="{20 + 15 * v}" y="47" text-anchor="middle">{v}{"+" if v == 20 else ""}</text>' for v in (0, 5, 10, 15, 20))
    html.append(f'<svg class="key {theme}-content" viewBox="0 0 450 56" role="img" aria-label="Colour key: distance to the survey from 0 cm to 20 cm or more."><defs><linearGradient id="dist-{theme}">{stops}</linearGradient></defs>'
                f'<rect x="20" y="16" width="300" height="12" fill="url(#dist-{theme})"/>{ticks}<text class="tick" x="334" y="26">cm to the survey</text></svg>')
DOC.write_text(put(DOC.read_text(), "distance", "\n".join(html)))
print(f"of the cells in front, {(val[seen] <= .05).mean():.3f} of the drawn area within 5 cm")
