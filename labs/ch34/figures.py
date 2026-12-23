"""Figure for Chapter 34: one reference image, its plane-sweep depth map and score, from the code of mvs.py.

    python -W error -m labs.ch34.figures INDEX STEM [--cpu]

Writes STEM{,-dark,-narrow,-narrow-dark}.webp and prints the HTML of the page (docs/tools/figures.py). Only the image and
its neighbours are loaded. --cpu runs the sweep without a graphics card (minutes instead of a second).
Known answer: the share of kept pixels is the one the full run logged for this image (300: 0.78).
"""
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from labs.ch35 import nvs
from labs.ch34 import mvs as V

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs/tools"))
import figures  # noqa: E402

ALT = ("Three panels: a grey image of the quad, a depth map in colour, nearly full on the facades and the lawn and scattered on the path, "
       "and a score image that is bright on the facades, darker on the path and lowest in the sky.")


def poses_of(fr, sim):
    """camera_from_world of every image, as V.load computes them, without reading the images."""
    s, Rm, t = sim; out = []
    for f in fr:
        Rw = Rm @ f["c2w"][:3, :3]; T = np.eye(4); T[:3, :3] = Rw.T; T[:3, 3] = -Rw.T @ (s * Rm @ f["c2w"][:3, 3] + t); out.append(T)
    return np.array(out)


def main(i, stem):
    fr = nvs.frames(); sim, _ = nvs.to_survey(fr); nb = V.neighbours(poses_of(fr, sim))[i]
    stack, poses, Ks, hw = V.load([fr[i]] + [fr[j] for j in nb], sim)                    # the reference first
    Kt = torch.tensor(Ks, dtype=torch.float32, device=V.DEV); hwt = torch.tensor(hw, dtype=torch.float32, device=V.DEV)
    Rs, ts = zip(*[V.rel_pose(poses[0], p) for p in poses[1:]]); h, w = hw[0]
    z, s = V.sweep(stack[0, :h, :w], Kt[0], stack[1:], Kt[1:], torch.stack(Rs), torch.stack(ts), hwt[1:])
    z, s = z.cpu().numpy(), s.cpu().numpy(); g = stack[0, :h, :w].cpu().numpy()
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
    shown = (ax[0].imshow(g, cmap="gray", vmin=0, vmax=1),
             ax[1].imshow(np.where(s >= V.KEEP, z, np.nan), cmap="viridis", vmin=2, vmax=30, norm="log"),
             ax[2].imshow(s, cmap="magma", vmin=0, vmax=1))
    for a, im, name in zip(ax, shown, ("image", "depth (m)", "best score")):
        a.set_title(name); a.axis("off"); bar = fig.colorbar(im, ax=a, location="bottom")   # a bar under each, so that the panels stay equal
        if name == "depth (m)":
            bar.set_ticks([2, 5, 10, 30], labels=["2", "5", "10", "30"]); bar.minorticks_off()
        else:
            bar.set_ticks([0, .5, 1])
    print(figures.save(fig, stem, "../assets/ch34/" + Path(stem).name, ALT))
    print(f"image {i}: {Path(fr[i]['path']).name}, neighbours {list(map(int, nb))}, kept {np.mean(s >= V.KEEP):.3f}", file=sys.stderr)


if __name__ == "__main__":
    if "--cpu" in sys.argv:
        V.DEV = "cpu"
    main(int(sys.argv[1]), sys.argv[2])
