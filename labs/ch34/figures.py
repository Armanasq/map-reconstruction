"""Figure for Chapter 34: one reference image, its plane-sweep depth map and score, from the code of mvs.py.

    python -W error -m labs.ch34.figures INDEX OUT_PNG
"""
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from labs.ch35 import nvs
from labs.ch34 import mvs as V


def main(i, out):
    fr = nvs.frames(); sim, _ = nvs.to_survey(fr); stack, poses, Ks, hw = V.load(fr, sim); nb = V.neighbours(poses)
    Kt = torch.tensor(Ks, dtype=torch.float32, device=V.DEV); hwt = torch.tensor(hw, dtype=torch.float32, device=V.DEV)
    Rs, ts = zip(*[V.rel_pose(poses[i], poses[j]) for j in nb[i]]); h, w = hw[i]
    z, s = V.sweep(stack[i, :h, :w], Kt[i], stack[list(nb[i])], Kt[list(nb[i])], torch.stack(Rs), torch.stack(ts), hwt[list(nb[i])])
    z, s = z.cpu().numpy(), s.cpu().numpy(); g = stack[i, :h, :w].cpu().numpy()
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.2))
    ax[0].imshow(g, cmap="gray"); ax[0].set_title("reference image")
    im = ax[1].imshow(np.where(s >= V.KEEP, z, np.nan), cmap="viridis", vmin=1, vmax=40); ax[1].set_title(f"depth (m), score >= {V.KEEP}")
    fig.colorbar(im, ax=ax[1], fraction=0.03)
    im = ax[2].imshow(s, cmap="magma", vmin=-0.2, vmax=1); ax[2].set_title("best ZNCC score"); fig.colorbar(im, ax=ax[2], fraction=0.03)
    for a in ax:
        a.axis("off")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"image {i}: {fr[i]['path'].split('/')[-1]}, neighbours {list(map(int, nb[i]))}, kept {np.mean(s >= V.KEEP):.3f}")


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
