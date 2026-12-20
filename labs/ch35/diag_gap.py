"""Cause test for the gap between the field's training fit and its test images (labs/ch35/nerf.py, full run): the last
training steps reached about 24 dB on their ray batches, the 69 in-sequence test images 18.23 dB.

    python -W error -m labs.ch35.diag_gap RUN_DIR OUT_JSON          (RUN_DIR holds field.pt of the full run)

Rules, written before this script ran (12 images each, the first of every 6th in the lists):
 H1 (evaluation path) rendering training images whole, with their own appearance codes, gives at least 23 dB. If
    not, the image rendering path differs from the training path and the test numbers are not trustworthy.
 H2 (appearance) for training images, the mean code instead of their own loses more than 2 dB, and for the
    in-sequence test images the code of the nearest training image in time from the same camera gains more than
    2 dB over the mean code. Supported only if both hold.
 H3 (view interpolation) if H1 holds and H2 does not, the field fits its training views and fails between them;
    reported as the remaining explanation, without a test of its own here.
Result (runs/ch35/diag_gap.json): H1 holds (training images rendered whole: 24.09 dB with their own codes). H2 not
supported: the mean code costs training images 1.57 dB (below the 2 dB of the rule), while the nearest training
image's code gains the test images 2.24 dB (18.26 to 20.50 dB). H3 is left: the field fits its training views and
loses about 6 dB between them, of which a different appearance code recovers about 2 dB.
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
from labs.ch35 import nvs
from labs.ch35.nerf import Field, Rays, render_image, DEV


def score(field, R, codes, rng):
    out = []
    for k in range(len(R.fr)):
        c, _, _ = render_image(field, R, k, codes[k:k + 1], rng); h, w = int(R.hw[k, 0]), int(R.hw[k, 1])
        out.append(nvs.psnr(c.clamp(0, 1).cpu().numpy(), R.img[k, :h, :w].float().cpu().numpy() / 255))
    return float(np.mean(out))


def main(run, out):
    fr = nvs.frames(); sp = nvs.split(fr); tr = sp["train"]
    C = np.array([f["c2w"][:3, 3] for f in tr]); norm = (C.mean(0), float(np.abs(C - C.mean(0)).max()))
    field = Field(len(tr)).to(DEV); field.load_state_dict(torch.load(Path(run) / "field.pt", map_location=DEV)); field.eval()
    rng = torch.Generator(device=DEV); rng.manual_seed(35); A = field.app.weight.detach(); mean = A.mean(0, keepdim=True)
    ti = list(range(0, len(tr), 6))[:12]; Rt = Rays([tr[i] for i in ti], norm)
    own, tmean = score(field, Rt, A[ti], rng), score(field, Rt, mean.repeat(len(ti), 1), rng)
    te = sp["in_seq"][::6][:12]; Re = Rays(te, norm)
    near = [min((i for i, f in enumerate(tr) if f["cam"] == g["cam"]), key=lambda i: abs(tr[i]["t"] - g["t"])) for g in te]
    emean, enear = score(field, Re, mean.repeat(len(te), 1), rng), score(field, Re, A[near], rng)
    r = dict(train_own=own, train_mean=tmean, test_mean=emean, test_nearest_code=enear)
    r["H1_holds"] = bool(own >= 23); r["H2_supported"] = bool(own - tmean > 2 and enear - emean > 2)
    print(r); Path(out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
