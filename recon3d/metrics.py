"""Reconstruction metrics between two point sets (Chapter 12).

  distances(a, b) -> for each point of a, the distance to the nearest point of b
  scores(d_acc, d_cmp, thresholds) -> accuracy, completeness, precision, recall and F-score per threshold, Chamfer
                                      and Hausdorff distances

Accuracy is the mean distance from the reconstruction to the reference, completeness the mean distance from the
reference to the reconstruction. Precision at tau is the share of reconstruction points nearer than tau to the
reference (strictly), recall the share of reference points nearer than tau to the reconstruction. These follow the
dataset's own evaluation code (oxspires_tools/eval.py); Chapter 12 checks that they agree with it.
"""
import numpy as np
from scipy.spatial import cKDTree


def distances(a, b):
    return cKDTree(b).query(a, workers=-1)[0]


def scores(d_acc, d_cmp, thresholds=(0.03, 0.05, 0.1, 0.2)):
    out = dict(accuracy=float(d_acc.mean()), completeness=float(d_cmp.mean()), chamfer=float((d_acc.mean() + d_cmp.mean()) / 2),
               hausdorff=float(max(d_acc.max(), d_cmp.max())), at={})
    for t in thresholds:
        p, r = float((d_acc < t).mean()), float((d_cmp < t).mean())
        out["at"][str(t)] = dict(precision=p, recall=r, f_score=0.0 if p + r == 0 else 2 * p * r / (p + r))
    return out
