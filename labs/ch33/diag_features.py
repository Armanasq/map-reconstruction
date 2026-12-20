"""Why does the full run's extraction log report up to 18,094 features for an image when max_num_features is 8,192?

    python -W error -m labs.ch33.diag_features

Rules, written before this script ran, on 5 images of cam0 spread over the walk:
 H1 (the cap is applied before orientations) with max_num_features 8,192 and the default max_num_orientations, some
    image keeps more than 8,192 features, and with max_num_orientations 1 none does. Supported if both hold.
 H2 (the option is not passed at all) the count with max_num_features 8,192 equals the count with 100,000 for every
    image. Supported if so.
Result: both refuted. Counts (cap 8,192 / cap 8,192 with one orientation / cap 100,000) were 12,041 / 10,179 /
20,545, 10,647 / 9,025 / 17,384, 11,961 / 9,962 / 11,961, 10,426 / 8,865 / 16,802 and 13,548 / 11,365 / 23,257. The
setting reaches the extractor and lowers the count, but does not hold it at 8,192 even with one orientation per
keypoint. How COLMAP applies the limit was not tested further; the lab's numbers are those of this setting.
"""
import numpy as np
import pycolmap
from labs.ch32.mvg import Images


def count(g, mx, mo=None):
    o = pycolmap.FeatureExtractionOptions(); o.sift.max_num_features = mx
    if mo is not None:
        o.sift.max_num_orientations = mo
    kp, _ = pycolmap.FeatureExtractor.create(o, pycolmap.Device.cpu).extract_from_uint8_array(g)
    return len(kp)


img = Images(); rows = []
for t in np.linspace(img.t[0][0] + 30, img.t[0][-1] - 30, 5):
    g = (img.gray(0, img.nearest(0, t)) * 255).astype(np.uint8) if img.gray(0, 0).dtype != np.uint8 else img.gray(0, img.nearest(0, t))
    rows.append((count(g, 8192), count(g, 8192, 1), count(g, 100000)))
print("default orientations / one orientation / cap 100000:", rows, "default max_num_orientations",
      pycolmap.FeatureExtractionOptions().sift.max_num_orientations)
print("H1 supported:", any(a > 8192 for a, _, _ in rows) and all(b <= 8192 for _, b, _ in rows))
print("H2 supported:", all(a == c for a, _, c in rows))
