TITLE = "Build bench: average a wall in seven steps"
INTRO = "One row of voxels, one wall, and a sensor that errs by a few centimetres. You write what every dense mapping system does in each voxel, and find the wall between two voxels."
FILE = "recon3d/tsdf.py"
SETUP = '''import numpy as np
def plot(*rows):
    return dict(layers=[dict(xy=[[round(float(a), 4), round(float(b), 4)] for a, b in xy], name=name, colour=colour, line=True) for xy, name, colour in rows], x='depth (m)', y='signed distance (m)')
zero = [[0.0, 0.0], [1.0, 0.0]]
'''
A1 = '''"""Signed distances, their average, and the surface in it. Begun in Chapter 18. Metres."""
import numpy as np


def ramp(depth, reading, trunc):
    """The signed distance a reading gives to voxels at `depth` along the beam.

    Positive in front of the surface, NaN where the reading says nothing.
    """
    d = reading - depth
    capped = np.minimum(d, trunc)
    return np.where(d < -trunc, np.nan, capped)
'''
A2 = A1 + '''

def add(D, W, d, w=1.0):
    """Take one more ramp d of weight w into the running mean D with total weight W."""
    seen = ~np.isnan(d)
    total = W[seen] * D[seen] + w * d[seen]
    D[seen] = total / (W[seen] + w)
    W[seen] += w
'''
A3 = A2 + '''

def crossing(depth, D, W):
    """Where D falls through zero between two neighbouring voxels, one depth per surface.

    Both neighbours must have been seen, that is, have W above zero.
    """
    a, b = D[:-1], D[1:]
    both = (W[:-1] > 0) & (W[1:] > 0)
    i = np.flatnonzero(both & (a > 0) & (b <= 0))
    share = D[i] / (D[i] - D[i + 1])
    return depth[i] + (depth[i + 1] - depth[i]) * share
'''
STEPS = [
 dict(title="Twenty voxels in a row", say="<p>The beam runs along a row of 20 voxels, each 5 cm wide, starting at the sensor. A voxel is represented by its <em>centre</em>. Where are the centres?</p>", start="size = 0.05\ndepth = ...", solution="size = 0.05\ndepth = (np.arange(20) + 0.5) * size", look=["depth"],
  checks=[("np.shape(depth) == (20,)", "One number for each of the 20 voxels."), ("np.allclose(depth, np.arange(20) * 0.05 + 0.025)", "The first voxel reaches from 0 to 5 cm, so its centre is at 2.5 cm.")], hints=[("np.shape(depth) == (20,) and np.allclose(depth, np.arange(20) * 0.05)", "Those are the front faces. The centres are half a voxel further.")], wrong=[("size = 0.05\ndepth = np.arange(20) * size", "front faces")],
  show="print(depth[:4], '...', round(depth[-1], 3))", done="No voxel centre is at 0.61 m, where the wall will be. Remember that when the wall is found anyway."),
 dict(title="What one reading says", say="<p>The sensor reads 0.61 m. For each voxel: how far in front of the wall is it? In front is positive, behind is negative.</p>", start="reading = 0.61\nd = ...", solution="reading = 0.61\nd = reading - depth", look=["d"],
  checks=[("np.shape(d) == (20,) and np.allclose(d, 0.61 - depth)", "The voxel at 0.025 m is 0.585 m in front of the wall.")], hints=[("np.shape(d) == (20,) and np.allclose(d, depth - 0.61)", "The sign is turned round. A voxel between the sensor and the wall should be positive.")], wrong=[("reading = 0.61\nd = depth - reading", "turned round")],
  show="print('voxels 10 to 13:', d[10:14].round(3))", draw="plot((np.c_[depth, d], 'distance', 'source'), (zero, 'zero', 'target'))", done="A straight ramp that falls through zero at the wall. Between voxel 11 at +3.5 cm and voxel 12 at −1.5 cm, to be exact."),
 dict(title="Say only what you know", say="<p>Behind the wall the beam saw nothing: there may be a room. So a voxel more than <code>trunc</code> behind the wall gets no answer, <code>nan</code>. Far in front it is enough to know that the space is free, so the ramp stops rising at <code>trunc</code>.</p>", start="def ramp(depth, reading, trunc):\n    d = reading - depth\n    capped = ...\n    return np.where(..., np.nan, capped)\n\nd = ramp(depth, 0.61, 0.15)", solution="def ramp(depth, reading, trunc):\n    d = reading - depth\n    capped = np.minimum(d, trunc)\n    return np.where(d < -trunc, np.nan, capped)\n\nd = ramp(depth, 0.61, 0.15)", look=["d"],
  ask=("How many of the 20 voxels lie behind the wall and still get a distance?", ["none", "3", "8"], 1, "The band is 15 cm, three voxels. The other five behind the wall are left alone."),
  checks=[("np.isnan(d).sum() == 5", "Voxels more than 15 cm behind the wall should be nan. There are five of them."), ("np.nanmax(d) == 0.15", "In front, no value may be larger than 0.15."), ("np.isclose(d[12], -0.015)", "Close to the wall nothing should change.")], hints=[("'ambiguous' in _error", "<code>min</code> and <code>if</code> want one number. <code>np.minimum(d, trunc)</code> goes through the list, entry by entry."), ("np.isnan(d).sum() == 8", "All voxels behind the wall are gone. Without a few negative ones there is no change of sign, and no wall.")], wrong=[("def ramp(depth, reading, trunc):\n    d = reading - depth\n    return np.where(d < 0, np.nan, np.minimum(d, trunc))\n\nd = ramp(depth, 0.61, 0.15)", "no change of sign"), ("def ramp(depth, reading, trunc):\n    d = reading - depth\n    return np.where(d < -trunc, np.nan, d)\n\nd = ramp(depth, 0.61, 0.15)", "larger than 0.15")],
  show="print(d.round(3))", draw="plot((np.c_[depth, d][~np.isnan(d)], 'one reading', 'source'), (zero, 'zero', 'target'))", done="Truncated signed distance, the TSD of TSDF. This is all that one reading leaves behind.", file=A1),
 dict(title="Keep a running mean", say="<p>A second reading arrives. Do not store both. Each voxel keeps its mean <code>D</code> and how much weight went into it, <code>W</code>. With a new value \\(d\\) of weight \\(w\\), \\(D \\leftarrow \\dfrac{WD + wd}{W + w}\\) and \\(W \\leftarrow W + w\\). Change only the voxels the ramp has <code>seen</code>.</p>", start="def add(D, W, d, w=1.0):\n    seen = ~np.isnan(d)\n    D[seen] = ...\n    W[seen] += w\n\nD, W = np.zeros(20), np.zeros(20)\nfor reading in (0.61, 0.65, 0.60):\n    add(D, W, ramp(depth, reading, 0.15))", solution="def add(D, W, d, w=1.0):\n    seen = ~np.isnan(d)\n    total = W[seen] * D[seen] + w * d[seen]\n    D[seen] = total / (W[seen] + w)\n    W[seen] += w\n\nD, W = np.zeros(20), np.zeros(20)\nfor reading in (0.61, 0.65, 0.60):\n    add(D, W, ramp(depth, reading, 0.15))", look=["D", "W"],
  checks=[("not np.isnan(D).any()", "A nan got into the mean. Use d[seen], not d."), ("np.isclose(D[12], (0.61 + 0.65 + 0.60) / 3 - 0.625)", "Voxel 12 is at 0.625 m. Its mean should be 0.62 − 0.625 = −0.005.")], hints=[("'boolean array' in _error or 'broadcast' in _error", "On the left are only the voxels that were seen. On the right, <code>D</code>, <code>W</code> and <code>d</code> need the same <code>[seen]</code>."), ("not np.isnan(D).any() and np.isclose(D[12], ((((0.61 - 0.625) + (0.65 - 0.625)) / 2) + (0.60 - 0.625)) / 2)", "Each new value counts as much as all earlier ones together. The old mean has to be weighted by W.")], wrong=[("def add(D, W, d, w=1.0):\n    seen = ~np.isnan(d)\n    D[seen] = np.where(W[seen] > 0, (D[seen] + d[seen]) / 2, d[seen])\n    W[seen] += w\n\nD, W = np.zeros(20), np.zeros(20)\nfor reading in (0.61, 0.65, 0.60):\n    add(D, W, ramp(depth, reading, 0.15))", "weighted by W"), ("def add(D, W, d, w=1.0):\n    seen = ~np.isnan(d)\n    D[seen] = (W * D + w * d) / (W + w)\n    W[seen] += w\n\nD, W = np.zeros(20), np.zeros(20)\nfor reading in (0.61, 0.65, 0.60):\n    add(D, W, ramp(depth, reading, 0.15))", "need the same")],
  show="print('mean ', D[10:16].round(3)); print('count', W[10:16].astype(int))", draw="plot((np.c_[depth, D][W > 0], 'mean of three', 'source'), (zero, 'zero', 'target'))", done="Two numbers per voxel, whether it was seen three times or three million times. That is why a map of a whole college fits in memory.", file=A2),
 dict(title="Find the wall between two voxels", say="<p>The mean is positive at voxel 11 and negative at voxel 12, so the wall is in between. Draw a straight line through the two values and take its zero: \\(z = z_i + s\\,\\dfrac{D_i}{D_i - D_{i+1}}\\), with \\(s\\) the voxel size.</p>", start="def crossing(depth, D, W):\n    a, b = D[:-1], D[1:]\n    both = (W[:-1] > 0) & (W[1:] > 0)\n    i = np.flatnonzero(both & (a > 0) & (b <= 0))\n    return ...\n\nwall = crossing(depth, D, W)", solution="def crossing(depth, D, W):\n    a, b = D[:-1], D[1:]\n    both = (W[:-1] > 0) & (W[1:] > 0)\n    i = np.flatnonzero(both & (a > 0) & (b <= 0))\n    share = D[i] / (D[i] - D[i + 1])\n    return depth[i] + (depth[i + 1] - depth[i]) * share\n\nwall = crossing(depth, D, W)", look=["wall"],
  ask=("The readings were 0.61, 0.65 and 0.60. The voxels are 5 cm wide. Where will the wall be?", ["at a voxel centre, 0.625", "at the mean reading, 0.620", "at a voxel face, 0.600"], 1, "The mean of three straight ramps is a straight ramp, and it is zero at the mean of the three readings."),
  checks=[("np.shape(wall) == (1,)", "There is one change of sign here, so one wall."), ("np.allclose(wall, 0.62)", "The zero of the straight line should be at 0.62 m.")], hints=[("np.shape(wall) == (1,) and np.allclose(wall, 0.58)", "The share is counted from the wrong end. If D[i] is small, the wall is close to voxel i.")], wrong=[("def crossing(depth, D, W):\n    a, b = D[:-1], D[1:]\n    i = np.flatnonzero((W[:-1] > 0) & (W[1:] > 0) & (a > 0) & (b <= 0))\n    return depth[i] - (depth[i + 1] - depth[i]) * D[i + 1] / (D[i] - D[i + 1])\n\nwall = crossing(depth, D, W)", "wrong end")],
  show="print(wall.round(4))", done="0.620 to the last digit, out of voxels 5 cm wide. The surface is not stored anywhere. It is where the average changes sign.", file=A3),
 dict(title="A thousand readings", say="<p>Now 1,000 readings of the wall at 0.61 m, each off by about 2 cm. How far off is the wall that comes out?</p>", start="noise = np.random.default_rng(0).normal(0, 0.02, 1000)\nreadings = 0.61 + noise\nD, W = np.zeros(20), np.zeros(20)\nfor reading in readings:\n    ...\nwall = ...", solution="noise = np.random.default_rng(0).normal(0, 0.02, 1000)\nreadings = 0.61 + noise\nD, W = np.zeros(20), np.zeros(20)\nfor reading in readings:\n    add(D, W, ramp(depth, reading, 0.15))\nwall = crossing(depth, D, W)", look=["wall"],
  ask=("Roughly?", ["2 cm", "2 mm", "under 1 mm"], 2, "The error of a mean falls with the root of the count: 20 mm over √1000 is 0.6 mm."),
  checks=[("np.shape(wall) == (1,) and np.allclose(wall, readings.mean(), atol=1e-6)", "It should agree with the mean of the readings.")], show="print(f'wall {1000 * wall[0]:.2f} mm, mean of the readings {1000 * readings.mean():.2f} mm, truth 610 mm')", done="The mean of the voxels and the mean of the readings are the same number. Section 18.4 shows why, and where that stops being true."),
 dict(title="A thin wall, seen from both sides", say="<p>The wall at 0.61 m is 10 cm thick. Later you walk through the door and look back from 1.0 m: the back of the wall is at 0.71 m, so the reading from there is 0.29 m. The voxels are the same, only their depth counts from the other side. Fuse both and look for the front.</p>", start="def both(trunc):\n    D, W = np.zeros(20), np.zeros(20)\n    add(D, W, ramp(depth, 0.61, trunc))\n    add(D, W, ramp(..., 0.29, trunc))\n    return crossing(depth, D, W)\n\nnarrow, wide = both(0.05), both(0.15)", solution="def both(trunc):\n    D, W = np.zeros(20), np.zeros(20)\n    add(D, W, ramp(depth, 0.61, trunc))\n    add(D, W, ramp(1.0 - depth, 0.29, trunc))\n    return crossing(depth, D, W)\n\nnarrow, wide = both(0.05), both(0.15)", look=["narrow", "wide"],
  checks=[("np.shape(narrow) == (1,) and np.allclose(narrow, 0.61, atol=0.002)", "With a band of 5 cm the front should still be at 0.61 m. From the other side, voxel depth is 1.0 − depth."), ("np.shape(wide) == (1,) and np.isclose(wide[0], 0.5556, atol=0.002)", "The narrow band is right. With the wide one the two sides should disturb each other.")], hints=[("np.size(wide) == 1 and np.isclose(wide[0], 0.61, atol=0.002)", "Both beams start at the same end. Seen from the far side, a voxel at 0.8 m is 0.2 m away.")], wrong=[("def both(trunc):\n    D, W = np.zeros(20), np.zeros(20)\n    add(D, W, ramp(depth, 0.61, trunc))\n    add(D, W, ramp(depth, 0.29, trunc))\n    return crossing(depth, D, W)\n\nnarrow, wide = both(0.05), both(0.15)", "same end")],
  show="print('band  5 cm: front at', narrow.round(3)); print('band 15 cm: front at', wide.round(3))", done="With the wider band the front stands 5 cm too close to you. Each side wrote its idea of behind into the other side's front, and the wall got thicker. Section 18.3 works out by how much."),
]
