TITLE = "Build bench: a score for six points"
INTRO = "The map has three points and the survey has three. They lie on one line, so that every number can be checked by hand. In six steps you get from the points to precision, recall and the F-score, and to two functions that work on any map."
FILE = "score.py"
SETUP = '''import numpy as np
M = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0]])     # the map: one row per point, x and y in metres
G = np.array([[0.02, 0.0], [1.1, 0.0], [2.0, 0.0]])    # the survey
def _dots():
    a, b = [[float(x), 1.0] for x in M[:, 0]], [[float(x), 0.0] for x in G[:, 0]]
    return dict(layers=[dict(xy=a, name='map, drawn above', colour='source'), dict(xy=b, name='survey, drawn below', colour='target')],
                marks=[dict(xy=p, colour='source') for p in a] + [dict(xy=p, colour='target') for p in b], x='x (m)')
def _bars(da, dc, tau=None):
    a = [[float(x), float(d)] for x, d in zip(M[:, 0], da)]; b = [[float(x), float(d)] for x, d in zip(G[:, 0], dc)]
    L = [dict(xy=a, name='map points', colour='source', stems=True), dict(xy=b, name='survey points', colour='target', stems=True)]
    if tau: L.append(dict(xy=[[0.0, tau], [5.0, tau]], name='threshold', colour='ink', line=True))
    return dict(layers=L, marks=[dict(xy=p, colour='source') for p in a] + [dict(xy=p, colour='target') for p in b], x='x (m)', y='to the nearest (m)')
'''
F1 = '''"""The score of a map against a survey. Written in Section 12.2.

Points are rows of coordinates in metres. The table of all pairs is for small sets only.
"""
import numpy as np


def nearest(a, b):
    """For every point of a, the distance to the nearest point of b."""
    pairs = np.linalg.norm(a[:, None] - b[None], axis=2)
    return pairs.min(axis=1)


def score(d_acc, d_cmp, tau):
    """Precision, recall and F-score at the threshold tau.

    d_acc: from every map point to the survey; d_cmp: from every survey point to the map.
    """
    p = (d_acc < tau).mean()
    r = (d_cmp < tau).mean()
    f = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return p, r, f
'''
FN = '''def nearest(a, b):
    pairs = np.linalg.norm(a[:, None] - b[None], axis=2)
    return pairs.min(axis=%d)

def score(d_acc, d_cmp, tau):
    p = (d_acc %s tau).mean()
    r = (%s < tau).mean()
    f = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return p, r, f

p, r, f = score(nearest(M, G), nearest(G, M), 0.2)'''
KNOWN = "score(np.array([0.1, 0.25, 0.5, 0.1]), np.array([0.1, 0.9, 0.9, 0.9]), 0.25)"
STEPS = [
 dict(title="All pairs", say="<p>Start with the distance from every map point to every survey point: nine numbers. <code>gaps</code> holds the differences in three directions of counting: map point, survey point, coordinate. The length of a difference runs over its coordinates. Which <code>axis</code> is that?</p><p>Already defined: <code>M</code>, the map, and <code>G</code>, the survey. Both are 3 × 2 arrays, one row per point, x and y in metres.</p>",
  start="gaps = M[:, None] - G[None]     # shape (3, 3, 2)\npairs = np.linalg.norm(gaps, axis=...)", solution="gaps = M[:, None] - G[None]     # shape (3, 3, 2)\npairs = np.linalg.norm(gaps, axis=2)", look=["pairs"],
  checks=[("np.shape(pairs) == (3, 3)", "There should be one number for each pair, so a table of 3 by 3."), ("np.allclose(pairs, np.abs(M[:, :1] - G[:, 0]))", "The last map point is at 5 m and the last survey point at 2 m, so the number in the corner should be 3.")],
  hints=[("np.shape(pairs) == (3, 2)", "Six numbers: the length ran over the points. Coordinates are counted last, and the last of the three directions is <code>axis=2</code>.")],
  wrong=[("gaps = M[:, None] - G[None]\npairs = np.linalg.norm(gaps, axis=1)", "ran over the points"), ("gaps = M[:, None] - G[None]\npairs = gaps[:, :, 1]", "in the corner")],
  show="print('from the map point at 5 m to the survey point at 2 m:', pairs[2, 2], 'm')", draw="_dots()", done="Rows are map points, columns are survey points. Everything else on this page is read from these nine numbers."),
 dict(title="The nearest, both ways", say="<p>For each map point take the distance to its nearest survey point: <code>d_acc</code>. For each survey point take the distance to its nearest map point: <code>d_cmp</code>. Both are a minimum over the same table, once along the rows and once along the columns.</p><p>Already defined: <code>pairs</code> from step 1, map points down, survey points across.</p>",
  start="d_acc = pairs.min(axis=...)     # one per map point\nd_cmp = pairs.min(axis=...)     # one per survey point", solution="d_acc = pairs.min(axis=1)     # one per map point\nd_cmp = pairs.min(axis=0)     # one per survey point", look=["d_acc", "d_cmp"],
  ask=("The map point at 5 m has no survey point near it. The survey point at 2 m has no map point near it. Is the distance the same for both?", ["yes, 3 m", "no, 3 m and 1 m"], 1, "The nearest survey point to 5 m is at 2 m. The nearest map point to 2 m is at 1 m. Nearest is not a mutual relation."),
  checks=[("np.shape(d_acc) == (3,) and np.shape(d_cmp) == (3,)", "Each should have three numbers, one per point."), ("np.allclose(d_acc, [0.02, 0.1, 3.0])", "By hand: from the map points at 0, 1 and 5 m the nearest survey points are 0.02, 0.1 and 3 m away."), ("np.allclose(d_cmp, [0.02, 0.1, 1.0])", "By hand: from the survey points at 0.02, 1.1 and 2 m the nearest map points are 0.02, 0.1 and 1 m away.")],
  hints=[("np.allclose(d_acc, [0.02, 0.1, 1.0]) and np.allclose(d_cmp, [0.02, 0.1, 3.0])", "The two are exchanged. One number per map point means one number per row, so the minimum runs along the columns: <code>axis=1</code>."), ("np.shape(d_acc) == np.shape(d_cmp) == (3,) and np.allclose(d_acc, d_cmp)", "Both lists are the same. They have to look at the table from different sides.")],
  wrong=[("d_acc = pairs.min(axis=0)\nd_cmp = pairs.min(axis=1)", "exchanged"), ("d_acc = pairs.min(axis=1)\nd_cmp = pairs.min(axis=1)", "different sides")],
  show="print('from the map   ', d_acc.round(2))\nprint('from the survey', d_cmp.round(2))", draw="_bars(d_acc, d_cmp)", done="The first list tells whether the map is right, the second whether it is complete."),
 dict(title="How many are near enough?", say="<p>Choose a threshold: a point counts if its distance is below <code>tau</code>, here 20 cm. Precision is the share of map points that count, recall the share of survey points that count.</p><p>Already defined: <code>d_acc</code> and <code>d_cmp</code> from step 2.</p>",
  start="tau = 0.2\nprecision = ...\nrecall = ...", solution="tau = 0.2\nprecision = (d_acc < tau).mean()\nrecall = (d_cmp < tau).mean()", look=["precision", "recall"],
  checks=[("np.shape(precision) == () and np.shape(recall) == ()", "Each should be a single number."), ("np.isclose(precision, 2 / 3) and np.isclose(recall, 2 / 3)", "Two of the three map points are nearer than 20 cm to the survey, and two of the three survey points are nearer than 20 cm to the map.")],
  hints=[("np.isclose(precision, 2) and np.isclose(recall, 2)", "That is how many. The share is that number divided by how many there are: <code>.mean()</code> of True and False."), ("np.isclose(precision, 1 / 3)", "That is the share of points that are too far away."), ("np.shape(precision) == (3,)", "That is a yes or no for every point. The share is their mean.")],
  wrong=[("tau = 0.2\nprecision = (d_acc < tau).sum()\nrecall = (d_cmp < tau).sum()", "how many"), ("tau = 0.2\nprecision = d_acc < tau\nrecall = d_cmp < tau", "yes or no"), ("tau = 0.2\nprecision = (d_acc > tau).mean()\nrecall = (d_cmp > tau).mean()", "too far away")],
  show="print(f'precision {precision:.3f}, recall {recall:.3f}')", draw="_bars(d_acc, d_cmp, tau)", done="Both are 2/3, for different reasons. The map has one point too many, at 5 m, and it lacks one, at 2 m."),
 dict(title="One number for both", say="<p>A map can buy precision with recall: keep only the few points you are sure of. The F-score \\(F = \\dfrac{2PR}{P + R}\\), the harmonic mean, is there to stop that. Compute it for our map, and for a map that has a precision of 1 and a recall of 0.01.</p><p>Already defined: <code>precision</code> and <code>recall</code> from step 3.</p>",
  start="f = ...\nP, R = 1.0, 0.01\nf_few = ...", solution="f = 2 * precision * recall / (precision + recall)\nP, R = 1.0, 0.01\nf_few = 2 * P * R / (P + R)", look=["f", "f_few"],
  ask=("Precision 1, recall 0.01. What will the F-score be?", ["about 0.5", "about 0.02", "about 1"], 1, "The harmonic mean stays close to the smaller of the two. The ordinary mean would have said 0.505."),
  checks=[("np.isclose(f, 2 / 3)", "With precision and recall both at 2/3, the F-score is 2/3 too."), ("np.isclose(f_few, 0.02 / 1.01)", "Twice the product, divided by the sum: 0.02 / 1.01.")],
  hints=[("np.isclose(f_few, 0.505)", "That is the ordinary mean, and it lets the map get away with one point in a hundred. Twice the product, divided by the sum.")],
  wrong=[("f = (precision + recall) / 2\nP, R = 1.0, 0.01\nf_few = (P + R) / 2", "ordinary mean")],
  show="print(f'our map {f:.3f}, the map of a few sure points {f_few:.3f}')", done="One number is convenient for a ranking. It no longer says what is wrong with the map, so report precision and recall beside it."),
 dict(title="The stray point flies away", say="<p>The two averages are the other way to use the same distances: accuracy is the mean of <code>d_acc</code>, completeness the mean of <code>d_cmp</code>. Move the stray map point from 5 m to 50 m and compute accuracy and precision again.</p><p>Already defined: <code>M</code>, <code>G</code>, <code>d_acc</code>, <code>d_cmp</code> and <code>tau</code>.</p>",
  start="accuracy = d_acc.mean()\ncompleteness = d_cmp.mean()\n\nfar = M.copy()\nfar[2, 0] = 50.0\nd_far = np.linalg.norm(far[:, None] - G[None], axis=2).min(axis=1)\naccuracy_far = ...\nprecision_far = ...", solution="accuracy = d_acc.mean()\ncompleteness = d_cmp.mean()\n\nfar = M.copy()\nfar[2, 0] = 50.0\nd_far = np.linalg.norm(far[:, None] - G[None], axis=2).min(axis=1)\naccuracy_far = d_far.mean()\nprecision_far = (d_far < tau).mean()", look=["d_far", "accuracy_far", "precision_far"],
  ask=("What will the move do to precision?", ["nothing", "lower it a little", "lower it to nearly zero"], 0, "The point was wrong at 5 m and is wrong at 50 m. A share does not ask how wrong."),
  checks=[("np.isclose(accuracy_far, 48.12 / 3)", "The mean of the new distances 0.02, 0.1 and 48 m."), ("np.isclose(precision_far, 2 / 3)", "The share of the new distances below tau.")],
  hints=[("np.isclose(accuracy_far, d_acc.mean())", "That is the mean of the old distances. Use <code>d_far</code>.")],
  wrong=[("accuracy = d_acc.mean()\ncompleteness = d_cmp.mean()\n\nfar = M.copy()\nfar[2, 0] = 50.0\nd_far = np.linalg.norm(far[:, None] - G[None], axis=2).min(axis=1)\naccuracy_far = d_acc.mean()\nprecision_far = (d_acc < tau).mean()", "old distances")],
  show="print(f'stray point at  5 m: accuracy {accuracy:5.2f} m, precision {(d_acc < tau).mean():.3f}')\nprint(f'stray point at 50 m: accuracy {accuracy_far:5.2f} m, precision {precision_far:.3f}')\nprint(f'completeness {completeness:.2f} m')", done="One point in three moved the average by 15 m. That is why the course reads precision and recall first."),
 dict(title="Two functions for any map", say="<p>Put the lines into <code>nearest(a, b)</code> and <code>score(d_acc, d_cmp, tau)</code>. Two details matter to other people's numbers. A point exactly at the threshold does not count, as in the dataset's own code. And if precision and recall are both 0, the F-score is 0 and not a division by zero.</p><p>Already defined: <code>M</code> and <code>G</code>. The checks use other points than these.</p>",
  start="def nearest(a, b):\n    pairs = np.linalg.norm(a[:, None] - b[None], axis=2)\n    return ...\n\ndef score(d_acc, d_cmp, tau):\n    p = ...\n    r = ...\n    f = 0.0 if p + r == 0 else 2 * p * r / (p + r)\n    return p, r, f\n\np, r, f = score(nearest(M, G), nearest(G, M), 0.2)", solution=FN % (1, "<", "d_cmp"), look=["p", "r", "f"],
  checks=[("np.shape(nearest(M[:2], G)) == (2,) and np.allclose(nearest(M[:2], G), [0.02, 0.1])", "nearest(a, b) should give one distance per point of a."), ("np.isclose(" + KNOWN + "[0], 0.5)", "Tried on the distances 0.1, 0.25, 0.5 and 0.1 with a threshold of 0.25: two of four are below it."), ("np.isclose(" + KNOWN + "[1], 0.25)", "Recall should come from the second list, the distances of the survey points."), ("score(np.array([9.0]), np.array([9.0]), 0.2)[2] == 0", "With nothing near enough, the F-score should be 0."), ("np.allclose((p, r, f), 2 / 3)", "On the six points all three should be 2/3.")],
  hints=[("np.shape(nearest(M[:2], G)) == (3,)", "That is one distance per point of b. The minimum has to run over the points of b, <code>axis=1</code>."), ("np.isclose(" + KNOWN + "[0], 0.75)", "A point exactly at the threshold was counted. Use <, not <=."), ("np.isclose(" + KNOWN + "[0], 0.25) and np.isclose(" + KNOWN + "[1], 0.5)", "Precision and recall are exchanged. Return them in the order p, r, f."), ("np.isclose(" + KNOWN + "[1], 0.5)", "Recall was computed from the map's distances. It is about the survey points, <code>d_cmp</code>.")],
  wrong=[(FN % (0, "<", "d_cmp"), "per point of b"), (FN % (1, "<=", "d_cmp"), "exactly at the threshold"), (FN % (1, "<", "d_acc"), "map's distances"), ((FN % (1, "<", "d_cmp")).replace("return p, r, f", "return r, p, f"), "exchanged")],
  show="print(f'precision {p:.3f}, recall {r:.3f}, F-score {f:.3f}')\nline = np.c_[np.arange(0, 10, 0.1), np.zeros(100)]\nhalf = line[:50]\nprint('a map that is half of the survey: precision %.2f, recall %.2f, F-score %.2f' % score(nearest(half, line), nearest(line, half), 0.05))", done="The half map is the test to remember. A test with two equal sets gives 1 and 1 even if precision and recall are exchanged.", file=F1),
]
