TITLE = "Build bench: the motion between matched points"
INTRO = "Ten small steps. Each asks for a line or two, runs them, and tells you what it sees. At the end you have a tested <code>kabsch</code> and the start of your own <code>recon3d/register.py</code>."
FILE = "recon3d/register.py"
NEEDS = ["numpy"]
SETUP = """import numpy as np
P = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0.]])
Q = np.array([[1, 1, 0], [1, 3, 0], [0, 1, 0.]])
def tri(A, name, colour):
    return dict(xy=np.asarray(A)[:, :2], name=name, colour=colour, closed=True)
"""
HEAD = "import numpy as np\n\n\n"
F1 = HEAD + "def kabsch(P, Q):\n    p, q = P.mean(axis=0), Q.mean(axis=0)\n"
F2 = F1 + "    P0, Q0 = P - p, Q - q\n"
F3 = F2 + "    H = P0.T @ Q0\n"
F4 = F3 + "    U, s, Vt = np.linalg.svd(H)\n    R = Vt.T @ U.T\n"
F5 = F4 + "    t = q - R @ p\n"
F6 = F3 + "    U, s, Vt = np.linalg.svd(H)\n    sign = np.sign(np.linalg.det(Vt.T @ U.T))\n    R = Vt.T @ np.diag([1, 1, sign]) @ U.T\n    t = q - R @ p\n"
FULL = HEAD + '''def kabsch(P, Q):
    """The rigid motion T (4 x 4) that takes the rows of P to the matching rows of Q.

    Least squares over all pairs, in the units of P and Q.
    """
    if P.shape != Q.shape or len(P) < 3:
        raise ValueError(
            "need at least three matched points, "
            f"got {P.shape} and {Q.shape}")
    p, q = P.mean(axis=0), Q.mean(axis=0)
    P0, Q0 = P - p, Q - q
    H = P0.T @ Q0
    U, s, Vt = np.linalg.svd(H)
    if s[1] <= 1e-6 * s[0]:
        raise ValueError("the matched points lie on one line")
    sign = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, sign]) @ U.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = q - R @ p
    return T
'''
STEPS = [
 dict(title="Look before you compute", ready=True,
  say="<p>Three points, <code>P</code>, and where they went, <code>Q</code>. Row <code>i</code> of one belongs to row <code>i</code> of the other. Nothing to write yet: run the line and look at the picture.</p>",
  start="print(P.shape, Q.shape)", solution="print(P.shape, Q.shape)", checks=[], look=["P", "Q"],
  draw="dict(x='x', y='y', equal=True, layers=[tri(P, 'P', 'source'), tri(Q, 'Q', 'target')])",
  ask=("Which motion takes P to Q?", ["a shift only", "a quarter turn and a shift", "a mirror image and a shift"], 1, "The long side points right in P and up in Q, a quarter turn to the left. The rest of this bench lets the numbers say so."),
  done="One row per point, one column per coordinate. That convention, <code>(n, 3)</code>, holds in the whole course."),
 dict(title="Find the two centres", say="<p>The derivation says the best motion puts one centroid on the other. So start with the centroids: the mean position of each set, three numbers each.</p>",
  start="p = P.mean(...)\nq = Q.mean(...)", solution="p = P.mean(axis=0)\nq = Q.mean(axis=0)", look=["p", "q"],
  checks=[("np.shape(p) == (3,) and np.shape(q) == (3,)", "p and q should each hold three numbers, one per coordinate."), ("np.allclose(p, P.mean(0)) and np.allclose(q, Q.mean(0))", "The shapes are right, the values are not. Is q made from Q?")],
  hints=[("np.ndim(p) == 0", "That averaged all nine numbers into one. <code>mean</code> needs to be told which way to go: <code>axis=0</code> runs down the rows."),
         ("np.allclose(p, P.mean(1))", "That is the mean of x, y and z within each point. Averaging over the points means going down the rows, <code>axis=0</code>.")],
  wrong=[("p = P.mean()\nq = Q.mean()", "all nine numbers"), ("p = P.mean(axis=1)\nq = Q.mean(axis=1)", "within each point")],
  draw="dict(x='x', y='y', equal=True, layers=[tri(P, 'P', 'source'), tri(Q, 'Q', 'target')], marks=[dict(xy=p[:2], colour='source'), dict(xy=q[:2], colour='target')])",
  done="The two dots are the centroids. With three points, axis 0 and axis 1 both have length 3, so a wrong axis gives no error, only wrong numbers.", file=F1),
 dict(title="Take the shift away", say="<p>Subtract each centroid from its own points. What is left cannot contain any shift.</p>",
  start="P0 = ...\nQ0 = ...", solution="P0 = P - p\nQ0 = Q - q", look=["P0", "Q0"],
  checks=[("np.allclose(P0, P - p) and np.allclose(Q0, Q - q)", "Each set should have its own centroid subtracted. Their column sums must be zero.")],
  hints=[("not np.allclose(P.mean(0), [2 / 3, 1 / 3, 0]) or not np.allclose(Q.mean(0), [2 / 3, 5 / 3, 0])", "<code>P</code> or <code>Q</code> itself was changed, and it is needed again later. Leave both alone and put the differences into <code>P0</code> and <code>Q0</code>."), ("np.allclose(Q0, Q - p)", "Q was centred with P's centroid. Each set needs its own.")], wrong=[("P0 = P - p\nQ0 = Q - p", "its own")],
  show="print('column sums:', P0.sum(0).round(12), Q0.sum(0).round(12))",
  draw="dict(x='x', y='y', equal=True, layers=[tri(P0, 'P0', 'source'), tri(Q0, 'Q0', 'target')], marks=[dict(xy=[0, 0], colour='ink')])",
  done="Both triangles now turn about the same dot. The problem has shrunk from six unknowns to three.", file=F2),
 dict(title="One point's vote", say="<p>Each pair votes for a rotation through the table of products \\(\\mathbf p'_i\\,\\mathbf q_i'^\\top\\): three numbers times three numbers, nine products. Make the table for the second pair, row 1. NumPy has a function for it.</p>",
  start="vote = ...(P0[1], Q0[1])", solution="vote = np.outer(P0[1], Q0[1])", look=["vote"],
  checks=[("np.shape(vote) == (3, 3)", "Nine products are needed, a 3 by 3 table."), ("np.allclose(vote, np.outer(P0[1], Q0[1]))", "The table has the right shape and the wrong entries: rows should follow P, columns Q.")],
  hints=[("np.ndim(vote) == 0", "That is the inner product, one number. The table of all products is the outer product."), ("np.shape(vote) == (3, 3) and np.allclose(vote, np.outer(Q0[1], P0[1]))", "Transposed: the first argument gives the rows, and that should be P.")],
  wrong=[("vote = np.dot(P0[1], Q0[1])", "one number"), ("vote = np.outer(Q0[1], P0[1])", "Transposed")],
  show="print(vote.round(3))", done="The large entry is in row x, column y: what was along x in P is along y in Q. That is a quarter turn, seen by one point."),
 dict(title="Count all the votes", say="<p>Add the tables of all points: \\(H = \\sum_i \\mathbf p'_i\\,\\mathbf q_i'^\\top\\). As a loop this is clear, and slow for a real sweep. The sum of outer products is also a single matrix product. Write that one, without a loop.</p>",
  start="# the definition\nH_loop = sum(np.outer(a, b) for a, b in zip(P0, Q0))\n# the same as one product\nH = ...",
  solution="# the definition\nH_loop = sum(np.outer(a, b) for a, b in zip(P0, Q0))\n# the same as one product\nH = P0.T @ Q0", look=["H"],
  checks=[("np.shape(H) == (3, 3) and np.allclose(H, H_loop)", "H should equal the loop's result. Which array has to be transposed so that the points are summed over?")],
  hints=[("np.shape(H) == (3, 3) and np.allclose(H, P0 @ Q0.T)", "This one is sneaky. <code>P0 @ Q0.T</code> compares points with points and has shape (n, n). It only looks right because n is 3 here. The coordinates have to survive: <code>(3, n) @ (n, 3)</code>."),
         ("np.shape(H) == (3, 3) and np.allclose(H, Q0.T @ P0)", "That is the transpose of H. It would give the motion from Q to P."), ("np.shape(H) == (3, 3) and np.allclose(H, P0 * Q0)", "<code>*</code> multiplies entry by entry. The sum over points needs <code>@</code>.")],
  wrong=[("H_loop = sum(np.outer(a, b) for a, b in zip(P0, Q0))\nH = P0 @ Q0.T", "sneaky"), ("H_loop = sum(np.outer(a, b) for a, b in zip(P0, Q0))\nH = Q0.T @ P0", "transpose of H"), ("H_loop = sum(np.outer(a, b) for a, b in zip(P0, Q0))\nH = P0 * Q0", "entry by entry")],
  show="print('3 H =')\nprint((3 * H).round(6))", done="This is the matrix from the hand calculation. However many points there are, all they say about the rotation is now in these nine numbers.", file=F3),
 dict(title="Read the rotation from H", say="<p>Factor \\(H = U\\Sigma V^\\top\\). The derivation gave \\(R = V U^\\top\\). NumPy hands you \\(V^\\top\\), not \\(V\\).</p>",
  start="U, s, Vt = np.linalg.svd(H)\nR = ...", solution="U, s, Vt = np.linalg.svd(H)\nR = Vt.T @ U.T", look=["R", "s"],
  ask=("Suppose you forget that NumPy returns the transpose and write U @ Vt. What happens?", ["an error", "a rotation the wrong way round", "a matrix that is no rotation"], 1, "It is the transpose of the right answer, and the transpose of a rotation is the rotation back. No error, a plausible matrix, and a map that is wrong by twice the angle."),
  checks=[("np.shape(R) == (3, 3) and np.allclose(R @ R.T, np.eye(3))", "A rotation times its transpose is the identity. This matrix is not a rotation."), ("np.allclose(P0 @ R.T, Q0)", "This is a rotation, but it does not carry P0 onto Q0. Look at the picture."), ("_try(_code)", "Right here, and only by luck: for these three points \\(V\\) equals its own transpose. On three other points your line gives a wrong motion. The formula starts with \\(V\\), and you hold <code>Vt</code>.")],
  hints=[("np.allclose(R, U @ Vt)", "This turns the wrong way: it is the transpose of the answer. You have <code>Vt</code>, the formula wants \\(V\\).")], wrong=[("U, s, Vt = np.linalg.svd(H)\nR = U @ Vt", "wrong way"), ("U, s, Vt = np.linalg.svd(H)\nR = Vt @ U.T", "by luck")],
  show="print(R.round(6) + 0.0)", draw="dict(x='x', y='y', equal=True, layers=[tri(Q0, 'Q0', 'target'), tri(P0 @ R.T, 'P0, turned', 'source')], marks=[dict(xy=[0, 0], colour='ink')])",
  done="The first column says where the x axis goes: to y. The quarter turn, now from the numbers.", file=F4),
 dict(title="Put the shift back", say="<p>The turn was found about the centroids. Find the shift \\(\\mathbf t\\) for which \\(R\\,\\mathbf p + \\mathbf t\\) lands on \\(\\mathbf q\\).</p>",
  start="t = ...", solution="t = q - R @ p", look=["t"], checks=[("np.shape(t) == (3,) and np.allclose(t, q - R @ p)", "Turn the source's centroid first. What is then missing to reach the target's?")],
  hints=[("np.shape(t) == (3,) and np.allclose(t, q - p)", "That is the distance between the centroids before the turn. The turn moves P's centroid too, unless it sits at the origin."), ("np.shape(t) == (3,) and np.allclose(t, p - q)", "That points from the target back to the source, and leaves out the turn.")],
  wrong=[("t = q - p", "before the turn"), ("t = p - q", "back to the source")],
  show="print('t =', t.round(6))\nprint('distances left over:', np.linalg.norm(P @ R.T + t - Q, axis=1).round(12))",
  draw="dict(x='x', y='y', equal=True, layers=[tri(Q, 'Q', 'target'), tri(P @ R.T + t, 'P, moved', 'source')])", done="Turn 90°, shift (1, 1, 0): the motion worked out on paper. Points are rows, so \\(R\\mathbf p\\) for all of them is <code>P @ R.T</code>.", file=F5),
 dict(title="Meet the mirror", say="<p>Everything passes, and the code is still wrong. Below is a patch of wall, flat to a centimetre, measured twice with 5 cm of noise. Use your formula on it, then compute the determinant of the result. For a rotation it is +1.</p>",
  start="g = np.random.default_rng(11)\nW = np.c_[g.uniform(0, 2, (20, 2)), g.normal(0, 0.01, 20)]\n# the true motion is: none\nM = W + g.normal(0, 0.05, W.shape)\nHw = (W - W.mean(0)).T @ (M - M.mean(0))\nUw, sw, Vw = np.linalg.svd(Hw)\nRw = ...\ndet = ...",
  solution="g = np.random.default_rng(11)\nW = np.c_[g.uniform(0, 2, (20, 2)), g.normal(0, 0.01, 20)]\n# the true motion is: none\nM = W + g.normal(0, 0.05, W.shape)\nHw = (W - W.mean(0)).T @ (M - M.mean(0))\nUw, sw, Vw = np.linalg.svd(Hw)\nRw = Vw.T @ Uw.T\ndet = np.linalg.det(Rw)", look=["Rw", "det", "sw"],
  checks=[("np.allclose(Rw, Vw.T @ Uw.T)", "Use the same formula as before, with Uw and Vw."), ("np.isclose(det, np.linalg.det(Rw))", "<code>np.linalg.det</code> gives the determinant.")],
  show="print('determinant', round(det, 6))\nprint(Rw.round(3))", done="Determinant −1: the matrix turns the wall inside out. Look at the last entry, close to −1: front and back are swapped. The points hardly object, because a flat wall and its mirror image are nearly the same thing. A sensor cannot do this."),
 dict(title="Forbid the mirror", say="<p>When the determinant is −1, flip the direction the points know least about: the last one, which has the smallest singular value. Put a diagonal matrix with entries 1, 1 and the sign of the determinant between <code>V</code> and <code>U.T</code>.</p>",
  start="sign = np.sign(np.linalg.det(Vw.T @ Uw.T))\nRw = Vw.T @ ... @ Uw.T", solution="sign = np.sign(np.linalg.det(Vw.T @ Uw.T))\nRw = Vw.T @ np.diag([1, 1, sign]) @ Uw.T", look=["Rw", "sign"],
  checks=[("np.shape(Rw) == (3, 3) and np.isclose(np.linalg.det(Rw), 1)", "The determinant should be +1 now."), ("np.allclose(Rw, Vw.T @ np.diag([1, 1, sign]) @ Uw.T)", "A rotation, but not the best one. Which of the three directions costs least to flip?"), ("_free(_code)", "Right for this wall and wrong for most: a flip that is always there makes a mirror image where the determinant is already +1. Use <code>sign</code> in the diagonal, not −1.")],
  hints=[("np.shape(Rw) == (3, 3) and np.isclose(np.linalg.det(Rw), 1) and np.allclose(Rw, Vw.T @ np.diag([sign, 1, 1]) @ Uw.T)", "This flips the direction the points know best. The singular values are sorted from large to small, so the last place is the cheap one."), ("np.shape(Rw) == (3, 3) and np.allclose(Rw, sign * Vw.T @ Uw.T)", "Multiplying everything by −1 also gives determinant +1, and turns every axis round. Only one direction should flip.")],
  wrong=[("sign = np.sign(np.linalg.det(Vw.T @ Uw.T))\nRw = Vw.T @ np.diag([sign, 1, 1]) @ Uw.T", "know best"), ("sign = np.sign(np.linalg.det(Vw.T @ Uw.T))\nRw = Vw.T @ (sign * np.eye(3)) @ Uw.T", "Only one direction"), ("sign = np.sign(np.linalg.det(Vw.T @ Uw.T))\nRw = Vw.T @ np.diag([1, 1, -1]) @ Uw.T", "always there")],
  show="ang = np.degrees(np.arccos(np.clip((np.trace(Rw) - 1) / 2, -1, 1)))\nprint(f'determinant {np.linalg.det(Rw):.6f}, turned by {ang:.1f} deg; the truth is 0')", done="A rotation again. It is still 1.8° off, and that is honest: 20 noisy points on a 2 m patch do not know better. The sign fixes the kind of answer, not its accuracy.", file=F6),
 dict(title="Close the box", say="<p>Collect the lines into one function. It takes two <code>(n, 3)</code> arrays and returns one <code>4 x 4</code> matrix, so that motions can be chained with <code>@</code>. It has to refuse what it cannot decide, because NumPy will not complain. Two points leave a turn about their own line open, and so do fifty points on one line. Counting is not enough: the singular values in <code>s</code> say in how many directions the points spread, and the second one must not vanish next to the first.</p>",
  start='def kabsch(P, Q):\n    if ...:\n        raise ValueError(\n            "need at least three matched points, "\n            f"got {P.shape} and {Q.shape}")\n    p, q = P.mean(axis=0), Q.mean(axis=0)\n    U, s, Vt = np.linalg.svd((P - p).T @ (Q - q))\n    if ... <= 1e-6 * s[0]:\n        raise ValueError("the matched points lie on one line")\n    sign = np.sign(np.linalg.det(Vt.T @ U.T))\n    R = Vt.T @ np.diag([1, 1, sign]) @ U.T\n    T = np.eye(4)\n    T[:3, :3] = ...\n    T[:3, 3] = ...\n    return T',
  solution='def kabsch(P, Q):\n    if P.shape != Q.shape or len(P) < 3:\n        raise ValueError(\n            "need at least three matched points, "\n            f"got {P.shape} and {Q.shape}")\n    p, q = P.mean(axis=0), Q.mean(axis=0)\n    U, s, Vt = np.linalg.svd((P - p).T @ (Q - q))\n    if s[1] <= 1e-6 * s[0]:\n        raise ValueError("the matched points lie on one line")\n    sign = np.sign(np.linalg.det(Vt.T @ U.T))\n    R = Vt.T @ np.diag([1, 1, sign]) @ U.T\n    T = np.eye(4)\n    T[:3, :3] = R\n    T[:3, 3] = q - R @ p\n    return T', look=["T1"],
  checks=[("_t_hand(kabsch)", "Test 1, the hand example, fails: expected a quarter turn about z and the shift (1, 1, 0)."), ("_t_known(kabsch)", "Test 2 fails: a known motion of 50 random points does not come back."), ("_t_mirror(kabsch)", "Test 3 fails: one of 200 noisy wall patches comes back as a mirror image."), ("_t_two(kabsch)", "Test 4 fails: two points were accepted. The condition should refuse them, and also arrays of different shape."), ("_t_line(kabsch)", "Test 5 fails: fifty points on one line were accepted. They fix two of the three turns. Which singular value tells?")],
  wrong=[('def kabsch(P, Q):\n    if len(P) < 2:\n        raise ValueError("x")\n    p, q = P.mean(axis=0), Q.mean(axis=0)\n    U, s, Vt = np.linalg.svd((P - p).T @ (Q - q))\n    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T\n    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = q - R @ p\n    return T', "Test 4"),
         ('def kabsch(P, Q):\n    if len(P) < 3:\n        raise ValueError("x")\n    p, q = P.mean(axis=0), Q.mean(axis=0)\n    U, s, Vt = np.linalg.svd((P - p).T @ (Q - q))\n    R = Vt.T @ U.T\n    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = q - R @ p\n    return T', "Test 3"),
         ('def kabsch(P, Q):\n    if len(P) < 3:\n        raise ValueError("x")\n    p, q = P.mean(axis=0), Q.mean(axis=0)\n    U, s, Vt = np.linalg.svd((P - p).T @ (Q - q))\n    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T\n    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = q - p\n    return T', "Test 1"),
         ('def kabsch(P, Q):\n    if P.shape != Q.shape or len(P) < 3:\n        raise ValueError("x")\n    p, q = P.mean(axis=0), Q.mean(axis=0)\n    U, s, Vt = np.linalg.svd((P - p).T @ (Q - q))\n    if s[0] <= 1e-6 * s[0]:\n        raise ValueError("line")\n    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T\n    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = q - R @ p\n    return T', "Test 5")],
  show="T1 = kabsch(P, Q)\nprint('5 of 5 tests pass')\nprint(T1.round(6) + 0.0)", done="Five tests, one for each way this function could fail you. Download the file and put it in <code>recon3d/</code>: the next section calls it.", file=FULL),
]
SETUP += '''
def _try(code):
    A = np.array([[0.3, 1, 2], [2, -1, 0.5], [1, 0.2, -1], [0, 2, 1.0]]); c, s = np.cos(0.7), np.sin(0.7)
    B = A @ (np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])).T
    A, B = A - A.mean(0), B - B.mean(0); e = dict(np=np, H=A.T @ B); exec(code, e)
    return np.allclose(A @ e["R"].T, B)
def _free(code):
    e = dict(np=np, Uw=np.eye(3), Vw=np.eye(3)); exec(code, e)
    return np.allclose(e["Rw"], np.eye(3))
def _t_hand(f):
    return np.allclose(f(P, Q), [[0, -1, 0, 1], [1, 0, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]])
def _t_known(f):
    g = np.random.default_rng(0); A = g.normal(size=(50, 3)); c, s = np.cos(0.4), np.sin(0.4)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]); t = np.array([3, -1, 0.5])
    return np.allclose(f(A, A @ R.T + t), np.block([[R, t[:, None]], [np.zeros(3), 1]]))
def _t_mirror(f):
    for k in range(200):
        g = np.random.default_rng(k); W = np.c_[g.uniform(0, 2, (20, 2)), g.normal(0, 0.01, 20)]
        if np.linalg.det(f(W, W + g.normal(0, 0.05, W.shape))[:3, :3]) < 0:
            return False
    return True
def _t_two(f):
    for A, B in ((P[:2], Q[:2]), (P, Q[:2])):
        try:
            f(A, B)
        except ValueError:
            continue
        return False
    return True
def _t_line(f):
    g = np.random.default_rng(0); A = g.normal(size=(50, 1)) * [[1.0, 2.0, 0.5]]
    try:
        f(A, A + [1.0, 0, 0])
    except ValueError:
        return True
    return False
'''
