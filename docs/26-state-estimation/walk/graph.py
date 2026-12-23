TITLE = "Exercise: the walker, all measurements at once"
INTRO = "Someone starts at a door, walks along a corridor and stops three times. Four measurements between these four positions do not agree. In eight steps you compute the best positions and their uncertainty, and find out what has to be added before a solution exists."
FILE = "recon3d/estimate.py"
SETUP = '''import numpy as np
s = 0.1                      # every measurement is good to 10 cm
steps = [1.1, 1.0, 1.2]      # counted steps: from stop 0 to 1, 1 to 2, 2 to 3, in metres
tape = 3.0                   # a tape measure from stop 0 to stop 3
def corridor(rows):
    L = []
    for k, (xs, name, colour, *stops) in enumerate(rows):
        L.append(dict(xy=[[round(float(v), 4), -k] for v in xs], name=name, colour=colour, closed=True, labels=stops[0] if stops else None))
    return dict(layers=L, x='position (m), numbers are stops')
'''
HEAD = "import numpy as np\n\n\n"
LS1 = HEAD + '''def least_squares(factors, n):
    """The most probable x (n,), its covariance (n, n) and the normalised residuals.

    A factor (index, coefficients, value, sigma) says
    sum(coefficients * x[index]) = value + noise of standard deviation sigma.
    """
    H, h = np.zeros((n, n)), np.zeros(n)
    for index, coef, value, sigma in factors:
        c = np.asarray(coef, float) / sigma
        H[np.ix_(index, index)] += np.outer(c, c)
        h[index] += c * value / sigma
    C = np.linalg.inv(H)
    x = C @ h
    r = [(np.dot(coef, x[index]) - value) / sigma
         for index, coef, value, sigma in factors]
    return x, C, np.array(r)
'''
ROWS = "A = np.array([[-1, 1, 0, 0], [0, -1, 1, 0], [0, 0, -1, 1], [-1, 0, 0, 1]]) / s\ny = np.array([1.1, 1.0, 1.2, 3.0]) / s\n"
STEPS = [
 dict(title="The disagreement", ready=True, say="<p>Add up the three counted steps and compare with the tape.</p>", start="x_steps = np.r_[0, np.cumsum(steps)]\nprint('steps say', x_steps)\nprint('tape says', tape)", solution="x_steps = np.r_[0, np.cumsum(steps)]\nprint('steps say', x_steps)\nprint('tape says', tape)", look=["x_steps"],
  checks=[("np.shape(x_steps) == (4,)", "<code>x_steps</code> holds the four positions, one for each stop from 0 to 3."), ("np.allclose(x_steps, [0, 1.1, 2.1, 3.3])", "The positions by the steps are the sums of <code>steps</code> up to each stop: 0, 1.1, 2.1 and 3.3 m.")],
  hints=[("np.shape(x_steps) == (3,)", "The door is missing. Put its position, 0, in front of the three sums.")], wrong=[("", "does not define"), ("x_steps = np.cumsum(steps)", "The door is missing"), ("x_steps = 7", "four positions"), ("x_steps = np.r_[0, steps]", "sums of")],
  ask=("The steps add up to 3.3 m and the tape says 3.0 m. All four measurements are equally good. Where is stop 3?", ["at 3.0 m, the tape is direct", "at 3.15 m, halfway", "at 3.075 m, nearer to the tape"], 2, "The way over the steps adds three errors, the tape has one. So the tape counts three times as much: 3.3 minus three quarters of 0.3. The next steps give the same number for every stop at once."),
  draw="corridor([(x_steps, 'steps', 'source'), ([0, tape], 'tape', 'target', [0, 3])])", done="The steps and the tape differ by 30 cm, which have to be divided among them."),
 dict(title="One measurement is one row", say="<p>The unknowns are the four positions, \\(\\mathbf x = (x_0, x_1, x_2, x_3)\\). The second step says \\(x_2 - x_1 = 1.0\\). Write its row, the four numbers that turn \\(\\mathbf x\\) into the thing that was measured.</p>",
  start="row = np.array([..., ..., ..., ...])", solution="row = np.array([0, -1, 1, 0])", look=["row"], checks=[("np.shape(row) == (4,) and np.isclose(np.asarray(row) @ [5, 6, 8, 9], 2)", "Test it: for positions 5, 6, 8, 9 the row should give 8 − 6 = 2.")],
  hints=[("np.shape(row) == (4,) and np.isclose(row @ [5, 6, 8, 9], -2)", "This gives x1 − x2. The step was measured forwards."), ("np.shape(row) == (4,) and np.isclose(row @ [5, 6, 8, 9], 8)", "This claims that stop 2 is at 1.0 m. The step only measured the distance between two stops.")], wrong=[("row = np.array([0, 1, -1, 0])", "forwards"), ("row = np.array([0, 0, 1, 0])", "distance between two")],
  show="print('for positions 5, 6, 8, 9 the row gives', row @ [5, 6, 8, 9])", done="The row of a GPS reading would have a single 1. This one also has a −1, because a step measures a difference."),
 dict(title="Stack them, weighted", say="<p>Write all four rows, the three steps and the tape. Then divide rows and values by the standard deviation <code>s</code>, so that every residual is counted in units of its own expected error.</p>",
  start="A = np.array([[-1, 1, 0, 0],\n              ...,\n              ...,\n              ...]) / s\ny = np.array([1.1, 1.0, 1.2, 3.0]) / s", solution="A = np.array([[-1, 1, 0, 0],\n              [0, -1, 1, 0],\n              [0, 0, -1, 1],\n              [-1, 0, 0, 1]]) / s\ny = np.array([1.1, 1.0, 1.2, 3.0]) / s", look=["A", "y"],
  checks=[("np.shape(A) == (4, 4) and np.shape(y) == (4,)", "Four measurements, four unknowns: A is 4 x 4."), ("np.allclose(A * s @ [5, 6, 8, 9], [1, 2, 1, 4])", "For positions 5, 6, 8, 9 the four rows should give 1, 2, 1 and, for the tape, 4."), ("np.allclose(A @ [5, 6, 8, 9], np.array([1, 2, 1, 4]) / s) and np.allclose(y, np.array([1.1, 1, 1.2, 3]) / s)", "Both the rows and the values have to be divided by s.")],
  hints=[("np.shape(A) == (4, 4) and np.allclose(A @ [5, 6, 8, 9], [1, 2, 1, 4])", "The rows are right. They still have to be divided by <code>s</code>, like the values."), ("np.shape(A) == (4, 4) and np.allclose((A * s @ [5, 6, 8, 9])[3], 9)", "The tape went from stop 0 to stop 3. Its row needs a −1 for stop 0.")], wrong=[("A = np.array([[-1, 1, 0, 0], [0, -1, 1, 0], [0, 0, -1, 1], [0, 0, 0, 1]]) / s\ny = np.array([1.1, 1.0, 1.2, 3.0]) / s", "went from stop 0")],
  done="The division by s is the weighting. A tape good to 1 cm would get a row ten times as large."),
 dict(title="Solve, and find a free direction", say="<p>The best \\(\\mathbf x\\) solves \\(H\\mathbf x = \\mathbf h\\) with \\(H = A^\\top A\\) and \\(\\mathbf h = A^\\top\\mathbf y\\). Before solving, look at the eigenvalues of \\(H\\). Take the eigenvector that belongs to the smallest one.</p>",
  start="H = ...\nh = ...\nsize, axis = np.linalg.eigh(H)\nfree = ...", solution="H = A.T @ A\nh = A.T @ y\nsize, axis = np.linalg.eigh(H)\nfree = axis[:, 0]", look=["H", "size", "free"],
  checks=[("np.shape(H) == (4, 4) and np.allclose(H, A.T @ A) and np.allclose(h, A.T @ y)", "H is AᵀA and h is Aᵀy."), ("np.shape(free) == (4,) and np.isclose(abs(free @ np.ones(4)), 2)", "The eigenvectors are the columns of <code>axis</code>, sorted by eigenvalue.")],
  hints=[("np.shape(free) == (4,) and np.allclose(free, axis[0])", "That is a row. <code>eigh</code> puts eigenvectors in columns.")], wrong=[("H = A.T @ A\nh = A.T @ y\nsize, axis = np.linalg.eigh(H)\nfree = axis[0]", "is a row")],
  ask=("Four measurements for four unknowns. Will H have an inverse?", ["yes, the numbers match", "no"], 1, "Counting is not enough. Every measurement is a difference between two stops, so nothing here says where the corridor itself is."),
  show="print('eigenvalues')\nprint(size.round(6) + 0.0)\nprint('free direction')\nprint(free.round(3))\nprint('everyone moves 50 m: residuals change by', np.abs(A @ (free * 100)).max().round(9))",
  draw="corridor([(x_steps, 'x', 'source'), (x_steps + 0.6, 'x, everyone moved', 'target')])", done="One eigenvalue is zero and its direction is (1, 1, 1, 1). Moving all four stops together changes no measurement, however many steps and tapes there are. Such a direction is called unobservable. The sign of an eigenvector is arbitrary, so your four numbers may all be negative."),
 dict(title="Fix the free direction", say="<p>The data cannot determine where the corridor is, so we choose it. Stop 0 is the door, and the door is at 0. Add that as a fifth measurement with a tiny standard deviation, and solve.</p>",
  start="A5 = np.vstack([A, np.array([...]) / 1e-4])\ny5 = np.r_[y, 0 / 1e-4]\nx = np.linalg.solve(..., ...)", solution="A5 = np.vstack([A, np.array([1, 0, 0, 0]) / 1e-4])\ny5 = np.r_[y, 0 / 1e-4]\nx = np.linalg.solve(A5.T @ A5, A5.T @ y5)", look=["x"],
  checks=[("np.shape(A5) == (5, 4) and np.shape(y5) == (5,)", "Five measurements now: A5 has five rows and y5 five values."), ("np.shape(x) == (4,) and np.allclose(x, [0, 1.025, 1.95, 3.075], atol=1e-6)", "Expected the door at 0 and stop 3 at 3.075. Is the new row a statement about stop 0 alone, and do <code>A5</code> and <code>y5</code> go into the solve?")],
  hints=[("'square' in _error", "<code>A5</code> has five rows and four columns, and <code>solve</code> wants a square matrix. Use A5ᵀA5 on the left and A5ᵀy5 on the right, as in the last step."), ("'Singular' in _error or np.linalg.matrix_rank(A5) < 4 or not np.isfinite(x).all()", "Still singular: the fifth row must be about one position, not about a difference, or the fifth row was left out of the solve."), ("np.shape(x) == (4,) and np.isclose(x[3], 0, atol=1e-3)", "This pins stop 3 to 0. The door is stop 0.")], wrong=[("A5 = np.vstack([A, np.array([0, 0, 0, 1]) / 1e-4])\ny5 = np.r_[y, 0 / 1e-4]\nx = np.linalg.solve(A5.T @ A5, A5.T @ y5)", "pins stop 3"), ("A5 = np.vstack([A, np.array([-1, 1, 0, 0]) / 1e-4])\ny5 = np.r_[y, 1.1 / 1e-4]\nx = np.linalg.solve(A.T @ A * 0, A.T @ y)", "Still singular")],
  show="print('positions')\nprint(x.round(4) + 0.0)\nprint('steps now')\nprint(np.diff(x).round(4))\nprint(f'tape would read {x[3] - x[0]:.3f}')", draw="corridor([(x_steps, 'steps alone', 'target'), (x, 'best answer', 'source')])", done="The 30 cm were shared equally among four equally good measurements, 7.5 cm each. Stop 3 is at 3.075, and stops 1 and 2 have moved too."),
 dict(title="The uncertainty", say="<p>The covariance of the answer is \\(C = H^{-1}\\). Its diagonal holds the variances. Compute the standard deviation of each stop.</p>", start="C = ...\nsd = ...", solution="C = np.linalg.inv(A5.T @ A5)\nsd = np.sqrt(np.diag(C))", look=["C", "sd"],
  checks=[("np.shape(sd) == (4,) and np.allclose(sd, np.sqrt(np.diag(np.linalg.inv(A5.T @ A5))))", "Invert the whole matrix first, then take the diagonal, then the root.")],
  hints=[("np.shape(sd) == (4,) and np.allclose(sd, 1 / np.sqrt(np.diag(A5.T @ A5)))", "This inverts the diagonal entries one by one. That is how sure you would be of one stop if all the others were known exactly, which is too confident."), ("np.shape(sd) == (4,) and np.allclose(sd, np.diag(np.linalg.inv(A5.T @ A5)))", "These are variances, in m². Take the square root.")],
  wrong=[("C = np.linalg.inv(A5.T @ A5)\nsd = 1 / np.sqrt(np.diag(A5.T @ A5))", "too confident"), ("C = np.linalg.inv(A5.T @ A5)\nsd = np.diag(C)", "variances")],
  ask=("Which stop is known worst, apart from the door?", ["stop 1, next to the door", "stop 2, in the middle", "all three the same"], 1, "Stop 1 is held by the door on one side and stop 3 by the tape. Stop 2 is furthest from both."),
  show="print('standard deviations (cm)')\nprint((sd * 100).round(1))", done="Stop 2 is the least certain, because it is furthest from the door and from the end of the tape."),
 dict(title="Test the claimed errors", say="<p>Each residual, divided by its standard deviation, should be about 1 in size. Add the squares of the four measurements. Compare with the degrees of freedom: 5 rows minus 4 unknowns.</p>", start="r = A5 @ x - y5\nchi2 = ...", solution="r = A5 @ x - y5\nchi2 = np.sum(r ** 2)", look=["r", "chi2"],
  checks=[("np.ndim(chi2) == 0 and np.isclose(chi2, 2.25, atol=1e-3)", "Square first, then add. The result is 4 times 0.75²."), ("_chi(_code)", "2.25 is right, and only by coincidence. This adds first and squares afterwards, so errors of opposite sign cancel. With residuals 3 and −3 it would report 0.")], hints=[], wrong=[("r = A5 @ x - y5\nchi2 = np.sum(r) ** 2", "cancel")],
  show="print('normalised residuals')\nprint(r.round(3) + 0.0)\nprint(f'sum of squares {chi2:.2f}, expected about 1')", done="2.25 where 1 is expected. With one degree of freedom that happens by chance in 13 % of cases, so the 10 cm are believable. With a claimed error of 2 cm the sum would be 56, which refutes the claim without any ground truth."),
 dict(title="Write it for any problem", say="<p>A walk of 11 minutes has hundreds of unknowns, and each measurement touches two or three. Building the whole <code>A</code> would waste memory. Add each measurement straight into <code>H</code> and <code>h</code>, at the places of the unknowns it touches. Return the residuals of step 7 too, one per measurement, for the test.</p>",
  start="def least_squares(factors, n):\n    H, h = np.zeros((n, n)), np.zeros(n)\n    for index, coef, value, sigma in factors:\n        c = np.asarray(coef, float) / sigma\n        H[...] += np.outer(c, c)\n        h[index] += ...\n    C = np.linalg.inv(H)\n    x = C @ h\n    r = [(np.dot(coef, x[index]) - value) / sigma\n         for index, coef, value, sigma in factors]\n    return x, C, np.array(r)",
  solution="def least_squares(factors, n):\n    H, h = np.zeros((n, n)), np.zeros(n)\n    for index, coef, value, sigma in factors:\n        c = np.asarray(coef, float) / sigma\n        H[np.ix_(index, index)] += np.outer(c, c)\n        h[index] += c * value / sigma\n    C = np.linalg.inv(H)\n    x = C @ h\n    r = [(np.dot(coef, x[index]) - value) / sigma\n         for index, coef, value, sigma in factors]\n    return x, C, np.array(r)", look=["x2"],
  checks=[("np.allclose(least_squares(walk, 4)[0], x, atol=1e-6)", "It should give the four positions from before."), ("np.allclose(np.diag(least_squares(walk, 4)[1]), np.diag(C), atol=1e-9)", "The positions are right, the covariance is not.")],
  hints=[("'broadcast' in _error or 'match' in _error", "<code>H[index, index]</code> means the two diagonal entries only, not the 2 x 2 block. <code>np.ix_(index, index)</code> selects the block of rows and columns."), ("not np.allclose(least_squares(walk, 4)[0], x, atol=1e-3) and np.allclose(least_squares(walk[:1] + [([0], [1], 0, 1e-4), ([2], [1], 0, 1), ([3], [1], 0, 1)], 4)[0][1], 0.11, atol=1e-3)", "The value has to be divided by sigma, like the coefficients.")],
  wrong=[("def least_squares(factors, n):\n    H, h = np.zeros((n, n)), np.zeros(n)\n    for index, coef, value, sigma in factors:\n        c = np.asarray(coef, float) / sigma\n        H[index, index] += np.outer(c, c)\n        h[index] += c * value / sigma\n    C = np.linalg.inv(H)\n    return C @ h, C", "diagonal entries"), ("def least_squares(factors, n):\n    H, h = np.zeros((n, n)), np.zeros(n)\n    for index, coef, value, sigma in factors:\n        c = np.asarray(coef, float) / sigma\n        H[np.ix_(index, index)] += np.outer(c, c)\n        h[index] += c * value\n    C = np.linalg.inv(H)\n    return C @ h, C", "divided by sigma")],
  show="x2, C2, r2 = least_squares(walk, 4)\nprint(x2.round(4) + 0.0)\nprint(f'sum of squares {np.sum(r2 ** 2):.2f}')", done="The hands-on page uses this function for 681 headings, a sensor bias and 42 revisits. The version in the repository also raises an error when the measurements leave a direction free, as in step 4.", file=LS1),
]
SETUP += "walk = [([0, 1], [-1, 1], 1.1, .1), ([1, 2], [-1, 1], 1.0, .1), ([2, 3], [-1, 1], 1.2, .1), ([0, 3], [-1, 1], 3.0, .1), ([0], [1], 0.0, 1e-4)]\n"
SETUP += '''def _chi(code):
    e = dict(np=np, A5=np.eye(2), x=np.array([3.0, 0.0]), y5=np.array([0.0, 3.0])); exec(code, e)
    return np.isclose(e["chi2"], 18)
'''
