"""Mistakes that the tests of Chapter 27's programming exercises have to catch (docs/tools/check_exercises.py)."""

MUTANTS = {
    "ch27-robust": {
        "the final scale from the first round": [("k * 2.0 ** np.arange(4, -1, -1)", "[k]")],
        "the wide scale to the end": [("k * 2.0 ** np.arange(4, -1, -1)", "[16 * k]")],
        "scales from narrow to wide": [("np.arange(4, -1, -1)", "np.arange(5)")],
        "every scale starts again from the guess": [("        for _ in range(20):", "        T = np.array(guess, float)\n        for _ in range(20):")],
        "Huber's weight": [("1 / (1 + (r / k) ** 2) ** 2", "np.minimum(1, k / np.maximum(np.abs(r), 1e-12))")],
        "Cauchy's weight, the square forgotten": [("(1 + (r / k) ** 2) ** 2", "(1 + (r / k) ** 2)")],
        "the slope of the cost and not the slope over r": [("return 1 / (1", "return r / (1")],
        "weights on the matrix only": [("-A.T @ (w * r)", "-A.T @ r")],
        "the step applied on the wrong side": [("T = exp(x) @ T", "T = T @ exp(x)")],
        "the step taken backwards": [("-A.T @ (w * r)", "A.T @ (w * r)")],
    },
    "ch27-gicp": {
        "thin along the surface, wide across": [("np.eye(3) - (1 - e) * N", "e * np.eye(3) + (1 - e) * N")],
        "no thickness at all": [("(1 - e) * N", "1.0 * N")],
        "thickness counted twice": [("(1 - e) * N", "(1 - 2 * e) * N")],
        "covariances where their inverse belongs": [("np.linalg.inv(disc(Nq, e) + disc(Ns, e))", "disc(Nq, e) + disc(Ns, e)")],
        "the target's surface only": [("disc(Nq, e) + disc(Ns, e)", "2 * disc(Nq, e)")],
        "the source's surface only": [("disc(Nq, e) + disc(Ns, e)", "2 * disc(Ns, e)")],
        "all directions alike: point to point": [("np.linalg.inv(disc(Nq, e) + disc(Ns, e))", "np.tile(np.eye(3), (len(S), 1, 1))")],
        "the turn with the wrong sign": [("= z, -y", "= -z, y"), ("= -z, x", "= z, -x"), ("= y, -x", "= -y, x")],
        "the step taken backwards": [("np.linalg.solve(H, -g)", "np.linalg.solve(H, g)")],
        "shift before turn": [("return np.linalg.solve(H, -g)", "return np.roll(np.linalg.solve(H, -g), 3)")],
    },
}
