"""Mistakes that the tests of Chapter 26's programming exercises have to catch (docs/tools/check_exercises.py)."""

MUTANTS = {
    "ch26-root": {
        "the plain update, then a root of its result": """
import numpy as np
from recon3d.estimate import predict, update
def square_root(P):
    size, axis = np.linalg.eigh((P + P.T) / 2)
    return axis * np.sqrt(np.maximum(size, 0))
def predict_root(m, L, F, u, Lq):
    m, P = predict(m, L @ L.T, F, u, Lq @ Lq.T)
    return m, square_root(P)
def update_root(m, L, H, z, Lr):
    m, P = update(m, L @ L.T, H, z, Lr @ Lr.T)
    return m, square_root(P)
""",
        "the long form of the covariance, then its root": """
import numpy as np
from recon3d.estimate import predict
def square_root(P):
    size, axis = np.linalg.eigh((P + P.T) / 2)
    return axis * np.sqrt(np.maximum(size, 0))
def predict_root(m, L, F, u, Lq):
    m, P = predict(m, L @ L.T, F, u, Lq @ Lq.T)
    return m, square_root(P)
def update_root(m, L, H, z, Lr):
    P, R = L @ L.T, Lr @ Lr.T
    K = np.linalg.solve(H @ P @ H.T + R, H @ P).T
    A = np.eye(len(m)) - K @ H
    return m + K @ (z - H @ m), square_root(A @ P @ A.T + K @ R @ K.T)
""",
        "roots added instead of joined": [("narrow(np.hstack([F @ L, Lq]))", "F @ L + Lq")],
        "Q passed on as if it were a root of itself": [("[F @ L, Lq]", "[F @ L, Lq @ Lq.T]")],
        "R in place of its root": [("[[Lr, H @ L]", "[[Lr @ Lr.T, H @ L]")],
        "the root returned transposed": [('mode="r").T', 'mode="r")')],
        "the gain without dividing by S": [("G @ np.linalg.solve(S, z - H @ m)", "G @ (z - H @ m)")],
        "the gain divided by S twice": [("np.linalg.solve(S, z - H @ m)", "np.linalg.solve(S @ S.T, z - H @ m)")],
        "the innovation with the wrong sign": [("z - H @ m", "H @ m - z")],
    },
    "ch26-smooth": {
        "compares with the belief after the reading": [("before[k + 1]", "after[k + 1]")],
        "returns the filter's beliefs": [("return done[::-1]", "return after")],
        "returned from last to first": [("done[::-1]", "done")],
        "corrects with the filter's next belief and not the smoothed one": [("done[-1]\n", "after[k + 1]\n")],
        "F of the wrong step, transposed": [("F[k + 1] @ P", "F[k + 1].T @ P")],
        "the gain not transposed": [("F[k + 1] @ P).T", "F[k + 1] @ P)")],
        "covariance corrected the wrong way": [("(P_known - P_next)", "(P_next - P_known)")],
        "covariance left as the filter had it": [("P + G @ (P_known - P_next) @ G.T", "P")],
        "forgets that the next state is itself uncertain": [("(P_known - P_next)", "(-P_next)")],
    },
    "ch26-split": {
        "the covariance of neighbours with its sign": [("-np.mean(d[1:] * d[:-1])", "np.mean(d[1:] * d[:-1])")],
        "one reading error per difference": [("2 * len(d) * r", "len(d) * r")],
        "reading noise left in q": [(" - 2 * len(d) * r", "")],
        "steps taken as evenly spaced": [("np.sum(h)", "(len(d) * np.median(h))")],
        "per step and not per second": [("np.sum(h)", "len(d)")],
        "standard deviations returned": [("return q, r", "return q**0.5, r**0.5")],
        "may return a negative q": [("q = max((np.sum(d**2) - 2 * len(d) * r) / np.sum(h), 0)", "q = (np.sum(d**2) - 2 * len(d) * r) / np.sum(h)")],
        "may return a negative r": [("max(-np.mean(d[1:] * d[:-1]), 0)", "-np.mean(d[1:] * d[:-1])")],
    },
}
