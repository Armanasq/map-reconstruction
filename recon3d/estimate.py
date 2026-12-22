"""Linear estimation: a set of weighted measurements solved at once, and the same thing one measurement at a time. Written in Chapter 26.

A factor is one measurement: (index, coefficients, value, sigma), meaning sum(coefficients * x[index]) = value + noise of
standard deviation sigma.
"""
import numpy as np


def least_squares(factors, n):
    """The most probable x (n,) given the factors, its covariance (n, n) and the normalised residual of every factor."""
    H, h = np.zeros((n, n)), np.zeros(n)
    for index, coef, value, sigma in factors:
        c = np.asarray(coef, float) / sigma
        H[np.ix_(index, index)] += np.outer(c, c)
        h[index] += c * value / sigma
    weight = np.sqrt(np.diag(H))
    if (weight == 0).any():
        raise ValueError(f"no measurement touches unknowns {np.flatnonzero(weight == 0).tolist()}")
    size, axis = np.linalg.eigh(H / np.outer(weight, weight))         # scaled, so that metres and radians can share a matrix
    if size[0] < 1e-12:
        moved = np.flatnonzero(np.abs(axis[:, 0]) > 1e-3)
        raise ValueError(f"these measurements leave a direction free; it moves {len(moved)} of the {n} unknowns, among them {moved[:5].tolist()}")
    C = np.linalg.inv(H); x = C @ h
    r = np.array([(np.dot(coef, x[index]) - value) / sigma for index, coef, value, sigma in factors])
    return x, C, r


def predict(m, P, F, u, Q):
    """The belief (m, P) after a motion x -> F x + u with noise covariance Q."""
    return F @ m + u, F @ P @ F.T + Q


def update(m, P, H, z, R):
    """The belief (m, P) after a measurement z = H x with noise covariance R."""
    S = H @ P @ H.T + R
    K = np.linalg.solve(S, H @ P).T
    return m + K @ (z - H @ m), (np.eye(len(m)) - K @ H) @ P
