"""Mistakes that the tests of Chapter 28's programming exercises have to catch (docs/tools/check_exercises.py)."""

MUTANTS = {
    "ch28-frames": {
        "compares with the last keyframe only": [("K = X[frames]", "K = X[frames[-1:]]")],
        "drops the oldest": [("frames.pop(int(np.argmax(far)))", "frames.pop(0)")],
        "drops the nearest": [("np.argmax(far)", "np.argmin(far)")],
        "never drops": [("if len(frames) > most:", "if False:")],
        "ignores the direction": [(" & (cosine > limit + 1e-9)", "")],
        "ignores the place": [("(far < metres - 1e-9) & ", "")],
        "needs a new place and a new direction": [("(far < metres - 1e-9) & (cosine", "(far < metres - 1e-9) | (cosine")],
        "half angles": [("np.cos(np.radians(degrees))", "np.cos(np.radians(degrees / 2))")],
        "one list for all sweeps": [("history.append(list(frames))", "history.append(frames)")],
        "distance along x only, counted from the start": [("np.linalg.norm(K[:, :3, 3] - now[:3, 3], axis=1)", "np.abs(np.linalg.norm(K[:, :3, 3], axis=1) + now[0, 3])")],
        "angles added up over the whole walk": """
import numpy as np
def keep_frames(X, metres=1.0, degrees=20.0, most=30):
    frames, history, total, seen = [], [], 0.0, []
    for k, now in enumerate(X):
        if k:
            D = X[k - 1][:3, :3].T @ now[:3, :3]
            total += np.degrees(np.arctan2(D[1, 0], D[0, 0]))
        seen.append(total)
        near = [np.linalg.norm(X[j, :3, 3] - now[:3, 3]) < metres - 1e-9 and abs(seen[j] - total) < degrees - 1e-9 for j in frames]
        if not any(near):
            frames.append(k)
            if len(frames) > most:
                frames.pop(int(np.argmax([np.linalg.norm(X[j, :3, 3] - now[:3, 3]) for j in frames])))
        history.append(list(frames))
    return history
""",
    },
    "ch28-lost": {
        "a fixed limit of 15 cm": [("max(worse) > 5", "rms[k] > 0.15")],
        "fixed limits of 15 cm and 40 %": [("max(worse) > 5", "(rms[k] > 0.15) or (share[k] < 0.4)")],
        "fixed limits of 10 cm and 40 %": [("max(worse) > 5", "(rms[k] > 0.10) or (share[k] < 0.4)")],
        "fixed limits of 25 cm and 40 %": [("max(worse) > 5", "(rms[k] > 0.25) or (share[k] < 0.4)")],
        "a fixed limit of 8 cm": [("max(worse) > 5", "rms[k] > 0.08")],
        "watches the residual only": [("max(worse) > 5", "worse[0] > 5")],
        "watches the matched share only": [("max(worse) > 5", "worse[1] > 5")],
        "the share with the wrong sign": [("beyond(-share[past], -share[k])", "beyond(share[past], share[k])")],
        "one sweep is enough": [("if bad == row:", "if bad == 1:")],
        "suspicious sweeps counted over the whole run": [("            bad = 0\n", "")],
        "returns the sweep of the alarm": [("return k - row + 1", "return k")],
        "off by one": [("return k - row + 1", "return k - row")],
        "two scatters are enough": [("max(worse) > 5", "max(worse) > 1")],
        "compares with the first sweeps for ever": [("good[-window:]", "good[:window]")],
        "no lower limit for the scatter": [("max(scatter, floor * abs(middle))", "scatter")],
        "looks at the whole run, future included": [("past = good[-window:]", "past = np.arange(len(rms))")],
        "mean and standard deviation of the last ten sweeps, bad ones included": [
            ("past = good[-window:]", "past = np.arange(k - 10, k)"), ("np.median(past)", "np.mean(past)"),
            ("1.4826 * np.median(np.abs(past - middle))", "np.std(past)")],
    },
    "ch28-step-sigma": {
        "not divided by the root of n": [("axis=0) / n)", "axis=0))")],
        "divided by n": [("np.sqrt(np.mean(angles**2, axis=0) / n)", "np.sqrt(np.mean(angles**2, axis=0)) / n")],
        "compares poses and not motions": [("np.swapaxes(turn(G), 1, 2) @ turn(X)", "np.swapaxes(G[:, :3, :3], 1, 2) @ X[:, :3, :3]")],
        "motions in the world": [("np.swapaxes(T[:-n, :3, :3], 1, 2) @ T[n:, :3, :3]", "T[n:, :3, :3] @ np.swapaxes(T[:-n, :3, :3], 1, 2)")],
        "the standard deviation, which hides a constant error": [("np.sqrt(np.mean(angles**2, axis=0) / n)", "angles.std(axis=0) / np.sqrt(n)")],
        "radians": [("np.degrees(Rotation.from_matrix(error).as_rotvec())", "Rotation.from_matrix(error).as_rotvec()")],
        "one number for all axes": [("np.mean(angles**2, axis=0)", "np.full(3, np.mean(angles**2))")],
        "single steps, whatever n": [("T[:-n, :3, :3]", "T[:-1, :3, :3]"), ("T[n:, :3, :3]", "T[1:, :3, :3]")],
    },
}
