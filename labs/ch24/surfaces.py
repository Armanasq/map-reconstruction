"""Why do ground and walls give different values of b - c (Section 24.6)? Three rivals: the surface itself, errors of the
poses, and a range error of the sensor that changes with distance.

    python -W error -m labs.ch24.surfaces OUT.json [--smoke] [--stability]

Data: 300 sweeps, 60 from each of the walk's five visits to the 10 m square at (-30, 5), as in Section 24.2. The smoke run
takes every fifth of them. The survey is not read.

Unknowns: d = (b - c of the ground) - (b - c of the walls), b - c of the walls, kappa, one position per patch and side, and
    fixed        nothing else
    visits       six pose parameters per visit
    sweeps       six pose parameters per sweep
    range        poses fixed, one free function of range f(rho) for both surfaces instead of b - c and kappa
    range+visits, range+sweeps   both
Position parameters are eliminated exactly, pose parameters by a Schur complement with a weak prior (RIDGE), because a
shift of everything changes no residual. Standard errors: bootstrap over patches with the poses estimated again in each
draw. Patches of one visit share its pose error, so with fixed poses these errors are too small; the split by visit shows
by how much.

Checks, written before the first run:
K1  the fixed fit gives 4.33 and 1.53 cm, as Section 24.6 prints from the lab's own fit, within 0.05 cm
K2  made-up returns with a constant offset of 3 cm and exact poses: d within 3 standard errors of 0 in every variant
K3  the free-pose difference agrees within 2 combined standard errors with 0.58 (0.57) cm, which a separate program
    had found before
Power: made-up returns whose ground has 2.8 cm more than the walls. A variant can speak against the surface only if it
finds 2.8 cm there within 2 standard errors.
After the first smoke run: K2 failed for `sweeps` (0.27 (0.08) cm) and the power criterion for four variants, by 0.12 to 0.3 cm.
Test of the cause, rule written before it ran: the patches are found again in the noisy returns. With the true planes the
bias of `sweeps` must fall below 3 standard errors, otherwise the search is not the cause.
After the full run: with both the poses and the range function free d is back at 2.9 (0.5) cm. Rule for --stability, written
before it ran: this speaks for the surface only if it exceeds 2 standard errors also when these come from leaving out one
visit at a time, and with other knots. Otherwise the question stays undecided.
Reading: |d| < 2 standard errors with power present means that a surface effect of this size is not needed once the
variant's extra unknowns are allowed. If that holds for the poses and for the range function, the two stay undecided.
"""
import json, sys
from pathlib import Path
import numpy as np
from recon3d.observations import square_returns
from labs.ch24 import rangeerr as lab

VISITS = [(1, 210), (1789, 2016), (3787, 4099), (4100, 4498), (6594, 6827)]
CORNER, SIZE = np.array([-30.0, 5.0]), 10
KNOTS = np.array([2.0, 3.0, 4.5, 7.0, 10.0, 15.0])                            # of f(rho), constant beyond the ends
VARIANTS = {"fixed": (0, None), "visits": (0, "visit"), "sweeps": (0, "sweep"),
            "range": (1, None), "range+visits": (1, "visit"), "range+sweeps": (1, "sweep")}
RIDGE, NOISE = 1e-6, 0.012
lab.THICK = 0.025                                                            # as in Section 24.2


def prepare(p, o, sweep, planes=None):
    """Columns of all returns on patches within 80 degrees of the normal, ground and walls only. `planes` replaces the patches
    found in p by known ones (patch of every return, normals, centres)."""
    patch, normal, centre = planes or lab.patches(p)[:3]; i = np.flatnonzero(patch >= 0); up = np.abs(normal[patch[i], 2])
    i = i[(up > 0.95) | (up < 0.3)]; y, X, _, nu = lab.design(p[i], o[i], patch[i], normal, centre)
    k = np.abs(nu) > lab.MAXINC; i, y, nu, rho = i[k], y[k], nu[k], (X[k, 0] / nu[k]); n = normal[patch[i]]
    hats = np.stack([np.interp(rho, KNOTS, e) for e in np.eye(len(KNOTS))], 1)
    return dict(i=i, y=y, nu=nu, rho=rho, ground=np.abs(n[:, 2]) > 0.95, sweep=sweep[i],
                visit=np.searchsorted([a for a, _ in VISITS], sweep[i], side="right"),
                group=np.unique(2 * patch[i] + (nu > 0), return_inverse=True)[1].ravel(),
                flat=np.c_[nu, nu * rho], hats=nu[:, None] * hats, pose=np.c_[n, np.cross(p[i] - o[i], n)])


def solve(D, variant, draws, rng, keep=None):
    """Estimate and standard error of (d, then b - c of the walls and kappa, or f at the knots)."""
    curve, pose = VARIANTS[variant]; k = slice(None) if keep is None else keep; nu = D["nu"][k]
    main = np.c_[nu * D["ground"][k], D["hats"][k] if curve else D["flat"][k]]
    g = np.unique(D["group"][k], return_inverse=True)[1].ravel(); m = g.max() + 1; q = main.shape[1] + 1
    s = np.unique(D[pose][k], return_inverse=True)[1].ravel() if pose else np.zeros(len(g), int); ns = s.max() + 1
    Z = np.c_[main, D["y"][k], D["pose"][k]] if pose else np.c_[main, D["y"][k]]; K = Z.shape[1]
    cell, c = np.unique(g * ns + s, return_inverse=True); c = c.ravel(); cg, cs = cell // ns, cell % ns; B = np.empty((len(cell), K, K))
    for a in range(K):
        for b in range(a, K):
            B[:, a, b] = B[:, b, a] = np.bincount(c, Z[:, a] * Z[:, b], len(cell))
    one = np.stack([np.bincount(c, Z[:, a], len(cell)) for a in range(K)], 1); count = np.bincount(g, minlength=m)
    A = np.zeros((m, q)); np.add.at(A, cg, one[:, :q]); J = np.zeros((m, ns, K - q)); J[cg, cs] = one[:, q:]; J = J.reshape(m, -1)

    def once(w):
        v = w[cg]; h = (w / count)[:, None]; MM = np.einsum("c,cab->ab", v, B[:, :q, :q]) - A.T @ (h * A)
        if pose:
            P = np.zeros((ns, 6, 6)); np.add.at(P, cs, v[:, None, None] * B[:, q:, q:]); N = -(J.T @ (h * J))
            R = np.zeros((ns, 6, q)); np.add.at(R, cs, v[:, None, None] * B[:, q:, :q]); R = R.reshape(-1, q) - J.T @ (h * A)
            j = (np.arange(ns)[:, None, None] * 6 + np.arange(6)[:, None], np.arange(ns)[:, None, None] * 6 + np.arange(6))
            N[j] += P; N[np.diag_indices(len(N))] += RIDGE * np.trace(N) / len(N); MM = MM - R.T @ np.linalg.solve(N, R)
        return np.linalg.solve(MM[:-1, :-1], MM[:-1, -1])

    beta = once(np.ones(m)); again = [once(np.bincount(rng.integers(0, m, m), minlength=m).astype(float)) for _ in range(draws)]
    return beta, np.std(again, axis=0, ddof=1) if draws else None


def stability(D):
    """d without one visit at a time, its jackknife standard error, d from every other sweep, and d with other knots (cm)."""
    out, number = {}, np.unique(D["sweep"], return_inverse=True)[1].ravel()
    for name in ("fixed", "sweeps", "range", "range+sweeps"):
        one = lambda D, keep=None: 100 * solve(D, name, 0, None, keep)[0][0]
        d = np.array([one(D, np.flatnonzero(D["visit"] != v)) for v in range(1, 6)])
        out[name] = dict(without_visit=d.tolist(), se_visits=float(np.sqrt(0.8 * np.sum((d - d.mean()) ** 2))), halves=[one(D, np.flatnonzero(number % 2 == h)) for h in (0, 1)])
        if VARIANTS[name][0]:
            other = np.array([2.0, 3.5, 6.0, 12.0]); hats = D["nu"][:, None] * np.stack([np.interp(D["rho"], other, e) for e in np.eye(4)], 1)
            out[name]["other_knots"] = one(D | dict(hats=hats))
        print(name, out[name], flush=True)
    return out


def report(D, draws, seed=1, only=VARIANTS):
    out = {}
    for name in only:
        beta, se = solve(D, name, draws, np.random.default_rng(seed)); out[name] = dict(d_cm=100 * beta[0], se_cm=100 * se[0])
        if not VARIANTS[name][0]:
            out[name] |= dict(walls_cm=100 * beta[1], ground_cm=100 * (beta[0] + beta[1]), kappa=beta[2])
        else:
            out[name] |= dict(f_cm=(100 * (beta[1:] - beta[2])).tolist(), f_se_cm=(100 * se[1:]).tolist())
    return out


def made_up(p, o, sweep, error, rng, visit_pose=(0, 0), sweep_pose=(0, 0)):
    """The real geometry with known ranges: exact points on the patches, `error(rho, ground)` and noise along the beam, then
    pose errors (m, degrees per axis) per visit about the square's centre and per sweep about the sensor."""
    patch, normal, centre, _ = lab.patches(p); i = np.flatnonzero(patch >= 0); n = normal[patch[i]]; o, d = o[i], p[i] - o[i]
    u = d / np.linalg.norm(d, axis=1)[:, None]; nu = (n * u).sum(1); k = np.abs(nu) > 0.1; i, n, o, u, nu = i[k], n[k], o[k], u[k], nu[k]
    rho = (n * (centre[patch[i]] - o)).sum(1) / nu; s = sweep[i]; rho = rho + error(rho, np.abs(n[:, 2]) > 0.95) + rng.normal(0, NOISE, len(i))
    q = o + rho[:, None] * u; middle = np.r_[CORNER + SIZE / 2, 0]; v = np.searchsorted([a for a, _ in VISITS], s, side="right")
    for (shift, turn), label, about in ((sweep_pose, s, o), (visit_pose, v, middle)):
        if shift or turn:
            number = np.unique(label, return_inverse=True)[1].ravel(); m = number.max() + 1
            t, w = rng.normal(0, shift, (m, 3))[number], np.radians(rng.normal(0, turn, (m, 3)))[number]
            q, o = q + np.cross(w, q - about) + t, o + np.cross(w, o - about) + t
    return q, o, s, (patch[i], normal, centre)


def main(path, smoke, stable):
    step = 5 if smoke else 1; draws = 20 if smoke else 60
    ids = np.concatenate([np.linspace(a, b, 60).astype(int)[::step] for a, b in VISITS]); o, p, sweep = square_returns("kb04", ids, CORNER, SIZE)
    D = prepare(p, o, sweep); out = dict(smoke=smoke, sweeps=len(ids), returns=len(D["y"]), real=report(D, 2 if stable else draws))
    if stable:                                                                # a run of its own, for the time limit
        out["stability"] = stability(D); Path(path).write_text(json.dumps(out, indent=1)); return
    if smoke:
        out["note"] = "K1 refers to the full run"
    r = {k: np.percentile(D["rho"][D["ground"] == g], [5, 50, 95]).round(2).tolist() for k, g in (("ground", True), ("walls", False))}; out["range_5_50_95_m"] = r
    out["by_visit"] = {}
    for v in range(1, 6):
        b, s = solve(D, "fixed", draws, np.random.default_rng(1), np.flatnonzero(D["visit"] == v)); out["by_visit"][v] = dict(d_cm=100 * b[0], se_cm=100 * s[0])
    d = np.array([x["d_cm"] for x in out["by_visit"].values()]); out["visits_mean_cm"], out["visits_se_cm"] = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    print(json.dumps({k: v for k, v in out.items()}, indent=1), flush=True)
    worlds = {"constant 3 cm": (lambda rho, g: 0.03 + 0 * rho, {}, 1), "ground 2.8 cm more": (lambda rho, g: 0.015 + 0.028 * g, {}, 1),
              "2 cm at 3 m, fading": (lambda rho, g: 0.02 * np.exp(-(rho - 3) / 2), {}, 1),
              "constant 3 cm, poses wrong": (lambda rho, g: 0.03 + 0 * rho, dict(visit_pose=(0.01, 0.15), sweep_pose=(0.01, 0.1)), 4)}
    out["made_up"] = {}
    for name, (error, poses, times) in worlds.items():
        for j in range(times):
            q, a, s, planes = made_up(p, o, sweep, error, np.random.default_rng(100 + j), **poses); D = prepare(q, a, s); key = name if times == 1 else f"{name} ({j + 1})"
            out["made_up"][key] = report(D, 10 if smoke else 12)
            print(key, {k: (round(v["d_cm"], 2), round(v["se_cm"], 2)) for k, v in out["made_up"][key].items()}, flush=True)
            if name == "constant 3 cm":                                      # K2 with the true planes: is the bias the search?
                out["true_planes"] = report(prepare(q, a, s, planes), 10 if smoke else 12, only=("fixed", "sweeps"))
                print("with the true planes", out["true_planes"], flush=True)
    f, c = out["real"], out["made_up"]
    out["checks"] = dict(K1=bool(abs(f["fixed"]["ground_cm"] - 4.33) < 0.05 and abs(f["fixed"]["walls_cm"] - 1.53) < 0.05),
                         K2={k: bool(abs(v["d_cm"]) < 3 * v["se_cm"]) for k, v in c["constant 3 cm"].items()},
                         K3=bool(abs(f["sweeps"]["d_cm"] - 0.58) < 2 * np.hypot(f["sweeps"]["se_cm"], 0.57)),
                         power={k: bool(abs(v["d_cm"] - 2.8) < 2 * v["se_cm"]) for k, v in c["ground 2.8 cm more"].items()})
    print(json.dumps(out["checks"], indent=1)); Path(path).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv, "--stability" in sys.argv)
