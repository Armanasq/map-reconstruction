"""Chapter 6 lab, part 3: the range noise again, with every firing counted once.

    python -m labs.ch06.noise_copies CH01_RUN LABELS OUT_DIR [--smoke]

labs/ch06/noise.py sends every record of a sweep into its patches. In dual-return mode 96 % of the firings are recorded
twice with the same range, so a patch of 14 records holds about 7 measurements. Centring on the median takes more of the
spread away than 14 independent returns would lose, and the factor `shrink` measured there gives each copy a noise of its
own, so it corrects too little. Here the second copy goes first (recon3d.spires.dual_duplicate_mask). The rest is as in
noise.py: same sweeps, same matching, same patches (0.5 m cell of one sweep, at least 10 returns, now independent ones),
same estimator (1.4826 x MAD of the residuals centred on the patch median), divided by what unit noise reads on the same
patches. The record of noise.py stays as it is.

Rules, written before the first run
 E1 (another program's record) with the copies left in, every bin of results/ch06/noise/full/noise.json is found again:
    counts within 0.1 %, spread within 0.5 %. Full run only.
 E2 (planted noise) every firing gets Gaussian noise of 1.2 cm along its beam, the same for both copies, and every patch
    an offset of 3 cm. Corrected, every bin with 10,000 returns or more reads 1.2 cm within 4 %, and 2 to 10 m below 30 deg
    within 2 %. Reported beside it: what the method of noise.py makes of the same noise, which does not depend on range.
 E3 (planted noise) 3 cm added along every beam raises the corrected 2 to 10 m value to sqrt(s^2 + 3^2) within 3 %.
 E4 (pairs) the difference of two returns drawn from one patch needs no centre and no correction: 1.4826 x median |diff| /
    sqrt 2 agrees with the corrected value within 3 % at 2 to 10 m below 30 deg. If not, the noise is not Gaussian or not
    independent within a patch.
 Trend, the rule of 22 Dec unchanged: ratio of 10-15 m to 4-6 m below 15 deg. 0.90 or more: the fall with range was made
    by the estimator. Below 0.85: it was not. Between: undecided. 95 % interval from resampling blocks of 10 sweeps.

Incidence. The spread along the normal is divided by cos i, which multiplies anything that does not lie along the beam by
up to 8 beyond 75 deg. Models for the spread along the normal, all with one noise s_b per range band (2-4, 4-6, 6-10,
10-15 m) and one shared parameter, fitted to log spreads in 5 deg bins with 1,000 returns or more:
    rough    s_n^2 = (s_b cos i)^2 + s^2            constant beam noise, constant roughness s across the surface
    smear    s_beam^2 = s_b^2 + (k r tan i)^2       beam noise that grows with the smear of the spot (Section 6.3)
    power    s_beam = s_b (cos i)^-a                beam noise that grows as the echo gets weaker
    none     s_beam = s_b
    both     rough and power together
Within one range band `smear` is the same function of i as `rough`, with s = k r: only the bands together tell them apart.
 M0 (planted) with s_b = 1.2 cm and s = 0.35 cm planted, `rough` finds both within 5 %, and the 95 % interval of a in
    `both` holds 0. With s_b = 1.2 cm and a = 0.3 planted, without roughness, it holds 0.3.
 M1 `rough` explains the bins if it was fitted on the even blocks of 10 sweeps and predicts the odd ones with an rms error
    of at most 5 % and no bin worse than 15 %.
 M2 `rough` is preferred to a rival if its error on the odd blocks is smaller in at least 95 % of the resamplings.
 M3 a growth of the beam noise is found if the 95 % interval of a in `both` leaves out 0.
Reported too: s with the residual taken from the mean plane of the 32 survey points in place of the nearest point. If the
scatter of single survey points were the cause of s, s would fall.
SMOKE: 20 sweeps; E1 is not computed, and blocks are 2 sweeps.

History. The smoke run passed E2 to E4 and failed M0 (1.17, 1.17 and 1.16 cm found for 1.2, 0.36 for 0.35, and nonsense in
the band 10-15 m, which had no bin). M0 now judges only bands that have bins. Cause of the rest tested in
labs/ch06/diag_planted.py: over 40 new draws on the same 20 sweeps the fit is right on average within 0.8 % and scatters by
1.5 to 5 %, so 20 sweeps are too few for a tolerance of 5 %, and the fit is not biased. M1 cannot be met there either.
The first full run passed E1 to E4 and M0, and left two questions, for which three things were added. Every rule above is
unchanged.
 1. Once the copies are gone only 593 returns at 10 to 15 m lie in patches of 10 or more, and the factor there, from one
    draw of unit noise, was 0.82 between neighbours of 0.90. The ratio, 0.87 (0.79 to 1.01), was undecided. The factor is
    now the mean over 10 draws.
 2. Pairs. The estimator of E4 needs no patch of 10, so it is also run on every patch of 2 or more. Trend by pairs: the
    same two limits on the same two bins. Known answer: the planted 1.2 cm is read within 3 % in both.
 3. M1 failed: rms 9.1 %, worst bin 29 %. Possible cause: the odd blocks are other places than the even ones, and no
    model fitted on one half can predict the other better than the halves agree. Test: `repeat` is the rms difference of
    the two halves bin by bin, without any model. H_places: it is at least 0.8 of the rms error of `rough`. Otherwise the
    form of the model is at fault.
The second full run: E1 to E4 and M0 pass. M1 fails, rms 8.7 %, worst bin 30 %. H_places holds: the halves differ by
9.8 %, 1.13 of the model's error. M2 prefers `rough` to `none` and cannot tell it from `smear` or `power`. M3 finds no
growth. Trend: 0.81 (0.74 to 0.95) on patches of 10, 'not the estimator'; 0.915 (0.876 to 0.964) by pairs, 'estimator'.
Afterwards labs/ch01/build_data.py load_tls was changed to read the survey in pieces; this program does not call it.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from recon3d import geom, spires
from recon3d.pcd import xyz
from recon3d.runrec import RunRecord
from labs.ch06.noise import I_EDGES, R_EDGES, robust_sd

OLD = Path(__file__).resolve().parents[2] / "results/ch06/noise/full/noise.json"
BANDS, FINE = np.array([2, 4, 6, 10, 15]), np.arange(0, 91, 5)
STEP, HALF = 5e-5, 0.2                                      # histogram of centred residuals: 0.05 mm, +-20 cm


def groups(key):
    """Order that sorts by patch, start and size of each patch, and each element's patch number."""
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    return np.r_[0, np.cumsum(cnt)[:-1]], cnt, inv


def centre(v, g):
    start, cnt, inv = g
    s = v[np.lexsort((v, inv))]
    return v - (0.5 * (s[start + (cnt - 1) // 2] + s[start + cnt // 2]))[inv]


def factor(units, b):
    return float(np.mean([robust_sd(u[b]) for u in units]))


def table(c, resid, units, g):
    """Spread per range and incidence bin, as read and corrected."""
    ok = g[1][g[2]] >= 10; out = []
    for r0, r1 in zip(R_EDGES[:-1], R_EDGES[1:]):
        for i0, i1 in zip(I_EDGES[:-1], I_EDGES[1:]):
            b = ok & (c["r"] >= r0) & (c["r"] < r1) & (c["inc"] >= i0) & (c["inc"] < i1)
            if b.sum() >= 200:
                rd, sh = robust_sd(resid[b] / c["cos"][b]) * 100, factor(units, b)
                out.append(dict(r=[r0, r1], inc=[i0, i1], n=int(b.sum()), median_patch=int(np.median(g[1][g[2]][b])), sd_normal_cm=robust_sd(resid[b]) * 100,
                                sd_range_cm=rd, shrink=sh, corrected_cm=rd / sh, normal_corrected_cm=robust_sd(resid[b]) * 100 / sh,
                                intensity_p50=float(np.median(c["it"][b])), share_255=float((c["it"][b] >= 255).mean())))
    return out


def pick(tab, r, inc=(0, 15), key="corrected_cm"):
    return next((q[key] for q in tab if q["r"] == list(r) and q["inc"] == list(inc)), None)


# ---- models of the spread along the normal; p[:4] = beam noise per band (cm), then the shared parameters
def model(kind, p, band, ci, r):
    sb = np.abs(p[:4])[band]
    if kind == "none":
        return sb * ci
    if kind == "rough":
        return np.hypot(sb * ci, p[4])
    if kind == "smear":
        return np.hypot(sb * ci, p[4] * r * np.sqrt(1 - ci ** 2))
    if kind == "power":
        return sb * ci ** (1 - p[4])
    return np.hypot(sb * ci ** (1 - p[5]), p[4])                                    # both


START = dict(none=[], rough=[0.3], smear=[0.05], power=[0.1], both=[0.3, 0.05])


def fit(kind, sn, band, ci, r):
    f = lambda p: np.log(model(kind, p, band, ci, r) / sn)
    return least_squares(f, np.r_[np.full(4, 1.1), START[kind]], x_scale=np.r_[np.ones(4), np.full(len(START[kind]), 0.2)]).x


class Bins:
    """Histogram of centred residuals per block of sweeps and (band, 5 deg) bin, so that a resampling is a weighted sum."""
    def __init__(self, c, ok, units, block):
        self.nb = int(block.max()) + 1; k = np.digitize(c["r"], BANDS) - 1; a = np.minimum((c["inc"] / 5).astype(int), 17)
        ok = ok & (k >= 0) & (k < 4); b = k * 18 + a; n = np.bincount(b[ok], minlength=72); self.use = np.nonzero(n >= 1000)[0]; self.n = n[self.use]
        at = np.full(72, -1); at[self.use] = np.arange(len(self.use)); self.m = ok & (at[np.where(ok, b, 0)] >= 0); self.i = at[b[self.m]]; self.bl = block[self.m]
        mean = lambda v: np.bincount(self.i, v[self.m]) / self.n
        self.band, self.ci, self.r = self.use // 18, mean(c["cos"]), mean(c["r"])
        kept = [u[self.m] for u in units]; self.shrink = np.array([factor(kept, self.i == q) for q in range(len(self.use))])

    def hist(self, v):
        nx = int(2 * HALF / STEP); h = np.zeros((self.nb, len(self.use), nx), np.float32)
        q = np.clip(((v[self.m] + HALF) / STEP).astype(np.int64), 0, nx - 1)
        np.add.at(h, (self.bl, self.i, q), 1); return h

    def spread(self, h, w):
        """Corrected spread along the normal (cm) with weight w on every block; the centred residuals have median 0."""
        H = np.tensordot(w.astype(np.float32), h, 1).astype(float); n = H.shape[1] // 2; S = np.cumsum(H[:, n:] + H[:, :n][:, ::-1], 1)
        half = S[:, -1] / 2; j = (S < half[:, None]).sum(1); i = np.arange(len(S)); lo = np.where(j > 0, S[i, j - 1], 0)
        return 1.4826 * STEP * (j + (half - lo) / np.maximum(S[i, j] - lo, 1e-9)) * 100 / self.shrink

    def judge(self, h, draws, seed=0):
        """Fit on even blocks, predict odd ones; the whole for the parameters. Intervals from resampled blocks."""
        g = np.random.default_rng(seed); even = np.arange(self.nb) % 2 == 0; res = {}
        def one(w):
            a, b = self.spread(h, w * even), self.spread(h, w * ~even); whole = self.spread(h, w); out = {}
            ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(whole) & (a > 0) & (b > 0); out["repeat"] = float(np.sqrt(np.mean(np.log(a[ok] / b[ok]) ** 2))); ar = (self.band[ok], self.ci[ok], self.r[ok])
            for kind in START:
                e = np.log(model(kind, fit(kind, a[ok], *ar), *ar) / b[ok]); out[kind] = (float(np.sqrt(np.mean(e ** 2))), float(np.abs(e).max()), fit(kind, whole[ok], *ar))
            return out
        base = one(np.ones(self.nb)); boot = []
        for _ in range(draws):
            w = np.zeros(self.nb)
            for half in (even, ~even):
                q = np.nonzero(half)[0]; w += np.bincount(g.choice(q, len(q)), minlength=self.nb)
            boot.append(one(w))
        for kind in START:
            P = np.array([b[kind][2] for b in boot]); lo, hi = np.percentile(P, [2.5, 97.5], axis=0)
            res[kind] = dict(rms=base[kind][0], worst=base[kind][1], params=base[kind][2].tolist(), lo=lo.tolist(), hi=hi.tolist(),
                             worse_than_rough=float(np.mean([b[kind][0] > b["rough"][0] for b in boot])))
        res["repeat"] = base["repeat"]; return res


def collect(ch01, labels, idx):
    """Every return on flat survey in the chosen sweeps: residuals, angle, range, patch, copy flag and firing number."""
    S = spires.Sweeps("kb04"); ts, T = spires.tum(spires.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
    t = np.load(ch01 / "tls.npz"); off = t["offset"].astype(np.float64); x = t["xyz"].astype(np.float64); lab = np.load(labels)["label"]
    tree = cKDTree(x); pl = np.nonzero(lab == 1)[0]; normal = np.zeros((len(x), 3), np.float32); normal[pl] = geom.local_pca(x[pl], tree)[1]
    # distance of every flat survey point from the mean of its 32 neighbours, along its normal
    above = np.zeros(len(x), np.float32)
    for s in range(0, len(pl), 500_000):
        j = pl[s:s + 500_000]; dn, i = tree.query(x[j], k=geom.K, distance_upper_bound=geom.RADIUS, workers=-1); w = np.isfinite(dn)
        mu = (x[np.where(w, i, 0)] * w[..., None]).sum(1) / w.sum(1)[:, None]; above[j] = ((x[j] - mu) * normal[j]).sum(1)
    cols = {k: [] for k in ("d", "plane", "cos", "inc", "r", "it", "cell", "copy", "firing", "sweep")}; nf = seen = copies = 0
    for k, i in enumerate(idx):
        a = S[i]; p0 = xyz(a); az = np.degrees(np.arctan2(p0[:, 1], p0[:, 0])) % 360; o_ = np.lexsort((az, a["ring"])); a = a[o_]
        dup = spires.dual_duplicate_mask(a); firing = np.cumsum(~dup) - 1 + nf; nf = int(firing[-1]) + 1; D = spires.deskew(a, ts, T); keep = D["keep"]
        if len(keep) == 0:
            continue
        seen += len(keep); copies += int(dup[keep].sum()); p = D["p"] - off; o = D["o"] - off
        dq, j = tree.query(p, workers=-1); m = (lab[j] == 1) & (dq < 0.15); jj = j[m]
        beam = p[m] - o[m]; r = np.linalg.norm(beam, axis=1); u = beam / r[:, None]; n = normal[jj].astype(np.float64); sg = -np.sign((u * n).sum(1))
        d = ((p[m] - x[jj]) * n).sum(1) * sg; ci = np.abs((u * n).sum(1)); cell = np.floor(x[jj] / 0.5).astype(np.int64)
        cell = ((cell[:, 0] * 100003 + cell[:, 1]) * 100019 + cell[:, 2]) * 1000 + k
        for key, v in dict(d=d, plane=d + sg * above[jj], cos=ci, inc=np.degrees(np.arccos(np.clip(ci, 0, 1))), r=r, it=a["intensity"][keep][m].astype(np.float32),
                           cell=cell, copy=dup[keep][m], firing=firing[keep][m], sweep=np.full(len(r), k)).items():
            cols[key].append(v)
    c = {k: np.concatenate(cols.pop(k)) for k in list(cols)}
    return c, nf, seen, copies


def main(ch01, labels, out, smoke):
    ch01, out = Path(ch01), Path(out) / ("smoke" if smoke else "full")
    S = spires.Sweeps("kb04")
    idx = np.linspace(300, len(S) - 300, 20).astype(int) if smoke else np.arange(0, len(S), 20)
    per_block, draws = (2, 40) if smoke else (10, 400)
    with RunRecord(out, dict(sweeps=idx.tolist(), gate_m=0.15, cell_m=0.5, min_patch=10, planted_cm=[1.2, 3.0], block=per_block, draws=draws),
                   [ch01 / "tls.npz", Path(labels), OLD]) as rec:
        c, nf, seen, copies = collect(ch01, labels, idx)
        g = np.random.default_rng(1); f_noise = g.normal(0, 1, nf)                       # one draw per firing: both copies get the same
        gA = groups(c["cell"]); pose = g.normal(0, 0.03, len(gA[1]))[gA[2]]
        res = dict(sweeps=len(idx), returns=seen, copies=copies, matched=len(c["r"]), matched_copies=int(c["copy"].sum()))
        # the old way: all records
        old = table(c, centre(c["d"], gA), [centre(g.normal(0, 1, len(c["r"])), gA)], gA)
        planted = pose + 0.012 * c["cos"] * f_noise[c["firing"]]
        old_pl = table(c, centre(planted, gA), [centre(g.normal(0, 1, len(c["r"])), gA)], gA)
        # every firing once
        one = ~c["copy"]; c = {k: v[one] for k, v in c.items()}; planted = planted[one]; pose = pose[one]; gB = groups(c["cell"]); ok = gB[1][gB[2]] >= 10
        z = f_noise[c["firing"]]; uc = [centre(g.normal(0, 1, len(z)), gB).astype(np.float32) for _ in range(10)]; dc = centre(c["d"], gB); new, new_pl = table(c, dc, uc, gB), table(c, centre(planted, gB), uc, gB)
        res.update(used=int(ok.sum()), patches=int((gB[1] >= 10).sum()), table=new, table_with_copies=old, planted=new_pl, planted_with_copies=old_pl)
        # checks
        E = {}
        if not smoke:
            was = json.loads(OLD.read_text())["table"]; pairs = [(q, next((w for w in old if w["r"] == q["r"] and w["inc"] == q["inc"]), None)) for q in was]
            dn, ds = max(abs(b["n"] / a["n"] - 1) for a, b in pairs), max(abs(b["sd_range_cm"] / a["sd_range_cm"] - 1) for a, b in pairs)
            E["E1"] = dict(bins=len(pairs), worst_count=dn, worst_spread=ds, PASS=bool(dn <= 0.001 and ds <= 0.005))
        ref = ok & (c["r"] >= 2) & (c["r"] < 10) & (c["inc"] < 30); sh = factor(uc, ref); along = lambda v: robust_sd(v[ref] / c["cos"][ref]) * 100
        big = [q for q in new_pl if q["n"] >= 10_000]; worst = max(abs(q["corrected_cm"] / 1.2 - 1) for q in big); mid = along(centre(planted, gB)) / sh
        E["E2"] = dict(bins=len(big), worst=worst, mid_cm=mid, PASS=bool(worst <= 0.04 and abs(mid / 1.2 - 1) <= 0.02))
        s0 = along(dc) / sh; s1 = along(centre(c["d"] + 0.03 * z * c["cos"], gB)) / sh
        E["E3"] = dict(base_cm=s0, with_3cm=s1, expected=float(np.hypot(s0, 3)), PASS=bool(abs(s1 / np.hypot(s0, 3) - 1) <= 0.03))
        def pair_noise(order, sel, v=None):
            d, inv, ci = (c["d"] if v is None else v)[order], gB[2][order], c["cos"][order]; same = (inv[1:] == inv[:-1]) & sel[order][1:] & sel[order][:-1]
            return float(1.4826 * np.median(np.abs(np.diff(d)[same] / ci[1:][same])) / np.sqrt(2) * 100)
        beside = np.argsort(gB[2], kind="stable"); mixed = np.lexsort((g.random(len(z)), gB[2]))
        E["E4"] = dict(corrected_cm=s0, shrink=sh, read_cm=along(dc), n=int(ref.sum()), pairs_cm=pair_noise(mixed, ref), neighbours_cm=pair_noise(beside, ref))
        E["E4"]["PASS"] = bool(abs(E["E4"]["pairs_cm"] / s0 - 1) <= 0.03)
        res["pairs_by_range"] = [dict(r=[a, b], pairs_cm=pair_noise(mixed, s), neighbours_cm=pair_noise(beside, s)) for a, b in zip(R_EDGES[:-1], R_EDGES[1:])
                                 for s in [ok & (c["r"] >= a) & (c["r"] < b) & (c["inc"] < 15)] if s.sum() >= 1000]
        # trend with range, with an interval
        block = c["sweep"] // per_block; g2 = np.random.default_rng(2); nb = int(block.max()) + 1; V = dc / c["cos"]
        split = {w: [V[s & (block == b)] for b in range(nb)] for w, s in ((w, ok & (c["r"] >= w[0]) & (c["r"] < w[1]) & (c["inc"] < 15)) for w in ((4, 6), (10, 15)))}
        def rat(B):
            far, near = (np.concatenate([split[w][b] for b in B]) for w in ((10, 15), (4, 6)))
            return robust_sd(far) / robust_sd(near) if len(far) and len(near) else np.nan
        k = pick(new, (4, 6), key="shrink") / pick(new, (10, 15), key="shrink") if pick(new, (10, 15)) else np.nan
        ratio = rat(range(nb)) * k; R = [v for v in (rat(g2.integers(0, nb, nb)) * k for _ in range(draws)) if np.isfinite(v)]
        res["trend"] = dict(ratio=float(ratio), interval=np.percentile(R, [2.5, 97.5]).tolist() if R else None, verdict="no returns" if not R else "estimator" if ratio >= 0.90 else "not the estimator" if ratio < 0.85 else "undecided",
                            planted_with_copies=pick(old_pl, (10, 15)) / pick(old_pl, (4, 6)) if pick(old_pl, (10, 15)) else None)
        # the same by pairs, on every patch of two or more
        def halves(v, w):
            s = ((c["r"] >= w[0]) & (c["r"] < w[1]) & (c["inc"] < 15))[mixed]; inv, q, bl = gB[2][mixed], v[mixed], block[mixed]
            same = (inv[1:] == inv[:-1]) & s[1:] & s[:-1]; e = np.abs(np.diff(q)[same] / c["cos"][mixed][1:][same]); return [e[bl[1:][same] == b] for b in range(nb)]
        size = lambda E: float(1.4826 * np.median(np.concatenate(E)) / np.sqrt(2) * 100); rows = []
        for w in zip(R_EDGES[:-1], R_EDGES[1:]):
            e, q = halves(c["d"], w), halves(planted, w); n = sum(map(len, e))
            if n >= 200:
                rows.append(dict(r=list(w), pairs=n, noise_cm=size(e), planted_cm=size(q)))
        e4, e10 = halves(c["d"], (4, 6)), halves(c["d"], (10, 15)); far, near = (next((q for q in rows if q["r"] == w), None) for w in ([10, 15], [4, 6]))
        if far and near:
            boot = [size([e10[b] for b in B]) / size([e4[b] for b in B]) for B in (g2.integers(0, nb, nb) for _ in range(draws)) if sum(len(e10[b]) for b in B)]
            v = far["noise_cm"] / near["noise_cm"]
            res["trend_pairs"] = dict(ratio=v, interval=np.percentile(boot, [2.5, 97.5]).tolist(), verdict="estimator" if v >= 0.90 else "not the estimator" if v < 0.85 else "undecided",
                                      known_answer=bool(max(abs(q["planted_cm"] / 1.2 - 1) for q in (far, near)) <= 0.03))
        res["pairs_all_patches"] = rows
        # models of the incidence
        B = Bins(c, ok, uc, block); rough = np.random.default_rng(5).normal(0, 1, len(z)); M = {}
        for name, v in (("planted_rough", pose + 0.012 * c["cos"] * z + 0.0035 * rough), ("planted_power", pose + 0.012 * c["cos"] ** 0.7 * z), ("data", c["d"]), ("data_mean_plane", c["plane"])):
            M[name] = B.judge(B.hist(centre(v, gB)), draws if name == "data" else draws // 4)
        h = B.hist(dc); sn = B.spread(h, np.ones(B.nb))
        M["bins"] = [dict(r=[int(BANDS[a]), int(BANDS[a + 1])], inc=[int(q % 18) * 5, int(q % 18) * 5 + 5], n=int(n), normal_cm=float(s), rough_cm=float(m))
                     for a, q, n, s, m in zip(B.band, B.use, B.n, sn, model("rough", M["data"]["rough"]["params"], B.band, B.ci, B.r))]
        M["rough_per_band"] = []
        for b in range(4):
            q = B.band == b
            if q.sum() >= 4:
                p = least_squares(lambda p: np.log(np.hypot(p[0] * B.ci[q], p[1]) / sn[q]), [1.1, 0.3]).x
                M["rough_per_band"].append(dict(r=[int(BANDS[b]), int(BANDS[b + 1])], mean_r=float(np.average(B.r[q], weights=B.n[q])), beam_cm=float(abs(p[0])), rough_cm=float(abs(p[1]))))
        p, q, d = M["planted_rough"], M["planted_power"], M["data"]
        E["M0"] = dict(beam_cm=p["rough"]["params"][:4], rough_cm=p["rough"]["params"][4], a_rough=[p["both"]["lo"][5], p["both"]["hi"][5]], a_power=[q["both"]["lo"][5], q["both"]["hi"][5]])
        E["M0"]["PASS"] = bool(max(abs(p["rough"]["params"][b] / 1.2 - 1) for b in set(B.band.tolist())) <= 0.05 and abs(abs(p["rough"]["params"][4]) / 0.35 - 1) <= 0.05
                               and E["M0"]["a_rough"][0] <= 0 <= E["M0"]["a_rough"][1] and E["M0"]["a_power"][0] <= 0.3 <= E["M0"]["a_power"][1])
        E["M1"] = dict(rms=d["rough"]["rms"], worst=d["rough"]["worst"], PASS=bool(d["rough"]["rms"] <= 0.05 and d["rough"]["worst"] <= 0.15))
        E["H_places"] = dict(repeat=d["repeat"], share=d["repeat"] / d["rough"]["rms"], supported=bool(d["repeat"] >= 0.8 * d["rough"]["rms"]))
        E["M2"] = {k: dict(worse=d[k]["worse_than_rough"], preferred=bool(d[k]["worse_than_rough"] >= 0.95)) for k in ("none", "smear", "power")}
        E["M3"] = dict(a=d["both"]["params"][5], interval=[d["both"]["lo"][5], d["both"]["hi"][5]], growth_found=bool(d["both"]["lo"][5] > 0 or d["both"]["hi"][5] < 0))
        res.update(checks=E, models=M); res["PASS"] = bool(all(v["PASS"] for k, v in E.items() if "PASS" in v)); rec.extra["PASS"] = res["PASS"]
        (out / "noise_copies.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(checks=E, trend=res["trend"], trend_pairs=res.get("trend_pairs"), all_patches=rows, pairs=res["pairs_by_range"], per_band=M["rough_per_band"]), indent=1))
    for q, a in zip(new, old):
        print(q["r"], q["inc"], q["n"], "patch %d read %.2f shrink %.3f corrected %.2f cm, 255: %.0f %%" % (q["median_patch"], q["sd_range_cm"], q["shrink"], q["corrected_cm"], 100 * q["share_255"]))
    for k in START:
        print(k, {a: b if a != "params" else np.round(b, 3).tolist() for a, b in M["data"][k].items()}, "| mean plane", np.round(M["data_mean_plane"][k]["params"], 3))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], "--smoke" in sys.argv)
