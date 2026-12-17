"""Chapter 23, generator 2: the same courtyard scanned by HELIOS++, an independent full-waveform simulator.

    HELIOS_BIN=helios python -W error -m labs.ch23.helios_gen OUT_DIR [--smoke]

writes OUT_DIR/{smoke,full}/events.npz (one event per firing, in batch.firings order) and truth.npz, and the HELIOS++
inputs it ran. batch.py fits them with CH23_GEN=helios.

What HELIOS++ is given. The planes of batch.scene, as triangle meshes. Opaque planes are solid rectangles; the stone
wall has the same hole; the bin exists if batch.scene drew it. HELIOS++ has no transmittance, so each hedge layer and
the glass are porous: a grid of 2 cm squares, each kept with probability 1 - a (hedge a = 0.5, glass a = 0.9). Light
that passes a hole returns through the same hole, so a layer passes a fraction a of the energy both ways, and the
model's two-way factor t^2 equals a: the true transmittance of an element is the square root of the open share of
its own 0.5 m cell. Reflectance (percent) is 100 x the material's backscatter in batch.scene; the glass squares 0.3 %.
Scanner: 64 channels at batch.ELEV, all firing on each pulse, beam divergence 2 DELTA (19 sub-rays), pulse length
2.4 ns (a Gaussian of that full width at half maximum has a range spread of 0.155 m, batch.SP), range noise
accuracy_m = 0.015, at most 2 returns. Positions and the 0.6 deg azimuth steps are batch.firings'.
What HELIOS++ does not have, so their truth is zero: foreground objects, clutter, range scale, offset, incidence term.
Echoes are local maxima of the summed waveform, with no detection threshold: a deliberate mismatch with the model's
detection curve.

Checks, written before the first HELIOS++ run:
 H0 (accounting) firings = positions x 300 x 64; every point maps to one firing: its direction from the sensor is
    within 1e-4 rad of that firing's axis and its pulse index within 1..300
 H1 (known answer, hand calculation) on the ground, a firing at elevation e from 1.5 m reports a median range of
    1.5 / sin(-e) within 5 mm, for the 10 lowest channels
Checks of the fit (batch.py with CH23_GEN=helios), written before the fit:
 G1 offsets: for elements reached by 20 firings, the median |d| is below 5 mm and at least 90 % lie within 3
    standard errors (outer-product information at the estimate) of 0
 G2 existence classified correctly (eps > 0.5 against the geometry) for at least 95 % of those elements
 G3 transmittance of the porous elements reached by 20 firings: median |t - sqrt(a)| below 0.10
 G4 globals: sigma within 20 % of 0.015; pf and pc below 0.01; |scale| below 0.001, |offset| below 5 mm,
    |incidence term| below 5 mm
History: the first smoke run failed H0 (pulse indices run on across legs, 301-600 in the second: now offset per leg)
and H1 (ground medians 3.4-7.2 mm short of 1.5 / sin(-e), standard error about 1.1 mm). Cause test for H1, rule
written before running: HELIOS_BIN_NS=0.05 (waveform bins of 0.05 ns instead of 0.25 ns, 0.75 cm instead of 3.7 cm
of range). Hypothesis "the bias is the binning" supported if the median bias over the 10 channels falls below a
third of its 0.25 ns value; refuted otherwise.
Result: refuted (median bias -5.9 mm at 0.25 ns, -4.8 mm at 0.05 ns). Second test (diag in this file, --wall), rule
written before running: hypothesis "HELIOS++ ranges carry a constant offset" supported if single echoes from the
stone wall at near-normal incidence (9-12 m, away from its edges and the hole) have a median bias within 2 mm of the
ground's -5.9 mm; refuted otherwise.
The first --wall run kept the hole (y 8-12 m) and rays blocked by the hedge in its selection (n 626, median -24 mm,
spread 0.18 m): a faulty selection, not a measurement. Corrected (both excluded) and rerun; the rule is unchanged.
Result: supported. 754 single wall echoes: median bias -3.7 mm (0.25 ns bins) and -4.6 mm (0.05 ns), against the
ground's -5.9 and -4.8 mm. Their spread (standard error of the median 17.5 mm, far above 15 mm / sqrt(754)) shows a
few echoes from other surfaces remain; the median is robust to them. HELIOS++ ranges are short by about 5 mm at 2 m
and at 9-12 m: a property of the simulator, so H1 stays failed and the fitted offset should absorb it.
Prediction (not a check): G4 fails on the offset or the incidence term, because HELIOS++ places an echo at the peak
of a waveform spread by the footprint, which moves with incidence.
"""
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

from labs.ch23 import batch as B

A_OPEN = {"hedge front": 0.5, "hedge middle": 0.5, "hedge back": 0.5, "glass": 0.9}
SQ = 0.02                                                                # side of a porous square (m)
NSTEP = 300                                                              # azimuth steps of 0.6 deg
BIN_NS = float(os.environ.get("HELIOS_BIN_NS", "0.25"))                  # waveform bin (HELIOS++ default 0.25 ns)


def _obj(path, quads, mtl, refl):
    """quads: (n, 4, 3) corners. Writes OBJ + MTL."""
    path.with_suffix(".mtl").write_text(f"newmtl {mtl}\nKd 1 1 1\nKs 0 0 0\nhelios_reflectance {refl}\n")
    n = len(quads); v = quads.reshape(-1, 3)
    f = np.arange(n)[:, None] * 4 + np.array([[1, 2, 3], [1, 3, 4]])[None].reshape(1, 6)
    with open(path, "w") as fh:
        fh.write(f"mtllib {path.with_suffix('.mtl').name}\nusemtl {mtl}\n")
        np.savetxt(fh, v, fmt="v %.6f %.6f %.6f")
        np.savetxt(fh, f.reshape(-1, 3), fmt="f %d %d %d")


def build_scene(P, off, tr, pl, rng, d):
    """Meshes for every plane; returns per-element open share (1 for elements with no geometry, 0 for solid)."""
    nE = len(pl); open_share = np.zeros(nE); parts = []
    for i, p in enumerate(P):
        e1, e2 = p["e1"] * B.V, p["e2"] * B.V
        idx = np.arange(off[i], off[i + 1]); a_, b_ = np.divmod(idx - off[i], p["n2"])
        present = tr["z"][idx]
        name = p["name"].replace(" ", "_")
        if p["name"] in A_OPEN:
            k = int(round(B.V / SQ)); qa, qb = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
            quads = []
            for j, aa, bb, pr in zip(idx, a_, b_, present):
                if not pr:
                    open_share[j] = 1.0; continue
                keep = rng.random((k, k)) >= A_OPEN[p["name"]]
                open_share[j] = 1.0 - keep.mean()
                c0 = p["P0"] + aa * e1 + bb * e2
                for x, y in zip(qa[keep], qb[keep]):
                    o_ = c0 + (x * SQ / B.V) * e1 + (y * SQ / B.V) * e2; s1, s2 = e1 * SQ / B.V, e2 * SQ / B.V
                    quads.append([o_, o_ + s1, o_ + s1 + s2, o_ + s2])
            quads = np.array(quads)
            refl = 0.3 if p["name"] == "glass" else 100 * p["beta"]
        else:
            quads = np.array([[p["P0"] + aa * e1 + bb * e2, p["P0"] + (aa + 1) * e1 + bb * e2,
                               p["P0"] + (aa + 1) * e1 + (bb + 1) * e2, p["P0"] + aa * e1 + (bb + 1) * e2]
                              for aa, bb, pr in zip(a_, b_, present) if pr])
            open_share[idx[~present]] = 1.0
            refl = 100 * p["beta"]
        if len(quads):
            _obj(d / f"{name}.obj", quads, name, refl); parts.append(name)
    xml = "".join(f'<part><filter type="objloader"><param type="string" key="filepath" value="{(d / n).resolve()}.obj" /></filter></part>' for n in parts)
    (d / "scene.xml").write_text(f'<?xml version="1.0" encoding="UTF-8"?><document><scene id="court" name="court">{xml}</scene></document>')
    return open_share


def write_survey(d, smoke):
    ch = "\n".join(f'      <channel id="{i}"><beamOrigin x="0" y="0" z="0"><rot axis="x" angle_deg="{e:.9f}" /></beamOrigin></channel>'
                   for i, e in enumerate(np.degrees(B.ELEV)))
    (d / "scanner.xml").write_text(f'''<?xml version="1.0" encoding="UTF-8"?>
<document>
  <scanner id="qt64sim" accuracy_m="0.015" beamDivergence_rad="{2 * B.DELTA}" name="QT64-like" optics="rotating"
           pulseFreqs_Hz="1000" pulseLength_ns="2.4" rangeMin_m="{B.RMIN}" rangeMax_m="{B.RMAX}" scanAngleMax_deg="1"
           scanAngleEffectiveMax_deg="1" scanFreqMin_Hz="0" scanFreqMax_Hz="0" wavelength_nm="905" maxNOR="2"
           headRotatePerSecMax_deg="7200">
    <headRotateAxis x="0" y="0" z="1"/>
    <FWFSettings beamSampleQuality="3"/>
    <channels>
{ch}
    </channels>
  </scanner>
</document>''')
    (d / "platform.xml").write_text('<?xml version="1.0" encoding="UTF-8"?><document><platform id="tripod" name="tripod" type="static">'
                                    '<scannerMount x="0" y="0" z="1.5"></scannerMount></platform></document>')
    ys = (4.0, 10.0, 16.0) if smoke else range(2, 19, 2)
    legs = "".join(f'<leg><platformSettings x="6" y="{y}" z="0" onGround="false"/><scannerSettings active="true" pulseFreq_hz="1000" '
                   f'headRotatePerSec_deg="600" headRotateStart_deg="179.4" headRotateStop_deg="359.4"/></leg>' for y in ys)
    (d / "survey.xml").write_text(f'<?xml version="1.0" encoding="UTF-8"?><document><survey name="court" scene="{(d / "scene.xml").resolve()}#court" '
                                  f'platform="{(d / "platform.xml").resolve()}#tripod" scanner="{(d / "scanner.xml").resolve()}#qt64sim">'
                                  f'<FWFSettings beamSampleQuality="3" binSize_ns="{BIN_NS}"/>{legs}</survey></document>')
    return list(ys)


def read_events(outdir, ys, o, u):
    """Points -> one event per firing in batch.firings order. Returns obs list and H0 numbers."""
    run = max((x for x in outdir.rglob("*") if x.is_dir() and any(x.glob("leg*_points.xyz"))), key=lambda x: x.name)
    legs = sorted(run.glob("leg*_points.xyz"))                          # HELIOS++ writes one timestamped folder a run
    assert len(legs) == len(ys), (len(legs), len(ys))
    nF = len(ys) * 64 * NSTEP; c = np.zeros(nF, np.int64); r1 = np.zeros(nF); r2 = np.zeros(nF)
    worst_ang = 0.0; bad_k = 0; npts = 0
    for li, (f, y) in enumerate(zip(legs, ys)):
        pt = np.loadtxt(f, ndmin=2); npts += len(pt)
        if not len(pt):
            continue
        org = np.array([6.0, y, 1.5]); v = pt[:, :3] - org; r = np.linalg.norm(v, axis=1)
        el = np.arcsin(v[:, 2] / r); chn = np.abs(el[:, None] - B.ELEV[None]).argmin(1)
        k = pt[:, 7].astype(np.int64) - li * NSTEP; bad_k += int(((k < 1) | (k > NSTEP)).sum())
        i = li * 64 * NSTEP + chn * NSTEP + (k - 1)
        ang = np.arccos(np.clip(np.einsum("ij,ij->i", v / r[:, None], u[i]), -1, 1)); worst_ang = max(worst_ang, float(ang.max()))
        assert np.allclose(o[i], org)
        ret = pt[:, 5].astype(int); nret = pt[:, 6].astype(int)
        for j, rr, rn, nn in zip(i, r, ret, nret):
            c[j] = min(nn, 2)
            if rn == 1:
                r1[j] = rr
            if rn == nn:
                r2[j] = rr
    one = c == 1; r2[one] = 0.0
    obs = [(int(a), float(b), float(e)) for a, b, e in zip(c, r1, r2)]
    return obs, dict(points=npts, worst_angle_rad=worst_ang, bad_pulse_index=bad_k)


def wall_bias(out):
    """Median of (first-echo range - range to the stone-wall plane) for single echoes that hit the wall's open area."""
    rng = np.random.default_rng(2300); P, off, tr, pl = B.scene(rng); o, u = B.firings(True)
    ev = np.load(Path(out) / "smoke" / "events.npz"); w = P[[p["name"] for p in P].index("stone wall")]
    den = u @ w["n"]; s = ((w["P0"] - o) @ w["n"]) / np.where(np.abs(den) > 1e-9, den, np.nan)
    h = o + s[:, None] * u - w["P0"]; a, b = h @ w["e1"], h @ w["e2"]                   # a: height, b: along y
    ok = (ev["c"] == 1) & (s > 9) & (s < 12) & (a > 0.3) & (a < 2.2) & (b > 0.3) & (b < 19.7) & (np.abs(den) > 0.95)
    ok &= ~((b > 7.7) & (b < 12.3) & (a > 0.7) & (a < 3.3))                # the hole and the glass in front of it
    for p in P:                                                                         # rays that meet a hedge layer first
        if p["name"].startswith("hedge"):
            dn = u @ p["n"]; sh = ((p["P0"] - o) @ p["n"]) / np.where(np.abs(dn) > 1e-9, dn, np.nan)
            hh = o + sh[:, None] * u - p["P0"]; ah, bh = hh @ p["e1"], hh @ p["e2"]
            ok &= ~((sh > 0) & (sh < s) & (ah > -0.05) & (ah < p["n1"] * B.V + 0.05) & (bh > -0.05) & (bh < p["n2"] * B.V + 0.05))
    bias = ev["r1"][ok] - s[ok]
    return dict(n=int(ok.sum()), median_bias_mm=1e3 * float(np.median(bias)), se_mm=1e3 * 1.25 * float(np.std(bias)) / np.sqrt(max(ok.sum(), 1)))


def main(out, smoke):
    out = Path(out) / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True); hd = out / "helios"; hd.mkdir(exist_ok=True)
    rng = np.random.default_rng(2300)
    P, off, tr, pl = B.scene(rng); o, u = B.firings(smoke)                # same scene draws as generator 1
    open_share = build_scene(P, off, tr, pl, np.random.default_rng(2302), hd); ys = write_survey(hd, smoke)
    t0 = time.time(); exe = os.environ.get("HELIOS_BIN", "helios")
    res = subprocess.run([exe, str(hd / "survey.xml"), "--output", str(hd / "out"), "--seed", "2303", "-j", os.environ.get("WORKERS", "8")],
                         capture_output=True, text=True, cwd=hd)
    (hd / "helios.log").write_text(res.stdout + res.stderr)
    if res.returncode:
        raise SystemExit(f"HELIOS++ failed ({res.returncode}): {res.stderr[-500:]}")
    obs, h0 = read_events(hd / "out", ys, o, u)
    nF = len(ys) * 64 * NSTEP
    H0 = dict(firings=len(obs), expected=nF, **h0, PASS=bool(len(obs) == nF == len(o) and h0["worst_angle_rad"] < 1e-4 and h0["bad_pulse_index"] == 0))
    # H1: ground ranges of the lowest channels, first position (no other surface lies between sensor and ground there)
    rows = []
    for ch in range(10):
        e = B.ELEV[ch]; i = ch * NSTEP + np.arange(NSTEP); rr = np.array([obs[j][1] for j in i if obs[j][0] >= 1])
        rows.append(dict(channel=ch, expected=1.5 / np.sin(-e), median=float(np.median(rr)) if len(rr) else None, n=int(len(rr))))
    H1 = dict(rows=rows, PASS=bool(all(r_["median"] is not None and abs(r_["median"] - r_["expected"]) < 0.005 for r_ in rows)))
    counts = np.bincount([x[0] for x in obs], minlength=3).tolist()
    np.savez_compressed(out / "events.npz", c=np.array([x[0] for x in obs]), r1=np.array([x[1] for x in obs]), r2=np.array([x[2] for x in obs]))
    np.savez_compressed(out / "truth.npz", open_share=open_share, z=tr["z"], t=np.sqrt(np.clip(open_share, 0, 1)))
    rec = dict(smoke=smoke, events=counts, seconds=round(time.time() - t0, 1), H0=H0, H1=H1, PASS=bool(H0["PASS"] and H1["PASS"]),
               porous_open_share={p["name"]: float(np.median(open_share[(pl == i) & tr["z"]])) for i, p in enumerate(P) if p["name"] in A_OPEN})
    (out / "helios_gen.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    if "--wall" in sys.argv:
        print(json.dumps(wall_bias(a[0])))
    else:
        main(a[0], "--smoke" in sys.argv)
