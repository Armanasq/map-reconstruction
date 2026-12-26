"""The table and the chart of the results page (toc/results.qmd), every number read from results/.

    python docs/tools/results_table.py            write both into the page, the pictures into assets/results/
    python docs/tools/results_table.py --check    write nothing; exit 1 if the page's tables differ from the records

A row is a method, a chapter and the place of its scores in a record: file, then keys separated by '/'. Rows stand in groups;
only rows of one group were scored on the same region, against the same part of the survey, with the same sampling.
The checks are read by the rule of labs/ch42/ledger.py, bare booleans included. A check is judged by the runs of record; one that
only a smoke run holds is judged there. It counts as failed if it failed in any of them, also when a later variant passed.
"""
import html, json, re, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; DOCS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(DOCS / "tools")]
from labs.ch42.ledger import checks, kind, plain_checks                       # noqa: E402

P, R = "precision", "recall"
C40 = "ch40/capstone/capstone.json"
# (name in the table, name in the chart or None, its place there in points, family, chapter, file, precision, recall, trajectory error)
GROUPS = [
    ("walk", "Whole walk of Keble College 04, reference poses",
     "Precision against the whole survey, recall over the survey within 15 m of the path. A cloud counts one point per voxel, a mesh one sample per "
     "4 cm². The first two rows use 1 cm voxels, in which well-seen walls weigh more; the other rows start from the same 5 cm voxels or the same returns. VDBFusion leaves out voxels with a weight below 10, except in the row that says otherwise; the other fusions leave out none.", [
        ("Point map, 1 cm voxels", "1 cm points", (0, 8, "center"), "points", 15, "ch15/accumulate/full/accumulate.json", "map/precision", "map/recall", None),
        ("The same, outliers removed", "outliers\nremoved", (7, 0, "left"), "points", 15, "ch15/accumulate/full/accumulate.json", "SOR/precision", "SOR/recall", None),
        ("Point map, 5 cm voxels", "5 cm points", (0, 8, "center"), "points", 16, "ch16/surfaces/full/surfaces.json", "scores/points/precision", "scores/points/recall", None),
        ("Carved by free space", "carved", (0, -9, "center"), "points", 17, "ch17/baseline/full/baseline.json", "scores/carved/precision", "scores/carved/recall", None),
        ("Voxels with the fewest returns removed", "fewest returns removed", (0, 8, "center"), "points", 17, "ch17/baseline/full/baseline.json", "scores/count/precision", "scores/count/recall", None),
        ("Poisson surface", "Poisson", (0, 8, "center"), "mesh", 16, "ch16/surfaces/full/surfaces.json", "scores/poisson/precision", "scores/poisson/recall", None),
        ("Poisson surface, trimmed", "Poisson, trimmed", (10, 8, "center"), "mesh", 16, "ch16/surfaces/full/surfaces.json", "scores/poisson_trim/precision", "scores/poisson_trim/recall", None),
        ("Ball pivoting", "ball pivoting (0.34, 0.54)", (8, 0, "left"), "mesh", 16, "ch16/surfaces/full/surfaces.json", "scores/bpa/precision", "scores/bpa/recall", None),
        ("Visibility cut of tetrahedra", "visibility cut", (0, -9, "center"), "mesh", 16, "ch16/surfaces/full/surfaces.json", "scores/visibility/precision", "scores/visibility/recall", None),
        ("Signed distance fusion, projective", None, None, "fusion", 18, "ch18/fusion/full/fusion.json", "scores/proj/precision", "scores/proj/recall", None),
        ("Signed distance fusion, straight-line", "signed distance", (-8, 0, "right"), "fusion", 18, "ch18/fusion/full/fusion.json", "scores/euclid/precision", "scores/euclid/recall", None),
        ("VDBFusion, 5 cm, every return", "every return", (-8, 0, "right"), "fusion", 19, "ch19/vdb/full/vdb.json", "scores/vdb5_every/precision", "scores/vdb5_every/recall", None),
        ("VDBFusion, 5 cm, duplicates removed", "VDBFusion,\n5 cm", (8, 5, "left"), "fusion", 19, "ch19/vdb/full/vdb.json", "scores/vdb5_dedup/precision", "scores/vdb5_dedup/recall", None),
        ("VDBFusion without its minimum weight, 5 cm, duplicates removed", "VDBFusion, 5 cm,\nno minimum weight", (0, -9, "center"), "fusion", 19, "ch19/vdb/full/vdb.json", "scores/vdb5_dedup_w0/precision", "scores/vdb5_dedup_w0/recall", None),
        ("VDBFusion, 5 cm, first return only", "first return", (2, -9, "center"), "fusion", 19, "ch19/vdb/full/vdb.json", "scores/vdb5_first/precision", "scores/vdb5_first/recall", None),
        ("VDBFusion, 10 cm, duplicates removed", "VDBFusion, 10 cm", (4, 8, "right"), "fusion", 19, "ch19/vdb/full/vdb.json", "scores/vdb10_dedup/precision", "scores/vdb10_dedup/recall", None),
     ]),
    ("region", "One 50 m × 50 m region of that walk, reference poses",
     "The part with the most returns, 5 cm voxels, all fused by signed distance. Only the rule for combining the distances, or the choice of returns, differs.", [
        ("Plain average", "plain average", (8, -4, "left"), "fusion", 20, "ch20/obs/full/obs.json", "curves/real/precision/-1", "curves/real/recall/-1", None),
        ("Every return", "every return", (-8, 0, "right"), "fusion", 20, "ch20/obs/full/obs.json", "curves/every/precision/-1", "curves/every/recall/-1", None),
        ("Huber weights", "Huber weights", (8, 4, "left"), "fusion", 20, "ch20/obs/full/obs.json", "curves/huber/precision/-1", "curves/huber/recall/-1", None),
        ("Keyframes only", "keyframes", (8, 3, "left"), "fusion", 20, "ch20/obs/full/obs.json", "curves/keyframes/precision/-1", "curves/keyframes/recall/-1", None),
        ("Count filter before fusion", "count filter", (8, 0, "left"), "fusion", 20, "ch20/obs/full/obs.json", "curves/countfilter/precision/-1", "curves/countfilter/recall/-1", None),
        ("Gaussian and outliers, by EM", "EM, outliers", (0, 8, "center"), "model", 21, "ch21/em/full/em.json", "models/mix/precision", "models/mix/recall", None),
        ("Student-t, by ECM", None, None, "model", 21, "ch21/em/full/em.json", "models/t/precision", "models/t/recall", None),
        ("Variational mixture", "variational", (-8, 0, "right"), "model", 21, "ch21/em/full/em.json", "models/vb/precision", "models/vb/recall", None),
        ("Mixture in one pass", "one pass", (0, 8, "center"), "model", 21, "ch21/em/full/em.json", "models/online/precision", "models/online/recall", None),
        ("Fading weights, at least 10 updates", "10 updates", (-8, 0, "right"), "fusion", 25, "ch25/passes/region1/passes.json", "arms/count 1/precision/5", "arms/count 1/recall/5", None),
        ("The same, without what most beams passed", "beams that pass", (12, -11, "right"), "model", 25, "ch25/passes/region1/passes.json", "arms/model 1/precision/5", "arms/model 1/recall/5", None),
     ]),
    ("own", "Whole walk, the course's own trajectory",
     "Every fifth sweep in 10 cm voxels, moved onto the survey by one rigid alignment of the trajectory. The map built in the same way from the reference trajectory is "
     "there to compare with and is no upper limit. Do not compare with the groups above.", [
        ("Reference trajectory, Keble 04", "reference", (0, 8, "center"), "keble", 40, C40, "kb04/stages/reference/precision_0.05", "kb04/stages/reference/recall_0.05", None),
        ("LiDAR odometry, constant velocity, Keble 04", "LiDAR only", (7, 0, "left"), "keble", 28, "ch30/full/cv/loops.json", "map/odometry/precision_0.05", "map/odometry/recall_0.05", "scores/odometry/ate_m"),
        ("LiDAR-inertial odometry, Keble 04", "with IMU", (-8, 0, "right"), "keble", 29, "ch30/full/lio/loops.json", "map/odometry/precision_0.05", "map/odometry/recall_0.05", "scores/odometry/ate_m"),
        ("The same, loops closed, Keble 04", "loops closed", (0, 8, "center"), "keble", 30, "ch30/full/lio/loops.json", "map/gnc/precision_0.05", "map/gnc/recall_0.05", "scores/gnc/ate_m"),
        ("LiDAR-inertial odometry de-skewed at constant velocity, Keble 04", "Chapter 31", (-8, 0, "right"), "keble", 31, "ch31/refine/full/lio_cv/refine.json", "before/map/precision_0.05", "before/map/recall_0.05", "before/ate_m"),
        ("The same, refined against its map, Keble 04", None, None, "keble", 31, "ch31/refine/full/lio_cv/refine.json", "after/map/precision_0.05", "after/map/recall_0.05", "after/ate_m"),
        ("Loops closed, then refined by the corrected method, Keble 04", None, None, "keble", 31, "ch31/refine/full/gnc_fixed/refine.json", "after/map/precision_0.05", "after/map/recall_0.05", "after/ate_m"),
        ("Reference trajectory, Observatory 01", "reference", (0, 8, "center"), "obs", 40, C40, "oq01/stages/reference/precision_0.05", "oq01/stages/reference/recall_0.05", None),
        ("LiDAR-inertial odometry, Observatory 01", "with IMU", (0, -9, "center"), "obs", 40, C40, "oq01/stages/odometry/precision_0.05", "oq01/stages/odometry/recall_0.05", "oq01/stages/odometry/ate_m"),
        ("The same, loops closed, Observatory 01", "loops closed", (8, 0, "left"), "obs", 40, C40, "oq01/stages/loop_closure/precision_0.05", "oq01/stages/loop_closure/recall_0.05", "oq01/stages/loop_closure/ate_m"),
     ]),
    ("system", "Whole walk, the system of Chapter 40",
     "The system you build in Chapter 40. Points of 10 cm voxels as above, but every sweep is de-skewed with the gyroscope. The row of the reference trajectory is a comparison and no upper limit. With one point per voxel the recall at 5 cm cannot reach 1: the survey itself, thinned in the same way, has 0.69 at Keble and 0.87 at Observatory Quarter.", [
        ("Reference trajectory, Keble 04", None, None, "keble", 40, "ch40/system/kb04/result.json", "maps/reference poses/precision 0.05", "maps/reference poses/recall 0.05", None),
        ("Odometry, Keble 04", None, None, "keble", 40, "ch40/system/kb04/result.json", "maps/odometry/precision 0.05", "maps/odometry/recall 0.05", "ate_m/odometry"),
        ("Loops closed, Keble 04", None, None, "keble", 40, "ch40/system/kb04/result.json", "maps/loops closed/precision 0.05", "maps/loops closed/recall 0.05", "ate_m/loops closed"),
        ("Reference trajectory, Observatory 01", None, None, "obs", 40, "ch40/system/oq01/result.json", "maps/reference poses/precision 0.05", "maps/reference poses/recall 0.05", None),
        ("Odometry, Observatory 01", None, None, "obs", 40, "ch40/system/oq01/result.json", "maps/odometry/precision 0.05", "maps/odometry/recall 0.05", "ate_m/odometry"),
        ("Loops closed, Observatory 01", None, None, "obs", 40, "ch40/system/oq01/result.json", "maps/loops closed/precision 0.05", "maps/loops closed/recall 0.05", "ate_m/loops closed"),
     ]),
    ("images", "First 355 s of Keble College 04, images against LiDAR",
     "Points inside the survey's footprint, recall over the survey within 25 m of a camera, 1 cm voxels for the first two rows. Camera poses are those published with the dataset.", [
        ("LiDAR map of the same stretch, every fifth sweep", "LiDAR", (0, 8, "center"), "points", 34, "ch34/mvs.full.json", "lidar_map/precision_5cm", "lidar_map/recall_5cm", None),
        ("Plane-sweep stereo", "stereo", (0, 8, "center"), "image", 34, "ch34/mvs.full.json", "mvs/precision_5cm", "mvs/recall_5cm", None),
        ("Radiance field", "radiance field", (8, -4, "left"), "image", 35, "ch35/nerf.full.json", "geometry/precision_5cm", "geometry/recall_5cm", None),
        ("Gaussian splats", "Gaussian splats", (8, 5, "left"), "image", 36, "ch36/full_runs.json", "mean/geometry/precision_5cm", "mean/geometry/recall_5cm", None),
     ]),
    ("sample", "A sample of returns, no map",
     "The share of single returns within 5 cm of the survey. Recall is not defined for it.", [
        ("One pose per sweep", None, None, "", 14, "ch14/deskew/full/deskew.json", "V/single/precision", None, None),
        ("Constant velocity inside a sweep", None, None, "", 14, "ch14/deskew/full/deskew.json", "V/cv/precision", None, None),
        ("A pose for every return", None, None, "", 14, "ch14/deskew/full/deskew.json", "V/point/precision", None, None),
     ]),
    ("trajectory", "Trajectories without a scored map, Keble College 04",
     "Root mean square distance to the reference after one rigid alignment, over the whole walk of 783 m unless a row says otherwise. The two rows of Chapter 33 also fit a scale.", [
        ("LiDAR odometry, no de-skewing", None, None, "", 28, "ch28/full/odom_none.json", None, None, "none/score/ate_m"),
        ("LiDAR odometry, constant velocity, motion estimated twice", None, None, "", 28, "ch28/full/odom_cvi.json", None, None, "cvi/score/ate_m"),
        ("KISS-ICP, published code", None, None, "", 28, "ch28/full/kiss.json", None, None, "score/ate_m"),
        ("Structure from motion, first 60 s", None, None, "", 33, "ch33/diag_lever.json", None, None, "smoke/new/ate_m"),
        ("Structure from motion, whole walk", None, None, "", 33, "ch33/diag_lever.json", None, None, "full/new/ate_m"),
     ]),
]


def pick(file, path, _c={}):
    if path is None:
        return None
    d = _c.setdefault(file, json.loads((ROOT / "results" / file).read_text()))
    for k in path.split("/"):
        d = d[int(k)] if isinstance(d, list) else d[k]
    return float(d)


def tally():
    """{chapter: (number of checks, [failed])} from every record of the chapter, cause tests apart."""
    seen = defaultdict(lambda: defaultdict(list))
    for f in sorted((ROOT / "results").glob("ch*/**/*.json")):
        k = kind(f.resolve())
        if k == "diag" or f.name.startswith("run") or f.name.endswith("run.json"):
            continue
        try:
            d = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict):
            d.pop("predictions", None)                             # what we expected is no check
        c = plain_checks(d, {}); c.update(checks(d, {}))
        for name, ok in c.items():
            seen[int(f.relative_to(ROOT / "results").parts[0][2:])][name].append((k, ok))
    # Verdicts that the records of the runs themselves do not hold, read from what was measured.
    # Chapter 11: the survey had T3's verdict typed in; the corrected test is a record of its own.
    read = lambda name: json.loads((ROOT / "results" / name).read_text())
    seen[11]["T3"].append(("full", read("ch11/diag_t3/diag_t3.json")["T3"]["PASS"]))
    # Chapter 39: K3b (every selected cloud is placed) was added after the first full run, which lost 137 clouds.
    seen[39]["K3b"].append(("full", all(w["placed"] == w["selected"] for w in read("ch39/full/site.json")["K3"].values() if isinstance(w, dict))))
    # Chapter 37: the known answers for the published rule of visibility (the published colours use it): A1 and A2 a square at 13 ranges, A3 a ground plane.
    known = read("ch37/diag_cell/known.json")
    for name in ("A1", "A2", "A3"):
        rows = known[name] if isinstance(known[name], list) else [known[name]]
        seen[37][name].append(("full", all(r["cell"]["PASS"] for r in rows)))
    # Chapter 37, H1: the flat angle as the only reason why that rule removes open ground. A cause test, counted because the pages state the cause.
    seen[37]["H1"].append(("full", read("ch37/diag_occl.json")["H_grazing"] == "supported"))
    # Chapter 16: the units of the scores. U0: the same counts as the published scores; U1: area weights on two layers, failed as written; U1b: the same away from the border.
    u = read("ch16/units/full/units.json")
    for name, ok in (("U0", all(v["ok"] for v in u["U0"].values() if isinstance(v, dict))), ("U1", u["U1"]["PASS"]), ("U1b", u["U1"]["U1b_PASS"])):
        seen[16][name].append(("full", bool(ok)))
    # Chapter 37, H2: points a few centimetres off the survey's surface as the reason why the corrected rule still removes visible ones. Counted for the same reason as H1.
    seen[37]["H2"].append(("full", bool(read("ch37/diag_surface/full/diag_surface.json")["H_surface"])))
    # Verdicts written down in CHECKS.md only: the null maps of Chapter 13 (N2, R1), the beam geometry of the second simulator (H1) and the tail of the normal distribution (F2) in Chapter 23.
    for ch, names in ((13, ("N2", "R1")), (23, ("H1", "F2"))):
        text = (ROOT / f"results/ch{ch}/CHECKS.md").read_text()
        for name in names:
            lines = [l for l in text.splitlines() if re.match(rf"[|-] {name}\b", l)]
            assert lines, f"Chapter {ch}: {name} is not in CHECKS.md"
            seen[ch][name].append(("full", not any("**fail**" in l for l in lines)))
    # Chapter 23: the tests with joint standard errors, on the fit that decides: from the data, on the scene where nothing had been tried.
    fit = read("ch23/joint/scene_2301.json")["fits"]["smoke_file/fit"]
    for name in ("B3J", "B4J"):
        seen[23][name].append(("full", fit[name]["PASS"]))
    # Chapter 24: surfaces.py stores the verdicts of its four checks as plain values, two of them one for each variant of the fit.
    for name, v in zip(("G1", "G2", "G3", "G4"), (read("ch24/surfaces/full.json")["checks"][k] for k in ("K1", "K2", "K3", "power"))):
        seen[24][name].append(("full", all(v.values()) if isinstance(v, dict) else v))
    # Chapter 25: the first comparison with the earlier program, whose record a later run replaced, and the curtain with enough beams.
    seen[25]["R1"].append(("full", read("ch25/passes/first_block.json")["agrees"])); seen[25]["K2b"].append(("full", read("ch25/passes/curtain/curtain.json")["PASS"]))
    out = {}
    for ch, by in seen.items():
        failed = []
        for name, runs in by.items():
            judged = [ok for k, ok in runs if k == "full"] or [ok for _, ok in runs]
            failed += [] if all(judged) else [name]
        out[ch] = (len(by), sorted(failed))
    return out


def chapter_dir(n):
    return next(d for d in sorted(DOCS.glob(f"{n:02d}-*")) if (d / "index.qmd").exists() and "streaming" not in d.name)


STYLE = '<link rel="stylesheet" href="../assets/results/table.css">'


def table(rows, T):
    num = lambda v, d: "–" if v is None else f"{v:.{d}f}"
    o = [STYLE, '<table class="results">', '<thead><tr><th>Method</th><th><abbr title="Chapter">Ch.</abbr></th><th>Precision</th><th>Recall</th><th>Error (m)</th><th>Checks passed</th></tr></thead>', "<tbody>"]
    for key, title, note, _ in GROUPS:
        o.append(f'<tr class="group"><td colspan="6" id="results-{key}"><strong>{html.escape(title)}</strong> {html.escape(note)}</td></tr>')
        for name, ch, p, r, a in rows[key]:
            n, bad = T[ch]; verdict = f"{n - len(bad)} of {n}" + (f"; failed: {', '.join(bad)}" if bad else "")
            o.append(f'<tr><td>{html.escape(name)}</td><td><a href="../{chapter_dir(ch).name}/index.html">{ch}</a></td><td>{num(p, 3)}</td><td>{num(r, 3)}</td><td>{num(a, 2 if a and a >= 1 else 3)}</td>'
                     f"<td>{verdict}</td></tr>")
    return "\n".join(o + ["</tbody></table>"])


def ledger(T):
    o = ["| Chapter | Checks passed | Failed |", "|---|---:|---|"]
    for ch in sorted(T):
        n, bad = T[ch]
        if bad:
            t = re.search(r'^title: "(.*?)"', (chapter_dir(ch) / "index.qmd").read_text(), re.M)[1]; t = re.sub(r"^(Chapter )?\d+[.:]? *", "", t)
            o.append(f"| [{ch}. {t}](../{chapter_dir(ch).name}/state-of-this-chapter.qmd) | {n - len(bad)} of {n} | {', '.join(bad)} |")
    clean = sorted(c for c in T if not T[c][1]); total = sum(n for n, _ in T.values()); bad = sum(len(b) for _, b in T.values())
    return (f"The records hold {total} checks of {len(T)} chapters, counting a check once however often it was run; {bad} of them failed. "
            f"None of the counted checks failed in Chapters {', '.join(map(str, clean[:-1]))} and {clean[-1]}.\n\n" + "\n".join(o))


HUE = dict(points="#1f6fc9", mesh="#d1551a", fusion="#0a8f73", model="#d1551a", keble="#1f6fc9", obs="#d1551a", image="#d1551a")
SIGN = dict(points="o", mesh="s", fusion="D", model="s", keble="o", obs="s", image="s")
NAMES = dict(points="point clouds", mesh="meshes from points", fusion="fused distances", model="mixture models", keble="Keble", obs="Observatory", image="from images")
PANELS = [("walk", (.2, 1.0), (.722, .935), "Whole walk of Keble College 04, reference poses", dict(loc="lower left", bbox_to_anchor=(0, .1))),
          ("region", (.40, .95), (.836, .893), "50 m × 50 m region", dict(loc="upper right")),
          ("own", (-.03, .6), (-.03, .5), "Own trajectory", dict(loc="upper left")), ("images", (0, 1.0), (0, .85), "Images against LiDAR", dict(loc="center right"))]
BELOW = "Ball pivoting"                                                      # far under the other surfaces: a mark at the edge with its numbers


def chart():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#d9d9d6", "axes.titlelocation": "left", "axes.titlesize": 10})
    import figures
    fig = plt.figure(figsize=(8.6, 8.2)); g = fig.add_gridspec(2, 3, height_ratios=[1.35, 1]); axes = [fig.add_subplot(g[0, :])] + [fig.add_subplot(g[1, k]) for k in range(3)]
    for a, (key, xl, yl, title, where) in zip(axes, PANELS):
        rows = next(g for g in GROUPS if g[0] == key)[3]; shown = set()
        if key == "walk":
            three = [(pick(f, p), pick(f, r)) for n, *_, f, p, r, _ in rows if n.startswith("VDBFusion, 5 cm")]; a.plot(*zip(*three), color=HUE["fusion"], lw=1, zorder=1)
        for name, tag, off, fam, ch, f, p, r, _ in rows:
            x, y = pick(f, p), pick(f, r); mark = SIGN[fam]
            if name == BELOW:
                if f"({x:.2f}, {y:.2f})" not in tag:
                    raise ValueError(f"{name}: the label says {tag}, the record {x:.2f}, {y:.2f}")
                y, mark = yl[0] + .012, "v"
            if not (xl[0] <= x <= xl[1] and yl[0] <= y <= yl[1]):
                raise ValueError(f"{name}: ({x:.3f}, {y:.3f}) lies outside its panel")
            a.plot(x, y, mark, color=HUE[fam], ms=7, mec="w", mew=1, label="_" if fam in shown else NAMES[fam], ls=""); shown.add(fam)
            if tag:
                a.annotate(tag, (x, y), off[:2], textcoords="offset points", ha=off[2], va="top" if off[1] < -7 else "center" if abs(off[1]) < 8 else "bottom", linespacing=1.05)
        a.set_xlim(xl); a.set_ylim(yl); a.set_title(title); a.set_xlabel("precision at 5 cm"); a.set_ylabel("recall at 5 cm"); a.legend(frameon=False, handletextpad=.2, borderaxespad=.2, **where)
    figures.on_phone(axes[0], ratio=1.15, key_below=True)
    return fig


ALT = ("Four panels of recall against precision at 5 cm, one for each group of the table with both scores except the system of Chapter 40. Whole walk with reference poses: point maps lie highest, up to 0.91 recall; "
       "removing thinly seen voxels and VDBFusion move right to 0.75 to 0.85 precision while recall falls to between 0.84 and 0.76; meshes from points lie at the left. "
       "One point, ball pivoting at 0.34 and 0.54, lies below the drawing. In the region, keyframes only is furthest right and the mixture models highest. With the course's own trajectory, LiDAR only lies at the origin, the inertial sensor and loop closure "
       "move towards the reference trajectory's map without reaching it. For images, stereo lies near the LiDAR map in recall and left of it in precision; the radiance field and the splats lie near the origin.")


def lead(rows, text):
    """The numbers of the opening paragraph, against the records: what it calls highest must be highest."""
    walk = {n: (p, r) for n, _, p, r, _ in rows["walk"]}; own = {n: a for n, _, _, _, a in rows["own"]}; first = text.split("<!-- generated")[0]
    top_p, top_r = max(walk, key=lambda n: walk[n][0]), max(walk, key=lambda n: walk[n][1]); few = walk["Voxels with the fewest returns removed"]
    want = [f"{walk[top_p][0]:.3f}", f"{walk[top_r][1]:.3f}", f"{few[0]:.3f}", f"{few[1]:.3f}", f"{own['LiDAR odometry, constant velocity, Keble 04']:.1f} m", f"{own['The same, loops closed, Keble 04']:.3f} m"]
    good = top_p.startswith("VDBFusion, 5 cm, first") and top_r.startswith("Point map, 1 cm") and all(w in first for w in want)
    if not good:
        print("FAIL: the opening paragraph does not agree with the records; it needs", top_p, top_r, want)
    return good


def put(text, name, body):
    pat = re.compile(rf"(<!-- generated:{name} -->\n).*?(\n<!-- /generated:{name} -->)", re.S)
    if len(pat.findall(text)) != 1:
        raise SystemExit(f"{name}: no place in the page")
    return pat.sub(lambda m: m[1] + body + m[2], text)


def main():
    page = DOCS / "toc/results.qmd"; old = text = page.read_text(); T = tally()
    rows = {g[0]: [(r[0], r[4], pick(r[5], r[6]), pick(r[5], r[7]), pick(r[5], r[8])) for r in g[3]] for g in GROUPS}
    text = put(put(text, "results-table", table(rows, T)), "checks-table", ledger(T))
    good = lead(rows, text)
    if "--check" in sys.argv:
        print("results page agrees with the records" if text == old else "FAIL: the results page is older than results/: run docs/tools/results_table.py"); return text != old or not good
    import figures
    text = put(text, "results-chart", figures.save(chart(), DOCS / "assets/results/precision-recall", "../assets/results/precision-recall", ALT).rstrip())
    page.write_text(text); print(f"{page.name}: {sum(map(len, rows.values()))} rows, {len(T)} chapters with checks"); return not good


if __name__ == "__main__":
    sys.exit(main())
