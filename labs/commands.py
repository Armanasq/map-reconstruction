"""What `python -m labs.run NN` runs for each chapter, and which values it compares with the published record.

A row holds:
  short, full  the modules with their arguments, run in this order as `python -W error -m ...`
  out, ref     the file such a run writes and the published file it is compared with; {m} is smoke or full
  keys         (path inside that file, what it is, factor for printing, unit, relative tolerance)
  time         published run record of the same command, for the runtime: a name with {m}, or one for each mode
  measured     seconds of a run without a published run record
  needs        files that an earlier chapter's run has written, with the command that writes them
  env          an environment other than the course's own, or a program to install first
Tolerances are 1e-6 where a run repeats exactly. They are wide where it cannot: COLMAP and training on a graphics card.
"""
CH01 = ("runs/ch01/tls.npz", "python -m labs.run 1 --full")
CH05 = ("runs/ch05/classify/full/labels.npz", "python -m labs.run 5 --full")
SAME = 1e-6


def row(title, short, full, out, ref, keys, time=None, needs=(), env="", full_out=None, full_ref=None, full_keys=None, note="", measured=None):
    return dict(title=title, short=short, full=full, out=out, ref=ref, keys=keys, time=time, needs=needs, env=env,
                full_out=full_out or out, full_ref=full_ref or ref, full_keys=full_keys or keys, note=note, measured=measured or {})


def lab(n, name, *args):
    """The usual shape: labs.chNN.name writes runs/chNN/name/{smoke,full}/name.json, stored as results/chNN/name/..."""
    base = f"ch{n:02d}/{name}"
    call = " ".join([f"labs.ch{n:02d}.{name}", f"runs/{base}", *args])
    return dict(short=[call + " --smoke"], full=[call], out=f"runs/{base}/{{m}}/{name}.json",
                ref=f"results/{base}/{{m}}/{name}.json", time=f"results/{base}/{{m}}/run.json")


P5, R5 = "precision at 5 cm", "recall at 5 cm"
CHAPTERS = {
    1: row("The first map against the survey", ["labs.ch01.build_data runs/ch01_smoke --smoke"], ["labs.ch01.build_data runs/ch01"],
           "runs/ch01_smoke/stats.json", None, [],
           full_out="runs/ch01/stats.json", full_ref="results/ch01/stats.json",
           full_keys=[("accum_dist_to_tls/share_le_5cm", "points within 5 cm of the survey", 100, "%", SAME),
                      ("S3_median_deskew_m", "median distance of one sweep to the survey", 100, "cm", SAME)],
           note="the short run has no published record; it must print PASS for each of its checks", measured=dict(smoke=884, full=1151)),
    2: row("A sphere from simulated depth", **lab(2, "sphere"),
           keys=[("rows/0/mesh/median_abs_m", "median distance of the mesh to the sphere, 5 cm voxels", 1000, "mm", SAME)],
           full_keys=[("rows/1/mesh/median_abs_m", "median distance of the mesh to the sphere, 5 cm voxels", 1000, "mm", SAME)]),
    3: row("Plane fits with outliers", ["labs.ch03.robust runs/ch01/fig runs/ch01 runs/ch03/robust --smoke"],
           ["labs.ch03.robust runs/ch01/fig runs/ch01 runs/ch03/robust"], "runs/ch03/robust/{m}/robust.json", "results/ch03/robust/{m}/robust.json",
           [("R2/tls_offset_m", "offset error of least squares, 10 % outliers", 1000, "mm", SAME),
            ("R2/ransac_offset_m", "offset error of RANSAC", 1000, "mm", SAME)],
           "results/ch03/robust/{m}/run.json", [CH01, ("runs/ch01/fig", "python -m labs.ch01.fig_data runs/ch01 sweep")]),
    4: row("Wrong frames in a real map", ["labs.ch04.extrinsic runs/ch01 runs/ch04/extrinsic --smoke"], ["labs.ch04.extrinsic runs/ch01 runs/ch04/extrinsic"],
           "runs/ch04/extrinsic/{m}/extrinsic.json", "results/ch04/extrinsic/{m}/extrinsic.json",
           [("variants/V0/median_all_m", "median distance to the survey, correct frames", 100, "cm", SAME)],
           "results/ch04/extrinsic/{m}/run.json", [CH01]),
    5: row("Walls, edges and leaves in the survey", ["labs.ch05.classify runs/ch01 runs/ch05/classify --smoke"], ["labs.ch05.classify runs/ch01 runs/ch05/classify"],
           "runs/ch05/classify/{m}/classify.json", "results/ch05/classify/{m}/classify.json",
           [("test/recall/planar", "planar points recognised", 100, "%", SAME), ("test/recall/thin", "thin points recognised", 100, "%", SAME)],
           "results/ch05/classify/{m}/run.json", [CH01]),
    6: row("Range noise of the LiDAR", ["labs.ch06.noise runs/ch01 results/ch05/classify/full/labels.npz runs/ch06/noise --smoke"],
           ["labs.ch06.noise runs/ch01 results/ch05/classify/full/labels.npz runs/ch06/noise"],
           "runs/ch06/noise/{m}/noise.json", "results/ch06/noise/{m}/noise.json",
           [("N1/sd_range_cm", "standard deviation of a range", 1, "cm", SAME)], "results/ch06/noise/{m}/run.json", [CH01]),
    7: row("Undistorted images and straight lines", **lab(7, "lines"),
           keys=[("cameras/cam0/C2/p95_px", "95th percentile between two calibrations, camera 0", 1, "px", SAME)]),
    8: row("Gyroscope, accelerometer and drift", **lab(8, "imu"),
           keys=[("R_IB_fit_vs_calibration_deg", "IMU rotation against the calibration file", 1, "°", SAME),
                 ("bias/gyro_residual_rms", "residual of the gyroscope", 1000, "mrad/s", SAME)]),
    9: row("LiDAR edges in the images", **lab(9, "project"),
           keys=[("cameras/cam0/P0/score_px", "distance of depth edges to image edges, camera 0", 1, "px", SAME),
                 ("cameras/cam0/P0/random_px", "the same for random points", 1, "px", SAME)]),
    10: row("Inventory of the dataset", **lab(10, "inventory"),
            keys=[("sequences/2024-03-12-keble-college-04/ate/vilens-slam/rms_m", "ATE of the published SLAM trajectory", 100, "cm", SAME)]),
    11: row("Every record of every sweep", **lab(11, "survey"),
            keys=[("empty_share", "firings without a return", 100, "%", SAME), ("share_pairs_identical", "pairs that repeat one return", 100, "%", SAME)]),
    12: row("Our score against the dataset's tool", ["labs.ch12.evaluate runs/ch12/evaluate ../oxford_spires_dataset --smoke"],
            ["labs.ch12.evaluate runs/ch12/evaluate ../oxford_spires_dataset"], "runs/ch12/evaluate/{m}/evaluate.json", "results/ch12/evaluate/{m}/evaluate.json",
            [("official/0.05/precision", P5 + ", their tool", 1, "", SAME), ("official/0.05/recall", R5 + ", their tool", 1, "", SAME)],
            "results/ch12/evaluate/{m}/run.json", [("../oxford_spires_dataset", "git clone https://github.com/ori-drs/oxford_spires_dataset ../oxford_spires_dataset")]),
    13: row("The smallest difference two maps can show", **lab(13, "floor"),
            keys=[("diff/precision", "precision of map A minus map B", 100, "points", SAME), ("by_block/10/se_precision_A", "standard error from 10 m blocks", 100, "points", SAME)]),
    14: row("De-skewing by sweep and by return", **lab(14, "deskew"),
            keys=[("V/point/by_band/5-10 m/precision", P5 + ", one pose per return, 5 to 10 m", 1, "", SAME)]),
    15: row("The walk as one point cloud", **lab(15, "accumulate"), keys=[("map/precision", P5, 1, "", SAME), ("map/recall", R5, 1, "", SAME)]),
    16: row("Five surfaces from the same points", **lab(16, "surfaces"),
            keys=[("scores/poisson_trim/precision", P5 + ", trimmed Poisson", 1, "", SAME), ("scores/poisson_trim/recall", R5 + ", trimmed Poisson", 1, "", SAME)]),
    17: row("Free space removes points", **lab(17, "carve", "runs/ch01", "runs/ch05/classify/full"),
            keys=[("scores/points/precision", P5 + " before", 1, "", SAME), ("scores/carved/precision", P5 + " after", 1, "", SAME)],
            needs=[CH01, CH05]),
    18: row("Truncated signed distance fusion", **lab(18, "fusion"),
            keys=[("scores/proj/precision", P5 + ", projective distance", 1, "", SAME), ("scores/proj/recall", R5, 1, "", SAME)], needs=[CH01]),
    19: row("VDBFusion on the walk", **lab(19, "vdb", "runs/ch01", "runs/ch05/classify/full"),
            keys=[("scores/vdb5_dedup/precision", P5 + ", 5 cm voxels", 1, "", SAME), ("scores/vdb5_dedup/recall", R5, 1, "", SAME)],
            needs=[CH01, CH05], env="VDB_PYTHON: Python 3.10 with vdbfusion"),
    20: row("Error against the number of sweeps", ["labs.ch20.obs runs --smoke"], ["labs.ch20.obs runs"], "runs/ch20/obs/{m}/obs.json", "results/ch20/obs/{m}/obs.json",
            [("S1/slope", "slope on a simulated plane, -0.5 expected", 1, "", SAME), ("S3/median_mm", "error with exact returns", 1, "mm", SAME)],
            "results/ch20/obs/{m}/run.json"),
    21: row("Mixtures in every voxel", ["labs.ch21.em runs --smoke"], ["labs.ch21.em runs"], "runs/ch21/em/{m}/em.json", "results/ch21/em/{m}/em.json",
            [("models/gauss/precision", P5 + ", one Gaussian", 1, "", SAME), ("models/mix/precision", P5 + ", mixture", 1, "", 1e-3)],
            "results/ch21/em/{m}/run.json", [("runs/ch20/obs/{m}/export.json", "python -m labs.run 20 (--full before a full run)")]),
    22: row("The firing model against its own draws", ["labs.ch22.firing_model runs/ch22/firing --smoke"], ["labs.ch22.firing_model runs/ch22/firing"],
            "runs/ch22/firing/{m}/firing_model.json", "results/ch22/firing/{m}/firing_model.json",
            [("M2/min_ks_p", "smallest p of the test on ranges", 1, "", SAME)], "results/ch22/firing/{m}/run.json"),
    23: row("The full firing model fitted to synthetic data", ["labs.ch23.batch runs/ch23/batch --smoke"], ["labs.ch23.batch runs/ch23/batch"],
            "runs/ch23/batch/{m}/batch.json", "results/ch23/{m}.batch.json", [("median_se_d_mm", "median standard error of an offset", 1, "mm", SAME)],
            "results/ch23/{m}.run.json"),
    24: row("Range error from the walk itself", ["labs.ch24.rangeerr runs --smoke"], ["labs.ch24.rangeerr runs"], "runs/ch24/rangeerr/{m}/rangeerr.json", "results/ch24/rangeerr/{m}/rangeerr.json",
            [("three_term_design/rank", "rank of the design with three terms", 1, "", SAME), ("kappa", "scale error", 1000, "mm/m", SAME)],
            "results/ch24/rangeerr/{m}/run.json", [("runs/ch20/obs/{m}/export.json", "python -m labs.run 20 (--full before a full run)")]),
    25: row("Beams that stopped and beams that passed", ["labs.ch25.passes runs --smoke"], ["labs.ch25.passes runs --region 1"], "runs/ch25/passes/smoke/passes.json", "results/ch25/passes/smoke/passes.json",
            [("beams", "beams across the block", 1e-6, "million", SAME)], ("results/ch25/passes/smoke/run.json", "results/ch25/passes/region1/run.json"),
            [("runs/ch20/obs/{m}/export.json", "python -m labs.run 20 (--full before a full run)")],
            full_out="runs/ch25/passes/region1/passes.json", full_ref="results/ch25/passes/region1/passes.json"),
    26: row("Heading from a gyroscope and a reference", ["labs.ch26.heading_changes runs/ch26/heading_changes.json"], ["labs.ch26.heading_changes runs/ch26/heading_changes.json"],
            "runs/ch26/heading_changes.json", "results/ch26/heading_changes.json", [("real/rms_deg/1", "change of the reference heading in one second, rms", 1, "°", SAME)], measured=dict(smoke=8, full=8)),
    27: row("Four registrations from known shifts", ["labs.ch27.register runs/ch27 --smoke"], ["labs.ch27.register runs/ch27"], "runs/ch27/{m}/register.json", "results/ch27/{m}/register.json",
            [("K2/median_t_m", "translation error, point to plane", 1000, "mm", SAME)], "results/ch27/{m}/run.json"),
    28: row("LiDAR odometry", ["labs.ch28.odom runs/ch28 --smoke --variant cv"], ["labs.ch28.odom runs/ch28 --variant cv"], "runs/ch28/{m}/odom_cv.json", "results/ch28/{m}/odom_cv.json",
            [("cv/score/ate_m", "ATE", 1, "m", SAME)], "results/ch28/{m}/run_cv.json"),
    29: row("LiDAR and inertial odometry", ["labs.ch29.lio runs/ch29 --smoke --variant lio"], ["labs.ch29.lio runs/ch29 --variant lio"], "runs/ch29/{m}/lio_lio.json", "results/ch29/smoke/lio.json",
            [("lio/score/ate_m", "ATE", 1, "m", SAME)], ("results/ch29/smoke/run.json", "results/ch29/full/run_lio.json"), full_ref="results/ch29/full/lio.json"),
    30: row("Loop closure", ["labs.ch30.loops runs/ch30 results/ch29/full/lio-tum.txt --smoke --name lio"], ["labs.ch30.loops runs/ch30 results/ch29/full/lio-tum.txt --name lio"],
            "runs/ch30/{m}/lio/loops.json", "results/ch30/{m}/lio/loops.json", [("accepted", "loops accepted", 1, "", SAME)], "results/ch30/{m}/lio/run.json"),
    31: row("The trajectory against its own map", ["labs.ch31.refine runs/ch31/refine results/ch29/full/lio_cv-tum.txt --smoke"], ["labs.ch31.refine runs/ch31/refine results/ch29/full/lio_cv-tum.txt"],
            "runs/ch31/refine/{m}/lio_cv-tum/refine.json", "results/ch31/refine/{m}/lio_cv/refine.json", [("before/thickness_mm", "wall thickness before", 1, "mm", SAME), ("after/thickness_mm", "after", 1, "mm", SAME)],
            "results/ch31/refine/{m}/lio_cv/run.json"),
    32: row("Relative poses of image pairs", ["labs.ch32.mvg runs/ch32/mvg --smoke"], ["labs.ch32.mvg runs/ch32/mvg"], "runs/ch32/mvg/{m}/mvg.json", "results/ch32/mvg.{m}.json",
            [("M2/rot_median", "rotation error", 1, "°", SAME)], "results/ch32/run.{m}.json"),
    33: row("Structure from motion", ["labs.ch33.sfm runs/ch33/sfm --smoke"], ["labs.ch33.sfm runs/ch33/sfm"], "runs/ch33/sfm/{m}/sfm.json", "results/ch33/clean/{m}/sfm.json",
            [("trajectory/ate_m", "ATE", 100, "cm", 0.2), ("points/median_m", "median distance of the points to the survey", 100, "cm", 0.2)], "results/ch33/clean/{m}/run.json"),
    34: row("Depth from neighbouring images", ["labs.ch34.mvs runs/ch34/mvs --smoke"], ["labs.ch34.mvs runs/ch34/mvs"], "runs/ch34/mvs/{m}/mvs.json", "results/ch34/mvs.{m}.json",
            [("mvs/precision_10cm", "precision at 10 cm", 1, "", 0.02), ("mvs/recall_10cm", "recall at 10 cm", 1, "", 0.02)], "results/ch34/run.{m}.json", env="GPU environment"),
    35: row("A radiance field", ["labs.ch35.nerf runs/ch35/nerf --smoke"], ["labs.ch35.nerf runs/ch35/nerf"], "runs/ch35/nerf/{m}/nerf.json", "results/ch35/nerf.{m}.json",
            [("in_seq/psnr", "PSNR on held-out images", 1, "dB", 0.03)], "results/ch35/run.{m}.json", env="GPU environment"),
    36: row("Gaussian splatting", ["labs.ch36.splat runs/ch36/splat --smoke"], ["labs.ch36.splat runs/ch36/splat"], "runs/ch36/splat/{m}/splat.json", "results/ch36/splat.{m}.json",
            [("in_seq/psnr", "PSNR on held-out images", 1, "dB", 0.03)], "results/ch36/run.{m}.json", env="GPU environment with gsplat"),
    37: row("Colours for the map", **lab(37, "colour"), keys=[("survey/with_test/median", "colour difference to the survey, hidden points tested", 1, "", SAME)]),
    38: row("What changed between two walks", ["labs.ch38.change runs/ch38/smoke --smoke"], ["labs.ch38.change runs/ch38/full"], "runs/ch38/{m}/change.json", "results/ch38/{m}/change.json",
            [("38.1/V/recall_tested", "false points found by free space", 100, "%", SAME), ("38.1/V/flag_rate_surveyed", "true points flagged", 100, "%", SAME)], "results/ch38/{m}/run.json"),
    39: row("Four walks in one map", ["labs.ch39.site runs/ch39/all_clouds/smoke --smoke --all-clouds"], ["labs.ch39.site runs/ch39/all_clouds/full --all-clouds"], "runs/ch39/all_clouds/{m}/site.json", "results/ch39/all_clouds/{m}/site.json",
            [("vilens_ate_m/kb04", "ATE of the published SLAM trajectory", 100, "cm", SAME), ("recall_10cm/kb05", "recall of walk 05 at 10 cm", 1, "", SAME)], "results/ch39/all_clouds/{m}/run.json"),
    40: row("The whole pipeline", ["labs.ch40.system runs/ch40/system kb04 --smoke"], ["labs.ch40.system runs/ch40/system kb04"], "runs/ch40/system/kb04/smoke/result.json", "results/ch40/system/smoke/kb04-result.json",
            [("ate_m/odometry", "ATE", 100, "cm", SAME), ("maps/odometry/precision 0.1", "precision at 10 cm", 1, "", SAME)], (None, "results/ch40/system/clean/kb04/run.json"),
            full_out="runs/ch40/system/kb04/full/result.json", full_ref="results/ch40/system/clean/kb04/result.json"),
    41: row("One trajectory under several protocols", ["labs.ch41.protocol runs/ch41"], ["labs.ch41.protocol runs/ch41"], "runs/ch41/protocol.json", "results/ch41/protocol.json",
            [("trajectories/VILENS-SLAM/A/ate_m", "ATE of the published SLAM trajectory", 100, "cm", SAME)], measured=dict(smoke=3, full=3)),
    42: row("Ledger of all checks", ["labs.ch42.ledger runs/ch42/ledger.json"], ["labs.ch42.ledger runs/ch42/ledger.json"], "runs/ch42/ledger.json", "results/ch42/ledger.json",
            [("records", "records read", 1, "", SAME), ("checks", "checks found", 1, "", SAME)], measured=dict(smoke=1, full=1)),
}
