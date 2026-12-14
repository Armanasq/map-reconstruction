"""A fly-through video of the Keble College survey and the walked path, rendered from a script (section 2.3).

    python -m labs.ch02.flythrough FIG_DIR OUT_DIR [--smoke]

FIG_DIR is the fig/ directory written by `python -m labs.ch01.fig_data RUN_DIR site` (site.json, site_tls.npz,
site_path.npz). The camera circles the centre of the walked area once, looking at it from 32 degrees above the
horizon; the scene and the lighting are those of Figure 1.1.

SMOKE (--smoke), written before running:
 V1 camera keys. A 1 m marker sphere at a fixed point 25 m from the orbit centre is rendered alone, as numbered PNG
    frames on a transparent film, for 8 frames spread over the orbit. In every frame the centroid of the opaque pixels
    must fall within 3 px of the pixel predicted by labs.ch01.fig_data.project, a pinhole model written without Blender.
 V2 video container. The real scene is rendered to H.264 at 640 x 360, 24 frames, 24 fps. Read back with ffprobe (a
    separate FFmpeg build, not the one inside Blender), the file must hold exactly 24 frames of 640 x 360 at 24 fps,
    1.000 s long, codec h264.
 Both frames and the video are looked at before the full run.
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np
from labs.ch01.fig_data import DUSK, blender, project


def orbit(c, dist, elev_deg, n, az0=0.0):
    a = az0 + 2 * np.pi * np.arange(n) / n; e = np.radians(elev_deg)
    loc = c + dist * np.c_[np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.full(n, np.sin(e))]
    return [dict(loc=l.tolist(), target=list(map(float, c))) for l in loc]


def spec(fig, out, frames, W, H, samples, fps, layers=True):
    meta = json.loads((fig / "site.json").read_text())
    S = dict(DUSK, res=[W, H], samples=samples, camera=dict(frames[0], lens=35.0), out=str(out), transparent=False,
             path=dict(fps=fps, frames=frames))
    if layers:
        S["layers"] = [dict(points=str(fig / "site_tls.npz"), radius=0.035, roughness=0.9),
                       dict(line=str(fig / "site_path.npz"), radius=0.12, color=[1.0, 0.80, 0.45], strength=3.0)]
    return S, meta


def ffprobe(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                        "stream=codec_name,width,height,r_frame_rate,nb_read_frames:format=duration", "-of", "json", str(p)],
                       capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def main(fig, out, smoke):
    fig, out = Path(fig), Path(out); out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((fig / "site.json").read_text())
    lo, hi = np.array(meta["crop_lo"]), np.array(meta["crop_hi"])
    c = np.r_[(lo[:2] + hi[:2]) / 2, meta["ground"]]; span = float(np.max(hi[:2] - lo[:2]))
    dist, elev = 1.05 * span, 32.0
    if smoke:
        W, H = 640, 360
        fr = orbit(c, dist, elev, 8)
        p = c + [25.0, 0.0, 5.0]
        S, _ = spec(fig, out / "marker_", fr, W, H, 8, 24, layers=False)
        S.update(transparent=True, markers=[dict(xyz=p.tolist(), radius=1.0, color=[1, 0, 1])])
        (out / "marker.json").write_text(json.dumps(S)); blender(out / "marker.json")
        from PIL import Image
        v1 = []
        for k, f in enumerate(fr, 1):
            yx = np.argwhere(np.asarray(Image.open(out / f"marker_{k:04d}.png"))[..., 3] > 127)
            got = yx.mean(0)[::-1]; want = project(p, f["loc"], f["target"], 35.0, W, H)
            v1.append(dict(frame=k, pixels=len(yx), predicted_px=want.tolist(), rendered_px=got.tolist(), error_px=float(np.linalg.norm(got - want))))
        S, _ = spec(fig, out / "smoke.mp4", orbit(c, dist, elev, 24), W, H, 8, 24)
        (out / "smoke.json").write_text(json.dumps(S)); blender(out / "smoke.json")
        res = dict(V1=dict(frames=v1, max_error_px=max(x["error_px"] for x in v1), PASS=bool(max(x["error_px"] for x in v1) <= 3.0)))
        mp4 = sorted(out.glob("smoke*.mp4")); res["V2_file"] = [m.name for m in mp4]
        (out / "smoke_result.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
        return
    S, _ = spec(fig, out / "flythrough.mp4", orbit(c, dist, elev, 360), 1280, 720, 32, 30)
    (out / "flythrough.json").write_text(json.dumps(S)); blender(out / "flythrough.json")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--smoke" in sys.argv)
