"""Copy the Chapter 2 web assets into the docs.

    python -m labs.ch02.publish RUNS_CH02 docs/assets/ch02

facade_mesh.glb   from export/, unchanged
flythrough.mp4    from fly/, remuxed without re-encoding so that its index comes first (playback starts before the
                  whole file has loaded)
flythrough.webp   the first frame, as the video's poster

Check, written before the full video was read back: the published video must hold h264, 1280 x 720, 30/1 frames per
second, 360 frames, 12.000 s (ffprobe, as V2 of the smoke run). Needs ffmpeg and ffprobe on the path.
"""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path
from PIL import Image
from labs.ch02.flythrough import ffprobe


def main(runs, out):
    runs, out = Path(runs), Path(out); out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(runs / "export/facade_mesh.glb", out / "facade_mesh.glb")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(runs / "fly/flythrough.mp4"), "-c", "copy", "-movflags", "+faststart",
                    str(out / "flythrough.mp4")], check=True)
    with tempfile.TemporaryDirectory() as t:
        png = Path(t) / "f0.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out / "flythrough.mp4"), "-frames:v", "1", str(png)], check=True)
        Image.open(png).convert("RGB").save(out / "flythrough.webp", quality=82, method=6)
    p = ffprobe(out / "flythrough.mp4"); s = p["streams"][0]
    ok = (s["codec_name"], s["width"], s["height"], s["r_frame_rate"], s["nb_read_frames"], p["format"]["duration"]) == \
         ("h264", 1280, 720, "30/1", "360", "12.000000")
    res = dict(ffprobe=p, PASS=ok, bytes={f.name: f.stat().st_size for f in sorted(out.iterdir())})
    (runs / "fly/publish.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
    if not ok:
        raise SystemExit("published video does not match the requested format")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
