# 2. Tools and the working environment

Chapter 1 ended with numbers that a fresh copy of the repository reproduced to the digits shown. That outcome depends on four habits more than on any single algorithm:

- an environment that can be rebuilt package for package
- a way to look at 3D results without guessing what a file holds
- a record, stored next to every result, of the code, input and machine that made it
- tests whose pass criteria are written down before the code runs

This chapter sets up each one and uses it straight away. The lab then integrates a synthetic sphere with the signed distance code of Chapter 1. That code meets the half-voxel criterion of the course outline at every voxel size. It fails a stricter criterion written before the run at 10 and 20 cm voxels, for a reason the lab measures.

## 2.1 A reproducible environment and its lock file

`configs/` holds the environment twice. `environment.yml` lists 18 direct dependencies and leaves every version to the solver. `conda-linux-64.lock` is an explicit list: 311 download URLs, each with the MD5 checksum of the package file after a `#`.

```text
@EXPLICIT
https://conda.anaconda.org/conda-forge/linux-64/libgomp-16.2.0-he0feb66_8.conda#67bdb8e76d3bec81156cb2c710969894
...
```

Installing from the lock runs no solver. The same 311 files are fetched and checked, so the environment is the one that produced the published results, as long as conda-forge keeps serving those files. The `.yml` file is what you edit when the course needs a new package, and it is also what you fall back on when a locked file disappears.

A solver does not take the newest version of everything. On 15 December 2026 the unbounded file solved to numpy 1.26.4 and scikit-image 0.20.0, while the lock, made the same day, holds numpy 2.4.6 and scikit-image 0.26.0. Of the 295 packages the two shared, 280 had the same version. Nine packages appeared only in the unbounded solve (among them `pywavelets` and `dask-core`), and sixteen only in the lock (`imagecodecs` and the image codec libraries it links). Adding a single lower bound, `numpy>=2`, made the file solve to exactly the lock's 311 packages at the same versions. The comparison checks names and versions, not build strings.

That agreement says nothing about next month. The working rule of the course follows from it:

- results are made and published with the lock
- `environment.yml` carries a lower bound wherever an unbounded solve was seen to go backwards, with a comment saying when
- the lock is regenerated only together with a full re-run of the chapters it affects

To compare the two files on your own machine, ask the solver what it would install without installing it, then diff that plan against the lock:

```bash
micromamba create -n probe --dry-run --json -f configs/environment.yml > runs/ch02/solve.json
python -m labs.ch02.env_compare runs/ch02/solve.json runs/ch02/env_compare.json
```

The output lists the package counts, the packages found in only one of the two, and the versions of the 13 packages the course depends on most.

## 2.2 Building OpenVDB-based code from source

Not written yet. The section explains why the course links against the C++ library of VDBFusion (Vizzo et al., 2022) instead of using it only through its Python bindings, and builds it against the OpenVDB 14, Eigen 5 and pybind11 3 of the lock. The build has not been run, so the section and the VDBFusion half of the lab wait for it.

## 2.3 Viewing 3D data

A number such as "median 3.58 cm from the survey" means little until you have looked at where the errors sit. The course uses three viewers, chosen by what the question needs:

- **Open3D**, from Python, to look at an array while you work on it
- **CloudCompare**, to measure distances between clouds and meshes, crop, and compare
- **Blender**, driven by a script, for figures and videos that must be identical on every run

### Files a viewer can open

The chapters keep their working data in NumPy `.npz` files, which no 3D viewer reads. `labs/ch02/export.py` writes two Chapter 1 results in standard formats: the 2,022,166 returns of the doorway section as PLY, and the façade mesh as glTF binary (`.glb`).

```bash
python -m labs.ch02.export runs/ch01/fig runs/ch02/export
```

Each file is checked against its format specification, not by reading it back with the library that wrote it. A library that misreads its own output in the same way it wrote it would pass that test.

**PLY.** Open3D writes a 150-byte text header and then one binary record per point:

```text
ply
format binary_little_endian 1.0
comment Created by Open3D
element vertex 2022166
property double x
property double y
property double z
end_header
```

Three doubles make 24 bytes per point, so the file must be 150 + 2,022,166 × 24 = 48,532,134 bytes. It is. Binary PLY has no padding, so any other size means a wrong count, a wrong type or a truncated file.

**glTF binary.** A `.glb` file is a 12-byte header (`glTF`, version 2, total length), a JSON chunk that describes the mesh, and a binary chunk with the arrays. The check reads the header and the JSON and compares the declared vertex and index counts with the mesh. Open3D 0.20 also writes `.glb`, but it puts the arrays base64-encoded inside the JSON and leaves out the binary chunk. That is legal glTF and failed the check as written. The script now writes the file itself in about 20 lines, and the result is 4,439,472 bytes: 98,057 vertices with positions and normals, 173,761 triangles as 32-bit indices, and one matte grey material.

### The mesh in your browser

The viewer below loads that file. Drag to turn it and scroll to zoom. The arch, the window recesses and the steps are there, and so is a shrub at the left edge of the box. Around the foot of the doorway the surface breaks into loose fragments. Chapter 1 measured where those come from: 39 % of the mesh vertices sit in cells that rays crossed more often than they ended in, which plain averaging keeps as surface. Turn the model to look along the ground and they stand out clearly.

<figure class="plate">
<model-viewer src="../assets/ch02/facade_mesh.glb" alt="Interactive 3D mesh of a Keble College façade section with a doorway and steps, 8 metres wide and 8.5 metres high, in one light grey." camera-controls touch-action="pan-y" camera-orbit="35deg 75deg auto" shadow-intensity="0.6" exposure="1.0" interaction-prompt="none"></model-viewer>
<figcaption><b>Figure 2.1.</b> The mesh of Figure 1.2 as an interactive model, 173,761 triangles, 4.4 MB. It is not decimated: reducing it to 60,000 triangles moved 1 % of the original vertices more than 15 cm from the surface (exercise 6). The viewer is Google's <code>model-viewer</code> 4.4.0. Code: <code>labs/ch02/export.py</code>.</figcaption>
</figure>

### Open3D and CloudCompare

From Python, two lines open the PLY in an Open3D window:

```python
import open3d as o3d
o3d.visualization.draw_geometries([o3d.io.read_point_cloud("runs/ch02/export/facade_points.ply")])
```

`draw_geometries` needs a display. On a compute server without one, export the file and open it where you sit (Section 2.4). In CloudCompare, open the same PLY and, as a second entity, the mesh, then compute cloud-to-mesh distances and colour the cloud by them. The returns that lie far from the mesh are the ones averaging could not reconcile.

### Figures and videos from a script

Blender renders every 3D figure of the course. It is never used by hand. `labs/ch01/render.py` reads a JSON scene description and renders it:

- the camera position, target and focal length
- the lighting
- layers of points, meshes, lines and textured planes

The same description, rendered by the same Blender version, gives the same picture to within the noise of the path tracer. A camera path turns the description into a video. With an `.mp4` output, Blender encodes H.264 with its own copy of FFmpeg, so no other video tool is needed.

<figure class="plate">
<video controls muted loop playsinline preload="metadata" poster="../assets/ch02/flythrough.webp" width="1280" height="720" aria-label="Video: the camera circles Keble College once, at 32 degrees above the horizon, showing the survey in true colour and the walked path as a pale line."><source src="../assets/ch02/flythrough.mp4" type="video/mp4"></video>
<figcaption><b>Figure 2.2.</b> One orbit of the survey of Figure 1.1 with the walked path. 360 frames at 1280 × 720 and 30 frames per second, 12 s and 14 MB. Each frame is path-traced with 32 samples and denoised. Code: <code>labs/ch02/flythrough.py</code>, <code>labs/ch01/render.py</code>.</figcaption>
</figure>

A rendered video can be wrong in two ways that look fine at first: the camera can sit somewhere other than intended, and the file can differ from what was asked for. The smoke run of `flythrough.py` tests both before the long render starts:

- **Camera.** A 1 m sphere 25 m from the orbit centre is rendered alone, on a transparent background, at 8 points of the orbit. The centre of its pixels must fall within 3 px of the pixel predicted by a pinhole projection written without Blender. The largest error was 0.86 px
- **File.** A 24-frame video at 640 × 360 and 24 frames per second is read back with `ffprobe` from a separate FFmpeg installation. It must report codec `h264`, 640 × 360, 24/1 frames per second, 24 decoded frames and a duration of 1.000 s. All six matched

## 2.4 Data you cannot copy to your laptop

The three dataset files Chapter 1 reads take 6.2 GB, and the intermediate arrays of its run another 1.1 GB. The JSON results and figures published from it take 18 kB and 1.4 MB. The course is built around that asymmetry: the data and the heavy arrays stay on the machine that computes, and only small outputs travel.

```mermaid
flowchart LR
  subgraph L["Your laptop"]
    repo["repository<br/>code, docs, results/"]
    view["viewers<br/>browser, Open3D, CloudCompare"]
  end
  subgraph S["Compute server"]
    clone["working copy<br/>of the code"]
    data["data/spires<br/>6.2 GB, downloaded once"]
    runs["runs/<br/>1.1 GB for Chapter 1"]
  end
  repo -- "code only" --> clone
  data --> runs
  clone --> runs
  runs -- "JSON, run.json, figures, videos<br/>kilobytes to a few MB" --> repo
  repo --> view
```

In practice, with the server called `server` in your SSH configuration:

```bash
rsync -az --exclude __pycache__ labs recon3d tests configs server:map-reconstruction/
ssh server 'cd map-reconstruction && python -m labs.ch02.sphere runs/ch02/sphere'
rsync -az server:map-reconstruction/runs/ch02/sphere/ results/ch02/sphere/
```

Three details keep this from going wrong:

- Code moves in one direction only. Edits made on the server are lost at the next `rsync`, which is what you want, because the repository on the laptop is the one under version control
- The dataset is downloaded on the server, from the dataset's host, once. It never passes through the laptop
- A long run goes in the background, with its output in a log file, so a dropped connection does not end it: `nohup python -m ... > run.log 2>&1 &`

Because the server's copy of the code is synchronised rather than committed, its run records say `"dirty": true` (Section 2.5). That is accurate, and it is why the records published in `results/` come from a run of a clean clone at a released commit.

## 2.5 Run records

Every lab script of this chapter and the later ones writes a `run.json` next to its outputs. This is the record of the full sphere run of the lab, as published in `results/ch02/sphere/full/`:

```json
{
 "code": {"commit": "0a06a7caf7bf08dee0c21ce4b793ec689ca55c11", "dirty": false},
 "config": {"values": {"R": 1.0, "C": [0.3, -0.2, 1.7], "origins": 12, "rays_per_origin": 40000,
                       "seed": 0, "tau_voxels": 3, "voxels": [0.02, 0.05, 0.1, 0.2]},
            "sha256": "fb420b0e545b29968c5a652681fe8f7b05ba34624232b5f24e5ec6ff7deedfeb"},
 "inputs": [],
 "machine": {"os": "Linux-6.8.0-155-generic-x86_64-with-glibc2.39", "python": "3.11.16",
             "cpu": "AMD Ryzen Threadripper 1920X 12-Core Processor", "cpu_count": 24,
             "memory_bytes": 67294523392, "gpus": ["NVIDIA GeForce RTX 5070", "NVIDIA GeForce RTX 5070"],
             "packages": {"numpy": "2.4.6", "scipy": "1.17.1", "scikit-image": "0.26.0", "open3d": "0.20.0"}},
 "time": {"start": "2026-12-14T22:47:31+00:00", "end": "2026-12-14T22:47:35+00:00", "elapsed_s": 3.844},
 "memory": {"peak_self_bytes": 362237952, "peak_largest_child_bytes": 36474880},
 "status": "ok",
 "extra": {"PASS": false}
}
```

Each field answers a question that comes up when a number has to be explained months later:

- **code.** The commit says which version of every script ran. `dirty` says whether the working tree differed from that commit, in which case the commit alone does not reproduce the run
- **config.** The values, and a SHA-256 of their canonical JSON form (keys sorted, no spaces). Two runs with the same hash used the same settings, whatever order the keys were written in
- **inputs.** Size and SHA-256 of each input file. Hashing the 4.6 GB LiDAR archive took 2.9 s on the course machine with the file already in memory, a small price for knowing that two runs read the same bytes. Paths are stored relative to the dataset or the repository, never as absolute paths
- **machine.** Enough to explain a difference in speed or in the last digits: CPU, memory, GPUs and the versions of the packages that do the arithmetic. The host name is left out, because run records are published
- **time** and **memory.** Peak memory comes from the operating system's count for the process (`getrusage`), so it includes memory that NumPy allocates in C. On Linux that count is in kilobytes. On macOS it is in bytes, and the code would need a change there
- **status.** `"ok"`, or the exception that ended the run. A failed run still leaves its record

The record is a context manager in `recon3d/runrec.py`, about 100 lines with no dependencies outside the standard library:

```python
from recon3d.runrec import RunRecord

with RunRecord("runs/ch02/sphere/full", config, inputs=[]) as rec:
    rows = [run(v, config["rays_per_origin"]) for v in config["voxels"]]
    rec.extra["PASS"] = all(r["S1"] and r["S2"] and r["S3"] for r in rows)
```

Its tests in `tests/test_ch02.py` check it against answers that do not come from its own code:

- the published SHA-256 test vector of the string `abc`
- the commit reported by `git` itself
- a deliberate 300 MiB allocation, which must appear in the peak
- a deliberately raised exception, which must appear as the status

## 2.6 Smoke tests, acceptance files and known-answer tests

Every lab script in the course follows the same sequence, and its docstring records each step, failures included:

```mermaid
flowchart TD
  A["write the pass criteria in the script's docstring,<br/>with at least one known answer from an independent source"] --> B["smoke run: the same code, settings and data, a small amount"]
  B --> C{"PASS?"}
  C -- yes --> D["full run"]
  D --> E{"PASS?"}
  E -- yes --> F["publish the results with run.json"]
  C -- no --> G["find the cause with a test"]
  E -- no --> G
  G --> H{"is the cause a defect in the code?"}
  H -- yes --> I["fix the code, keep the criterion"]
  I --> B
  H -- no --> J["publish the failure and its measured cause"]
```

A **smoke run** uses everything the full run uses, including the real data, on a small amount of it: a few sweeps, a few frames, one voxel size. It ends in the same kind of output as the full run, and that output is looked at, not only its exit code.

A **known answer** comes from somewhere other than the code under test. The checks in this chapter are typical:

| Check | Known answer from |
|---|---|
| PLY file size | the format: header length + count × record size |
| glb structure | the glTF 2.0 specification |
| camera of a rendered frame | a pinhole projection written without Blender |
| video frame count and duration | `ffprobe`, a separate FFmpeg installation |
| sphere radius | the analytic sphere the rays were cast at |
| SHA-256 | the published test vector |

Agreement between two versions of your own code is a consistency check, not a known answer: both can share the same mistake.

An **acceptance file** is the JSON a run writes, with `"PASS": true` or `false` and the measured values behind it. When a criterion fails, it stays as written. The cause is found by a test, and either the code is fixed or the failure is published with its cause. Two failures in this chapter show both outcomes:

- The first export decimated the mesh to 60,000 triangles and failed its own limit of 1 cm at the 99th percentile, with 15 cm. A test showed that 95 % of the vertices that moved more than 5 cm belonged to the 1,801 small fragments of under 50 triangles, which decimation collapses. Excluding the fragments from the check would have passed it, and would have hidden exactly what the check is for. The export now keeps the full mesh, for which the distance is exactly 0
- The lab below fails its stricter criterion at two voxel sizes. The cause is a property of the method, not a defect in the code, so the result is published as a failure

A warning printed during a smoke run is treated as a finding. The commands in "Run it yourself" start the lab scripts with Python's `-W error`, which turns warnings into errors.

## Lab. A synthetic sphere

The question: does the signed distance code of Chapter 1 (`tsdf` and `mesh_from` in `labs/ch01/facade.py`) put a surface where the surface is? A sphere answers it, because its distance field is known exactly everywhere.

**Setup.** A sphere of radius $R = 1$ m, centred at $\mathbf c = (0.3, -0.2, 1.7)$ m so that no voxel corner falls on a symmetry point by construction. It is scanned without noise from the 12 vertices of an icosahedron 4 m from its centre, 40,000 rays from each, spread uniformly over the cone the sphere subtends. Every end point is the exact intersection of its ray with the sphere. The rays are fused at voxel sizes $v$ = 2, 5, 10 and 20 cm, with truncation $\tau = 3v$, as in Chapter 1.

**What is measured.** For the mesh vertices $\mathbf x_i$:

- the radius of a least-squares sphere fitted with a free centre, as an error $|R_\text{fit} - R|$
- the radial error with the known centre, $e_i = \lVert\mathbf x_i - \mathbf c\rVert - R$: its median absolute value, its 99th percentile and its mean

**Can the question be answered?** The defect most worth catching is a surface displaced by half a voxel, which comes from mixing up voxel corners and voxel centres. It moves each vertex by $(v/2)(1,1,1)\cdot\mathbf n_i$, a median of about $0.43\,v$ over a sphere. Meshing alone has an error floor. Linear interpolation of the sphere's distance between neighbouring voxel centres is off by at most $v^2/(8R)$, which is 0.3 mm at $v = 5$ cm against the 21 mm of a half-voxel shift, and each mesh has thousands of vertices. That check was done before the lab was built.

It also showed that the free-centre fit cannot detect a shift at all. Moving every vertex by $\mathbf s$ and the centre by the same $\mathbf s$ leaves every distance $\lVert\mathbf x_i - \mathbf c\rVert$ unchanged, so the fitted radius is the same. The course outline's criterion, radius within half a voxel, is therefore blind to the bug it should catch first. Two criteria were added before the run.

**Criteria, written before running:**

- **S1** (the course outline's): $|R_\text{fit} - R| \le v/2$ at every $v$
- **S2**: median $|e| \le v/10$ at every $v$
- **S3**, a negative control: the same meshes moved by $(v/2)(1,1,1)$ must fail S2 and still pass S1

The prediction $v^2/(8R)$ for the median error was not a criterion.

**Result.** S1 and S3 hold at every voxel size. **S2 fails at 10 and 20 cm.**

<figure class="plate">
<!-- generated:fig2-1-chart -->
<svg class="chart" viewBox="0 0 640 330" role="img" aria-labelledby="f21t f21d">
<title id="f21t">Median radial error of the sphere mesh against voxel size</title>
<desc id="f21d">Log-log chart over voxel sizes 2, 5, 10 and 20 cm. The Chapter 1 TSDF rises from 0.85 to 44.3 mm and crosses the v/10 limit between 5 and 10 cm. Meshing exact distances stays below the v squared over 8R line. The mesh moved by half a voxel sits near 0.43 v. Values in the table below.</desc>
<line class="grid" x1="56" x2="462" y1="282.0" y2="282.0"/><text class="tick" x="48" y="286.0" text-anchor="end">0.01</text>
<line class="grid" x1="56" x2="462" y1="216.5" y2="216.5"/><text class="tick" x="48" y="220.5" text-anchor="end">0.1</text>
<line class="grid" x1="56" x2="462" y1="151.0" y2="151.0"/><text class="tick" x="48" y="155.0" text-anchor="end">1</text>
<line class="grid" x1="56" x2="462" y1="85.5" y2="85.5"/><text class="tick" x="48" y="89.5" text-anchor="end">10</text>
<line class="grid" x1="56" x2="462" y1="20.0" y2="20.0"/><text class="tick" x="48" y="24.0" text-anchor="end">100</text>
<text class="tick" x="48" y="14" text-anchor="end">mm</text>
<text class="tick" x="89.0" y="300" text-anchor="middle">2</text>
<text class="tick" x="224.3" y="300" text-anchor="middle">5</text>
<text class="tick" x="326.7" y="300" text-anchor="middle">10</text>
<text class="tick" x="429.0" y="300" text-anchor="middle">20</text>
<text class="tick" x="259.0" y="322" text-anchor="middle">voxel size v (cm)</text>
<line class="ref" x1="73.4" x2="443.1" y1="134.3" y2="63.1"/>
<line class="ref dotted" x1="73.4" x2="443.1" y1="242.2" y2="99.8"/>
<polyline class="line s1" points="89.0,155.6 224.3,118.9 326.7,81.6 429.0,43.2"/>
<circle class="dot s1" cx="89.0" cy="155.6" r="4.5"><title>v = 2 cm, Chapter 1 TSDF: 0.851 mm</title></circle>
<circle class="dot s1" cx="224.3" cy="118.9" r="4.5"><title>v = 5 cm, Chapter 1 TSDF: 3.09 mm</title></circle>
<circle class="dot s1" cx="326.7" cy="81.6" r="4.5"><title>v = 10 cm, Chapter 1 TSDF: 11.5 mm</title></circle>
<circle class="dot s1" cx="429.0" cy="43.2" r="4.5"><title>v = 20 cm, Chapter 1 TSDF: 44.3 mm</title></circle>
<polyline class="line s2" points="89.0,90.1 224.3,63.6 326.7,43.2 429.0,22.2"/>
<circle class="dot s2" cx="89.0" cy="90.1" r="4.5"><title>v = 2 cm, moved half a voxel: 8.52 mm</title></circle>
<circle class="dot s2" cx="224.3" cy="63.6" r="4.5"><title>v = 5 cm, moved half a voxel: 21.6 mm</title></circle>
<circle class="dot s2" cx="326.7" cy="43.2" r="4.5"><title>v = 10 cm, moved half a voxel: 44.3 mm</title></circle>
<circle class="dot s2" cx="429.0" cy="22.2" r="4.5"><title>v = 20 cm, moved half a voxel: 92.5 mm</title></circle>
<polyline class="line s3" points="89.0,272.1 224.3,220.9 326.7,181.2 429.0,152.5"/>
<circle class="dot s3" cx="89.0" cy="272.1" r="4.5"><title>v = 2 cm, exact distances: 0.0142 mm</title></circle>
<circle class="dot s3" cx="224.3" cy="220.9" r="4.5"><title>v = 5 cm, exact distances: 0.0856 mm</title></circle>
<circle class="dot s3" cx="326.7" cy="181.2" r="4.5"><title>v = 10 cm, exact distances: 0.346 mm</title></circle>
<circle class="dot s3" cx="429.0" cy="152.5" r="4.5"><title>v = 20 cm, exact distances: 0.947 mm</title></circle>
<line class="line s2" x1="470" x2="484" y1="22.2" y2="22.2"/><text class="lab" x="490" y="26.2">moved half a voxel</text>
<line class="line s1" x1="470" x2="484" y1="43.2" y2="43.2"/><text class="lab" x="490" y="47.2">Chapter 1 TSDF</text>
<line class="ref" x1="470" x2="484" y1="63.1" y2="63.1"/><text class="lab" x="490" y="67.1">limit v/10 (S2)</text>
<line class="ref dotted" x1="470" x2="484" y1="99.8" y2="99.8"/><text class="lab" x="490" y="103.8">v²/(8R)</text>
<line class="line s3" x1="470" x2="484" y1="152.5" y2="152.5"/><text class="lab" x="490" y="156.5">exact distances</text>
</svg>
<!-- /generated:fig2-1-chart -->
<figcaption><b>Figure 2.3.</b> Median radial error of the sphere mesh against voxel size, both axes logarithmic. Blue: the signed distance code of Chapter 1. Aqua: exact distances at the voxel centres, meshed by the same code, which stay under the predicted bound <i>v</i><sup>2</sup>/(8<i>R</i>) (dotted). Orange: the Chapter 1 mesh moved by half a voxel, the negative control. The dashed line is the S2 limit <i>v</i>/10; blue crosses it between 5 and 10 cm. Code: <code>labs/ch02/sphere.py</code>, <code>chart.py</code>.</figcaption>
</figure>

<!-- generated:fig2-1-table -->
| v (cm) | fit error (mm) | median \|e\| (mm) | mean e (mm) | 99th pct \|e\| (mm) | exact distances, median (mm) | moved half a voxel, median (mm) | S2 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 2 | 0.47 | 0.85 | +0.47 | 3.8 | 0.014 | 8.5 | pass |
| 5 | 2.91 | 3.09 | +2.91 | 8.0 | 0.086 | 21.6 | pass |
| 10 | 11.48 | 11.47 | +11.47 | 23.0 | 0.346 | 44.3 | **fail** |
| 20 | 47.71 | 44.25 | +47.65 | 75.1 | 0.947 | 92.5 | **fail** |
<!-- /generated:fig2-1-table -->

The negative control behaves as intended: half a voxel of shift gives a median of 0.43 to 0.46 $v$, while the fitted radius does not change in the last digit shown. S1 also passes with a large margin at every size, 47.7 mm at 20 cm against a limit of 100 mm. Had S1 been the only criterion, the lab would have passed while missing both the shift and an error of 11.5 mm, more than a tenth of the voxel, at 10 cm.

The prediction failed by a factor of ten. At 5 cm the median error is 3.09 mm against a bound of 0.31 mm. The mean error has the same size and a positive sign, so the reconstructed sphere is uniformly too large, and the fitted radius agrees with the mean to within 0.1 mm at every size.

**Where the error comes from.** `labs/ch02/diag_sphere.py` removes one step of `tsdf` at a time on the same rays at 5 cm:

| What feeds marching cubes | median $\lvert e\rvert$ (mm) | mean $e$ (mm) |
|---|---:|---:|
| exact distances at the voxel centres | 0.09 | −0.10 |
| the samples of `tsdf`, each carrying its exact distance | 0.71 | +0.52 |
| `tsdf` as written, $\tau = 1.5v$ | 1.10 | +0.98 |
| `tsdf` as written, $\tau = 3v$ | 3.09 | +2.91 |
| `tsdf` as written, $\tau = 6v$ | 9.29 | +9.07 |

The first row confirms the prediction for meshing. The second shows the cost of binning: a sample is added to the voxel it falls in but stands for the voxel's centre. The rest comes from the distance itself and grows with the truncation.

`tsdf` assigns each sample the *projective* distance: its distance $k$ along the ray from the measured end point, not its distance to the surface. On a plane the two differ by the factor $\cos\theta$, the cosine of the angle between the ray and the surface normal, on both sides of the surface, and the zero crossing stays where it is. That is why the plane test of Chapter 1 passed. On a sphere, a point $k$ before the hit and a point $k$ after it lie at different distances from the surface:

$$
d_\text{front} = \sqrt{R^2 + 2kR\cos\theta + k^2} - R \approx k\cos\theta + \frac{k^2\sin^2\theta}{2R},
\qquad
d_\text{behind} = R - \sqrt{R^2 - 2kR\cos\theta + k^2} \approx k\cos\theta - \frac{k^2\sin^2\theta}{2R}.
$$

<figure class="plate">
<!-- generated:fig2-2 -->
<svg class="chart" viewBox="0 0 640 262" role="img" aria-labelledby="f22t f22d">
<title id="f22t">Projective distance on a curved surface</title>
<desc id="f22d">A ray meets a circle at 65 degrees from the normal. Two samples sit the same distance k along the ray, one before the hit and one after. The one in front is 1.34 times k cos theta from the surface, the one behind 0.53 times. Drawn to scale with k = 0.42 R.</desc>
<polyline class="line s3" points="79.3,194.6 82.2,189.3 85.2,184.0 88.4,178.9 91.7,173.8 95.1,168.7 98.7,163.8 102.3,158.9 106.1,154.2 110.0,149.5 114.0,144.9 118.1,140.5 122.4,136.1 126.7,131.8 131.1,127.7 135.7,123.6 140.3,119.7 145.0,115.8 149.8,112.1 154.7,108.5 159.7,105.1 164.8,101.7 169.9,98.5 175.2,95.4 180.5,92.4 185.8,89.6 191.3,86.9 196.8,84.3 202.4,81.9 208.0,79.5 213.7,77.4 219.4,75.4 225.2,73.5 231.0,71.7 236.9,70.1 242.8,68.6 248.7,67.3 254.7,66.1 260.6,65.1 266.7,64.2 272.7,63.5 278.7,62.9 284.8,62.5 290.9,62.2 297.0,62.0 303.0,62.0 309.1,62.2 315.2,62.5 321.3,62.9 327.3,63.5 333.3,64.2 339.4,65.1 345.3,66.1 351.3,67.3 357.2,68.6 363.1,70.1 369.0,71.7 374.8,73.5 380.6,75.4 386.3,77.4 392.0,79.5 397.6,81.9 403.2,84.3 408.7,86.9 414.2,89.6 419.5,92.4 424.8,95.4 430.1,98.5 435.2,101.7 440.3,105.1 445.3,108.5 450.2,112.1 455.0,115.8 459.7,119.7 464.3,123.6 468.9,127.7 473.3,131.8 477.6,136.1 481.9,140.5 486.0,144.9 490.0,149.5 493.9,154.2 497.7,158.9 501.3,163.8 504.9,168.7 508.3,173.8 511.6,178.9 514.8,184.0 517.8,189.3 520.7,194.6"/>
<line class="ref" x1="113.5" y1="96.1" x2="382.5" y2="38.9"/>
<line class="line s1" x1="65.3" y1="25.3" x2="399.0" y2="102.3"/>
<line class="line s2" x1="145.7" y1="43.8" x2="175.3" y2="95.3"/>
<line class="line s2" x1="350.3" y1="91.1" x2="355.5" y2="68.2"/>
<circle class="dot s1" cx="145.7" cy="43.8" r="5"/>
<circle class="dot s1" cx="350.3" cy="91.1" r="5"/>
<circle class="dot s3" cx="248.0" cy="67.5" r="5"/>
<text class="lab" x="155.7" y="27.8" text-anchor="start">in front, k before the hit: 0.565 k from the surface</text>
<text class="lab" x="362.3" y="109.1" text-anchor="start">behind, k after the hit: 0.223 k</text>
<text class="lab" x="258.0" y="55.5" text-anchor="start">hit</text>
<text class="lab" x="378.5" y="58.9" text-anchor="start">tangent plane: both 0.423 k</text>
<text class="lab" x="98.0" y="193.5" text-anchor="start">surface, radius R</text>
<text class="lab" x="59.3" y="11.3" text-anchor="start">ray, 65° from the normal</text>
</svg>
<!-- /generated:fig2-2 -->
<figcaption><b>Figure 2.4.</b> One ray meeting a circle 65° from the normal, drawn to scale with an exaggerated <i>k</i> = 0.42<i>R</i>. Both samples carry the projective value ±<i>k</i>. The one in front lies farther from the surface than the tangent plane suggests, the one behind nearer. Code: <code>labs/ch02/chart.py</code>.</figcaption>
</figure>

A voxel just inside the sphere therefore receives values more negative than it would below a plane at the same depth, and a voxel just outside receives values smaller than above a plane at the same height. Both push the zero crossing outward. The term grows with $k^2$, so with the truncation, and with $\sin^2\theta$, so it is largest for rays that graze the surface. Removing the rays that meet the sphere more than 60° from the normal, a quarter of them, tests that:

| $v$ | all rays | incidence below 60° | below 37° |
|---|---:|---:|---:|
| 5 cm | 3.09 mm | 1.05 mm | 1.02 mm |
| 10 cm | 11.47 mm | 2.69 mm | 2.85 mm |
| 20 cm | 44.25 mm | 12.59 mm | 9.10 mm |

Grazing rays account for most of the error. Filtering rays is a diagnosis here, not a repair, and the S2 result stands as measured. A second explanation was tested and ruled out: rays that leave the sphere again within the truncation band, so that a sample "behind" the surface is in free space. They hold 0.2 % of the behind samples at 5 cm.

For the rest of the course this means: at the 5 cm voxels of Chapter 1 the code inflates a surface curved at 1 m radius by about 3 mm, a tenth of the 3 cm range noise of the sensor, and it meets S2. At 10 cm and above it does not. Chapter 18 treats the signed distance function in full.

A later lab tried a repair from the literature. Curless and Levoy (1996, Sec. 3) give each range sample a weight that falls with the angle between the surface normal and the line of sight, because grazing samples are the least certain. `labs/ch02/fix_sphere.py` adds that weight, $\cos\theta$, to the code of Chapter 1 and changes nothing else. The normal comes from the 20 nearest end points, not from the known sphere, and it is within 0.07° of the true normal (median). The criteria are those of this lab, unchanged. S2 now holds at 10 cm, with 6.7 mm against a limit of 10 mm, and still fails at 20 cm, with 32.3 mm against 20 mm. At 2 and 5 cm the error falls to 0.57 and 1.55 mm. The weight is a partial repair. At 20 cm the truncation band is 60 cm deep on a sphere of radius 1 m, and the curvature term of the projective distance is the likely reason it is not enough, though that was not tested further. S2 stays failed at 20 cm.

**VDBFusion.** The course outline asks for the lab with VDBFusion. It is not built yet (Section 2.2). When it is, the same rays, criteria and negative control apply unchanged. Its distance is not the projective one: in `VDBVolume.cpp` (commit 1b22ae8), each voxel a ray crosses within $\pm\tau$ of the end point gets the Euclidean distance from its centre to the end point, signed by which side of the end point it lies on along the ray. The voxel centre is computed as `indexToWorld(voxel) + v/2`, exactly the convention the negative control S3 is there to check.

## Run it yourself

Follow [Setup](setup.md) first. The lab and the export need no download beyond Chapter 1. The export and the video read Chapter 1's `runs/ch01/fig/`, so run Chapter 1's `facade` and `fig_data site` steps before them. The video checks also need `ffprobe`, from any FFmpeg installation.

```bash
python -m pytest tests
micromamba create -n probe --dry-run --json -f configs/environment.yml > runs/ch02/solve.json
python -m labs.ch02.env_compare runs/ch02/solve.json runs/ch02/env_compare.json
python -W error -m labs.ch02.sphere runs/ch02/sphere --smoke
python -W error -m labs.ch02.sphere runs/ch02/sphere
python -W error -m labs.ch02.fix_sphere runs/ch02/fix_sphere --smoke
python -W error -m labs.ch02.fix_sphere runs/ch02/fix_sphere
python -W error -m labs.ch02.diag_sphere runs/ch02/sphere/diag_sphere.json
python labs/ch02/chart.py runs/ch02/sphere/full/sphere.json
python -W error -m labs.ch02.export runs/ch01/fig runs/ch02/export
python -m labs.ch02.flythrough runs/ch01/fig runs/ch02/fly_smoke --smoke
python -m labs.ch02.flythrough runs/ch01/fig runs/ch02/fly
python -m labs.ch02.publish runs/ch02 docs/assets/ch02
```

The sphere lab runs in under 10 s and needs 350 MB of memory. The video took 21 minutes on two RTX 5070 cards and 4.7 GB of memory, its smoke run under a minute. `publish` needs `ffmpeg` and `ffprobe` on the path.

The published outputs are in `results/ch02/`, with the same layout as `runs/ch02/`. The full lab ends with `"PASS": false`, the S2 failure described above. These values are quick to compare:

| File and key | Value |
|---|---|
| `sphere/full/sphere.json`, `rows[1].mesh.median_abs_m` ($v$ = 5 cm) | 0.003090 |
| `sphere/full/sphere.json`, `rows[2].S2` ($v$ = 10 cm) | `false` |
| `sphere/full/run.json`, `config.sha256` | `fb420b0e…` |
| `export/export.json`, `E1.file_bytes` and `E2.file_bytes` | 48532134 and 4439472 |
| `fix_sphere/full/fix_sphere.json`, `rows[2].S2` and `rows[3].S2` ($v$ = 10 and 20 cm) | `true` and `false` |

The sphere numbers depend only on NumPy's random generator with seed 0 and on the arithmetic, and should agree to the digits shown on any machine with the locked versions.

## Exercises

1. **Byte accounting.** The PLY of Section 2.3 holds 2,022,166 points with a 150-byte header. What size would it be with `float` instead of `double` coordinates, and what fraction of the precision would that lose at 100 m from the origin?
   *Answer: 150 + 2,022,166 × 12 = 24,266,142 bytes. A 32-bit float has a 24-bit significand, so at 100 m the spacing between representable values is $2^{6-23} \approx 7.6\,\mu$m, far below the sensor's noise. In a georeferenced frame such as UTM, with coordinates near $10^6$ m, the spacing would be $2^{19-23} = 6.25$ cm, which is why coordinates are shifted to a local origin before they are stored as float*
2. **Predict a file size.** From the counts in Section 2.3, predict the size of `facade_mesh.glb` before opening it. The JSON chunk is 944 bytes.
   *Answer: 98,057 × 12 × 2 (positions and normals) + 173,761 × 3 × 4 = 4,438,500 bytes of binary data, plus 12 + 8 + 944 + 8 = 4,439,472 bytes*
3. **A blind criterion.** Show that a least-squares sphere fit with a free centre returns the same radius for a point set and for the same set moved by any vector $\mathbf s$. Which other defect would it also miss?
   *Answer: the residuals $\lVert\mathbf x_i - \mathbf c\rVert - R$ are unchanged when $\mathbf x_i \to \mathbf x_i + \mathbf s$ and $\mathbf c \to \mathbf c + \mathbf s$, and the minimiser moves with them. A rotation of the mesh about any point is missed for the same reason*
4. **The curvature term.** For $R = 1$ m, $\theta = 70°$ and $k = 15$ cm, compute $k\cos\theta$ and the second-order term. How far from the surface are the two samples?
   *Answer: $k\cos\theta = 5.13$ cm and $k^2\sin^2\theta/(2R) = 0.99$ cm, so about 6.1 cm in front and 4.1 cm behind, for the same projective value of 15 cm*
5. **A smaller band.** Set $\tau = 1.5v$ in `sphere.py` and re-run the full lab. Does S2 pass at 10 and 20 cm? What stops you from using such a narrow band on the real data of Chapter 1?
   *Answer: yes, with median errors of 3.38 mm at 10 cm and 15.79 mm at 20 cm. At $v$ = 5 cm the band would be ±7.5 cm, only 2.5 times the 3 cm range noise, so noisy returns would fall outside it. Chapter 18 returns to that trade-off*
6. **Decimation.** Run `python -m labs.ch02.export runs/ch01/fig runs/ch02/export_dec --faces 60000` and read E3 in the output. Then find which vertices moved: count the connected components of the original mesh with Open3D's `cluster_connected_triangles` and compare the far vertices with the components' sizes.
   *Answer: E3 fails with a 99th percentile of 15.4 cm and a maximum of 86 cm. The mesh has 1,838 components, 1,801 of them with fewer than 50 triangles. 95 % of the vertices that moved more than 5 cm belong to those small ones*
7. **Run records.** Change one value in the lab's configuration, run the smoke test, and compare the `config.sha256` of the two records. Then write the same configuration with its keys in a different order. What changes?
   *Answer: a different value gives a different hash. A different key order gives the same hash, because the hash is taken over JSON with sorted keys*
8. **Drift.** Repeat the comparison of Section 2.1 a month after reading this. How many of the 311 packages still match the lock?

## References

Marks follow the course convention: **[I]** implemented here, **[R]** re-run here, **[P]** discussed from the paper.

- Curless, B. and Levoy, M. (1996). A volumetric method for building complex models from range images. *SIGGRAPH*. The projective signed distance used by `tsdf`, and the angle weight of `fix_sphere.py`. [P], implemented in Ch. 18
- Lorensen, W. E. and Cline, H. E. (1987). Marching cubes: a high resolution 3D surface construction algorithm. *ACM SIGGRAPH Computer Graphics* 21(4), 163–169. Used through scikit-image. [P]
- Museth, K. (2013). VDB: high-resolution sparse volumes with dynamic topology. *ACM Transactions on Graphics* 32(3), article 27. doi:10.1145/2487228.2487235. The data structure of OpenVDB. [P]
- Vizzo, I., Guadagnino, T., Behley, J. and Stachniss, C. (2022). VDBFusion: flexible and efficient TSDF integration of range sensor data. *Sensors* 22(3), 1296. doi:10.3390/s22031296. [P], to be re-run in the lab
- The Khronos Group. glTF 2.0 Specification, section "GLB File Format Specification". <https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html>

## State of this chapter

| Item | Status |
|---|---|
| 2.1 lock file and environment comparison | written, measured on 15 December 2026 |
| 2.2 building VDBFusion from source | **not written**, build not run |
| 2.3 exports, interactive viewer, fly-through video | written, checks E1, E2, E3, V1, V2 pass |
| 2.4 remote compute | written |
| 2.5 run records | written, 5 known-answer tests pass |
| 2.6 conventions | written |
| Lab with the Chapter 1 code | run, S1 and S3 pass, **S2 fails** at 10 and 20 cm, cause measured. With the angle weight of Curless and Levoy (`fix_sphere.py`), S2 passes at 10 cm and still fails at 20 cm |
| Lab with VDBFusion | **not run**, waits for 2.2 |
| Exercises | answers from the runs or checked by hand |
| Re-run from a clean clone of commit `0a06a7c` | sphere, export and environment numbers identical; the video re-render has a byte-identical scene file and passes V2, but its pixels differ from the published video (PSNR 41.8 dB on average, 40.1 dB at worst). The cause of that difference has not been tested |
| `fix_sphere.py` re-run from a clean clone of commit `1afab55` | smoke and full outputs match the numbers above; 66 tests pass |

The export first decimated the mesh for the web and failed its own distance limit (Section 2.6). The decimation was removed, not the check. The lab's stricter criterion S2 was written to catch a defect the course outline's criterion cannot see. It fails for a different reason, the curvature error of the projective distance, and the failure is published as measured. The prediction of the median error, $v^2/(8R)$, was wrong by a factor of ten for the full method and right for the meshing step alone.
