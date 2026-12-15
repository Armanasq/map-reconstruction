"""Export Chapter 1 results for outside viewers (section 2.3): a PLY point cloud for CloudCompare or Open3D, and a glTF
binary (.glb) mesh for the viewer embedded in the chapter page.

    python -m labs.ch02.export FIG_DIR OUT_DIR [--faces N]   (N > 0 decimates the mesh to N triangles first)

FIG_DIR is the fig/ directory written by `python -m labs.ch01.facade RUN_DIR`.

Checks, written before running. Each one reads the file against its format specification, not with the library
that wrote it.
 E1 PLY: the header declares the npz's point count, and the file size equals the header length plus that count times
    the record size implied by the header's property types (binary PLY has no padding).
 E2 glb (glTF 2.0 spec, section "GLB file format"): magic "glTF", version 2, the declared length equals the file size,
    a JSON chunk then a BIN chunk, the POSITION accessor count equals the decimated mesh's vertex count and the index
    accessor count equals 3 x its triangle count.
 E3 decimation: the distance from every original vertex to the exported surface is reported (median, 99th
    percentile, max). Pass if the 99th percentile is below 1 cm, a fifth of the 5 cm voxel the mesh was built on.
    History: the first run decimated to 60,000 triangles and failed (p99 15 cm, max 86 cm). Cause test: 95 % of the
    vertices more than 5 cm away belong to the 1,801 fragments of under 50 triangles, which quadric decimation
    collapses; 79 % lie on open boundaries. The default is now no decimation, for which the known answer is exactly 0.
"""
import json, struct, sys
from pathlib import Path
import numpy as np
from recon3d.runrec import RunRecord

PLY_BYTES = {"char": 1, "uchar": 1, "int8": 1, "uint8": 1, "short": 2, "ushort": 2, "int16": 2, "uint16": 2,
             "int": 4, "uint": 4, "int32": 4, "uint32": 4, "float": 4, "float32": 4, "double": 8, "float64": 8}


def ply_check(path, n):
    raw = Path(path).read_bytes(); end = raw.index(b"end_header\n") + len(b"end_header\n")
    head = raw[:end].decode("ascii").splitlines()
    count = next(int(l.split()[2]) for l in head if l.startswith("element vertex"))
    rec = sum(PLY_BYTES[l.split()[1]] for l in head if l.startswith("property"))
    return dict(header=head, declared=count, record_bytes=rec, file_bytes=len(raw), expected_bytes=end + count * rec,
                PASS=bool(count == n and len(raw) == end + count * rec))


def glb_check(path, nv, nf):
    raw = Path(path).read_bytes()
    magic, version, length = struct.unpack_from("<4sII", raw, 0)
    jlen, jtype = struct.unpack_from("<I4s", raw, 12); doc = json.loads(raw[20:20 + jlen])
    _, btype = struct.unpack_from("<I4s", raw, 20 + jlen)
    prim = doc["meshes"][0]["primitives"][0]; acc = doc["accessors"]
    got_v, got_i = acc[prim["attributes"]["POSITION"]]["count"], acc[prim["indices"]]["count"]
    ok = magic == b"glTF" and version == 2 and length == len(raw) and jtype == b"JSON" and btype == b"BIN\x00" \
        and got_v == nv and got_i == 3 * nf
    return dict(version=version, declared_length=length, file_bytes=len(raw), attributes=sorted(prim["attributes"]),
                position_count=got_v, index_count=got_i, PASS=bool(ok))


def write_glb(path, v, n, f):
    """Minimal glTF 2.0 binary: one mesh, float32 POSITION and NORMAL, uint32 indices, data in the BIN chunk.
    Open3D 0.20 writes .glb with no BIN chunk: the data sits base64-encoded in the JSON chunk, 4 bytes of text for
    every 3 bytes of data. That is legal glTF but fails E2 as written."""
    v, n, f = v.astype("<f4"), n.astype("<f4"), f.astype("<u4")
    blobs = [v.tobytes(), n.tobytes(), f.tobytes()]; off = np.cumsum([0] + [len(b) for b in blobs])
    doc = dict(asset=dict(version="2.0", generator="labs.ch02.export"), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)],
               meshes=[dict(primitives=[dict(attributes=dict(POSITION=0, NORMAL=1), indices=2, mode=4, material=0)])],
               materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[0.42, 0.40, 0.37, 1.0], metallicFactor=0.0, roughnessFactor=0.85),
                               doubleSided=True)],
               buffers=[dict(byteLength=int(off[-1]))],
               bufferViews=[dict(buffer=0, byteOffset=int(off[i]), byteLength=len(blobs[i]), target=t) for i, t in enumerate((34962, 34962, 34963))],
               accessors=[dict(bufferView=0, componentType=5126, count=len(v), type="VEC3", min=v.min(0).tolist(), max=v.max(0).tolist()),
                          dict(bufferView=1, componentType=5126, count=len(n), type="VEC3"),
                          dict(bufferView=2, componentType=5125, count=f.size, type="SCALAR")])
    j = json.dumps(doc, separators=(",", ":")).encode(); j += b" " * (-len(j) % 4)
    b = b"".join(blobs); b += b"\0" * (-len(b) % 4)
    Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(j) + 8 + len(b)) + struct.pack("<I4s", len(j), b"JSON") + j
                           + struct.pack("<I4s", len(b), b"BIN\0") + b)


def main(fig, out, faces):
    fig = Path(fig)
    with RunRecord(out, dict(faces=faces), [fig / "facade_points.npz", fig / "facade_mesh.npz"]) as rec:
        rec.extra["PASS"] = export(fig, Path(out), faces)


def export(fig, out, faces):
    import open3d as o3d                                # here, so the format checks and the writer import without it
    res = {}
    xyz = np.load(fig / "facade_points.npz")["xyz"].astype(np.float64)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    o3d.io.write_point_cloud(str(out / "facade_points.ply"), pc, write_ascii=False)
    res["E1"] = ply_check(out / "facade_points.ply", len(xyz))

    d = np.load(fig / "facade_mesh.npz"); v, f = d["verts"].astype(np.float64), d["faces"]
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f))
    s = m.simplify_quadric_decimation(target_number_of_triangles=faces).remove_unreferenced_vertices() if faces else m
    scene = o3d.t.geometry.RaycastingScene(); scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(s))
    dist = scene.compute_distance(o3d.core.Tensor(v.astype(np.float32))).numpy()
    q = np.percentile(dist, [50, 99, 100])
    res["E3"] = dict(faces_in=len(f), faces_out=len(s.triangles), vertices_out=len(s.vertices), median_m=q[0], p99_m=q[1],
                     max_m=q[2], PASS=bool(q[1] < 0.01))
    # glTF is y-up and looks along -z by default; the façade frame is (a along, b out of the wall, h up). (a, b, h) ->
    # (-a, h, b) is a rotation (determinant +1), so the triangles keep their winding and the outside faces the camera
    sv = np.asarray(s.vertices); s.vertices = o3d.utility.Vector3dVector(np.c_[-sv[:, 0], sv[:, 2] - sv[:, 2].min(), sv[:, 1]])
    s.compute_vertex_normals()
    write_glb(out / "facade_mesh.glb", np.asarray(s.vertices), np.asarray(s.vertex_normals), np.asarray(s.triangles))
    res["E2"] = glb_check(out / "facade_mesh.glb", len(s.vertices), len(s.triangles))
    res["PASS"] = all(res[k]["PASS"] for k in ("E1", "E2", "E3"))
    (out / "export.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
    return res["PASS"]


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], int(a[a.index("--faces") + 1]) if "--faces" in a else 0)
