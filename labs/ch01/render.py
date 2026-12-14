"""Render one scene description with Blender (Cycles).

    blender -b --factory-startup -P labs/ch01/render.py -- SCENE.json

SCENE.json
  out, res [W, H], samples, view ("AgX" | "Standard"), look (AgX look name or null), transparent (bool)
  camera   {loc, target, lens (mm, 36 mm sensor width)}
  world    {"sky": {sun_elev, sun_az, strength}} | {"color": [r, g, b], "strength": s}
  sun      {elev, az, strength, color, angle}                      optional key light, degrees
  layers   list of
           {"points": npz, radius, shader: "diffuse"|"emission", color: [r,g,b] (if the npz has no rgb), roughness,
            cube: edge length (draw a cube per point instead of a sphere)}
           {"mesh": npz (verts, faces), color, roughness}
           {"line": npz (xyz, ordered), radius, color, strength}   an emissive tube
           {"plane": png, corners: [[x,y,z] x 4] (image u,v = 0,0 / 1,0 / 1,1 / 0,1), strength}
  markers  list of {xyz, radius, color} emissive spheres (used by the camera smoke test)
  path     optional fly-through {fps, frames: [{loc, target}, ...]}: one camera key per frame. out ending in .mp4 writes an
           H.264 video with Blender's own FFmpeg; any other out is a prefix for numbered PNG frames (out0001.png, ...).
Every npz holds float32 'xyz' (or 'verts' + 'faces') in the figure's local frame and optional uint8 'rgb' (sRGB).
"""
import json, math, sys
import bpy
import numpy as np
from mathutils import Vector


def lin(c):
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def material(name, color=None, attr=None, shader="diffuse", strength=1.0, roughness=0.8, image=None, specular=0.5):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    if image:
        src = nt.nodes.new("ShaderNodeTexImage"); src.image = bpy.data.images.load(image); src.interpolation = "Closest"
        sock = src.outputs["Color"]
    elif attr:
        src = nt.nodes.new("ShaderNodeAttribute"); src.attribute_name = attr; src.attribute_type = "GEOMETRY"; sock = src.outputs["Color"]
    else:
        sock = None
    if shader == "emission":
        s = nt.nodes.new("ShaderNodeEmission"); s.inputs["Strength"].default_value = strength
        if sock: nt.links.new(sock, s.inputs["Color"])
        else: s.inputs["Color"].default_value = (*lin(color), 1)
        if image:  # keep the image's transparent pixels transparent
            mix = nt.nodes.new("ShaderNodeMixShader"); tr = nt.nodes.new("ShaderNodeBsdfTransparent")
            nt.links.new(src.outputs["Alpha"], mix.inputs["Fac"]); nt.links.new(tr.outputs[0], mix.inputs[1]); nt.links.new(s.outputs[0], mix.inputs[2]); s = mix
        nt.links.new(s.outputs[0], out.inputs["Surface"])
    else:
        s = nt.nodes.new("ShaderNodeBsdfPrincipled"); s.inputs["Roughness"].default_value = roughness; s.inputs["Specular IOR Level"].default_value = specular
        if sock: nt.links.new(sock, s.inputs["Base Color"])
        else: s.inputs["Base Color"].default_value = (*lin(color), 1)
        nt.links.new(s.outputs[0], out.inputs["Surface"])
    return m


def link(ob):
    bpy.context.scene.collection.objects.link(ob); return ob


def points(L, i):
    d = np.load(L["points"]); xyz = d["xyz"].astype(np.float32)
    me = bpy.data.meshes.new(f"pts{i}"); me.vertices.add(len(xyz)); me.vertices.foreach_set("co", xyz.ravel())
    if "rgb" in d:
        a = me.attributes.new("col", "FLOAT_COLOR", "POINT")
        a.data.foreach_set("color", np.c_[lin(d["rgb"] / 255.0), np.ones(len(xyz))].astype(np.float32).ravel())
        mat = material(f"m{i}", attr="col", shader=L.get("shader", "diffuse"), strength=L.get("strength", 1.0), roughness=L.get("roughness", 0.8), specular=0.0)
    else:
        mat = material(f"m{i}", color=L["color"], shader=L.get("shader", "diffuse"), strength=L.get("strength", 1.0), roughness=L.get("roughness", 0.8), specular=0.0)
    ob = link(bpy.data.objects.new(f"pts{i}", me))
    ng = bpy.data.node_groups.new(f"gn{i}", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi, go = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
    sm = ng.nodes.new("GeometryNodeSetMaterial"); sm.inputs["Material"].default_value = mat
    if L.get("cube"):  # one cube of edge L["cube"] per point (occupancy cells), small gap between cells
        cb = ng.nodes.new("GeometryNodeMeshCube"); cb.inputs["Size"].default_value = (L["cube"] * 0.92,) * 3
        io = ng.nodes.new("GeometryNodeInstanceOnPoints")
        ng.links.new(cb.outputs[0], sm.inputs["Geometry"]); ng.links.new(gi.outputs[0], io.inputs["Points"])
        ng.links.new(sm.outputs[0], io.inputs["Instance"]); ng.links.new(io.outputs[0], go.inputs[0])
    else:
        mp = ng.nodes.new("GeometryNodeMeshToPoints"); mp.inputs["Radius"].default_value = L["radius"]
        ng.links.new(gi.outputs[0], mp.inputs["Mesh"]); ng.links.new(mp.outputs[0], sm.inputs["Geometry"]); ng.links.new(sm.outputs[0], go.inputs[0])
    ob.modifiers.new("points", "NODES").node_group = ng
    return len(xyz)


def mesh(L, i):
    d = np.load(L["mesh"]); v, f = d["verts"].astype(np.float32), d["faces"].astype(np.int32)
    me = bpy.data.meshes.new(f"mesh{i}"); me.vertices.add(len(v)); me.vertices.foreach_set("co", v.ravel())
    me.loops.add(f.size); me.loops.foreach_set("vertex_index", f.ravel())
    me.polygons.add(len(f)); me.polygons.foreach_set("loop_start", np.arange(0, f.size, 3, dtype=np.int32))
    me.update(); me.validate()
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    me.materials.append(material(f"mm{i}", color=L["color"], roughness=L.get("roughness", 0.7)))
    link(bpy.data.objects.new(f"mesh{i}", me)); return len(f)


def line(L, i):
    p = np.load(L["line"])["xyz"]
    cu = bpy.data.curves.new(f"line{i}", "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = L["radius"]; cu.bevel_resolution = 4
    sp = cu.splines.new("POLY"); sp.points.add(len(p) - 1); sp.points.foreach_set("co", np.c_[p, np.ones(len(p))].astype(np.float32).ravel())
    cu.materials.append(material(f"ml{i}", color=L["color"], shader="emission", strength=L.get("strength", 4.0)))
    link(bpy.data.objects.new(f"line{i}", cu)); return len(p)


def plane(L, i):
    c = [Vector(x) for x in L["corners"]]
    me = bpy.data.meshes.new(f"plane{i}"); me.from_pydata(c, [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new(); [setattr(uv.data[k], "uv", t) for k, t in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)])]
    me.materials.append(material(f"mp{i}", shader="emission", image=L["plane"], strength=L.get("strength", 1.0)))
    link(bpy.data.objects.new(f"plane{i}", me)); return 1


def main(spec):
    S = json.load(open(spec))
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.samples = S.get("samples", 128); sc.cycles.use_denoising = True
    pr = bpy.context.preferences.addons["cycles"].preferences
    for dev in ("OPTIX", "CUDA"):
        try:
            pr.compute_device_type = dev; pr.get_devices()
            gpus = [d for d in pr.devices if d.type == dev]
            if gpus:
                for d in pr.devices: d.use = d.type == dev
                sc.cycles.device = "GPU"; break
        except TypeError:
            continue
    print("RENDER_DEVICE", sc.cycles.device, pr.compute_device_type, [d.name for d in pr.devices if d.use])
    sc.render.resolution_x, sc.render.resolution_y = S["res"]; sc.render.resolution_percentage = 100
    sc.render.film_transparent = S.get("transparent", False)
    sc.view_settings.view_transform = S.get("view", "AgX")
    if S.get("look"): sc.view_settings.look = S["look"]
    sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA" if S.get("transparent") else "RGB"
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; nt = w.node_tree; bg = nt.nodes["Background"]
    W = S["world"]
    if "sky" in W:
        sk = nt.nodes.new("ShaderNodeTexSky"); sk.sky_type = "NISHITA"
        sk.sun_elevation = math.radians(W["sky"]["sun_elev"]); sk.sun_rotation = math.radians(W["sky"]["sun_az"]); sk.sun_disc = False
        nt.links.new(sk.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = W["sky"]["strength"]
    else:
        bg.inputs[0].default_value = (*lin(W["color"]), 1); bg.inputs[1].default_value = W["strength"]
    if S.get("sun"):
        s = S["sun"]; ld = bpy.data.lights.new("sun", "SUN"); ld.energy = s["strength"]; ld.color = tuple(lin(s.get("color", [1, 1, 1])))
        ld.angle = math.radians(s.get("angle", 1.0)); ob = link(bpy.data.objects.new("sun", ld))
        e, a = math.radians(s["elev"]), math.radians(s["az"])
        ob.rotation_euler = (Vector((math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)))).to_track_quat("Z", "Y").to_euler()
    C = S["camera"]; cd = bpy.data.cameras.new("cam"); cd.lens = C["lens"]; cd.sensor_width = 36; cd.sensor_fit = "HORIZONTAL"
    cd.clip_start, cd.clip_end = 0.1, 5000; cam = link(bpy.data.objects.new("cam", cd)); cam.location = C["loc"]
    cam.rotation_euler = (Vector(C["target"]) - Vector(C["loc"])).to_track_quat("-Z", "Y").to_euler(); sc.camera = cam
    P = S.get("path")
    if P:  # a key on every frame, so no interpolation happens between the frames that are rendered
        for k, f in enumerate(P["frames"], 1):
            cam.location = f["loc"]; cam.rotation_euler = (Vector(f["target"]) - Vector(f["loc"])).to_track_quat("-Z", "Y").to_euler()
            cam.keyframe_insert("location", frame=k); cam.keyframe_insert("rotation_euler", frame=k)
        sc.frame_start, sc.frame_end = 1, len(P["frames"]); sc.render.fps = P["fps"]; sc.render.use_persistent_data = True
        if S["out"].endswith(".mp4"):
            im = sc.render.image_settings; im.file_format = "FFMPEG"; im.color_mode = "RGB"; sc.render.film_transparent = False
            ff = sc.render.ffmpeg; ff.format = "MPEG4"; ff.codec = "H264"; ff.constant_rate_factor = "HIGH"; ff.ffmpeg_preset = "BEST"
    for i, L in enumerate(S.get("layers", [])):
        kind = next(k for k in ("points", "mesh", "line", "plane") if k in L)
        print("LAYER", kind, L[kind], globals()[kind](L, i))
    for i, M in enumerate(S.get("markers", [])):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=M["radius"], location=M["xyz"], segments=32, ring_count=16)
        bpy.context.object.data.materials.append(material(f"mk{i}", color=M["color"], shader="emission", strength=1.0))
    sc.render.filepath = S["out"]
    if P:
        bpy.ops.render.render(animation=True); print("WROTE", S["out"], len(P["frames"]), "frames")
    else:
        bpy.ops.render.render(write_still=True); print("WROTE", S["out"])


main(sys.argv[sys.argv.index("--") + 1])
