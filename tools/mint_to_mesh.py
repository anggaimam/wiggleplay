#!/usr/bin/env python3
"""Converts the Mint (mint.gg, CC0 1.0) truck GLBs into .mesh files and one texture each.

Usage:  python3 tools/mint_to_mesh.py <folder with the five Mint GLBs>

Writes app/src/main/assets/race/meshes/truck-<name>.mesh (full detail), truck-<name>-lo.mesh (for distant trucks) and
app/src/main/assets/race/tex/truck-<name>.png. The PNG's alpha is a material mask read by gl/TruckShader:
0..127 = not paintable, 128..255 = paintable body colour; inside each half the value is the gloss (clear coat strength).
Needs numpy, Pillow and meshoptimizer. Never runs inside the app.
"""
import ctypes
import glob
import io
import json
import os
import struct
import sys

import meshoptimizer
import meshoptimizer.simplifier
import numpy as np
from PIL import Image

# name, file name fragment, length in game units, paint hue window (degrees), min saturation, min value
TRUCKS = [
    ("baja", "baja-trophy", 2.9, (195, 235), 0.45, 0.20),
    ("mud", "mud-bogging", 2.7, (340, 16), 0.55, 0.20),
    ("overland", "overland-expedition", 2.9, (22, 55), 0.18, 0.40),
    ("cargo", "cargo-lorry", 3.0, (185, 240), 0.40, 0.15),
    ("fixer", "utility-service", 2.9, None, 0.16, 0.55),     # white paint: saturation below 0.16
]
# The single-mesh models: wheel circles read off the side view, in model units:
# (radius, height of the axles, |x| of the wheels' inner face, {axle name: z})
CUT = {
    "cargo": (0.168, -0.323, 0.205, {"front": 0.565, "mid": -0.311, "back": -0.622}),
    "fixer": (0.162, -0.280, 0.215, {"front": 0.620, "back": -0.489}),
}
WHEELS = {"FrontLeftWheel": "wheel-front-left", "FrontRightWheel": "wheel-front-right",
          "RearLeftWheel": "wheel-back-left", "RearRightWheel": "wheel-back-right"}
TEX_SIZE = 1024
MID_RATIO = 0.5    # the player's own truck on Low
LO_RATIO = 0.14    # the other trucks


def read(path):
    b = open(path, "rb").read()
    n = struct.unpack_from("<I", b, 12)[0]
    return json.loads(b[20:20 + n]), b[28 + n:]


def accessor(j, data, i):
    a = j["accessors"][i]
    v = j["bufferViews"][a["bufferView"]]
    dt = {5126: "<f4", 5123: "<u2", 5125: "<u4"}[a["componentType"]]
    n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
    off = v.get("byteOffset", 0) + a.get("byteOffset", 0)
    size = np.dtype(dt).itemsize * n
    stride = v.get("byteStride", size)
    raw = np.frombuffer(data, np.uint8, stride * (a["count"] - 1) + size, off)
    rows = np.stack([raw[k * stride:k * stride + size] for k in range(a["count"])])
    return rows.view(dt).reshape(a["count"], n)


def image(j, data, tex):
    v = j["bufferViews"][j["images"][j["textures"][tex["index"]]["source"]]["bufferView"]]
    o = v.get("byteOffset", 0)
    return Image.open(io.BytesIO(data[o:o + v["byteLength"]])).convert("RGB")


def matrix(node):
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r @ np.diag(node.get("scale", [1, 1, 1]))
    m[:3, 3] = node.get("translation", [0, 0, 0])
    return m


def parts_of(j, data):
    out = {}

    def walk(i, parent):
        node = j["nodes"][i]
        world = parent @ matrix(node)
        if "mesh" in node:
            (pr,) = j["meshes"][node["mesh"]]["primitives"]
            pos = accessor(j, data, pr["attributes"]["POSITION"]).astype(np.float64)
            nor = accessor(j, data, pr["attributes"]["NORMAL"]).astype(np.float64)
            uv = accessor(j, data, pr["attributes"]["TEXCOORD_0"]).astype(np.float64)
            idx = accessor(j, data, pr["indices"]).ravel().astype(np.uint32)
            pos = pos @ world[:3, :3].T + world[:3, 3]
            nor = nor @ np.linalg.inv(world[:3, :3])
            nor /= np.linalg.norm(nor, axis=1, keepdims=True) + 1e-12
            out[node["name"]] = (pos, nor, uv, idx)
        for c in node.get("children", []):
            walk(c, world)

    for r in j["scenes"][j.get("scene", 0)]["nodes"]:
        walk(r, np.eye(4))
    return out


def cut_wheels(src, name):
    """Splits a one-piece truck into body and wheels, and stands it on the ground."""
    radius, axle_y, inner, axles = CUT[name]
    (pos, nor, uv, idx), = src.values()
    tri = idx.reshape(-1, 3)
    taken = np.zeros(len(tri), bool)
    out = {}
    for axle, z in axles.items():
        for side, sign in (("left", 1.0), ("right", -1.0)):
            inside = (pos[:, 0] * sign > inner) & (np.hypot(pos[:, 1] - axle_y, pos[:, 2] - z) <= radius)
            mine = inside[tri].all(axis=1) & ~taken
            assert mine.sum() > 100, (name, axle, side, int(mine.sum()))
            taken |= mine
            out["wheel-%s-%s" % (axle, side)] = compact(pos, nor, uv, tri[mine].ravel())
    out["body"] = compact(pos, nor, uv, tri[~taken].ravel())
    ground = axle_y - radius + 0.008
    return {k: (p - (0, ground, 0), n, t, i) for k, (p, n, t, i) in out.items()}


def compact(pos, nor, uv, idx):
    used, inverse = np.unique(idx, return_inverse=True)
    return pos[used], nor[used], uv[used], inverse.astype(np.uint32)


def simplify(pos, nor, uv, idx, ratio, options=0, error=0.08):
    # call the C function directly with full argument types (the Python wrapper passes size_t values as 32-bit ints)
    fn = meshoptimizer.simplifier.lib.meshopt_simplifyWithAttributes
    u, f, z = ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t
    fn.argtypes = [u, u, z, f, z, z, f, z, f, z, ctypes.c_void_p, z, ctypes.c_float, ctypes.c_uint, f]
    fn.restype = z
    dest = np.zeros(len(idx), np.uint32)
    p32 = np.ascontiguousarray(pos, np.float32)
    attrs = np.ascontiguousarray(np.hstack([nor, uv]), np.float32)
    weights = np.array([0.5, 0.5, 0.5, 1.0, 1.0], np.float32)
    idx = np.ascontiguousarray(idx, np.uint32)
    n = fn(dest.ctypes.data_as(u), idx.ctypes.data_as(u), len(idx), p32.ctypes.data_as(f), len(p32), 12,
           attrs.ctypes.data_as(f), 20, weights.ctypes.data_as(f), 5, None, int(len(idx) * ratio) // 3 * 3, error, options, None)
    return compact(pos, nor, uv, dest[:n])


def write_mesh(path, parts):
    out = bytearray(b"MTVM" + struct.pack("<HHB", 1, len(parts), 0))
    for name, t, pos, nor, uv, idx in parts:
        assert len(pos) <= 65535, name
        nb = name.encode()
        out += struct.pack("<H", len(nb)) + nb + struct.pack("<h", -1)
        out += struct.pack("<3f4f3f", *t, 0, 0, 0, 1, 1, 1, 1)
        out += struct.pack("<II", len(pos), len(idx))
        out += np.hstack([pos, nor, uv]).astype("<f4").tobytes()
        out += idx.astype("<u2").tobytes()
    open(path, "wb").write(out)


def texture(j, data, hue, min_s, min_v):
    m = j["materials"][0]["pbrMetallicRoughness"]
    base = image(j, data, m["baseColorTexture"]).resize((TEX_SIZE, TEX_SIZE), Image.LANCZOS)
    rough = image(j, data, m["metallicRoughnessTexture"]).resize((TEX_SIZE, TEX_SIZE), Image.BILINEAR)
    rgb = np.asarray(base, np.float32) / 255
    hsv = np.asarray(base.convert("HSV"), np.float32) / 255
    h = hsv[..., 0] * 360
    if hue is None:
        paint = (hsv[..., 1] < min_s) & (hsv[..., 2] >= min_v)
    else:
        lo, hi = hue
        in_hue = (h >= lo) & (h <= hi) if lo <= hi else (h >= lo) | (h <= hi)
        paint = in_hue & (hsv[..., 1] >= min_s) & (hsv[..., 2] >= min_v)
    r = np.asarray(rough, np.float32)[..., 1] / 255
    gloss = np.clip((0.95 - r) / 0.5, 0.0, 1.0)
    gloss = np.where(paint, np.maximum(gloss, 0.8), gloss)
    alpha = np.where(paint, 128 + gloss * 127, gloss * 127)
    ref = float(np.percentile(rgb.max(axis=2)[paint], 60)) if paint.any() else 1.0
    rgba = np.dstack([np.asarray(base), np.round(alpha).astype(np.uint8)])
    return Image.fromarray(rgba, "RGBA"), ref, float(paint.mean())


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mesh_dir = os.path.join(root, "app/src/main/assets/race/meshes")
    tex_dir = os.path.join(root, "app/src/main/assets/race/tex")
    os.makedirs(tex_dir, exist_ok=True)
    for name, frag, length, hue, min_s, min_v in TRUCKS:
        (path,) = glob.glob(os.path.join(sys.argv[1], "*%s*.glb" % frag))
        j, data = read(path)
        src = parts_of(j, data)
        if name in CUT:
            src = cut_wheels(src, name)
        allpos = np.concatenate([p[0] for p in src.values()])
        scale = length / (allpos[:, 2].max() - allpos[:, 2].min())
        for suffix, ratio in (("", 1.0), ("-mid", MID_RATIO), ("-lo", LO_RATIO)):
            parts = []
            # the old Kenney trucks had an "underside" part; keep the name with one empty triangle
            parts.append(("underside", (0, 0, 0), np.zeros((3, 3)), np.tile([0.0, 1.0, 0.0], (3, 1)),
                          np.zeros((3, 2)), np.zeros(3, np.uint32)))
            for node, (pos, nor, uv, idx) in src.items():
                pos = pos * scale
                part = node if node.startswith("wheel-") else WHEELS.get(node, "body")
                centre = np.zeros(3)
                if part != "body":
                    centre = (pos.max(axis=0) + pos.min(axis=0)) / 2
                    pos = pos - centre
                if ratio < 1:
                    # the far copy may also join vertices across texture seams (option 32), which reaches fewer triangles
                    pos, nor, uv, idx = simplify(pos, nor, uv, idx, ratio, 32 if suffix == "-lo" else 0, 0.5 if suffix == "-lo" else 0.08)
                parts.append((part, tuple(centre), pos, nor, uv, idx))
            write_mesh(os.path.join(mesh_dir, "truck-%s%s.mesh" % (name, suffix)), parts)
            print("truck-%s%s: %d triangles" % (name, suffix, sum(len(p[5]) // 3 for p in parts)))
        img, ref, share = texture(j, data, hue, min_s, min_v)
        img.save(os.path.join(tex_dir, "truck-%s.png" % name), optimize=True)
        print("  scale %.4f  paint reference %.2f  paintable %.0f%%" % (scale, ref, share * 100))
    return 0


if __name__ == "__main__":
    sys.exit(main())
