"""Tiny GLB reader (numpy only)."""
import json
import struct
import numpy as np


class Glb:
    T = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
    N = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

    def __init__(self, path):
        with open(path, "rb") as f:
            b = f.read()
        n = struct.unpack("<I", b[12:16])[0]
        self.g, self.b = json.loads(b[20:20 + n]), b[28 + n:]

    def view(self, i, off, dt, count, comps):
        v = self.g["bufferViews"][i]
        dt = np.dtype(dt)
        return np.ndarray((count, comps), dt, self.b, v.get("byteOffset", 0) + off,
                          (v.get("byteStride") or dt.itemsize * comps, dt.itemsize)).copy()

    def acc(self, i):
        a = self.g["accessors"][i]
        c, dt = self.N[a["type"]], self.T[a["componentType"]]
        r = self.view(a["bufferView"], a.get("byteOffset", 0), dt, a["count"], c) if "bufferView" in a \
            else np.zeros((a["count"], c), dt)
        s = a.get("sparse")
        if s:
            ix = self.view(s["indices"]["bufferView"], s["indices"].get("byteOffset", 0), self.T[s["indices"]["componentType"]], s["count"], 1)
            r[ix.ravel()] = self.view(s["values"]["bufferView"], s["values"].get("byteOffset", 0), dt, s["count"], c)
        if a.get("normalized"):
            r = r.astype("f4") / np.iinfo(np.dtype(dt)).max
        return r

    def image(self, i):
        v = self.g["bufferViews"][self.g["images"][i]["bufferView"]]
        o = v.get("byteOffset", 0)
        return self.b[o:o + v["byteLength"]]                 # PNG bytes


def trs(n):
    m = np.eye(4)
    if "matrix" in n:
        return np.array(n["matrix"], float).reshape(4, 4).T
    x, y, z, w = n.get("rotation", (0, 0, 0, 1))
    m[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.array(n.get("scale", (1, 1, 1)))
    m[:3, 3] = n.get("translation", (0, 0, 0))
    return m
