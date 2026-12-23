"""chest_blender's Raiden bust shape (not its waist slimming) on a converted official GLB, edited in place of Blender.
   venv/bin/python chest_official.py in.glb out.glb [name=raiden] [--waist] [--no-chest]
--waist = chest_blender's waist slimming too; CHEST_OVR='{"AMP":0.9}' overrides settings. Start from the unshaped model: it stacks."""
import json, os, re, struct, sys
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
from glb import Glb
args = [a for a in sys.argv[1:] if not a.startswith("--")]
SRC, OUT = args[:2]; NAME = args[2] if len(args) > 2 else "raiden"
assert os.path.abspath(SRC) != os.path.abspath(OUT)
SLIM, CHEST = "--waist" in sys.argv, "--no-chest" not in sys.argv
# --flat-adult: for an adult whose chest starts flat (shape 1). Aims for a modest shape 2, not the full shape 3. Never guessed from
# the mesh: it has to be asked for. Refused for the characters who are, or read as, minors.
FLAT_ADULT = re.search(r"amber|barbara|furina|hu-?tao|keqing|lumine|mona|yoimiya", SRC + " " + OUT, re.I)
# the shape comes from chest_blender.py itself, so there is one definition of it
src = open(os.path.join(here, "chest_blender.py")).read()
ns = {"np": np, "NAME": NAME, "os": os}
exec(src[src.index("CFG = {"):src.index("import os, json as _json")], ns)
exec(src[src.index("DROP = CFG.get"):src.index("AMP = float(R[0])")], ns); ns["CFG"].update(json.loads(os.environ.get("CHEST_OVR", "{}"))); ns["WIDTH"], ns["LOWR"] = ns["CFG"].get("WIDTH", 1.3), ns["CFG"].get("LOWR", 0.8); ns["AMP"] = ns["CFG"]["AMP"] if CHEST else 0.0
if not CHEST: ns["CFG"].update(SAG=0, DROP=0); ns["SAG"] = ns["DROP"] = 0
exec(src[src.index("sm = lambda t:"):src.index("g2b = lambda a:")].replace("meshes = [o for o in S.objects if o.type == \"MESH\"]", ""), ns)
sm, CY = ns["sm"], ns["CY"]
G = Glb(SRC); g = G.g; blob = bytearray(G.b)
# ONLY THE CHEST MOVES: the shape's footprint is far wider and deeper than the bust, which pushed the ribs out at the sides. How far
# the bust reaches to the side and back is read from the model's own breast weights, and the push fades out just past it.
bj = [k for k, j in enumerate(g["skins"][0]["joints"]) if g["nodes"][j].get("name") in ("breast_L", "breast_R")]
chest = []
for p in (p for m in g["meshes"] for p in m["primitives"]):
    a = p["attributes"]
    chest.append(G.acc(a["POSITION"])[(G.acc(a["WEIGHTS_0"]) * np.isin(G.acc(a["JOINTS_0"]), bj)).sum(1) > 0.3])
chest = np.vstack(chest)
if len(chest) <= 20:                                      # a flat model may have no breast bones: the usual adult chest box
    assert FLAT_ADULT, "no breast weights: can't tell where the chest ends"
    chest = np.array([[x, y, z] for x in (-1.25, 1.25) for y in (15.9, 17.0) for z in (1.25, 2.1)])
SIDE, BACK = float(np.percentile(np.abs(chest[:, 0]), 98)), float(np.percentile(chest[:, 2], 2))
BOTTOM = float(np.percentile(chest[:, 1], 2))            # where the bust ends underneath: the cloth below stays where it was
whole = ns["disp"]
ARC = SEAM = None
def disp(P, weights=False):
    on = ns["WAIST_ON"]; ns["WAIST_ON"] = False
    D, W = whole(P, weights=True)
    D = D * ((1 - sm((np.abs(P[:, 0]) - SIDE) / 0.4)) * sm((P[:, 2] - (BACK - 0.45)) / 0.6) * sm((P[:, 1] - (BOTTOM - 0.4)) / 0.45))[:, None]
    if ARC is not None:                                   # fuller underside (ROUND), see below
        side = (1 - sm((np.abs(P[:, 0]) - SIDE) / 0.4)) * sm((P[:, 2] - (BACK - 0.45)) / 0.6)
        D[:, 2] += np.interp(P[:, 1], *ARC, left=0, right=0) * side * sm((np.abs(P[:, 0]) - 0.05) / 0.4)
    hang = ns["CFG"].get("HANG", 0.0)
    if hang and SEAM is not None:                         # overhang: nothing drops at the seam, the most just in front of it, less
        zs, zt = SEAM                                     # toward the tip. By depth, not height, so the surface can't turn inside out.
        u = np.clip((P[:, 2] + D[:, 2] - zs) / (zt - zs), 0, 1)
        side = 1 - sm((np.abs(P[:, 0]) - SIDE) / 0.4)
        low = (1 - sm((P[:, 1] - BOTTOM) / 0.7)) * sm((P[:, 1] - (BOTTOM - 0.6)) / 0.25)
        arc = np.sqrt(np.clip(1 - (np.where(u < 0.55, (0.55 - u) / 0.55, (u - 0.55) / 0.5)) ** 2, 0, 1))   # a half ellipse
        D[:, 1] -= hang * arc * side * low
    if on:                                                # the waist slimming is meant to reach the sides: added unmasked
        ns["WAIST_ON"] = True; a = whole(P); ns["WAIST_ON"] = False; D = D + a - whole(P)
    ns["WAIST_ON"] = on
    return (D, W) if weights else D
# ROUND: the side view's outline is made one round curve, no point at the tip: from the top of the bust, round the tip, down to
# where the cloth turns back. The front outline is measured (furthest forward at each height, over the cup) and the gap to two
# quarter ellipses is added as volume. HANG (in disp) then lets the underside dip below the seam.
if FLAT_ADULT:                                            # smaller, gently rounded, no overhang (CHEST_OVR still wins)
    ns["CFG"].update({"AMP": 0.4, "ROUND": 0.5, "HANG": 0.0, **json.loads(os.environ.get("CHEST_OVR", "{}"))})
    ns["AMP"] = ns["CFG"]["AMP"] if CHEST else 0.0
ns["CFG"].setdefault("ROUND", 1.0); ns["CFG"].setdefault("HANG", 0.42)
if ns["CFG"]["ROUND"]:
    Pa = np.vstack([G.acc(p["attributes"]["POSITION"]) for m in g["meshes"] for p in m["primitives"]
                    if g["materials"][p["material"]]["name"] in ("cloth", "skin")]).astype(float)
    Pa = Pa[(np.abs(Pa[:, 0]) > 0.3) & (np.abs(Pa[:, 0]) < SIDE) & (Pa[:, 1] > BOTTOM - 0.8) & (Pa[:, 1] < BOTTOM + 1.9) & (Pa[:, 2] > BACK)]
    hang, ns["CFG"]["HANG"] = ns["CFG"]["HANG"], 0.0      # measure the outline before anything hangs
    z = Pa[:, 2] + disp(Pa)[:, 2]
    ns["CFG"]["HANG"] = hang
    ys = np.arange(BOTTOM - 0.4, BOTTOM + 1.65, 0.07)
    front = np.array([z[np.abs(Pa[:, 1] - y) < 0.09].max(initial=-9) for y in ys])
    k = int(front[ys < BOTTOM + 1.0].argmax())
    top = min(len(ys) - 1, int(np.searchsorted(ys, ys[k] + 0.95)))
    quarter = lambda end: front[end] + (front[k] - front[end]) * np.sqrt(np.clip(1 - ((ys - ys[k]) / (ys[end] - ys[k])) ** 2, 0, 1))
    arc = np.where(ys < ys[k], quarter(0), quarter(top))
    add = np.where((np.arange(len(ys)) <= top) & (front > -9), np.maximum(arc - front, 0), 0) * ns["CFG"]["ROUND"]
    add = np.convolve(np.pad(add, 2, mode="edge"), [0.1, 0.25, 0.3, 0.25, 0.1], "valid"); add[0] = add[-1] = 0
    ARC = (ys, np.minimum(add, 0.45))
    SEAM = (float(front[0]), float(front[k] + ARC[1][k]))
    print("round: tip y %.2f, added up to %.2f" % (ys[k], ARC[1].max()))
def put(i, a):
    ac = g["accessors"][i]; o = g["bufferViews"][ac["bufferView"]].get("byteOffset", 0) + ac.get("byteOffset", 0)
    b = a.astype("<f4").tobytes(); blob[o:o + len(b)] = b
    if "min" in ac: ac["min"], ac["max"] = a.min(0).tolist(), a.max(0).tolist()
# the waist must not drag what hangs off the arms (sleeves, tassels): skin slots under the shoulders
kids = {c: i for i, n in enumerate(g["nodes"]) for c in n.get("children", ())}
def on_arm(i):
    while i is not None:
        if g["nodes"][i].get("name") in ("shoulder_L", "shoulder_R"): return True
        i = kids.get(i)
    return False
armj = [k for k, j in enumerate(g["skins"][0]["joints"]) if on_arm(j)]
for m in g["meshes"]:
    for p in m["primitives"]:
        role = g["materials"][p["material"]]["name"]
        if role not in ("cloth", "skin", "hair", "ornament"): continue
        ns["WAIST_ON"] = SLIM and role != "hair"
        P = G.acc(p["attributes"]["POSITION"]).astype(float); f = 0.9 if role == "skin" else 1.0
        D = disp(P) * f
        if SLIM:                                          # arm-weighted points get the chest only
            a = p["attributes"]; aw = (G.acc(a["WEIGHTS_0"]) * np.isin(G.acc(a["JOINTS_0"]), armj)).sum(1)[:, None]
            on = ns["WAIST_ON"]; ns["WAIST_ON"] = False; C = disp(P) * f; ns["WAIST_ON"] = on
            D = C + (D - C) * np.clip(1 - aw * 2, 0, 1)
        if np.abs(D).max() < 1e-9: continue
        J = np.zeros((len(P), 3, 3))
        for k in range(3):
            e = np.zeros(3); e[k] = 1e-3; J[:, :, k] = (disp(P + e) - disp(P - e)) / 2e-3
        J = np.eye(3) + J * f
        N = G.acc(p["attributes"]["NORMAL"]).astype(float)
        Ln = np.einsum("nji,nj->ni", np.linalg.inv(J), N); Ln /= np.maximum(np.linalg.norm(Ln, axis=1, keepdims=True), 1e-9)
        _, W = disp(P, weights=True)
        t = np.maximum(sm((P[:, 1] - (CY - 0.5)) / 0.9), np.clip((W[0] + W[1]) * 4, 0, 1))[:, None]
        Ln = N + (Ln - N) * t; Ln /= np.maximum(np.linalg.norm(Ln, axis=1, keepdims=True), 1e-9)
        put(p["attributes"]["POSITION"], P + D); put(p["attributes"]["NORMAL"], Ln)
        print(m["name"], "moved", int((np.linalg.norm(D, axis=1) > 1e-6).sum()), "max", round(float(np.linalg.norm(D, axis=1).max()), 3))
# ORNAMENTS keep their shape: every small loose piece of the outfit (clasp, bell, brooch, knot) is moved and turned as one solid
# thing to where the cloth under it went, instead of being stretched over the new curve.
prims = [p for m in g["meshes"] for p in m["primitives"] if g["materials"][p["material"]]["name"] in ("cloth", "ornament")]
old = [Glb(SRC).acc(p["attributes"]["POSITION"]).astype(float) for p in prims]
P0 = np.vstack(old); start = np.cumsum([0] + [len(x) for x in old])
_, weld = np.unique(P0.round(3), axis=0, return_inverse=True)        # seams split vertices: same place = same piece
weld = weld.ravel(); up = np.arange(weld.max() + 1)
def root(i):
    while up[i] != i:
        up[i] = up[up[i]]; i = up[i]
    return i
for p, o in zip(prims, start):
    for tri in weld[G.acc(p["indices"]).ravel().astype(int) + o].reshape(-1, 3):
        r = root(tri[0])
        for v in tri[1:]: up[root(v)] = r
piece = np.array([root(i) for i in range(len(up))])[weld]
cur, nor = [], []
for p in prims:
    for name, out in (("POSITION", cur), ("NORMAL", nor)):
        ac = g["accessors"][p["attributes"][name]]; o = g["bufferViews"][ac["bufferView"]].get("byteOffset", 0) + ac.get("byteOffset", 0)
        out.append(np.frombuffer(bytes(blob[o:o + ac["count"] * 12]), "<f4").reshape(-1, 3).astype(float))
P1 = np.vstack(cur); N1 = np.vstack(nor)
N0 = np.vstack([Glb(SRC).acc(p["attributes"]["NORMAL"]).astype(float) for p in prims])
rigid = 0
order = np.argsort(piece, kind="stable"); cuts = np.flatnonzero(np.diff(piece[order])) + 1
for ix in np.split(order, cuts):
    A, B = P0[ix], P1[ix]
    if np.ptp(A, axis=0).max() > 1.1 or np.linalg.norm(B - A, axis=1).max() < 0.02: continue
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    C = (A - ca) @ R + cb
    C[:, 2] += max(0.0, float(np.percentile(B[:, 2] - C[:, 2], 85)))  # sit on the cloth, not sunk into it
    P1[ix] = C; N1[ix] = N0[ix] @ R; rigid += 1
for k, p in enumerate(prims):
    put(p["attributes"]["POSITION"], P1[start[k]:start[k + 1]]); put(p["attributes"]["NORMAL"], N1[start[k]:start[k + 1]])
print("ornaments moved solid:", rigid)
js = json.dumps(g).encode(); js += b" " * (-len(js) % 4)
open(OUT, "wb").write(struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(blob)) + struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob))
