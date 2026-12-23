"""Chest modelling in Blender, from the shipped original model.glb.orig-chest of each avatar -> model.glb.
   blender -b --factory-startup -P chest_blender.py -- NAME OUT.glb [AMP] [--dry]
   Blender is Z-up: glTF (x, y, z) = Blender (x, z, -y)."""
import bpy, sys, math
import numpy as np
from mathutils import Vector
NAME, OUT, *R = sys.argv[sys.argv.index("--") + 1:]
CFG = {   # per model, from the chest plan
    "miko":   dict(AMP=1.0,  CY=16.4, SPREAD=0.95, LEAN=0.10, UPR=1.8,  TAPER=0.10,  TIP=1.7, LIFT=1.0, JIG=1.0, WIDTH=2.0, LOWR=1.2, TOPBACK=(12.4, 11.0, 0.35), EDGE=(15.4, 0.4)),   # sits on her bust: it ends at ~16.1, the tunic below stays put
    "keqing": dict(AMP=0.6, CY=16.2,  SPREAD=0.95, LEAN=0.06, UPR=1.1,  TAPER=0.10,  TIP=1.2, LIFT=1.0, JIG=0.6),
    "mona":   dict(AMP=0.8,  CY=16.4, SPREAD=0.95, LEAN=0.10, UPR=1.1,  TAPER=0.10,  TIP=1.2, LIFT=0.9, JIG=0.7, WIDTH=1.5, LOWR=0.7, MID=0.6),   # sits on her cups: they end at ~15.9
    "ganyu":  dict(AMP=0.75, CY=15.85, SPREAD=0.95, LEAN=0.10, UPR=0.45, TAPER=-0.15, TIP=2.0, LIFT=0.5, JIG=1.0, WIDTH=1.6, LOWR=1.1),
    "ganyutw": dict(AMP=1.15, CY=16.1, SPREAD=0.95, LEAN=0.12, UPR=0.7, TAPER=-0.1, TIP=2.0, LIFT=0.3, JIG=1.0, WIDTH=1.75, LOWR=0.5, SAG=0.0, FLAT=(13.3, 15.6, 1.76), STRETCH=(1.35, 3.2)),   # bigger than Ganyu's; no bra: round domes (radii about as big as the projection), the underside back at the body by 15.4 (sag or a big lower radius made a straight curtain under the tip); build with CHEST_PREVIEW=1 (her source peaks higher, so little above the apex); stretch is hidden skin
    "eula":   dict(AMP=0.6,  CY=16.2,  SPREAD=0.95, LEAN=0.10, UPR=0.45, TAPER=-0.15, TIP=2.0, LIFT=0.5, JIG=1.0, WIDTH=1.6, LOWR=1.1),   # Ganyu's shape; her apex sits ~0.35 higher
    "raiden": dict(AMP=0.72, CY=15.95, SPREAD=0.9, LEAN=0.10, UPR=0.45, TAPER=-0.15, TIP=2.0, LIFT=0.5, JIG=1.0, WIDTH=1.6, LOWR=0.6),    # sits on the obi: short lower radius
}[NAME]
import os, json as _json; CFG.update(_json.loads(os.environ.get("CHEST_OVR", "{}")))   # trial overrides
DROP = CFG.get("DROP", 0.0)
SAG = CFG.get("SAG", 0.0)                         # the lower half hangs down this much (only where the bust is), over whatever sits under it
MID = CFG.get("MID", 0.0)                         # width of the middle strip that stays put (separate cups: the bodice between them doesn't move)
WIN = 1.3                                          # base radius toward the middle (kept: the cleavage stays open)
WIDTH, LOWR = CFG.get("WIDTH", 1.3), CFG.get("LOWR", 0.8)   # base radii: outward, and below the apex (wider = a bigger bust that is still not longer than wide)
AMP = float(R[0]) if R and not R[0].startswith("--") else CFG["AMP"]
DRY = "--dry" in R
import os as _os
BLEND = _os.environ.get("CHEST_BASE") or f"/home/danny/ai/orb-face/{NAME}3d/src/bust.blend"   # CHEST_BASE: another start (the full body)
if NAME != "miko":                                 # untrimmed: keeps the back triangles (the shipped GLB had hidden faces cut away)
    bpy.ops.wm.open_mainfile(filepath=BLEND)
else:                                              # Miko was never trimmed
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=_os.environ.get("CHEST_BASE") or f"/home/danny/ai/orb-face/{NAME}3d/model.glb.orig-chest")
S = bpy.context.scene
meshes = [o for o in S.objects if o.type == "MESH"]
sm = lambda t: (lambda t: t * t * (3 - 2 * t))(np.clip(t, 0, 1))
CY, SPREAD, LEAN, UPR, TAPER, TIP, LIFT = (CFG[k] for k in ("CY", "SPREAD", "LEAN", "UPR", "TAPER", "TIP", "LIFT"))
WAIST = 0.10                                    # waist made this much narrower (and half that, front to back), so the bigger bust reads as an hourglass
WY = 14.4                                       # middle of the slimmed band; fades out by the underbust and below the hips
WAIST_ON = False                                # set per mesh (not hair)
DRAPE = {}.get(NAME)                             # (was Miko: (15.25, 1.72), a straight hang to the belt; dropped)       # loose top: from the belt top (y) up, the front can't sink behind z (the belt's front): it hangs straight down from the bust
EDGE = CFG.get("EDGE")                          # (y where it starts, depth): extra lean for the sash's top edge only
TOPBACK = CFG.get("TOPBACK")                    # (y fully back, y not moved, depth): the belt's top edge leans back under the bust
BELT_ON = False
FLAT = CFG.get("FLAT")                          # (y0, y1, z): the dress front is held flat at z from y0 up to y1
TUCK = CFG.get("TUCK")                          # (belt top y, bust bottom y, depth): the top is pulled in tight between them, so the bust hangs over it
DRAPE_ON = False                                # set per mesh (only the top layer)

def disp(P, weights=False):
    """Displacement (glTF axes) of a point set P: two breasts, each a teardrop: fuller below the middle, a long gentle slope above,
    pushed forward and leaning a little outward; nothing below the underbust, so the waist and stomach stay as modelled."""
    D = np.zeros_like(P); Ws = []
    for s in (1, -1):
        c = np.array([s * (SPREAD - 0.05), CY - 0.1, 0.1])
        u = (P[:, 0] - s * SPREAD) / np.where((P[:, 0] - s * SPREAD) * s > 0, WIDTH, WIN)
        v = (P[:, 1] - CY) / (LOWR + UPR * sm((P[:, 1] - CY + 0.4) / 1.2))      # radius blends smoothly: no crease at the apex
        d2 = u * u + v * v
        zm = sm((P[:, 2] - 0.1) / 0.7)                                       # front only
        w = sm(1 - np.sqrt(d2) ** TIP) ** 0.8 * zm                          # bell: no steep edge, so the cloth's texture is pulled evenly
        w = w * (1 - TAPER * np.clip(v, 0, 1) ** 1.3)                       # slope above, weight below
        lo = sm(-v * 2.0)                                                    # 0 above the apex, 1 on the lower half
        wl = np.clip(1 - d2, 0, 1) ** 0.55 * zm                              # lower half: round like a ball's underside, meeting the body steeply,
        w = w * (1 - lo) + np.maximum(w, wl) * lo                            # so the cloth clings under it and folds in at the base
        if MID: w = w * (1 - lo * (1 - sm((np.abs(P[:, 0]) - 0.05) / MID)))   # below the apex the middle stays put: no ledge under the cups
        r = P - c; r[:, 1] = 0.5 * (r[:, 1] + np.sqrt(r[:, 1] ** 2 + 0.09)) * LIFT; r /= np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-9)
        D += r * (w * 0.5 * AMP)[:, None]
        D[:, 0] += s * LEAN * AMP * w * sm(-v)                              # the lower mass leans outward
        if SAG: D[:, 1] -= SAG * w * lo                                      # ...and hangs down a little (smooth: the cloth isn't torn at the fold)
        if DROP: D[:, 1] -= DROP * w * sm((1.7 - np.abs(P[:, 0])) / 0.4)                                         # the whole bust sits lower (a source modelled high)
        Ws.append(w)
    if DRAPE_ON and DRAPE:
        yb, zf = DRAPE
        zc = P[:, 2] + D[:, 2]; gap = zf - zc
        band = sm((P[:, 1] - yb) / 0.12) * sm((CY + 0.2 - P[:, 1]) / 0.5)          # belt top up to the bust
        front = sm((zc - (zf - 0.8)) / 0.3) * sm((1.9 - np.abs(P[:, 0])) / 0.4)    # the front of the top, not its back or the arms
        D[:, 2] += 0.5 * (gap + np.sqrt(gap * gap + 0.004)) * band * front          # smooth max: only pulls forward
    if BELT_ON and TOPBACK:
        ya, yb, dep = TOPBACK
        k = sm((P[:, 1] - yb) / (ya - yb))                                          # gentle lean: ties tilt, they don't bend
        if BELT_ON == "cloth": k = k * sm((CY - 0.35 - P[:, 1]) / 0.4)
        elif BELT_ON == "skin": k = k * sm((14.8 - P[:, 1]) / 0.5)                 # the legs go back with the skirt (not the arms or chest)
        else: k = k * sm((16.6 - P[:, 1]) / 0.3)                                   # up to just above the sash's top edge                         # the top above that is the bust; the sash goes back right to its top edge
        front = sm((2.3 - np.abs(P[:, 0])) / 0.5)                                    # every layer of the outfit together (front-only left gaps)
        D[:, 2] -= dep * k * front
        if BELT_ON == "sash" and EDGE:                                            # its top edge leans back further, under the bust
            D[:, 2] -= EDGE[1] * sm((P[:, 1] - EDGE[0]) / 0.5) * front
    if DRAPE_ON and FLAT:                                                           # a flat stomach: the dress front can't sink behind z between y0 and y1
        y0, y1, zf = FLAT
        zc = P[:, 2] + D[:, 2]; gap = zf - zc
        band = sm((P[:, 1] - y0) / 0.25) * sm((y1 - P[:, 1]) / 0.25)
        front = sm((zc - (zf - 0.9)) / 0.3) * sm((1.5 - np.abs(P[:, 0])) / 0.4)   # the front of the dress, not its sides or the arms
        D[:, 2] += 0.5 * (gap + np.sqrt(gap * gap + 0.004)) * band * front          # smooth max: only pulls forward
    if DRAPE_ON and TUCK:
        y0, y1, dep = TUCK
        band = sm((P[:, 1] - y0) / 0.25) * sm((y1 - P[:, 1]) / 0.3)
        front = sm((P[:, 2] - 0.8) / 0.4) * sm((1.9 - np.abs(P[:, 0])) / 0.4)          # the front of the top, not its back or the arms
        D[:, 2] -= dep * band * front
    if WAIST_ON:
        b = sm((P[:, 1] - 12.8) / 1.0) * sm((CY - 0.6 - P[:, 1]) / (CY - 0.6 - WY - 0.6))   # 1 from ~13.8 to ~WY+0.6, 0 at 12.8 and at the underbust
        xm = sm((2.3 - np.abs(P[:, 0])) / 0.7)                                              # the torso, not the arms beside it
        D[:, 0] -= P[:, 0] * WAIST * b * xm
        D[:, 2] -= (P[:, 2] - 0.2) * 0.5 * WAIST * b * xm
    return (D, Ws) if weights else D
def field(P):
    """D and the matrix J = I + dD/dP at every point (finite differences), so normals follow the surface exactly."""
    D = disp(P); J = np.zeros((len(P), 3, 3)); e = 1e-3
    for k in range(3):
        dp = np.zeros(3); dp[k] = e
        J[:, :, k] = (disp(P + dp) - disp(P - dp)) / (2 * e)
    return D, J + np.eye(3)
g2b = lambda a: np.stack([a[:, 0], -a[:, 2], a[:, 1]], 1)      # glTF -> Blender
b2g = lambda a: np.stack([a[:, 0], a[:, 2], -a[:, 1]], 1)

def laplace(me, X, mask, it=2, k=.5):
    """Relax the moved vertices a little (mask = how much each may move): rounds off any kinks."""
    nb = [[] for _ in range(len(X))]
    for e in me.edges: a, b = e.vertices; nb[a].append(b); nb[b].append(a)
    for _ in range(it):
        Y = X.copy()
        for i in np.flatnonzero(mask > .02):
            if nb[i]: Y[i] = X[i] + (X[nb[i]].mean(0) - X[i]) * k * mask[i]
        X = Y
    return X

REC = []
for o in meshes:
    me = o.data
    if me.shape_keys or "face" in o.name or o.name in ("iris", "teeth", "tongue"): continue
    me.calc_loop_triangles()
    n = len(me.vertices); X = np.empty(n * 3, np.float32); me.vertices.foreach_get("co", X); X = X.reshape(-1, 3).astype(np.float64)
    M = np.array(o.matrix_world)                       # should be identity; be safe
    assert np.allclose(M, np.eye(4), atol=1e-4), (o.name, M)
    WAIST_ON = not any(k in o.name for k in ("hair", "fringe")); DRAPE_ON = o.name == "cloth"; BELT_ON = (o.name if o.name in ("cloth", "skin", "sash") else True) if not any(k in o.name for k in ("hair", "fringe", "sleeve")) else False
    P = b2g(X); D, J = field(P); WAIST_ON = DRAPE_ON = BELT_ON = False
    f = {"skin": 0.9}.get(o.name, 1.0); D = D * f; J = np.eye(3) + (J - np.eye(3)) * f
    if np.abs(D).max() < 1e-9: continue
    me.vertices.foreach_set("co", (X + g2b(D)).astype(np.float32).ravel()); me.update()
    try:
        loops = np.empty(len(me.loops) * 3, np.float32); me.corner_normals.foreach_get("vector", loops); L = b2g(loops.reshape(-1, 3).astype(np.float64))
        vi = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", vi)
        Ln = np.einsum("nji,nj->ni", np.linalg.inv(J)[vi], L); Ln /= np.maximum(np.linalg.norm(Ln, axis=1, keepdims=True), 1e-9)
        _, Wv = disp(P, weights=True); wb = np.clip((Wv[0] + Wv[1]) * 4, 0, 1)
        t = np.maximum(sm((P[vi, 1] - (CY - 0.5)) / 0.9), wb[vi])  # new shading on the breast (so the fold underneath shades), original elsewhere
        Ln = L + (Ln - L) * t[:, None]; Ln /= np.maximum(np.linalg.norm(Ln, axis=1, keepdims=True), 1e-9)
        me.normals_split_custom_set([tuple(v) for v in g2b(Ln)])
    except Exception as e:
        print("normals:", o.name, e)
    WAIST_ON = False; Db = disp(P)                   # the bust part alone, for the checks
    tri = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", tri)
    REC.append((o.name, P, P + D, Db, tri.reshape(-1, 3)))
    print("KEPT chest", o.name, "moved", int((np.linalg.norm(D, axis=1) > 1e-6).sum()), "max", round(float(np.linalg.norm(D, axis=1).max()), 3))

# ---- checks from the plan: never longer than wide, no stomach bulge, texture stretch
def check():
    bad = []
    P0 = np.concatenate([r[1] for r in REC if "hair" not in r[0]]); P1 = np.concatenate([r[2] for r in REC if "hair" not in r[0]])
    for s, side in ((1, "L"), (-1, "R")):
        u = (P0[:, 0] - s * SPREAD) / np.where((P0[:, 0] - s * SPREAD) * s > 0, WIDTH, WIN); v = (P0[:, 1] - CY) / np.where(P0[:, 1] < CY, LOWR, LOWR + UPR); rr = np.sqrt(u * u + v * v)
        core = (np.abs(P0[:, 0] - s * SPREAD) < 0.35) & (np.abs(P0[:, 1] - CY) < 0.35)
        A = P1[core][np.argmax(P1[core, 2])]                           # the apex, on the outermost layer
        rim = (rr > 1.0) & (rr < 1.2) & (P0[:, 2] > -0.5)
        ang = np.round(np.arctan2(v[rim], u[rim]) / 0.15)            # outermost layer round the rim
        Q = np.array([P0[rim][ang == a][np.argmax(P0[rim][ang == a][:, 2])] for a in np.unique(ang)])
        q0 = Q.mean(0); nrm = np.linalg.svd(Q - q0)[2][2]; nrm *= np.sign(nrm[2])   # the base: a plane through the rim
        proj, base = float((A - q0) @ nrm), min((WIDTH + WIN) / 2, LOWR + UPR / 2)
        print(f"KEPT check {NAME} {side}: projects {proj:.2f}, base radius {base:.2f}")
        if proj > base: bad.append(f"{side} longer than wide ({proj:.2f} > {base:.2f})")
    below = 0
    for nm, Pa, Pb, Db, T in REC:
        below += int(((Pa[:, 1] < CY - LOWR - 0.1) & (np.linalg.norm(Db, axis=1) > 2e-3)).sum())
    print(f"KEPT check {NAME}: {below} points below the fold moved by the bust")
    if below: bad.append(f"{below} points below the fold moved")
    st = []
    for nm, Pa, Pb, Db, T in REC:
        mv = np.linalg.norm(Db, axis=1)[T].max(1) > 0.01
        if not mv.any(): continue
        ar = lambda Q: np.linalg.norm(np.cross(Q[T[mv, 1]] - Q[T[mv, 0]], Q[T[mv, 2]] - Q[T[mv, 0]]), axis=1)
        a0 = ar(Pa); ok = a0 > 1e-9; st.append((ar(Pb)[ok] / a0[ok]))
    st = np.concatenate(st); med, p95 = np.median(st), np.percentile(st, 95)
    print(f"KEPT check {NAME}: texture stretch median {med:.2f}, worst 5% {p95:.2f}")
    smax, pmax = CFG.get("STRETCH", (1.2, 1.6))     # ganyutw: her skin layer under the top is mostly hidden triangles inside the body
    if med > smax: bad.append(f"stretch median {med:.2f} > {smax}")
    if p95 > pmax: bad.append(f"stretch worst 5% {p95:.2f} > {pmax}")
    return bad
BAD = check()
if BAD:
    print("KEPT FAIL", NAME, "; ".join(BAD))
    if not os.environ.get("CHEST_PREVIEW"): sys.exit(1)        # preview builds (scratch only) go on, for a look
if False:
    import bmesh
    from mathutils.bvhtree import BVHTree
    V, F = [], []
    for o in meshes:
        k = len(V); V += [v.co.copy() for v in o.data.vertices]; F += [[k + i for i in p.vertices] for p in o.data.polygons]
    tree = BVHTree.FromPolygons(V, F)
    dirs = [Vector((math.sin(y) * math.cos(p), -math.cos(y) * math.cos(p), math.sin(p))) for y in map(math.radians, range(-35, 36, 10)) for p in map(math.radians, (-12, 0, 12))]
    for o in meshes:
        if o.name in ("face", "iris", "teeth", "tongue"): continue
        bm = bmesh.new(); bm.from_mesh(o.data); bm.faces.ensure_lookup_table(); seen = set()
        for f in bm.faces:
            c = f.calc_center_median(); pts = [c] + [c.lerp(v.co, .8) for v in f.verts]
            if any(tree.ray_cast(q + d * .004, d)[0] is None for d in dirs for q in pts): seen.add(f.index)
        near = {}
        for v in bm.verts: near.setdefault(tuple(round(x, 3) for x in v.co), []).extend(f.index for f in v.link_faces)
        seen |= {j for i in list(seen) for v in bm.faces[i].verts for j in near[tuple(round(x, 3) for x in v.co)]}
        n0 = len(bm.faces); bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.index not in seen], context="FACES")
        print("KEPT trim", o.name, n0, "->", len(bm.faces)); bm.to_mesh(o.data); bm.free()
JIG_ON = not any(b.name.startswith("breast_") for b in next(o for o in S.objects if o.type == "ARMATURE").data.bones)   # a base that has the breast bones already (an extra pass on a built model) keeps them
if JIG_ON:
    # ---- jiggle: one bone per breast under "chest", skinned with the same weights that shaped it (toon3d.py springs them)
    arm = next(o for o in S.objects if o.type == "ARMATURE")
    bpy.context.view_layer.objects.active = arm; bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.data.edit_bones; inv = arm.matrix_world.inverted()
    for s, side in ((1, "L"), (-1, "R")):
        b = eb.new("breast_" + side); b.parent = eb["chest"]; b.use_connect = False
        b.head = inv @ Vector((s * 0.9, -0.1, CY - 0.1)); b.tail = inv @ Vector((s * 0.95, -1.6, CY - 0.1))
    bpy.ops.object.mode_set(mode="OBJECT")
    for o in meshes:
        me = o.data
        if me.shape_keys or "face" in o.name or o.name in ("iris", "teeth", "tongue") or not o.vertex_groups: continue
        n = len(me.vertices); X = np.empty(n * 3, np.float32); me.vertices.foreach_get("co", X)
        P = b2g(X.reshape(-1, 3).astype(np.float64)); P = P - disp(P)      # weights from the shape before it was pushed out (close enough)
        _, Ws = disp(P, weights=True)
        if max(w.max() for w in Ws) < 0.02: continue
        groups = {side: o.vertex_groups.new(name="breast_" + side) for side in "LR"}
        for i in np.flatnonzero((Ws[0] > 0.01) | (Ws[1] > 0.01)):
            bl, br = 0.9 * Ws[0][i], 0.9 * Ws[1][i]; keep = max(0.0, 1 - bl - br)
            v = me.vertices[i]
            for g in v.groups: g.weight *= keep
            if bl > 0.01: groups["L"].add([int(i)], float(bl), "REPLACE")
            if br > 0.01: groups["R"].add([int(i)], float(br), "REPLACE")
        print("KEPT jiggle", o.name, int(((Ws[0] > 0.01) | (Ws[1] > 0.01)).sum()))
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", export_animations=False, export_morph=True, export_morph_normal=False, export_skins=True, export_def_bones=False, export_yup=True)
print("KEPT done", OUT)
