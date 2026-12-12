"""Procedural coconut palm (Cocos nucifera) generator.

All geometry is generated with numpy and pushed into Blender meshes with
foreach_set, so a full grove (millions of polygons) builds in seconds.

Botanical reference values used for the model:
  * trunk 14-26 m tall, ~30 cm diameter, swollen bole, leaf-scar rings every 5-12 cm
  * crown of ~25-35 pinnate fronds, 4-6 m long, ~25 % bare petiole
  * 90-120 leaflets per side, 0.5-1.0 m long, 2.5-4.5 cm wide, V-folded (induplicate)
  * coconut bunches hanging in the leaf axils, 6-15 nuts each
"""

import math
import numpy as np

Z = np.array([0.0, 0.0, 1.0])

# Material slot indices shared by every palm mesh
M_TRUNK, M_FIBER, M_RACHIS, M_LEAF, M_NUT = range(5)
ATTRS = ("rnd", "rnd2", "dry", "age")


def _norm(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def _smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _transport_frames(T):
    """Parallel-transport frames (N, B) along unit tangents T (n,3)."""
    n = len(T)
    N = np.zeros_like(T)
    ref = np.array([0.0, 0.0, 1.0]) if abs(T[0][2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    N[0] = _norm(np.cross(T[0], ref))
    for i in range(1, n):
        v = N[i - 1] - np.dot(N[i - 1], T[i]) * T[i]
        N[i] = v / max(np.linalg.norm(v), 1e-12)
    B = np.cross(T, N)
    return N, B


class MeshBuilder:
    """Accumulates polygons (any vertex count per call) + per-face attributes."""

    def __init__(self):
        self.verts, self.faces, self.totals, self.mats, self.uvs = [], [], [], [], []
        self.attrs = {k: [] for k in ATTRS}
        self.nv = 0

    def add(self, verts, faces, mat, uvs=None, **attrs):
        faces = np.asarray(faces, dtype=np.int64)
        f, k = faces.shape
        self.verts.append(np.asarray(verts, dtype=np.float64).reshape(-1, 3))
        self.faces.append((faces + self.nv).ravel())
        self.totals.append(np.full(f, k, dtype=np.int64))
        self.mats.append(np.full(f, mat, dtype=np.int64))
        if uvs is None:
            uvs = np.zeros((f, k, 2))
        self.uvs.append(np.asarray(uvs, dtype=np.float64).reshape(-1, 2))
        for name in ATTRS:
            v = attrs.get(name, 0.0)
            self.attrs[name].append(np.broadcast_to(np.asarray(v, dtype=np.float64), (f,)).copy())
        self.nv += len(self.verts[-1])

    def merge(self, other):
        for i in range(len(other.verts)):
            self.verts.append(other.verts[i])
            self.faces.append(other.faces[i] + self.nv)
            self.totals.append(other.totals[i])
            self.mats.append(other.mats[i])
            self.uvs.append(other.uvs[i])
            for k in ATTRS:
                self.attrs[k].append(other.attrs[k][i])
            self.nv += len(other.verts[i])

    @property
    def face_count(self):
        return int(sum(len(t) for t in self.totals))

    def build(self, name, materials, smooth=True):
        import bpy

        V = np.concatenate(self.verts).astype(np.float32)
        F = np.concatenate(self.faces).astype(np.int32)
        T = np.concatenate(self.totals).astype(np.int32)
        S = np.zeros_like(T)
        S[1:] = np.cumsum(T)[:-1]
        me = bpy.data.meshes.new(name)
        me.vertices.add(len(V))
        me.vertices.foreach_set("co", V.ravel())
        me.loops.add(len(F))
        me.loops.foreach_set("vertex_index", F)
        me.polygons.add(len(T))
        me.polygons.foreach_set("loop_start", S)
        me.update(calc_edges=True)
        for m in materials:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", np.concatenate(self.mats).astype(np.int32))
        uv = me.uv_layers.new(name="UVMap")
        uv.uv.foreach_set("vector", np.concatenate(self.uvs).astype(np.float32).ravel())
        for k in ATTRS:
            a = me.attributes.new(k, "FLOAT", "FACE")
            a.data.foreach_set("value", np.concatenate(self.attrs[k]).astype(np.float32))
        if smooth:
            me.shade_smooth()
        me.validate(clean_customdata=False)
        return me


# --------------------------------------------------------------------------- tubes
def tube(mb, P, radius, sides, mat, frame=None, uv_scale=1.0, cap=False, rough=None, **attrs):
    """Sweep a circle of per-ring radius along polyline P."""
    n = len(P)
    T = np.zeros_like(P)
    T[1:-1] = P[2:] - P[:-2]
    T[0] = P[1] - P[0]
    T[-1] = P[-1] - P[-2]
    T = _norm(T)
    if frame is None:
        N, B = _transport_frames(T)
    else:
        N, B = frame
    ang = np.linspace(0, 2 * np.pi, sides + 1)  # duplicated seam for clean UVs
    ca, sa = np.cos(ang), np.sin(ang)
    r = np.broadcast_to(np.asarray(radius, dtype=float), (n,))[:, None]
    if rough is not None:
        r = r * rough
    V = P[:, None, :] + r[..., None] * (ca[None, :, None] * N[:, None, :] + sa[None, :, None] * B[:, None, :])
    # arc length along the tube for v, circumference in metres for u
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    rm = float(np.mean(r))
    U = (ang * rm)[None, :] * uv_scale + 0 * s[:, None]
    Vv = s[:, None] * uv_scale + 0 * ang[None, :]
    idx = np.arange(n * (sides + 1)).reshape(n, sides + 1)
    a = idx[:-1, :-1]
    b = idx[1:, :-1]
    c = idx[1:, 1:]
    d = idx[:-1, 1:]
    faces = np.stack([a, d, c, b], axis=-1).reshape(-1, 4)
    uvv = np.stack([U, Vv], axis=-1).reshape(-1, 2)
    uvs = uvv[faces]
    mb.add(V.reshape(-1, 3), faces, mat, uvs, **attrs)
    if cap:
        tip = P[-1] + T[-1] * float(r[-1]) * 0.5
        base = len(V.reshape(-1, 3))
        verts = np.concatenate([V.reshape(-1, 3), tip[None]])
        ring = idx[-1]
        f2 = np.stack([ring[:-1], ring[1:], np.full(sides, base)], axis=-1)
        # Add the cap as its own polygon set referencing the same verts
        mb.add(verts, f2, mat, np.zeros((sides, 3, 2)), **attrs)
    return T


# --------------------------------------------------------------------------- trunk
def make_trunk(rng, base, height, lean, lean_az, curve, r0, sides=22, ds=0.08):
    n = int(height / ds) + 1
    s = np.linspace(0.0, height, n)
    t = s / height
    p = rng.uniform(1.1, 2.2)
    wob_a = rng.uniform(0.015, 0.05)
    wob_f = rng.uniform(0.5, 1.4)
    wob_p = rng.uniform(0, 2 * np.pi)
    # lean that relaxes toward vertical with height (palms curve up toward the light),
    # plus a slight base "kick" typical of coconut trunks growing out of sand
    tilt = lean * (1.0 - curve * t ** p) + wob_a * np.sin(2 * np.pi * wob_f * t + wob_p)
    tilt = tilt + rng.uniform(0.0, 0.12) * np.exp(-s / 1.2)
    az = lean_az + rng.uniform(-0.25, 0.25) * t + 0.06 * np.sin(2 * np.pi * rng.uniform(0.3, 1.0) * t + rng.uniform(0, 6))
    D = np.stack([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)], axis=-1)
    steps = 0.5 * (D[1:] + D[:-1]) * ds
    P = base + np.concatenate([np.zeros((1, 3)), np.cumsum(steps, axis=0)])
    # radius: swollen bole, slow taper, gentle girth undulation from growth seasons
    girth = 1.0 + 0.035 * np.sin(2 * np.pi * (s / rng.uniform(3, 7)) + rng.uniform(0, 6)) + 0.02 * np.sin(2 * np.pi * s / 1.7)
    r = r0 * (1.0 - 0.2 * t) * (1.0 + 0.65 * np.exp(-s / 0.45)) * girth
    return P, D, r


def make_trunk_between(rng, base, top, bow, r0, ds=0.08):
    """Curved trunk from base to top: leans harder at the base and curves up toward
    the crown (typical of coconut palms leaning toward open sky / the sea)."""
    base = np.asarray(base, float)
    top = np.asarray(top, float)
    ax = top - base
    L = np.linalg.norm(ax)
    hd = ax.copy()
    hd[2] = 0
    hl = np.linalg.norm(hd)
    hd = hd / hl if hl > 1e-6 else np.array([1.0, 0, 0])
    tilt = math.atan2(hl, ax[2])
    t0 = min(tilt + bow, math.radians(80))
    t1 = max(tilt - bow * rng.uniform(0.9, 1.4), 0.0)
    a1 = rng.normal(0, 0.12)
    hd1 = np.array([hd[0] * math.cos(a1) - hd[1] * math.sin(a1), hd[0] * math.sin(a1) + hd[1] * math.cos(a1), 0])
    T0 = np.array([math.sin(t0) * hd[0], math.sin(t0) * hd[1], math.cos(t0)])
    T1 = np.array([math.sin(t1) * hd1[0], math.sin(t1) * hd1[1], math.cos(t1)])
    P1 = base + T0 * L * 0.36
    P2 = top - T1 * L * 0.36
    u = np.linspace(0, 1, 600)[:, None]
    B = (1 - u) ** 3 * base + 3 * (1 - u) ** 2 * u * P1 + 3 * (1 - u) * u ** 2 * P2 + u ** 3 * top
    seg = np.linalg.norm(np.diff(B, axis=0), axis=1)
    sarc = np.concatenate([[0], np.cumsum(seg)])
    Ltot = sarc[-1]
    n = int(Ltot / ds) + 1
    s = np.linspace(0, Ltot, n)
    P = np.stack([np.interp(s, sarc, B[:, k]) for k in range(3)], axis=-1)
    # gentle lateral wobble (growth irregularities), zero at both ends
    side = np.cross(hd, [0, 0, 1.0])
    t = s / Ltot
    wob = (rng.uniform(0.05, 0.25) * np.sin(np.pi * t) * np.sin(2 * np.pi * rng.uniform(0.7, 1.6) * t + rng.uniform(0, 6)))
    P = P + wob[:, None] * side[None, :]
    D = np.zeros_like(P)
    D[1:-1] = P[2:] - P[:-2]
    D[0] = P[1] - P[0]
    D[-1] = P[-1] - P[-2]
    D = _norm(D)
    girth = 1.0 + 0.035 * np.sin(2 * np.pi * (s / rng.uniform(3, 7)) + rng.uniform(0, 6)) + 0.02 * np.sin(2 * np.pi * s / 1.7)
    r = r0 * (1.0 - 0.2 * t) * (1.0 + 0.65 * np.exp(-s / 0.45)) * girth
    return P, D, r


# --------------------------------------------------------------------------- frond
def make_frond(mb, rng, B, az, el0, Lf, bend, age, dry, wind, *, open_=1.0, nseg=8,
               density=1.0, lmax=1.12, wmax=0.044, droop=1.3, missing=0.03):
    """One pinnate frond. Angles in radians. `wind` is a 3-vector."""
    ns = 40
    s = np.linspace(0.0, Lf, ns)
    t = s / Lf
    p = rng.uniform(1.5, 2.4)
    el = el0 - bend * t ** p
    el = np.clip(el, -1.50, 1.50)
    wind_h = np.array([wind[0], wind[1], 0.0])
    # lateral sway of the rachis with the wind
    side_dir = np.array([-math.sin(az), math.cos(az), 0.0])
    lat = float(np.dot(wind_h, side_dir)) * 0.35 + rng.normal(0, 0.06)
    azs = az + lat * t ** 2
    D = np.stack([np.cos(el) * np.cos(azs), np.cos(el) * np.sin(azs), np.sin(el)], axis=-1)
    steps = 0.5 * (D[1:] + D[:-1]) * (Lf / (ns - 1))
    P = B + np.concatenate([np.zeros((1, 3)), np.cumsum(steps, axis=0)])
    S = np.stack([-np.sin(azs), np.cos(azs), np.zeros(ns)], axis=-1)
    U = np.cross(D, S)
    roll = rng.normal(0, 0.18) + rng.normal(0, 0.35) * t
    S2 = np.cos(roll)[:, None] * S + np.sin(roll)[:, None] * U
    U2 = -np.sin(roll)[:, None] * S + np.cos(roll)[:, None] * U

    # rachis: thick petiole tapering to a thin tip
    rr = 0.058 * (1 - t) ** 0.85 + 0.0045
    rr = rr * (1 + 0.5 * np.exp(-s / 0.25))
    tube(mb, P, rr, 7, M_RACHIS, frame=(S2, U2), rnd=rng.random(), dry=dry, age=age)

    # ---------------- leaflets (both sides vectorised)
    s0 = rng.uniform(0.19, 0.26) * Lf
    s1 = Lf * 0.985
    N = max(8, int(rng.uniform(92, 118) * density * (Lf / 5.0)))
    spacing = (s1 - s0) / N
    sl = []
    side = []
    for sg in (1.0, -1.0):
        x = np.linspace(s0, s1, N) + (0.5 * spacing if sg < 0 else 0.0)
        x = x + rng.normal(0, 0.18 * spacing, N)
        sl.append(np.clip(x, s0, s1))
        side.append(np.full(N, sg))
    sl = np.concatenate(sl)
    side = np.concatenate(side)
    keep = rng.random(len(sl)) > missing
    # occasional gaps of several leaflets torn away by wind
    for _ in range(rng.poisson(0.6 + 1.5 * age)):
        c = rng.uniform(s0, s1)
        w = rng.uniform(0.05, 0.25)
        sg = rng.choice([-1.0, 1.0])
        keep &= ~((np.abs(sl - c) < w) & (side == sg))
    sl, side = sl[keep], side[keep]
    nl = len(sl)
    if nl == 0:
        return

    def interp(A):
        return np.stack([np.interp(sl, s, A[:, k]) for k in range(3)], axis=-1)

    Pl, Dl, Sl, Ul = interp(P), _norm(interp(D)), _norm(interp(S2)), _norm(interp(U2))
    rrl = np.interp(sl, s, rr)
    tl = (sl - s0) / (s1 - s0)
    prof = np.interp(tl, [0, 0.08, 0.3, 0.55, 0.8, 1.0], [0.42, 0.68, 1.0, 0.94, 0.66, 0.28])
    Ll = lmax * prof * rng.uniform(0.86, 1.1, nl)
    broken = rng.random(nl) < 0.06 + 0.1 * age
    Ll = np.where(broken, Ll * rng.uniform(0.35, 0.75, nl), Ll)
    Wl = wmax * (0.55 + 0.45 * prof) * rng.uniform(0.85, 1.15, nl)

    beta = np.radians(np.interp(tl, [0, 0.5, 1.0], [64, 55, 30])) * (0.35 + 0.65 * open_)
    beta = beta + np.radians(rng.normal(0, 5, nl))
    # wind makes neighbouring leaflets stick together in clumps -> ragged, gappy fronds
    lam = rng.uniform(0.2, 0.42)
    ph = rng.uniform(0, 2 * np.pi, 2)
    clump = np.sin(2 * np.pi * sl / lam + ph[(side > 0).astype(int)])
    beta = beta + np.radians(rng.uniform(5, 12)) * clump * (0.4 + 0.6 * tl)
    g0 = np.radians(np.interp(age, [0, 0.2, 0.45, 1.0], [32, 8, -14, -28]))
    gamma = g0 + np.radians(65) * (1 - open_) + np.radians(rng.normal(0, 9, nl))
    gamma = gamma + np.radians(rng.uniform(6, 16)) * np.sin(2 * np.pi * sl / (lam * 1.7) + ph[0] * 1.3)
    L0 = np.cos(beta)[:, None] * Dl + np.sin(beta)[:, None] * (
        side[:, None] * np.cos(gamma)[:, None] * Sl + np.sin(gamma)[:, None] * Ul)
    L0 = _norm(L0)

    m = nseg
    u = np.linspace(0, 1, m + 1)
    k = droop * (Ll / 0.9) * rng.uniform(0.7, 1.3, nl) * (0.45 + 0.55 * open_)
    wk = rng.uniform(0.15, 0.45, nl)
    d = (L0[:, None, :]
         - (k[:, None] * u[None, :] ** 1.35)[..., None] * Z[None, None, :]
         + (wk[:, None] * u[None, :] ** 1.6)[..., None] * wind[None, None, :])
    d = _norm(d)
    seg = (Ll / m)[:, None, None]
    dm = 0.5 * (d[:, 1:] + d[:, :-1])
    root = Pl + side[:, None] * Sl * rrl[:, None] * 0.8
    C = np.concatenate([root[:, None, :], root[:, None, :] + np.cumsum(dm * seg, axis=1)], axis=1)

    w = Dl[:, None, :] - np.sum(Dl[:, None, :] * d, axis=-1, keepdims=True) * d
    w = _norm(w)
    tw = (np.radians(rng.normal(0, 22, nl)) + side * np.radians(8))[:, None] * u[None, :]
    dxw = np.cross(d, w)
    w = np.cos(tw)[..., None] * w + np.sin(tw)[..., None] * dxw
    n = np.cross(d, w)
    flip = np.sign(np.sum(n[:, :1] * Ul[:, None, :], axis=-1, keepdims=True))
    flip[flip == 0] = 1
    n = n * flip

    shape = (0.35 + 0.65 * np.sin(0.5 * np.pi * np.minimum(u / 0.33, 1.0))) * (1 - u ** 2.3)
    shape = np.maximum(shape, 0.015)
    hw = 0.5 * Wl[:, None] * shape[None, :]
    hw = np.where(broken[:, None], 0.5 * Wl[:, None] * np.maximum(shape, 0.35 * (u > 0.6))[None, :], hw)
    fold = rng.uniform(0.35, 0.6, nl)[:, None]
    left = C + w * hw[..., None]
    mid = C - n * (fold * hw)[..., None]
    right = C - w * hw[..., None]
    V = np.stack([left, mid, right], axis=2)  # (nl, m+1, 3, 3)

    base = (np.arange(nl) * (m + 1) * 3)[:, None]
    j = np.arange(m)[None, :]

    def vid(jj, c):
        return base + jj * 3 + c

    q1 = np.stack([vid(j, 0), vid(j, 1), vid(j + 1, 1), vid(j + 1, 0)], axis=-1)
    q2 = np.stack([vid(j, 1), vid(j, 2), vid(j + 1, 2), vid(j + 1, 1)], axis=-1)
    faces = np.stack([q1, q2], axis=2).reshape(-1, 4)
    uu = np.broadcast_to(u[None, :, None], (nl, m + 1, 3))
    vv = np.broadcast_to(np.array([0.0, 0.5, 1.0])[None, None, :], (nl, m + 1, 3))
    uvv = np.stack([uu, vv], axis=-1).reshape(-1, 2)
    uvs = uvv[faces]
    per_face = 2 * m
    rnd = np.repeat(rng.random(nl), per_face)
    rnd2 = np.repeat(rng.random(nl), per_face)
    mb.add(V.reshape(-1, 3), faces, M_LEAF, uvs, rnd=rnd, rnd2=rnd2, dry=dry, age=age)


# --------------------------------------------------------------------------- coconuts
def _nut_mesh(nu=14, nv=9):
    th = np.linspace(0, np.pi, nv + 1)
    ph = np.linspace(0, 2 * np.pi, nu + 1)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    rr = 1 + 0.06 * np.cos(3 * PH) * np.sin(TH) ** 2  # trigonal ridges of the husk
    X = np.sin(TH) * np.cos(PH) * rr
    Y = np.sin(TH) * np.sin(PH) * rr
    Zz = -np.cos(TH) * 1.12  # elongated, pointing along -z (z+ is the stalk end)
    Zz = Zz - 0.12 * np.sin(TH) ** 2 * np.cos(TH)
    V = np.stack([X, Y, Zz], axis=-1).reshape(-1, 3)
    idx = np.arange((nv + 1) * (nu + 1)).reshape(nv + 1, nu + 1)
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
    F = np.stack([a, b, c, d], axis=-1).reshape(-1, 4)
    return V, F


_NUT_V, _NUT_F = _nut_mesh()


def add_bunch(mb, rng, center, outward, count, ripeness):
    pts = []
    tries = 0
    while len(pts) < count and tries < 400:
        tries += 1
        dvec = _norm(rng.normal(size=3) + outward * 0.9 + np.array([0, 0, -0.6]))
        q = center + dvec * rng.uniform(0.12, 0.34)
        if all(np.linalg.norm(q - o) > 0.22 for o in pts):
            pts.append(q)
    for q in pts:
        axis = _norm(q - center + np.array([0, 0, -0.15]))  # nut tip points away from stalk
        ref = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
        e1 = _norm(np.cross(axis, ref))
        e2 = np.cross(axis, e1)
        sc = rng.uniform(0.11, 0.14)
        Rm = np.stack([e1, e2, -axis], axis=1)  # local z -> -axis (stalk end toward bunch)
        V = (_NUT_V * sc) @ Rm.T + q
        mb.add(V, _NUT_F, M_NUT, None, rnd=rng.random(), rnd2=ripeness, dry=0.0, age=ripeness)


# --------------------------------------------------------------------------- palm
def make_palm(rng, base, top, bow, wind, lod=1.0):
    """Returns (MeshBuilder, info). lod scales leaflet density/segments for far trees."""
    mb = MeshBuilder()
    r0 = rng.uniform(0.14, 0.17)
    P, D, r = make_trunk_between(rng, base, top, bow, r0, ds=0.08 if lod >= 0.8 else 0.25)
    tube(mb, P, r, 22 if lod >= 0.8 else 12, M_TRUNK, rnd=rng.random())
    top = P[-1]
    tdir = D[-1]
    A = _norm(0.45 * tdir + 0.55 * Z)

    # fibrous leaf-base mass around the top of the trunk
    nfb = 24
    sb = np.linspace(-1.05, 0.25, nfb)
    Pf = top[None, :] + sb[:, None] * A[None, :]
    rf = np.interp(sb, [-1.05, -0.8, -0.35, 0.0, 0.25], [r[-1] * 0.98, r[-1] * 1.25, r[-1] * 1.75, r[-1] * 1.6, 0.06])
    tube(mb, Pf, rf, 18, M_FIBER, rnd=rng.random())

    # spear leaf (newest, unopened frond)
    sp = np.linspace(0, 1, 10)
    Psp = top + 0.2 * A + (sp * rng.uniform(1.6, 2.4))[:, None] * _norm(A + rng.normal(0, 0.08, 3))[None, :]
    tube(mb, Psp, 0.055 * (1 - sp) + 0.004, 6, M_RACHIS, rnd=0.5, dry=0.0, age=0.0)

    nfr = int(rng.integers(26, 34))
    az0 = rng.uniform(0, 2 * np.pi)
    golden = np.radians(137.508)
    Lmax = rng.uniform(4.4, 5.6)
    nseg = 8 if lod >= 0.8 else (5 if lod >= 0.4 else 3)
    dens = 1.0 if lod >= 0.8 else 0.7
    for i in range(nfr):
        a = i / (nfr - 1)  # 0 youngest -> 1 oldest
        az = az0 + i * golden + rng.normal(0, 0.12)
        el0 = np.radians(np.interp(a, [0, 0.12, 0.5, 1.0], [72, 55, 22, -22]) + rng.normal(0, 7))
        bend = np.radians(np.interp(a, [0, 0.5, 1.0], [18, 48, 62]) + rng.normal(0, 8))
        Lf = Lmax * np.interp(a, [0, 0.08, 0.2, 1.0], [0.55, 0.8, 1.0, 1.0]) * rng.uniform(0.9, 1.06)
        open_ = float(np.interp(a, [0, 0.07, 0.14], [0.25, 0.7, 1.0]))
        hdir = np.array([math.cos(az), math.sin(az), 0.0])
        Bp = top + A * np.interp(a, [0, 1], [0.15, -0.75]) + hdir * (0.12 + 0.15 * a)
        yellow = max(0.0, (a - 0.8) / 0.2) * rng.uniform(0.3, 0.9) if rng.random() < 0.6 else 0.0
        make_frond(mb, rng, Bp, az, el0, Lf, bend, a, yellow, wind, open_=open_, nseg=nseg,
                   density=dens, missing=0.02 + 0.05 * a)

    # dead fronds hanging against the trunk
    for _ in range(int(rng.integers(0, 3))):
        az = rng.uniform(0, 2 * np.pi)
        hdir = np.array([math.cos(az), math.sin(az), 0.0])
        Bp = top - A * rng.uniform(0.6, 0.9) + hdir * 0.25
        make_frond(mb, rng, Bp, az, np.radians(rng.uniform(-75, -55)), Lmax * rng.uniform(0.8, 1.0),
                   np.radians(rng.uniform(8, 20)), 1.0, 1.0, wind * 0.3, open_=0.55, nseg=max(3, nseg - 2),
                   density=0.6 * dens, droop=1.6, missing=0.25, lmax=0.75)

    # coconut bunches in the leaf axils
    ripe = rng.uniform(0, 1)
    for b in range(int(rng.integers(2, 5))):
        az = az0 + rng.uniform(0, 2 * np.pi)
        hdir = np.array([math.cos(az), math.sin(az), 0.0])
        c = top - A * rng.uniform(0.25, 0.65) + hdir * rng.uniform(0.32, 0.45)
        add_bunch(mb, rng, c, hdir, int(rng.integers(5, 13)), float(np.clip(ripe + rng.normal(0, 0.2), 0, 1)))

    info = dict(top=top, axis=A, trunk=P, radius=r)
    return mb, info
