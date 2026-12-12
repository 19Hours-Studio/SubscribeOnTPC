"""Coconut palm grove under a tropical sky: scene build + render pipeline.

    blender -b --factory-startup --python scene.py -- [--shots 1,2] [--scale 0.25] [--spp 32]

Per shot:
  1. Cycles path-traces the palms (transparent film) + Environment pass (exact sky radiance)
  2. clouds.c ray-marches the cumulus / cirrus layers for the same camera
  3. composite in linear light, lens effects, AgX tone mapping -> PNG/JPEG
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

import materials  # noqa: E402
import palm  # noqa: E402
import sky  # noqa: E402

SUN_ELEV = 56.0
SUN_ROT = 62.0  # sun toward +X/+Y, front-right of the hero camera -> backlit palms
WIND = np.array([-0.28, 0.12, 0.0])
WB = np.ones(3, np.float32)
SENSOR = 34.6  # mm, gives an iPhone-like 26 mm equivalent field of view at 26 mm


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", default="1,2,3,4,5")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--spp", type=int, default=160)
    ap.add_argument("--cloud-spp", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "renders"))
    ap.add_argument("--work", default=os.environ.get("PALM_SKY_WORK", os.path.join(tempfile.gettempdir(), "palm-sky-work")),
                    help="cache for intermediate EXR / cloud buffers / calibration")
    ap.add_argument("--skip-cycles", action="store_true")
    ap.add_argument("--skip-clouds", action="store_true")
    ap.add_argument("--no-compose", action="store_true", help="render the passes only")
    ap.add_argument("--compose-only", action="store_true",
                    help="composite cached passes without building the scene (low memory)")
    ap.add_argument("--no-grove", action="store_true", help="hero trees only (fast previews)")
    ap.add_argument("--save-blend", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--cloud", default="", help="JSON overrides for cloud parameters")
    ap.add_argument("--cloud-map", action="store_true", help="top-down map of the cloud field + shot footprints")
    ap.add_argument("--contact", type=int, default=0, help="N cloud-offset variants over the cached cycles render")
    ap.add_argument("--variants", default="", help="JSON file: list of cloud-param dicts for a contact sheet")
    return ap.parse_args(argv)


A = args()
os.makedirs(A.out, exist_ok=True)
os.makedirs(A.work, exist_ok=True)
CLOUDS_BIN = os.path.join(A.work, "clouds")


def log(*a):
    print("[palm-sky %7.1fs]" % (time.time() - T0), *a, flush=True)


T0 = time.time()


# ============================================================================ cameras
class Shot:
    def __init__(self, sid, name, loc, az, pitch, lens, res, roll=0.0, sun_disc=False, cloud=None):
        self.id, self.name = sid, name
        self.loc = Vector(loc)
        self.az, self.pitch, self.roll = az, pitch, roll
        self.lens, self.res = lens, res
        self.sun_disc = sun_disc
        self.cloud = cloud or {}

    @property
    def forward(self):
        a, p = math.radians(self.az), math.radians(self.pitch)
        return Vector((math.cos(a) * math.cos(p), math.sin(a) * math.cos(p), math.sin(p)))

    def rot_matrix(self):
        f = self.forward
        a = math.radians(self.az)
        # camera up: perpendicular to forward, in the vertical plane of the view azimuth
        right = Vector((math.sin(a), -math.cos(a), 0.0))
        up = right.cross(f).normalized()
        if abs(self.roll) > 1e-6:
            q = Matrix.Rotation(math.radians(self.roll), 3, f)
            right = q @ right
            up = q @ up
        back = -f
        return Matrix((right, up, back)).transposed()  # columns: x(right), y(up), z(back)

    def tan_half(self):
        w, h = self.res
        t = (SENSOR / 2.0) / self.lens
        return (t, t * h / w) if w >= h else (t * w / h, t)

    def ray(self, u, v):
        """u, v in [0,1] from the top-left corner."""
        tx, ty = self.tan_half()
        R = self.rot_matrix()
        d = R @ Vector(((2 * u - 1) * tx, (1 - 2 * v) * ty, -1.0))
        return d.normalized()

    def project(self, p):
        R = self.rot_matrix()
        q = R.transposed() @ (Vector(p) - self.loc)
        if q.z >= -1e-3:
            return None
        tx, ty = self.tan_half()
        x, y = q.x / -q.z / tx, q.y / -q.z / ty
        return (x + 1) / 2, (1 - y) / 2, -q.z


SUN_DIR = sky.sun_vector(SUN_ELEV, SUN_ROT)
SUN_AZ = math.degrees(math.atan2(SUN_DIR.y, SUN_DIR.x))

W0, H0 = 2000, 1500

# Shot 1 - hero: recreates the reference photo (looking up, palms leaning in from lower left)
HERO = Shot(1, "01_hero_palms_sky", (0.0, 0.0, 1.6), 100.0, 47.0, 26.0, (W0, H0), roll=-4.0,
            cloud=dict(offx=-8600.0, offy=-3800.0, coverage=0.5, ci_amount=0.85))

# crown targets for the hero composition: (u, v, distance, lean_deg, lean_az_deg, bow_deg, seed)
HERO_TREES = [
    (0.255, 0.33, 25.0, 30, -5, 9, 11),    # big crown upper left
    (0.415, 0.585, 32.0, 36, 0, 8, 12),    # mid crown
    (0.745, 0.43, 31.0, 44, 20, 16, 13),   # long, strongly curved trunk, crown right
    (0.595, 0.675, 42.0, 40, 10, 10, 14),  # crown with coconuts
    (0.165, 0.77, 44.0, 26, -10, 7, 15),   # smaller crown lower left
    (-0.02, 0.50, 26.0, 18, -20, 6, 16),   # partial crown at the left edge
    (0.16, 0.95, 60.0, 22, 0, 6, 17),      # background crowns along the bottom
    (0.47, 0.93, 75.0, 20, 15, 6, 18),
    (0.53, 0.99, 85.0, 18, 5, 5, 19),
]


def hero_tree_specs():
    specs = []
    for (u, v, d, lean, laz, bow, seed) in HERO_TREES:
        top = HERO.loc + HERO.ray(u, v) * d
        lt, la = math.radians(lean), math.radians(laz)
        chord = Vector((math.sin(lt) * math.cos(la), math.sin(lt) * math.sin(la), math.cos(lt)))
        L = top.z / chord.z
        base = top - chord * L
        specs.append(dict(base=np.array(base), top=np.array(top), bow=math.radians(bow), seed=seed, hero=True))
    return specs


def extra_shots(trees):
    """Cameras for shots 2-5, derived from the grove so each has a strong composition."""
    shots = []
    # 2 - straight up from inside the grove: crowns radiate around the frame
    shots.append(Shot(2, "02_zenith_canopy", (-34.0, 52.0, 1.6), SUN_AZ + 180.0, 89.0, 19.0, (W0, H0), roll=0.0,
                      cloud=dict(offx=1156.0, offy=1254.0, coverage=0.45, ci_amount=0.8)))
    # 3 - telephoto crown portrait with coconuts, side-lit by the sun
    t3 = trees["crown3"]
    tgt = Vector(t3["top"]) + Vector((0, 0, -0.6))
    vaz = math.radians(SUN_AZ + 95.0)
    horiz = Vector((math.cos(vaz), math.sin(vaz), 0.0))
    cam = tgt - horiz * 13.0
    cam.z = 1.6
    d = (tgt - cam).normalized()
    shots.append(Shot(3, "03_crown_closeup", cam, math.degrees(math.atan2(d.y, d.x)),
                      math.degrees(math.asin(d.z)) + 2.0, 72.0, (W0, H0), roll=3.0,
                      cloud=dict(offx=1345.0, offy=115.0, coverage=0.5, ci_amount=0.6)))
    # 4 - into the sun: the sun peeks through a crown
    t4 = trees["sun4"]
    tgt = Vector(t4["top"]) + Vector((0, 0, -0.4))
    dist = (tgt.z - 1.6) / SUN_DIR.z
    cam = tgt - SUN_DIR * dist
    cam += Vector((0.6, -1.2, 0.0))  # sun slightly off the crown centre
    cam.z = 1.6
    shots.append(Shot(4, "04_sunburst_through_fronds", cam, SUN_AZ + 7.0, SUN_ELEV - 4.0, 22.0, (W0, H0), roll=-2.0,
                      sun_disc=True, cloud=dict(offx=-286.0, offy=5194.0, coverage=0.42, ci_amount=0.9)))
    # 5 - portrait, front-lit: palms against the deep blue sky opposite the sun
    shots.append(Shot(5, "05_portrait_grove", (45.0, 15.0, 1.6), SUN_AZ + 157.0, 36.0, 30.0, (1500, 2000),
                      roll=1.5, cloud=dict(offx=-5101.0, offy=-2375.0, coverage=0.58, ci_amount=0.5)))
    return shots


# ============================================================================ grove
def poisson(rng, n_try, rmin, radius, center, existing):
    pts = [np.asarray(p, float) for p in existing]
    out = []
    for _ in range(n_try):
        p = center + rng.uniform(-radius, radius, 2)
        if np.linalg.norm(p - center) > radius:
            continue
        if all(np.linalg.norm(p - q) >= rmin for q in pts):
            pts.append(p)
            out.append(p)
    return out


def seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
    return np.linalg.norm(p - (a + t * ab))


def layout(no_grove=False):
    rng = np.random.default_rng(2026)
    trees = hero_tree_specs()
    named = {}
    # dedicated trees for shots 3 and 4
    t3 = dict(base=np.array([22.0, 30.0, 0.0]), top=np.array([30.0, 33.0, 19.5]), bow=math.radians(8), seed=31, hero=True)
    t4 = dict(base=np.array([-30.0, 26.0, 0.0]), top=np.array([-22.0, 27.0, 20.5]), bow=math.radians(7), seed=41, hero=True)
    trees += [t3, t4]
    named["crown3"], named["sun4"] = t3, t4
    shots = [HERO] + extra_shots(named)
    if no_grove:
        return trees, shots
    # zenith shot: a ring of palms leaning over the camera
    zc = np.array(shots[1].loc[:2])
    for k, ang in enumerate([10, 70, 135, 190, 245, 305]):
        a = math.radians(ang + rng.normal(0, 10))
        rr = rng.uniform(3.5, 6.5)
        b = zc + rr * np.array([math.cos(a), math.sin(a)])
        lean = math.radians(rng.uniform(9, 20))
        # lean outward: crowns ring an open patch of sky above the camera
        laz = a + rng.normal(0, 0.35)
        H = rng.uniform(15, 23)
        base = np.array([b[0], b[1], 0.0])
        top = base + H / math.cos(lean) * np.array([math.sin(lean) * math.cos(laz), math.sin(lean) * math.sin(laz), math.cos(lean)])
        trees.append(dict(base=base, top=top, bow=math.radians(rng.uniform(5, 12)), seed=int(rng.integers(1e6)), hero=False, ring=True))
    # sight lines that random trees must not block: (camera, target, radius)
    clear = [(np.array(s.loc), np.array(t["top"]), 4.5) for s, t in ((shots[2], t3), (shots[3], t4))]
    cams = [np.array(s.loc[:2]) for s in shots]
    existing = [t["base"][:2] for t in trees]
    pts = poisson(rng, 9000, 7.2, 80.0, np.array([0.0, 10.0]), existing + cams)
    tops = [np.asarray(t["top"]) for t in trees]
    for p in pts:
        H = rng.uniform(13.0, 24.0)
        lean = math.radians(rng.uniform(5, 30))
        laz = rng.normal(0, math.radians(35))
        base = np.array([p[0], p[1], 0.0])
        top = base + H / math.cos(lean) * np.array([math.sin(lean) * math.cos(laz), math.sin(lean) * math.sin(laz), math.cos(lean)])
        if min(np.linalg.norm(top - q) for q in tops) < 6.0:
            continue
        if any(seg_dist(top, a, b) < r for a, b, r in clear):
            continue
        if any(np.linalg.norm(base[:2] - c) < 3.0 for c in cams):
            continue
        # keep the hero composition for the hero trees: no foreign crowns in the upper
        # frame and no trunks crossing the frame close to the camera
        pr = HERO.project(top)
        if pr is not None and -0.15 < pr[0] < 1.15 and pr[1] < 0.8 and pr[2] < 90:
            continue
        bad = False
        for f in np.linspace(0.0, 1.0, 12):
            q = HERO.project(base + (top - base) * f)
            if q is not None and -0.05 < q[0] < 1.05 and -0.05 < q[1] < 1.05 and q[2] < 45:
                bad = True
                break
        if bad:
            continue
        tops.append(top)
        trees.append(dict(base=base, top=top, bow=math.radians(rng.uniform(3, 15)), seed=int(rng.integers(1e6)), hero=False))
    return trees, shots


def build_trees(scene, trees, shots, mats):
    coll = bpy.data.collections.new("Palms")
    scene.collection.children.link(coll)
    camp = [np.array(s.loc) for s in shots]
    nf = 0
    for i, t in enumerate(trees):
        dmin = min(np.linalg.norm(np.asarray(t["top"]) - c) for c in camp)
        lod = 1.0 if (t["hero"] or dmin < 50) else (0.5 if dmin < 90 else 0.3)
        rng = np.random.default_rng(t["seed"])
        mb, info = palm.make_palm(rng, t["base"], t["top"], t["bow"], WIND, lod=lod)
        me = mb.build("palm%03d" % i, mats)
        ob = bpy.data.objects.new("palm%03d" % i, me)
        coll.objects.link(ob)
        nf += mb.face_count
    log("built %d palms, %.2fM polygons" % (len(trees), nf / 1e6))
    return coll


def build_ground(scene):
    me = bpy.data.meshes.new("Ground")
    s = 4000.0
    me.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
    from nodes import new_material
    m, nb = new_material("Ground")
    co = nb.node("ShaderNodeTexCoord").outputs["Object"]
    n1 = nb.noise(co, 0.05, 4, 0.6)
    n2 = nb.noise(co, 1.5, 6, 0.6)
    sand = nb.mix(n2, (0.42, 0.36, 0.26), (0.55, 0.48, 0.36))
    grass = nb.mix(n2, (0.05, 0.08, 0.02), (0.10, 0.12, 0.04))
    c = nb.mix(nb.maprange(n1, 0.45, 0.6), sand, grass)
    pr = nb.node("ShaderNodeBsdfPrincipled")
    nb.set(pr.inputs["Base Color"], c)
    pr.inputs["Roughness"].default_value = 0.95
    nb.output(pr.outputs[0])
    me.materials.append(m)
    ob = bpy.data.objects.new("Ground", me)
    scene.collection.objects.link(ob)
    return ob


# ============================================================================ helpers
def read_exr(path):
    import OpenImageIO as oiio
    inp = oiio.ImageInput.open(path)
    out = {}
    sub = 0
    while inp.seek_subimage(sub, 0):  # multi-part EXR: one part per render pass
        spec = inp.spec()
        data = inp.read_image(sub, 0, 0, spec.nchannels, oiio.FLOAT)
        data = np.asarray(data).reshape(spec.height, spec.width, spec.nchannels)
        for i, n in enumerate(spec.channelnames):
            out[n] = data[..., i]
        sub += 1
    inp.close()
    return out


def write_exr(path, rgb):
    import OpenImageIO as oiio
    h, w, c = rgb.shape
    spec = oiio.ImageSpec(w, h, c, oiio.FLOAT)
    out = oiio.ImageOutput.create(path)
    out.open(path, spec)
    out.write_image(np.ascontiguousarray(rgb.astype(np.float32)))
    out.close()


def write_img(path, rgb8):
    import OpenImageIO as oiio
    h, w, c = rgb8.shape
    spec = oiio.ImageSpec(w, h, c, oiio.UINT8)
    if path.endswith(".jpg"):
        spec.attribute("Compression", "jpeg:95")
    out = oiio.ImageOutput.create(path)
    out.open(path, spec)
    out.write_image(np.ascontiguousarray(rgb8))
    out.close()


def read_img(path):
    import OpenImageIO as oiio
    inp = oiio.ImageInput.open(path)
    spec = inp.spec()
    data = np.asarray(inp.read_image(0, 0, 0, spec.nchannels, oiio.FLOAT)).reshape(spec.height, spec.width, spec.nchannels)
    inp.close()
    return data


def set_camera(scene, cam_ob, shot):
    cd = cam_ob.data
    cd.lens = shot.lens
    cd.sensor_fit = "AUTO"
    cd.sensor_width = SENSOR
    cd.clip_start = 0.05
    cd.clip_end = 100000.0
    cam_ob.location = shot.loc
    cam_ob.matrix_world = Matrix.Translation(shot.loc) @ shot.rot_matrix().to_4x4()
    w, h = shot.res
    scene.render.resolution_x = max(16, int(round(w * A.scale)))
    scene.render.resolution_y = max(16, int(round(h * A.scale)))


# ============================================================================ calibration
def calibrate(scene, sun_ob):
    path = os.path.join(A.work, "calib_%g_%g.json" % (SUN_ELEV, SUN_ROT))
    if os.path.exists(path):
        return json.load(open(path))
    r = scene.render
    keep = (r.resolution_x, r.resolution_y, scene.cycles.samples, r.film_transparent, scene.camera,
            r.image_settings.file_format, scene.view_settings.view_transform)
    cd = bpy.data.cameras.new("calib")
    co = bpy.data.objects.new("calib", cd)
    scene.collection.objects.link(co)
    scene.camera = co
    r.film_transparent = False
    r.image_settings.media_type = "IMAGE"
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_depth = "32"
    scene.cycles.use_denoising = False
    hidden = [o for o in scene.objects if o.type == "MESH"]
    for o in hidden:
        o.hide_render = True
    skies = [n for n in scene.world.node_tree.nodes if n.bl_idname == "ShaderNodeTexSky" and n.sun_disc]

    def shoot(name, res, spp):
        r.resolution_x = r.resolution_y = res
        scene.cycles.samples = spp
        r.filepath = os.path.join(A.work, name)
        bpy.ops.render.render(write_still=True)
        ch = read_exr(r.filepath)
        return np.stack([ch["R"], ch["G"], ch["B"]], -1)

    fov = math.radians(2.0)
    cd.sensor_fit = "HORIZONTAL"
    cd.sensor_width = 36
    cd.lens = 18 / math.tan(fov / 2)
    co.location = (0, 0, 500)
    co.rotation_euler = SUN_DIR.to_track_quat("-Z", "Y").to_euler()
    on = shoot("cal_sun_on.exr", 64, 64)
    for n in skies:
        n.sun_disc = False
    off = shoot("cal_sun_off.exr", 64, 64)
    for n in skies:
        n.sun_disc = True
    E_sun = (on - off).sum(axis=(0, 1)) * (fov / 64) ** 2
    # sky irradiance on a horizontal white Lambertian plane, sun lamp off
    me = bpy.data.meshes.new("calplane")
    me.from_pydata([(-1e4, -1e4, 0), (1e4, -1e4, 0), (1e4, 1e4, 0), (-1e4, 1e4, 0)], [], [(0, 1, 2, 3)])
    mat = bpy.data.materials.new("calwhite")
    mat.use_nodes = True
    b = mat.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (1, 1, 1, 1)
    b.inputs["Roughness"].default_value = 1.0
    b.inputs["Specular IOR Level"].default_value = 0.0
    me.materials.append(mat)
    pl = bpy.data.objects.new("calplane", me)
    pl.location = (0, 0, 400)
    scene.collection.objects.link(pl)
    sun_ob.hide_render = True
    co.location = (0, 0, 410)
    co.rotation_euler = (0, 0, 0)
    cd.lens = 50
    L = shoot("cal_plane.exr", 32, 256).mean(axis=(0, 1))
    sun_ob.hide_render = False
    E_sky = L * math.pi
    bpy.data.objects.remove(pl)
    bpy.data.objects.remove(co)
    for o in hidden:
        o.hide_render = False
    (r.resolution_x, r.resolution_y, scene.cycles.samples, r.film_transparent, scene.camera,
     _, scene.view_settings.view_transform) = keep
    scene.cycles.use_denoising = True
    res = dict(E_sun=E_sun.tolist(), E_sky=E_sky.tolist())
    json.dump(res, open(path, "w"))
    return res


# ============================================================================ clouds
def render_clouds(shot, calib, W, H, raw):
    R = shot.rot_matrix()
    tx, ty = shot.tan_half()
    Es = np.array(calib["E_sun"])
    Ek = np.array(calib["E_sky"])
    Lsky = Ek / math.pi
    Lgnd = 0.11 * (Es * SUN_DIR.z + Ek) / math.pi
    c = dict(z0=1150.0, z1=2900.0, coverage=0.5, sigma=0.11, base_scale=1 / 2400.0, det_scale=1 / 300.0,
             cov_scale=1 / 3300.0, warp_scale=1 / 3500.0, warp_amp=1300.0, ero=1.0, offx=0.0, offy=0.0, seed=3.0,
             ms_gain=1.6, amb_gain=1.0, airdist=18000.0, maxdist=30000.0, ms_a=0.5, ms_b=0.5,
             fill=0.72, wmix=0.55, kappa=0.3, sharp=0.4, d2w=0.45, dif=0.8, shear=0.5, billow=0.85,
             ci_z=8200.0, ci_amount=0.7, ci_seed=2.0, ci_angle=math.radians(28), ci_tau=0.25)
    c.update(shot.cloud)
    if A.cloud:
        c.update(json.loads(A.cloud))
    lines = [f"W {W}", f"H {H}", f"spp {A.cloud_spp}",
             "cam %f %f %f" % tuple(shot.loc),
             "cx %f %f %f" % tuple(R.col[0]), "cy %f %f %f" % tuple(R.col[1]), "cz %f %f %f" % tuple(R.col[2]),
             f"tx {tx}", f"ty {ty}",
             "sun %f %f %f" % tuple(SUN_DIR), "Esun %f %f %f" % tuple(Es),
             "Lsky %f %f %f" % tuple(Lsky), "Lgnd %f %f %f" % tuple(Lgnd)]
    lines += [f"{k} {v}" for k, v in c.items()]
    pf = raw + ".txt"
    open(pf, "w").write("\n".join(lines) + "\n")
    t = time.time()
    subprocess.run([CLOUDS_BIN, pf, raw], check=True)
    log("clouds %dx%d in %.1fs" % (W, H, time.time() - t))


def ensure_clouds_bin():
    src = os.path.join(HERE, "clouds.c")
    if not os.path.exists(CLOUDS_BIN) or os.path.getmtime(CLOUDS_BIN) < os.path.getmtime(src):
        subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-fopenmp", src, "-o", CLOUDS_BIN, "-lm"], check=True)


# ============================================================================ post
def gauss_blur(img, sigma):
    if sigma < 0.3:
        return img
    r = int(3 * sigma) + 1
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    out = img
    for ax in (0, 1):
        pad = [(0, 0)] * img.ndim
        pad[ax] = (r, r)
        p = np.pad(out, pad, mode="edge")
        acc = np.zeros_like(out)
        for i, kv in enumerate(k):
            sl = [slice(None)] * img.ndim
            sl[ax] = slice(i, i + out.shape[ax])
            acc += kv * p[tuple(sl)]
        out = acc
    return out


def downsample(img, f):
    h, w = img.shape[:2]
    h2, w2 = h // f, w // f
    return img[:h2 * f, :w2 * f].reshape(h2, f, w2, f, -1).mean(axis=(1, 3))


def upsample(img, shape):
    h, w = shape
    ys = (np.arange(h) + 0.5) * img.shape[0] / h - 0.5
    xs = (np.arange(w) + 0.5) * img.shape[1] / w - 0.5
    y0 = np.clip(np.floor(ys).astype(int), 0, img.shape[0] - 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, img.shape[1] - 1)
    y1 = np.clip(y0 + 1, 0, img.shape[0] - 1)
    x1 = np.clip(x0 + 1, 0, img.shape[1] - 1)
    fy = np.clip(ys - y0, 0, 1)[:, None, None]
    fx = np.clip(xs - x0, 0, 1)[None, :, None]
    a = img[y0][:, x0] * (1 - fx) + img[y0][:, x1] * fx
    b = img[y1][:, x0] * (1 - fx) + img[y1][:, x1] * fx
    return a * (1 - fy) + b * fy


def bloom(img, strength, sun=False):
    """Veiling glare / bloom from very bright pixels (lens + sensor), energy-preserving-ish."""
    h, w = img.shape[:2]
    lum = img.mean(-1, keepdims=True)
    thr = 6.0
    bright = img * np.clip((lum - thr) / (lum + 1e-6), 0, None)
    bright = np.minimum(bright, 4.0e3)  # the sun disc would otherwise dominate everything
    acc = np.zeros_like(img)
    f = 2
    cur = downsample(bright, 2)
    weights = [0.30, 0.25, 0.2, 0.15, 0.1] if not sun else [0.2, 0.2, 0.2, 0.2, 0.2]
    for i, wgt in enumerate(weights):
        bl = gauss_blur(cur, 1.5 * (2 ** 0))
        acc += wgt * upsample(bl, (h, w))
        cur = downsample(cur, 2) if min(cur.shape[:2]) > 16 else cur
        f *= 2
    return img + strength * acc


def fft_conv_same(img, ker):
    """2D convolution (same size) of each channel with a centred kernel via FFT."""
    h, w = img.shape[:2]
    kh, kw = ker.shape
    H2, W2 = h + kh, w + kw
    K = np.fft.rfft2(ker, (H2, W2))
    out = np.empty_like(img)
    for c in range(img.shape[2]):
        F = np.fft.rfft2(img[..., c], (H2, W2))
        r = np.fft.irfft2(F * K, (H2, W2))
        out[..., c] = r[kh // 2:kh // 2 + h, kw // 2:kw // 2 + w]
    return out


def sun_glare(lin, thr=3000.0):
    """Lens glare from the visible part of the sun: halo, veiling glare, diffraction
    spikes and ghost reflections, all scaled by the sun energy that reaches the lens
    (fronds partly covering the disc reduce it)."""
    h, w = lin.shape[:2]
    lum = lin.mean(-1)
    m = lum > thr
    if not m.any():
        return lin
    src = lin * m[..., None]
    E = src.sum(axis=(0, 1))
    ys, xs = np.nonzero(m)
    wts = lum[m]
    cy, cx = (ys * wts).sum() / wts.sum(), (xs * wts).sum() / wts.sum()
    D = math.hypot(w, h)
    R = int(0.42 * D) | 1
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
    r = np.sqrt(xx ** 2 + yy ** 2) + 1e-3

    def g(s):
        k = np.exp(-0.5 * (r / s) ** 2)
        return k / k.sum()

    ker = 0.010 * g(0.004 * D) + 0.006 * g(0.025 * D) + 0.012 * g(0.12 * D)
    # faint 1/r^2 veiling glare tail
    tail = 1.0 / (1.0 + (r / (0.01 * D)) ** 2)
    ker += 0.010 * tail / tail.sum()
    # diffraction / internal-reflection spikes
    ang = np.arctan2(yy, xx)
    sp = np.zeros_like(r)
    for k in range(6):
        a = math.radians(17 + 60 * k)
        dth = np.abs(np.angle(np.exp(1j * (ang - a))))
        sp += np.exp(-0.5 * (dth * r / 1.2) ** 2) * np.exp(-r / (0.06 * D))
    ker += 0.0025 * sp / sp.sum()
    # stamp at the sun (the visible disc is tiny compared with the kernel)
    glare = np.zeros_like(lin)
    y0, x0 = int(round(cy)), int(round(cx))
    ya, yb = max(0, y0 - R), min(h, y0 + R + 1)
    xa, xb = max(0, x0 - R), min(w, x0 + R + 1)
    kk = ker[ya - (y0 - R):yb - (y0 - R), xa - (x0 - R):xb - (x0 - R)]
    glare[ya:yb, xa:xb] = kk[..., None] * E[None, None, :]
    # ghost reflections on the line through the optical centre
    gc = np.array([w / 2.0, h / 2.0])
    sun = np.array([cx, cy])
    yy2, xx2 = np.mgrid[0:h, 0:w].astype(np.float32)
    for t, rad, tint, wgt in ((1.35, 0.010, (0.55, 1.0, 0.65), 2.0e-6), (1.7, 0.022, (0.7, 0.8, 1.0), 1.4e-6),
                              (2.25, 0.008, (1.0, 0.7, 0.5), 2.5e-6), (2.6, 0.035, (0.6, 1.0, 0.8), 0.8e-6)):
        p = sun + (gc - sun) * t
        d = np.sqrt((xx2 - p[0]) ** 2 + (yy2 - p[1]) ** 2) / (rad * D)
        disk = np.clip(1.2 - d, 0, 1) ** 1.5
        glare += disk[..., None] * (wgt * E * np.array(tint))[None, None, :]
    out = lin.copy()
    out[m] = np.minimum(out[m], thr * 40)
    return out + glare


def lens_fx(img, chroma=0.6, vignette=0.32):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    rn = np.sqrt(((xx - cx) / (0.5 * math.hypot(w, h))) ** 2 + ((yy - cy) / (0.5 * math.hypot(w, h))) ** 2)
    out = img.copy()
    # lateral chromatic aberration: red slightly magnified, blue slightly shrunk
    s = chroma / max(w, h)
    for ch, k in ((0, 1.0 + s), (2, 1.0 - s)):
        sx = cx + (xx - cx) / k
        sy = cy + (yy - cy) / k
        x0 = np.clip(np.floor(sx).astype(int), 0, w - 2)
        y0 = np.clip(np.floor(sy).astype(int), 0, h - 2)
        fx, fy = np.clip(sx - x0, 0, 1), np.clip(sy - y0, 0, 1)
        c = img[..., ch]
        out[..., ch] = (c[y0, x0] * (1 - fx) * (1 - fy) + c[y0, x0 + 1] * fx * (1 - fy)
                        + c[y0 + 1, x0] * (1 - fx) * fy + c[y0 + 1, x0 + 1] * fx * fy)
    # natural vignetting (cos^4-like falloff of a wide lens)
    v = 1.0 - vignette * rn ** 2.2
    return out * v[..., None]


def tonemap(scene, lin, path_png):
    tmp = path_png + ".lin.exr"
    write_exr(tmp, lin)
    img = bpy.data.images.load(tmp)
    img.colorspace_settings.name = "Linear Rec.709"
    s = scene.render.image_settings
    s.media_type = "IMAGE"
    s.file_format = "PNG"
    s.color_mode = "RGB"
    s.color_depth = "16"
    img.save_render(path_png, scene=scene)
    bpy.data.images.remove(img)
    os.remove(tmp)


def finish(png16, jpg_path, grain=0.012, sharpen=0.35, seed=0):
    img = read_img(png16)[..., :3]
    # mild unsharp mask (phone-camera style) and luminance grain
    bl = gauss_blur(img, 1.2)
    img = img + sharpen * (img - bl)
    rng = np.random.default_rng(seed)
    n = rng.normal(0, 1, img.shape[:2]).astype(np.float32)
    n = gauss_blur(n[..., None], 0.6)[..., 0] * 1.6
    lum = img.mean(-1)
    img = img + (grain * n * (0.35 + 0.65 * np.sqrt(np.clip(1 - lum, 0, 1))))[..., None]
    out = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    write_img(jpg_path, out)


# ============================================================================ main
def setup_render(scene):
    r = scene.render
    r.engine = "CYCLES"
    c = scene.cycles
    c.device = "CPU"
    c.samples = A.spp
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.012
    c.use_denoising = True
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    c.denoising_prefilter = "ACCURATE"
    c.max_bounces = 10
    c.diffuse_bounces = 3
    c.glossy_bounces = 3
    c.transmission_bounces = 8
    c.transparent_max_bounces = 8
    c.volume_bounces = 0
    c.sample_clamp_indirect = 8.0
    c.caustics_reflective = False
    c.caustics_refractive = False
    c.pixel_filter_type = "BLACKMAN_HARRIS"
    c.filter_width = 1.5
    r.film_transparent = True
    r.use_persistent_data = True
    vl = scene.view_layers[0]
    vl.use_pass_environment = True
    vl.use_pass_normal = True
    aov = vl.aovs.add()
    aov.name = "wire"
    aov.type = "VALUE"
    vs = scene.view_settings
    vs.view_transform = "AgX"
    vs.look = "AgX - Medium High Contrast"
    vs.exposure = -4.3
    vs.gamma = 1.0


def cloud_map(calib, shots):
    """Render the cloud field from 30 km above and draw where each shot looks."""
    N = 1000
    shot = Shot(0, "map", (0.0, 0.0, 30000.0), 90.0, -90.0, 24.7, (N, N), cloud={"ci_amount": 0.0})
    raw = os.path.join(A.work, "cloudmap.raw")
    keep = A.cloud_spp
    A.cloud_spp = 1
    render_clouds(shot, calib, N, N, raw)
    A.cloud_spp = keep
    cl = np.fromfile(raw, dtype=np.float32).reshape(N, N, 5)
    img = np.repeat((1 - cl[..., 3:4]) * 0.85, 3, -1)
    tx, _ = shot.tan_half()
    zc = 1700.0
    span = (30000 - zc) * tx

    def px(x, y):
        return int((x / span + 1) / 2 * N), int((1 - y / span) / 2 * N)

    cols = [(1, 0, 0), (0, 1, 0), (0.2, 0.4, 1), (1, 1, 0), (1, 0, 1)]
    for k in range(-20, 21, 5):  # 5 km grid
        a = px(k * 1000, 0)[0]
        if 0 <= a < N:
            img[:, a] = img[:, a] * 0.5 + 0.25
            img[a, :] = img[a, :] * 0.5 + 0.25
    for i, s in enumerate(shots):
        for u in np.linspace(0, 1, 60):
            for v in (0.0, 0.5, 1.0):
                for (uu, vv) in ((u, v), (v, u)):
                    d = s.ray(uu, vv)
                    if d.z <= 0.05:
                        continue
                    t = (zc - s.loc.z) / d.z
                    x, y = px(s.loc.x + d.x * t, s.loc.y + d.y * t)
                    if 0 <= x < N and 0 <= y < N:
                        img[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = cols[i % 5]
        d = s.ray(0.15, 0.15)  # mark the top-left area
        t = (zc - s.loc.z) / d.z
        x, y = px(s.loc.x + d.x * t, s.loc.y + d.y * t)
        img[max(0, y - 6):y + 7, max(0, x - 6):x + 7] = cols[i % 5]
    sx, sy = px(SUN_DIR.x * 20000, SUN_DIR.y * 20000)
    write_img(os.path.join(A.work, "cloudmap.png"), (np.clip(img, 0, 1) * 255).astype(np.uint8))
    log("cloud map written; sun marker toward pixel", sx, sy)


def main():
    ensure_clouds_bin()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    setup_render(scene)
    sky.setup_world(scene, SUN_ELEV, SUN_ROT, aerosol=0.8)
    calib0 = {"E_sun": [1, 1, 1]}
    sun_ob = sky.add_sun(scene, SUN_DIR, calib0["E_sun"])
    calib = calibrate(scene, sun_ob)
    Es = np.array(calib["E_sun"])
    sun_ob.data.energy = float(Es.max())
    sun_ob.data.color = tuple(Es / Es.max())
    log("calibration: E_sun", np.round(Es, 2), "E_sky", np.round(calib["E_sky"], 2))
    # camera white balance: neutralise the daylight illuminant on a horizontal surface
    global WB
    illum = Es * SUN_DIR.z + np.array(calib["E_sky"])
    WB = (illum[1] / illum).astype(np.float32)
    log("white balance gains", np.round(WB, 3))

    trees, shots = layout(no_grove=A.no_grove)
    if A.cloud_map:
        cloud_map(calib, shots)
        return
    if not A.compose_only:
        mats = materials.palm_materials()
        build_trees(scene, trees, shots, mats)
        build_ground(scene)
    cd = bpy.data.cameras.new("Camera")
    cam = bpy.data.objects.new("Camera", cd)
    scene.collection.objects.link(cam)
    scene.camera = cam
    if A.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=A.save_blend, compress=True)

    want = [int(s) for s in A.shots.split(",") if s]
    for shot in shots:
        if shot.id not in want:
            continue
        set_camera(scene, cam, shot)
        W, H = scene.render.resolution_x, scene.render.resolution_y
        base = os.path.join(A.work, shot.name + A.tag)
        exr = base + "_cycles.exr"
        raw = base + "_clouds.raw"
        if A.compose_only:
            compose(scene, shot, exr, raw, W, H)
            continue
        if not A.skip_cycles or not os.path.exists(exr):
            scene.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
            scene.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
            scene.render.image_settings.color_depth = "32"
            scene.render.image_settings.exr_codec = "ZIP"
            scene.render.filepath = exr
            t = time.time()
            bpy.ops.render.render(write_still=True)
            log("shot %d cycles %dx%d in %.1fs" % (shot.id, W, H, time.time() - t))
        if A.contact or A.variants:
            contact_sheet(scene, shot, calib, exr, W, H)
            continue
        if not A.skip_clouds or not os.path.exists(raw):
            render_clouds(shot, calib, W, H, raw)
        if not A.no_compose:
            compose(scene, shot, exr, raw, W, H)


def contact_sheet(scene, shot, calib, exr, W, H):
    ch = read_exr(exr)
    rgba = chan(ch, "Combined", "RGBA")
    env = chan(ch, "Environment", "RGB")
    rng = np.random.default_rng(len(shot.name) + A.contact)
    base_cloud = dict(shot.cloud)
    tiles = []
    variants = json.load(open(A.variants)) if A.variants else None
    n = len(variants) if variants else A.contact
    for i in range(n):
        off = dict(offx=float(rng.uniform(-9000, 9000)), offy=float(rng.uniform(-9000, 9000)))
        if i == 0:
            off = dict(offx=base_cloud.get("offx", 0.0), offy=base_cloud.get("offy", 0.0))
        if variants:
            off = variants[i]
        shot.cloud = dict(base_cloud, **off)
        raw = os.path.join(A.work, "contact.raw")
        render_clouds(shot, calib, W, H, raw)
        cl = np.fromfile(raw, dtype=np.float32).reshape(H, W, 5)
        a = rgba[..., 3:4]
        lin = (rgba[..., :3] + env * cl[..., 3:4] + env * cl[..., 4:5] + (1 - a) * cl[..., :3]) * WB
        png = os.path.join(A.work, "contact_%02d.png" % i)
        tonemap(scene, lin, png)
        tiles.append(read_img(png)[..., :3])
        log("contact %d: %s" % (i, json.dumps(off)))
    shot.cloud = base_cloud
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.ones((rows * (H + 4), cols * (W + 4), 3), np.float32)
    for i, t in enumerate(tiles):
        r_, c_ = divmod(i, cols)
        sheet[r_ * (H + 4):r_ * (H + 4) + H, c_ * (W + 4):c_ * (W + 4) + W] = t
    write_img(os.path.join(A.work, "contact_%s.jpg" % shot.name), (np.clip(sheet, 0, 1) * 255).astype(np.uint8))


def chan(ch, layer, comps):
    for pre in ("ViewLayer.%s." % layer, "%s." % layer):
        if pre + comps[0] in ch:
            return np.stack([ch[pre + c] for c in comps], -1)
    raise KeyError("%s not in %s" % (layer, sorted(ch)[:20]))


def compose(scene, shot, exr, raw, W, H):
    ch = read_exr(exr)
    log("EXR channels:", sorted(ch)[:40])
    rgba = chan(ch, "Combined", "RGBA")
    env = chan(ch, "Environment", "RGB")
    cl = np.fromfile(raw, dtype=np.float32).reshape(H, W, 5)
    Lc, T, Aw = cl[..., :3], cl[..., 3:4], cl[..., 4:5]
    alpha = rgba[..., 3:4]
    palms = rgba[..., :3]
    # env is already weighted by sky coverage of each pixel; cloud light needs that weight too
    sky_lin = env * T + env * Aw + (1.0 - alpha) * Lc
    lin = (palms + sky_lin) * WB
    lin = sun_glare(lin)
    lin = bloom(lin, 0.02)
    lin = lens_fx(lin)
    png = os.path.join(A.work, shot.name + A.tag + ".png")
    tonemap(scene, lin, png)
    jpg = os.path.join(A.out, shot.name + A.tag + ".jpg")
    finish(png, jpg, seed=shot.id)
    log("wrote", jpg)
    if shot.id == 1:
        passes(scene, shot, ch, alpha, png)


def passes(scene, shot, ch, alpha, png):
    """Breakdown images like the references: camera-space normals and a wireframe overlay."""
    a = np.clip(alpha, 1e-4, 1)
    n = chan(ch, "Normal", "XYZ") / a
    R = np.array(shot.rot_matrix())
    nc = n @ R  # world -> camera space (R orthonormal, columns = camera axes)
    nc = nc / np.maximum(np.linalg.norm(nc, axis=-1, keepdims=True), 1e-6)
    col = nc * 0.5 + 0.5
    bgc = np.array([0.5, 0.5, 1.0])
    img = col * alpha + bgc * (1 - alpha)
    write_img(os.path.join(A.out, shot.name + A.tag + "_normals.jpg"), (np.clip(img, 0, 1) * 255 + .5).astype(np.uint8))
    wire = None
    for k in ch:
        if k.lower().startswith(("viewlayer.wire", "wire")):
            wire = ch[k][..., None]
            break
    beauty = read_img(png)[..., :3]
    if wire is not None:
        wv = np.clip(wire, 0, 1)
        lc = np.array([0.82, 0.97, 0.95])
        img = beauty * (1 - 0.65 * wv) + lc * 0.65 * wv
        write_img(os.path.join(A.out, shot.name + A.tag + "_wireframe.jpg"), (np.clip(img, 0, 1) * 255 + .5).astype(np.uint8))


main()
log("done")
