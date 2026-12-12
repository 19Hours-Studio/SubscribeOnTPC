"""Physical sky, calibrated sun and volumetric clouds."""

import math
import bpy
import numpy as np
from mathutils import Vector
from nodes import NB, new_material


def sun_vector(elev_deg, rot_deg):
    """Direction *toward* the sun, matching Blender's sky texture convention (verified by render)."""
    e, r = math.radians(elev_deg), math.radians(rot_deg)
    return Vector((math.sin(r) * math.cos(e), math.cos(r) * math.cos(e), math.sin(e)))


def setup_world(scene, elev, rot, aerosol=1.0, air=1.0, ozone=1.0):
    w = bpy.data.worlds.new("Sky")
    scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    nb = NB(nt)

    def sky(disc):
        s = nb.node("ShaderNodeTexSky", sky_type="MULTIPLE_SCATTERING", sun_disc=disc)
        s.sun_elevation = math.radians(elev)
        s.sun_rotation = math.radians(rot)
        s.aerosol_density = aerosol
        s.air_density = air
        s.ozone_density = ozone
        s.altitude = 10.0
        return s.outputs[0]

    lp = nb.node("ShaderNodeLightPath")
    # Lighting comes from the sky dome without the sun disc (the disc is replaced by an
    # importance-sampled sun lamp of identical irradiance); camera rays see the real disc.
    col = nb.mix(lp.outputs["Is Camera Ray"], sky(False), sky(True))
    bg = nb.node("ShaderNodeBackground")
    nb.set(bg.inputs[0], col)
    out = nb.node("ShaderNodeOutputWorld")
    nb.links.new(bg.outputs[0], out.inputs["Surface"])
    w.cycles.sampling_method = "MANUAL"
    w.cycles.sample_map_resolution = 2048
    return w


def add_sun(scene, sun_dir, irradiance_rgb):
    E = np.asarray(irradiance_rgb, float)
    strength = float(E.max())
    lamp = bpy.data.lights.new("Sun", "SUN")
    lamp.energy = strength
    lamp.color = tuple(E / strength)
    lamp.angle = math.radians(0.545)
    ob = bpy.data.objects.new("Sun", lamp)
    scene.collection.objects.link(ob)
    ob.rotation_euler = sun_dir.to_track_quat("Z", "Y").to_euler()
    return ob


def _box(name, x0, x1, y0, y1, z0, z1):
    me = bpy.data.meshes.new(name)
    v = [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
    f = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    me.from_pydata(v, [], f)
    return me


def cumulus_material(z0, z1, coverage=0.5, density=0.02, seed=0.0, scale=1.0, offset=(0, 0),
                     phase="MIE", detail=1.0):
    """Cumulus field: 2D coverage map x height gradient x 3D billows, eroded at the edges.

    Standard 'remap' formulation used in production cloud renderers: billow noise is
    thresholded by local coverage, so clear sky is exactly empty (cheap to trace).
    """
    m, nb = new_material("Cumulus")
    P = nb.node("ShaderNodeTexCoord").outputs["Object"]
    P = nb.vmath("ADD", P, (offset[0] + seed * 7919.0, offset[1] + seed * 3571.0, 0.0))
    P = nb.vmath("SCALE", P, scale=1.0 / scale)
    x, y, z = nb.separate(P)
    # domain warp for natural, sheared shapes (1 octave per channel)
    warp = nb.noise(P, 1.0 / 2600.0, 0, 0.5, out="Color")
    warp = nb.vmath("SUBTRACT", warp, (0.5, 0.5, 0.5))
    Q = nb.vmath("ADD", P, nb.vmath("MULTIPLY", warp, (1100.0, 1100.0, 260.0)))
    qx, qy, qz = nb.separate(Q)
    h = nb.maprange(z, z0, z1, 0.0, 1.0, clamp=True)
    # coverage (2D, large scale)
    cov_n = nb.noise(nb.combine(qx, qy, 0.0), 1.0 / 2300.0, 3, 0.55, dims="2D")
    lo = 0.60 - 0.20 * coverage
    cov = nb.maprange(cov_n, lo, lo + 0.17, 0.0, 1.0, "SMOOTHSTEP")
    # height gradient: flat base, rounded top whose height follows coverage
    top = nb.math("MULTIPLY_ADD", cov, 0.75, 0.25)
    hg = nb.math("MULTIPLY", nb.maprange(h, 0.0, 0.06, 0.0, 1.0, "SMOOTHSTEP"),
                 nb.maprange(h, top, nb.math("MULTIPLY", top, 0.5), 0.0, 1.0, "SMOOTHSTEP"))
    c = nb.math("MULTIPLY", cov, hg)
    # billows
    bil = nb.maprange(nb.noise(Q, 1.0 / 430.0, 3 * detail, 0.5), 0.3, 0.7, 0.0, 1.0)
    base = nb.maprange(bil, nb.math("SUBTRACT", 1.0, c), 1.0, 0.0, 1.0)
    # wispy erosion of the edges
    ero = nb.maprange(nb.noise(Q, 1.0 / 105.0, 2 * detail, 0.55), 0.3, 0.7, 0.0, 1.0)
    fin = nb.maprange(base, nb.math("MULTIPLY", ero, 0.42), 1.0, 0.0, 1.0)
    dens = nb.math("MULTIPLY", fin, density)
    vs = nb.node("ShaderNodeVolumeScatter", phase=phase)
    vs.inputs["Color"].default_value = (1, 1, 1, 1)
    if phase == "MIE":
        vs.inputs["Diameter"].default_value = 15.0
    else:
        vs.inputs["Anisotropy"].default_value = 0.75
    nb.set(vs.inputs["Density"], dens)
    nb.output(volume=vs.outputs[0])
    m.cycles.volume_interpolation = "LINEAR"
    return m


def add_cumulus(scene, z0=1100.0, z1=2700.0, extent=16000.0, **kw):
    me = _box("CumulusDomain", -extent, extent, -extent, extent, z0, z1)
    me.materials.append(cumulus_material(z0, z1, **kw))
    ob = bpy.data.objects.new("Cumulus", me)
    scene.collection.objects.link(ob)
    ob.visible_shadow = True
    return ob


def cirrus_material(seed=0.0, amount=0.6):
    m, nb = new_material("Cirrus")
    P = nb.node("ShaderNodeTexCoord").outputs["Object"]
    # rotate/stretch to get streaky fibres
    rot = nb.node("ShaderNodeVectorRotate", rotation_type="Z_AXIS")
    nb.set(rot.inputs["Vector"], P)
    rot.inputs["Angle"].default_value = math.radians(35)
    R = rot.outputs[0]
    rx, ry, _ = nb.separate(R)
    S = nb.combine(nb.math("MULTIPLY", rx, 1 / 9000.0), nb.math("MULTIPLY", ry, 1 / 2200.0), seed)
    big = nb.noise(nb.combine(nb.math("MULTIPLY", rx, 1 / 14000.0), nb.math("MULTIPLY", ry, 1 / 9000.0), seed), 1.0, 3, 0.5)
    fib = nb.noise(S, 1.0, 8, 0.62, 2.2)
    fine = nb.noise(nb.combine(nb.math("MULTIPLY", rx, 1 / 900.0), nb.math("MULTIPLY", ry, 1 / 350.0), seed + 5), 1.0, 6, 0.65, 1.0)
    mask = nb.maprange(nb.math("ADD", fib, nb.math("MULTIPLY", fine, 0.35)), 0.62, 0.95, 0.0, 1.0, "SMOOTHSTEP")
    region = nb.maprange(big, 0.5, 0.62, 0.0, 1.0, "SMOOTHSTEP")
    a = nb.math("MULTIPLY", nb.math("MULTIPLY", mask, region), amount)
    tr = nb.node("ShaderNodeBsdfTransparent")
    tl = nb.node("ShaderNodeBsdfTranslucent")
    df = nb.node("ShaderNodeBsdfDiffuse")
    m1 = nb.node("ShaderNodeMixShader")
    m1.inputs[0].default_value = 0.6
    nb.links.new(df.outputs[0], m1.inputs[1])
    nb.links.new(tl.outputs[0], m1.inputs[2])
    m2 = nb.node("ShaderNodeMixShader")
    nb.set(m2.inputs[0], a)
    nb.links.new(tr.outputs[0], m2.inputs[1])
    nb.links.new(m1.outputs[0], m2.inputs[2])
    nb.output(m2.outputs[0])
    return m


def add_cirrus(scene, z=8500.0, size=60000.0, seed=0.0, amount=0.6):
    me = bpy.data.meshes.new("CirrusPlane")
    s = size
    me.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
    me.materials.append(cirrus_material(seed, amount))
    ob = bpy.data.objects.new("Cirrus", me)
    ob.location = (0, 0, z)
    scene.collection.objects.link(ob)
    ob.visible_shadow = False
    return ob
