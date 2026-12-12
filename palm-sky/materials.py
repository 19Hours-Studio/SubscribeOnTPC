"""Physically based materials for the palms (Cycles)."""

from nodes import new_material


def _wire_aov(nb):
    w = nb.node("ShaderNodeWireframe", use_pixel_size=True)
    w.inputs["Size"].default_value = 1.0
    nb.aov("wire", value=w.outputs[0])


def leaf_material():
    m, nb = new_material("CoconutLeaf")
    uv = nb.node("ShaderNodeUVMap", uv_map="UVMap").outputs[0]
    u, v, _ = nb.separate(uv)
    rnd, rnd2, dry, age = nb.attr("rnd"), nb.attr("rnd2"), nb.attr("dry"), nb.attr("age")

    # healthy green with per-leaflet variation (linear values)
    g = nb.mix(rnd, (0.026, 0.056, 0.009), (0.050, 0.085, 0.014))
    g = nb.mix(nb.math("MULTIPLY", age, 0.5), g, (0.07, 0.095, 0.018))  # older fronds paler
    # midrib: lighter, yellower stripe in the centre of the fold
    mid = nb.maprange(nb.math("ABSOLUTE", nb.math("SUBTRACT", v, 0.5)), 0.0, 0.07, 1.0, 0.0, "SMOOTHSTEP")
    g = nb.mix(nb.math("MULTIPLY", mid, 0.55), g, (0.15, 0.17, 0.04))
    # yellowing of old fronds
    yel = nb.mix(rnd, (0.20, 0.16, 0.03), (0.30, 0.20, 0.035))
    g = nb.mix(nb.math("MULTIPLY", dry, 1.2, clamp=True), g, yel)
    # dead fronds: straw / tan brown
    deadc = nb.mix(rnd, (0.13, 0.075, 0.032), (0.26, 0.17, 0.075))
    isdead = nb.math("GREATER_THAN", age, 0.999)
    deadmask = nb.math("MULTIPLY", isdead, nb.math("GREATER_THAN", dry, 0.99))
    g = nb.mix(deadmask, g, deadc)
    # dry brown tips on some leaflets
    tipstart = nb.math("MULTIPLY_ADD", rnd, 0.12, 0.8)
    tip = nb.maprange(u, tipstart, nb.math("ADD", tipstart, 0.05), 0.0, 1.0, "SMOOTHSTEP")
    tipm = nb.math("MULTIPLY", tip, nb.math("LESS_THAN", rnd2, 0.28))
    g = nb.mix(tipm, g, (0.20, 0.13, 0.055))
    # fine longitudinal veins (bump only)
    veins = nb.math("SINE", nb.math("MULTIPLY", v, 75.0))
    streak = nb.noise(nb.combine(nb.math("MULTIPLY", v, 30.0), nb.math("MULTIPLY", u, 3.0), rnd), 1.0, 3, 0.6)
    h = nb.math("MULTIPLY_ADD", veins, 0.15, nb.math("MULTIPLY", streak, 0.4))
    nrm = nb.bump(h, 0.12, 0.002)

    pr = nb.node("ShaderNodeBsdfPrincipled")
    nb.set(pr.inputs["Base Color"], g)
    nb.set(pr.inputs["Roughness"], nb.math("MULTIPLY_ADD", rnd2, 0.12, 0.36))
    pr.inputs["Specular IOR Level"].default_value = 0.55
    nb.set(pr.inputs["Normal"], nrm)
    # light transmitted through the blade: brighter, yellower green
    tcol = nb.mix(rnd, (0.08, 0.15, 0.012), (0.12, 0.19, 0.018))
    tcol = nb.mix(nb.math("MAXIMUM", dry, tipm), tcol, (0.30, 0.20, 0.06))
    tr = nb.node("ShaderNodeBsdfTranslucent")
    nb.set(tr.inputs["Color"], tcol)
    nb.set(tr.inputs["Normal"], nrm)
    mx = nb.node("ShaderNodeMixShader")
    nb.set(mx.inputs[0], nb.mixf(deadmask, 0.24, 0.18))
    nb.links.new(pr.outputs[0], mx.inputs[1])
    nb.links.new(tr.outputs[0], mx.inputs[2])
    nb.output(mx.outputs[0])
    _wire_aov(nb)
    return m


def rachis_material():
    m, nb = new_material("CoconutRachis")
    uv = nb.node("ShaderNodeUVMap", uv_map="UVMap").outputs[0]
    u, v, _ = nb.separate(uv)
    rnd, dry, age = nb.attr("rnd"), nb.attr("dry"), nb.attr("age")
    c = nb.mix(rnd, (0.10, 0.12, 0.025), (0.20, 0.19, 0.045))
    c = nb.mix(nb.math("MULTIPLY", dry, 1.0), c, (0.22, 0.14, 0.05))
    isdead = nb.math("GREATER_THAN", age, 0.999)
    c = nb.mix(isdead, c, (0.20, 0.13, 0.06))
    n = nb.noise(nb.combine(nb.math("MULTIPLY", u, 40), nb.math("MULTIPLY", v, 2), 0), 1.0, 4, 0.6)
    pr = nb.node("ShaderNodeBsdfPrincipled")
    nb.set(pr.inputs["Base Color"], c)
    pr.inputs["Roughness"].default_value = 0.5
    nb.set(pr.inputs["Normal"], nb.bump(n, 0.15, 0.004))
    pr.inputs["Subsurface Weight"].default_value = 0.0
    nb.output(pr.outputs[0])
    _wire_aov(nb)
    return m


def trunk_material():
    m, nb = new_material("CoconutTrunk")
    uv = nb.node("ShaderNodeUVMap", uv_map="UVMap").outputs[0]
    u, v, _ = nb.separate(uv)
    rnd = nb.attr("rnd")
    vec = nb.combine(u, v, nb.math("MULTIPLY", rnd, 50.0))
    # leaf-scar rings: spacing ~7-11 cm, wobbling around the trunk
    wob = nb.noise(nb.combine(nb.math("MULTIPLY", u, 3.0), nb.math("MULTIPLY", v, 1.2), nb.math("MULTIPLY", rnd, 9)), 1.0, 2, 0.5)
    freq = nb.math("MULTIPLY_ADD", nb.noise(nb.combine(0, nb.math("MULTIPLY", v, 0.15), rnd), 1.0, 1, 0.5), 6.0, 9.0)
    phase = nb.math("ADD", nb.math("MULTIPLY", v, freq), nb.math("MULTIPLY", wob, 1.6))
    f = nb.math("FRACT", phase)
    groove = nb.math("MULTIPLY", nb.maprange(f, 0.0, 0.12, 1.0, 0.0, "SMOOTHSTEP"),
                     1.0)
    groove = nb.math("MAXIMUM", groove, nb.maprange(f, 0.9, 1.0, 0.0, 1.0, "SMOOTHSTEP"))
    # vertical fissures in the bark
    fiss = nb.noise(nb.combine(nb.math("MULTIPLY", u, 9.0), nb.math("MULTIPLY", v, 0.9), rnd), 1.0, 6, 0.65, 0.3)
    fissm = nb.maprange(fiss, 0.35, 0.5, 1.0, 0.0, "SMOOTHSTEP")
    # colour: weathered grey with brown and lichen patches
    big = nb.noise(vec, 0.6, 4, 0.55)
    c = nb.mix(big, (0.085, 0.072, 0.06), (0.21, 0.19, 0.165))
    lich = nb.noise(nb.combine(nb.math("MULTIPLY", u, 1.0), nb.math("MULTIPLY", v, 0.6), rnd), 3.0, 5, 0.7)
    lm = nb.maprange(lich, 0.56, 0.62, 0.0, 1.0, "SMOOTHSTEP")
    c = nb.mix(nb.math("MULTIPLY", lm, 0.7), c, (0.38, 0.38, 0.33))
    dark = nb.maprange(nb.noise(vec, 2.0, 3, 0.6), 0.55, 0.7, 0.0, 1.0, "SMOOTHSTEP")
    c = nb.mix(nb.math("MULTIPLY", dark, 0.6), c, (0.06, 0.05, 0.04))
    c = nb.mix(nb.math("MULTIPLY", groove, 0.55), c, (0.05, 0.042, 0.035))
    c = nb.mix(nb.math("MULTIPLY", fissm, 0.4), c, (0.07, 0.06, 0.05))
    fine = nb.noise(vec, 40.0, 6, 0.7)
    h = nb.math("ADD", nb.math("MULTIPLY", groove, -0.6), nb.math("MULTIPLY", fissm, -0.35))
    h = nb.math("ADD", h, nb.math("MULTIPLY", fine, 0.25))
    pr = nb.node("ShaderNodeBsdfPrincipled")
    nb.set(pr.inputs["Base Color"], c)
    pr.inputs["Roughness"].default_value = 0.88
    pr.inputs["Specular IOR Level"].default_value = 0.35
    nb.set(pr.inputs["Normal"], nb.bump(h, 0.55, 0.012))
    nb.output(pr.outputs[0])
    _wire_aov(nb)
    return m


def fiber_material():
    m, nb = new_material("CoconutFiber")
    uv = nb.node("ShaderNodeUVMap", uv_map="UVMap").outputs[0]
    u, v, _ = nb.separate(uv)
    rnd = nb.attr("rnd")
    fib = nb.noise(nb.combine(nb.math("MULTIPLY", u, 60.0), nb.math("MULTIPLY", v, 6.0), rnd), 1.0, 6, 0.7, 1.5)
    patch = nb.noise(nb.combine(u, v, rnd), 4.0, 3, 0.5)
    c = nb.mix(fib, (0.05, 0.03, 0.015), (0.20, 0.13, 0.065))
    c = nb.mix(nb.maprange(patch, 0.45, 0.6), c, (0.11, 0.10, 0.05))
    pr = nb.node("ShaderNodeBsdfPrincipled")
    nb.set(pr.inputs["Base Color"], c)
    pr.inputs["Roughness"].default_value = 0.92
    nb.set(pr.inputs["Normal"], nb.bump(fib, 0.8, 0.02))
    nb.output(pr.outputs[0])
    _wire_aov(nb)
    return m


def nut_material():
    m, nb = new_material("Coconut")
    rnd, ripe = nb.attr("rnd"), nb.attr("age")
    c = nb.node("ShaderNodeValToRGB")
    cr = c.color_ramp
    cr.elements[0].position = 0.0
    cr.elements[0].color = (0.05, 0.12, 0.012, 1)
    cr.elements[1].position = 0.55
    cr.elements[1].color = (0.20, 0.22, 0.02, 1)
    e = cr.elements.new(0.8)
    e.color = (0.40, 0.24, 0.03, 1)
    e = cr.elements.new(1.0)
    e.color = (0.14, 0.08, 0.03, 1)
    nb.set(c.inputs[0], nb.math("ADD", ripe, nb.math("MULTIPLY", nb.math("SUBTRACT", rnd, 0.5), 0.15), clamp=True))
    gco = nb.node("ShaderNodeTexCoord").outputs["Object"]
    blot = nb.noise(gco, 6.0, 4, 0.6)
    col = nb.mix(nb.maprange(blot, 0.55, 0.7, 0.0, 0.5), c.outputs[0], (0.12, 0.09, 0.04))
    pr = nb.node("ShaderNodeBsdfPrincipled")
    nb.set(pr.inputs["Base Color"], col)
    pr.inputs["Roughness"].default_value = 0.32
    nb.set(pr.inputs["Normal"], nb.bump(nb.noise(gco, 30.0, 3, 0.5), 0.1, 0.003))
    nb.output(pr.outputs[0])
    _wire_aov(nb)
    return m


def palm_materials():
    # order must match palm.M_* indices
    return [trunk_material(), fiber_material(), rachis_material(), leaf_material(), nut_material()]
