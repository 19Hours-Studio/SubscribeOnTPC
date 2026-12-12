"""Tiny helper for building Blender shader node trees from Python."""

import bpy


class NB:
    def __init__(self, tree):
        self.tree = tree
        self.nodes = tree.nodes
        self.links = tree.links
        self.x = 0

    def node(self, kind, **props):
        n = self.nodes.new(kind)
        n.location = (self.x, 0)
        self.x += 30
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def set(self, sock, val):
        if isinstance(val, bpy.types.NodeSocket):
            self.links.new(val, sock)
        elif val is not None:
            if hasattr(sock, "default_value"):
                dv = sock.default_value
                if hasattr(dv, "__len__") and not hasattr(val, "__len__"):
                    val = [val] * len(dv)
                elif hasattr(dv, "__len__") and len(val) != len(dv):
                    val = list(val) + [1.0] * (len(dv) - len(val))
                sock.default_value = val

    def inp(self, n, name_or_idx, val):
        sock = n.inputs[name_or_idx]
        self.set(sock, val)
        return n

    # ----- common nodes
    def math(self, op, a, b=None, c=None, clamp=False):
        n = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        self.set(n.inputs[0], a)
        if b is not None:
            self.set(n.inputs[1], b)
        if c is not None:
            self.set(n.inputs[2], c)
        return n.outputs[0]

    def vmath(self, op, a, b=None, scale=None):
        n = self.node("ShaderNodeVectorMath", operation=op)
        self.set(n.inputs[0], a)
        if b is not None:
            self.set(n.inputs[1], b)
        if scale is not None:
            self.set(n.inputs["Scale"], scale)
        return n.outputs[1] if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else n.outputs[0]

    def maprange(self, v, a, b, c=0.0, d=1.0, interp="LINEAR", clamp=True):
        n = self.node("ShaderNodeMapRange", interpolation_type=interp, clamp=clamp)
        self.set(n.inputs["Value"], v)
        self.set(n.inputs["From Min"], a)
        self.set(n.inputs["From Max"], b)
        self.set(n.inputs["To Min"], c)
        self.set(n.inputs["To Max"], d)
        return n.outputs["Result"]

    def mix(self, fac, a, b, blend="MIX", clamp=False):
        n = self.node("ShaderNodeMix", data_type="RGBA", blend_type=blend, clamp_result=clamp)
        self.set(n.inputs["Factor"], fac)
        self.set(n.inputs[6], a)  # A_Color
        self.set(n.inputs[7], b)  # B_Color
        return n.outputs[2]  # Result_Color

    def mixf(self, fac, a, b):
        n = self.node("ShaderNodeMix", data_type="FLOAT")
        self.set(n.inputs["Factor"], fac)
        self.set(n.inputs[2], a)
        self.set(n.inputs[3], b)
        return n.outputs[0]

    def noise(self, vec=None, scale=1.0, detail=2.0, rough=0.5, dist=0.0, dims="3D", w=None, lac=2.0,
              normalize=True, ntype="FBM", out="Fac"):
        n = self.node("ShaderNodeTexNoise", noise_dimensions=dims, noise_type=ntype, normalize=normalize)
        if vec is not None:
            self.set(n.inputs["Vector"], vec)
        if w is not None:
            self.set(n.inputs["W"], w)
        self.set(n.inputs["Scale"], scale)
        self.set(n.inputs["Detail"], detail)
        self.set(n.inputs["Roughness"], rough)
        self.set(n.inputs["Lacunarity"], lac)
        self.set(n.inputs["Distortion"], dist)
        return n.outputs[out]

    def voronoi(self, vec=None, scale=1.0, feature="F1", metric="EUCLIDEAN", rand=1.0, out="Distance", dims="3D"):
        n = self.node("ShaderNodeTexVoronoi", feature=feature, distance=metric, voronoi_dimensions=dims)
        if vec is not None:
            self.set(n.inputs["Vector"], vec)
        self.set(n.inputs["Scale"], scale)
        self.set(n.inputs["Randomness"], rand)
        return n.outputs[out]

    def attr(self, name, out="Fac"):
        n = self.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name=name)
        return n.outputs[out]

    def combine(self, x, y, z):
        n = self.node("ShaderNodeCombineXYZ")
        self.set(n.inputs[0], x)
        self.set(n.inputs[1], y)
        self.set(n.inputs[2], z)
        return n.outputs[0]

    def separate(self, v):
        n = self.node("ShaderNodeSeparateXYZ")
        self.set(n.inputs[0], v)
        return n.outputs

    def rgb(self, col):
        n = self.node("ShaderNodeRGB")
        n.outputs[0].default_value = list(col) + [1.0] * (4 - len(col))
        return n.outputs[0]

    def bump(self, height, strength=0.3, distance=0.01, normal=None):
        n = self.node("ShaderNodeBump")
        self.set(n.inputs["Height"], height)
        self.set(n.inputs["Strength"], strength)
        self.set(n.inputs["Distance"], distance)
        if normal is not None:
            self.set(n.inputs["Normal"], normal)
        return n.outputs[0]

    def output(self, surface=None, volume=None, target="ALL"):
        n = self.node("ShaderNodeOutputMaterial", target=target)
        if surface is not None:
            self.links.new(surface, n.inputs["Surface"])
        if volume is not None:
            self.links.new(volume, n.inputs["Volume"])
        return n

    def aov(self, name, value=None, color=None):
        n = self.node("ShaderNodeOutputAOV")
        n.aov_name = name
        if value is not None:
            self.set(n.inputs["Value"], value)
        if color is not None:
            self.set(n.inputs["Color"], color)
        return n


def new_material(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    return m, NB(m.node_tree)
