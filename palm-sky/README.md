# Palm Sky

A procedural coconut-palm grove under a tropical midday sky, rendered as five photographic stills. The scene was built from a phone photo looking up at leaning palms against cumulus and cirrus.

| File | Shot |
|---|---|
| `renders/01_hero_palms_sky.jpg` | Hero: looking up through leaning palms, 26 mm (phone-camera framing of the reference) |
| `renders/02_zenith_canopy.jpg` | Lying on the sand looking straight up at a ring of crowns, 19 mm |
| `renders/03_crown_closeup.jpg` | 72 mm detail of one crown: leaflets, coconuts, leaf bases, fibre |
| `renders/04_sunburst_through_fronds.jpg` | Into the sun through the fronds, with diffraction spikes, veiling glare and ghosts |
| `renders/05_portrait_grove.jpg` | Vertical view down the grove toward the horizon, 30 mm |
| `renders/01_hero_palms_sky_normals.jpg` | Camera-space normal pass of the hero shot |
| `renders/01_hero_palms_sky_wireframe.jpg` | Wireframe overlay of the hero shot |

## How it is made

Everything is generated from code. No downloaded models, textures or HDRIs are used.

* **Palms** (`palm.py`). numpy builds the meshes, which are pushed into Blender in bulk.
  * **Trunk:** a curved Bezier, swollen at the base.
  * **Fronds:** 26–34 per crown, set out on the golden angle. Each has a 7-sided rachis and 90–120 V-folded leaflets per side. The leaflets have gravity droop, wind clumping, age-dependent angle, and missing or broken leaflets.
  * **Crown extras:** coconut bunches, dead hanging fronds, a fibrous leaf-base mass and the spear leaf.
  * **Instancing:** about 200 unique trees, with distance-based level of detail.
* **Materials** (`materials.py`, `nodes.py`).
  * **Leaves:** Principled BSDF mixed with Translucent BSDF, so backlit leaflets glow. Per-leaflet attributes drive colour variation, yellowing, dry tips and dead fronds.
  * **Trunk:** procedural ring scars, fissures and lichen.
* **Sky** (`sky.py`). Blender's physically based multiple-scattering sky model.
  * **Calibration:** the sun lamp is calibrated against the sky's own sun disc, so sun and sky irradiance agree physically.
  * **White balance:** a camera white balance neutralises that illuminant.
* **Clouds** (`clouds.c`). A dedicated OpenMP volumetric ray-marcher in C, because Cycles volumes were far too slow on CPU.
  * **Cumulus field:** a 2-D coverage map, height profiles with turret tops, and Perlin-Worley billows. Two octaves of wind-sheared Worley detail erode the edges.
  * **Lighting:** a sun shadow march and a two-lobe Mie-like phase function. Multiple scattering uses octaves plus a diffusion term, with sky and ground ambient light and aerial perspective.
  * **Marching:** steps are coarse in clear air and fine inside the cloud envelope, so edges stay crisp at low sample counts.
  * **Cirrus:** a warped, stretched sheet at 8 km.
* **Composite** (`scene.py`). Cycles renders the palms over a transparent background, together with an exact Environment (sky) pass. The clouds are rendered separately for the identical camera and combined in linear light. The finishing steps are:
  1. Sun glare: core, halo, diffraction spikes and ghosts.
  2. Bloom, lateral chromatic aberration and vignetting.
  3. AgX tone mapping, a light unsharp mask and sensor grain.

## Running it

Requires Blender 5.x (developed on 5.3; it uses the 5.x image-format API), gcc with OpenMP, and numpy (bundled with Blender).

```sh
# full set of five 2000 px stills, plus the hero normal and wireframe passes
blender -b --factory-startup --python scene.py -- --shots 1,2,3,4,5

# fast preview
blender -b --factory-startup --python scene.py -- --scale 0.3 --spp 32 --cloud-spp 1
```

The final set takes about 80 minutes on a 4-core CPU, at 160 path-traced samples plus OIDN denoising. Intermediate EXRs and cloud buffers are cached in `$PALM_SKY_WORK`, which defaults to the system temp directory. Use `--skip-cycles` or `--skip-clouds` to re-composite without re-rendering.

Other options:

* `--cloud '{"coverage":0.6}'` overrides any cloud parameter.
* `--contact 8` renders a contact sheet of cloud-field offsets for framing.
* `--save-blend scene.blend` writes the Blender scene.
