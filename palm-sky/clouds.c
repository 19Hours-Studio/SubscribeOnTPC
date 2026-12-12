/*
 * clouds.c - volumetric cloud ray-marcher (cumulus layer + cirrus sheet)
 *
 * Renders, for an exact Blender camera, the light scattered by clouds and the
 * cloud transmittance, in the same radiometric units as Blender's
 * multiple-scattering sky texture (sun irradiance and sky radiance are
 * measured from Blender and passed in). The result is composited over the
 * Cycles sky/palm render:  sky_final = Env * T + Lc + Env * A
 *
 * Model
 *  - density: 2D coverage map x height gradient x tileable Perlin-Worley
 *    billows, eroded by Worley fBm (wispy at the base, billowy at the top)
 *  - lighting: sun transmittance march, Mie-like dual-lobe phase function,
 *    multiple-scattering octaves (Wrenninge et al. 2013), occluded sky and
 *    ground ambient light, energy-conserving integration (Hillaire 2016)
 *  - aerial perspective weight for airlight between camera and cloud
 *
 * build: gcc -O3 -march=native -ffast-math -fopenmp clouds.c -o clouds -lm
 * usage: clouds params.txt out.raw    (float32 HxWx5: Lr Lg Lb T A, rows top-down)
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct { float x, y, z; } v3;
static inline v3 V3(float x, float y, float z) { v3 r = {x, y, z}; return r; }
static inline v3 add(v3 a, v3 b) { return V3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline v3 mul(v3 a, float s) { return V3(a.x * s, a.y * s, a.z * s); }
static inline float dot(v3 a, v3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline v3 normz(v3 a) { return mul(a, 1.0f / sqrtf(dot(a, a))); }
static inline float clampf(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }
static inline float sstep(float a, float b, float x) {
    float t = clampf((x - a) / (b - a), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}
static inline float remapc(float v, float lo, float hi) {
    if (hi - lo < 1e-6f) return v >= hi ? 1.f : 0.f;
    return clampf((v - lo) / (hi - lo), 0.f, 1.f);
}
static inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }

/* ------------------------------------------------------------------ hashing */
static inline uint32_t hu(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}
static inline uint32_t h3(int x, int y, int z, uint32_t s) {
    return hu((uint32_t)x * 0x8da6b343U ^ hu((uint32_t)y * 0xd8163841U ^ hu((uint32_t)z * 0xcb1ab31fU ^ s)));
}
static inline float u01(uint32_t h) { return (float)(h >> 8) * (1.0f / 16777216.0f); }
static inline int wrapi(int i, int P) {
    if (P <= 0) return i;
    i %= P;
    return i < 0 ? i + P : i;
}

/* ------------------------------------------------------------------ noise */
static inline float grad(uint32_t h, float x, float y, float z) {
    switch (h & 15) {
        case 0: return x + y;  case 1: return -x + y; case 2: return x - y;  case 3: return -x - y;
        case 4: return x + z;  case 5: return -x + z; case 6: return x - z;  case 7: return -x - z;
        case 8: return y + z;  case 9: return -y + z; case 10: return y - z; case 11: return -y - z;
        case 12: return x + y; case 13: return -x + y; case 14: return -y + z; default: return -y - z;
    }
}
static inline float fade(float t) { return t * t * t * (t * (t * 6.f - 15.f) + 10.f); }

static float perlin3(float x, float y, float z, int P, uint32_t s) {
    float fx = floorf(x), fy = floorf(y), fz = floorf(z);
    int ix = (int)fx, iy = (int)fy, iz = (int)fz;
    x -= fx; y -= fy; z -= fz;
    float u = fade(x), v = fade(y), w = fade(z);
    int x0 = wrapi(ix, P), x1 = wrapi(ix + 1, P);
    int y0 = wrapi(iy, P), y1 = wrapi(iy + 1, P);
    int z0 = wrapi(iz, P), z1 = wrapi(iz + 1, P);
    float n000 = grad(h3(x0, y0, z0, s), x, y, z);
    float n100 = grad(h3(x1, y0, z0, s), x - 1, y, z);
    float n010 = grad(h3(x0, y1, z0, s), x, y - 1, z);
    float n110 = grad(h3(x1, y1, z0, s), x - 1, y - 1, z);
    float n001 = grad(h3(x0, y0, z1, s), x, y, z - 1);
    float n101 = grad(h3(x1, y0, z1, s), x - 1, y, z - 1);
    float n011 = grad(h3(x0, y1, z1, s), x, y - 1, z - 1);
    float n111 = grad(h3(x1, y1, z1, s), x - 1, y - 1, z - 1);
    float a = lerpf(lerpf(n000, n100, u), lerpf(n010, n110, u), v);
    float b = lerpf(lerpf(n001, n101, u), lerpf(n011, n111, u), v);
    return lerpf(a, b, w);
}

static float worley3(float x, float y, float z, int P, uint32_t s) {
    float fx = floorf(x), fy = floorf(y), fz = floorf(z);
    int ix = (int)fx, iy = (int)fy, iz = (int)fz;
    x -= fx; y -= fy; z -= fz;
    float best = 9.f;
    for (int dz = -1; dz <= 1; dz++)
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++) {
                uint32_t h = h3(wrapi(ix + dx, P), wrapi(iy + dy, P), wrapi(iz + dz, P), s);
                float px = dx + u01(h) - x;
                float py = dy + u01(hu(h ^ 0x68bc21ebU)) - y;
                float pz = dz + u01(hu(h ^ 0x02e5be93U)) - z;
                float d = px * px + py * py + pz * pz;
                if (d < best) best = d;
            }
    return sqrtf(best);
}

/* tileable noise volumes */
#define NB 128
#define ND 64
static float *texB; /* NB^3 x 2 : perlin-worley, worley fbm */
static float *texD; /* ND^3     : worley fbm (detail) */

static void build_textures(void) {
    texB = (float *)malloc(sizeof(float) * NB * NB * NB * 2);
    texD = (float *)malloc(sizeof(float) * ND * ND * ND);
#pragma omp parallel for schedule(dynamic)
    for (int k = 0; k < NB; k++)
        for (int j = 0; j < NB; j++)
            for (int i = 0; i < NB; i++) {
                float x = (i + .5f) / NB, y = (j + .5f) / NB, z = (k + .5f) / NB;
                float pf = 0, amp = 1, tot = 0;
                for (int o = 0; o < 4; o++) {
                    int P = 4 << o;
                    pf += amp * perlin3(x * P, y * P, z * P, P, 11 + o);
                    tot += amp; amp *= 0.5f;
                }
                pf = clampf(pf / tot * 0.85f + 0.5f, 0.f, 1.f);
                float w1 = 1.f - worley3(x * 4, y * 4, z * 4, 4, 101);
                float w2 = 1.f - worley3(x * 8, y * 8, z * 8, 8, 102);
                float w3 = 1.f - worley3(x * 16, y * 16, z * 16, 16, 103);
                float wf = clampf(w1 * 0.625f + w2 * 0.25f + w3 * 0.125f, 0.f, 1.f);
                size_t id = ((size_t)k * NB + j) * NB + i;
                texB[id * 2 + 0] = pf;
                texB[id * 2 + 1] = wf;
            }
#pragma omp parallel for schedule(dynamic)
    for (int k = 0; k < ND; k++)
        for (int j = 0; j < ND; j++)
            for (int i = 0; i < ND; i++) {
                float x = (i + .5f) / ND, y = (j + .5f) / ND, z = (k + .5f) / ND;
                float w1 = 1.f - worley3(x * 2, y * 2, z * 2, 2, 201);
                float w2 = 1.f - worley3(x * 4, y * 4, z * 4, 4, 202);
                float w3 = 1.f - worley3(x * 8, y * 8, z * 8, 8, 203);
                texD[((size_t)k * ND + j) * ND + i] = clampf(w1 * 0.625f + w2 * 0.25f + w3 * 0.125f, 0.f, 1.f);
            }
}

static inline void tri_setup(float c, int N, int *i0, int *i1, float *f) {
    c = c * N - 0.5f;
    float fl = floorf(c);
    *f = c - fl;
    int i = (int)fl;
    i %= N; if (i < 0) i += N;
    *i0 = i; *i1 = (i + 1) % N;
}
static inline void sampleB(v3 p, float *pw, float *wf) {
    int x0, x1, y0, y1, z0, z1; float fx, fy, fz;
    tri_setup(p.x, NB, &x0, &x1, &fx); tri_setup(p.y, NB, &y0, &y1, &fy); tri_setup(p.z, NB, &z0, &z1, &fz);
#define IB(i, j, k) ((((size_t)(k) * NB + (j)) * NB + (i)) * 2)
    float r[2];
    for (int c = 0; c < 2; c++) {
        float a = lerpf(lerpf(texB[IB(x0, y0, z0) + c], texB[IB(x1, y0, z0) + c], fx), lerpf(texB[IB(x0, y1, z0) + c], texB[IB(x1, y1, z0) + c], fx), fy);
        float b = lerpf(lerpf(texB[IB(x0, y0, z1) + c], texB[IB(x1, y0, z1) + c], fx), lerpf(texB[IB(x0, y1, z1) + c], texB[IB(x1, y1, z1) + c], fx), fy);
        r[c] = lerpf(a, b, fz);
    }
    *pw = r[0]; *wf = r[1];
}
static inline float sampleD(v3 p) {
    int x0, x1, y0, y1, z0, z1; float fx, fy, fz;
    tri_setup(p.x, ND, &x0, &x1, &fx); tri_setup(p.y, ND, &y0, &y1, &fy); tri_setup(p.z, ND, &z0, &z1, &fz);
#define ID(i, j, k) (((size_t)(k) * ND + (j)) * ND + (i))
    float a = lerpf(lerpf(texD[ID(x0, y0, z0)], texD[ID(x1, y0, z0)], fx), lerpf(texD[ID(x0, y1, z0)], texD[ID(x1, y1, z0)], fx), fy);
    float b = lerpf(lerpf(texD[ID(x0, y0, z1)], texD[ID(x1, y0, z1)], fx), lerpf(texD[ID(x0, y1, z1)], texD[ID(x1, y1, z1)], fx), fy);
    return lerpf(a, b, fz);
}

/* ------------------------------------------------------------------ params */
typedef struct {
    int W, H, spp;
    int crx, cry, crw, crh; /* optional crop window (pixels of the full frame) */
    v3 cam, cx, cy, cz;  /* camera position and world axes (right, up, back) */
    float tx, ty;        /* tan of half fov in x / y */
    float sx, sy;        /* lens shift (fraction of the larger dimension) */
    v3 sun;              /* direction toward the sun */
    v3 Esun;             /* sun irradiance (rgb) */
    v3 Lsky;             /* mean sky radiance, upper hemisphere */
    v3 Lgnd;             /* ground radiance seen from below */
    float z0, z1, coverage, sigma, base_scale, det_scale, cov_scale, warp_scale, warp_amp, ero;
    float offx, offy, seed;
    float ms_gain, amb_gain, airdist, maxdist;
    float ci_z, ci_amount, ci_seed, ci_angle, ci_tau;
    float g1, g2, gmix;
    float ms_a, ms_b, wmix, dif, kappa, fill, pwlo, pwhi, shear, sharp, dif0, billow, d2w, fineonly;
} Params;
static Params C;

static int read_params(const char *fn) {
    FILE *f = fopen(fn, "r");
    if (!f) return 0;
    char key[64];
    memset(&C, 0, sizeof(C));
    C.spp = 4; C.ms_gain = 1.0f; C.amb_gain = 1.0f; C.airdist = 40000; C.maxdist = 60000;
    C.g1 = 0.82f; C.g2 = -0.3f; C.gmix = 0.8f; C.ero = 0.38f; C.ms_a = 0.5f; C.ms_b = 0.5f; C.wmix = 0.7f; C.dif = 1.0f; C.kappa = 0.11f; C.fill = 0.85f; C.pwlo = 0.3f; C.pwhi = 0.85f; C.shear = 0.55f; C.sharp = 0.6f; C.dif0 = 0.3f; C.billow = 0.f; C.d2w = 0.34f;
    while (fscanf(f, "%63s", key) == 1) {
#define F1(n) else if (!strcmp(key, #n)) { if (fscanf(f, "%f", &C.n) != 1) return 0; }
#define V(n) else if (!strcmp(key, #n)) { if (fscanf(f, "%f %f %f", &C.n.x, &C.n.y, &C.n.z) != 3) return 0; }
        if (!strcmp(key, "W")) { if (fscanf(f, "%d", &C.W) != 1) return 0; }
        else if (!strcmp(key, "H")) { if (fscanf(f, "%d", &C.H) != 1) return 0; }
        else if (!strcmp(key, "spp")) { if (fscanf(f, "%d", &C.spp) != 1) return 0; }
        else if (!strcmp(key, "crop")) { if (fscanf(f, "%d %d %d %d", &C.crx, &C.cry, &C.crw, &C.crh) != 4) return 0; }
        V(cam) V(cx) V(cy) V(cz) V(sun) V(Esun) V(Lsky) V(Lgnd)
        F1(tx) F1(ty) F1(sx) F1(sy) F1(z0) F1(z1) F1(coverage) F1(sigma) F1(base_scale) F1(det_scale)
        F1(cov_scale) F1(warp_scale) F1(warp_amp) F1(ero) F1(offx) F1(offy) F1(seed) F1(ms_gain) F1(amb_gain)
        F1(airdist) F1(maxdist) F1(ci_z) F1(ci_amount) F1(ci_seed) F1(ci_angle) F1(ci_tau) F1(g1) F1(g2) F1(gmix) F1(ms_a) F1(ms_b) F1(wmix) F1(dif) F1(kappa) F1(fill) F1(pwlo) F1(pwhi) F1(shear) F1(sharp) F1(dif0) F1(billow) F1(d2w) F1(fineonly)
        else { fprintf(stderr, "unknown key %s\n", key); return 0; }
    }
    fclose(f);
    return 1;
}

/* ------------------------------------------------------------------ cloud field */
static float coverage_at(float x, float y) {
    float c = 0, amp = 0.5f, f = C.cov_scale, tot = 0;
    for (int o = 0; o < 5; o++) {
        c += amp * perlin3(x * f, y * f, 0.37f + 7.1f * o + C.seed, 0, 21 + o);
        tot += amp; amp *= 0.5f; f *= 2.03f;
    }
    return c / tot * 0.9f + 0.5f;
}

/* lod 0: full detail, 1: no erosion */
static float density(v3 p, int lod) {
    float h = (p.z - C.z0) / (C.z1 - C.z0);
    if (h <= 0.f || h >= 1.f) return 0.f;
    v3 q = V3(p.x + C.offx, p.y + C.offy, p.z);
    float ws = C.warp_scale;
    float wx = perlin3(q.x * ws, q.y * ws, q.z * ws * 3.f + C.seed, 0, 7);
    float wy = perlin3(q.x * ws + 31.7f, q.y * ws + 11.3f, q.z * ws * 3.f + C.seed, 0, 8);
    q.x += wx * C.warp_amp; q.y += wy * C.warp_amp;
    float c = coverage_at(q.x, q.y);
    float lo = 0.62f - 0.24f * C.coverage;
    float cov = sstep(lo, lo + 0.16f, c);
    if (cov <= 0.f) return 0.f;
    float pf, wf;
    v3 qb = mul(V3(q.x, q.y, q.z * 1.15f), C.base_scale);
    sampleB(qb, &pf, &wf);
    /* billows: inverted-Worley fBm isosurfaces give the bumps-on-bumps cumulus look */
    float pw = remapc(lerpf(pf, wf, C.wmix), C.pwlo, C.pwhi);
    /* turret tops: cloud top height follows coverage and the billows */
    float top = 0.12f + 0.88f * cov * (0.55f + 0.6f * pw);
    float hg = sstep(0.f, 0.14f, h) * sstep(top, top * 0.5f, h);
    float ch = cov * hg * C.fill;
    if (ch <= 0.002f) return 0.f;
    float shape = remapc(pw, 1.f - ch, 1.f);
    if (shape <= 0.f) return 0.f;
    if (lod == 0) {
        /* edge erosion: wispy (inverted) near the base, billowy toward the top */
        /* detail is sheared/stretched along the wind -> fibrous, feathery edges */
        v3 qs = V3(q.x * C.shear + q.z * 0.35f, q.y, q.z * 1.25f);
        v3 qd = mul(qs, C.det_scale);
        qd.z += 0.37f * wx; /* a little turbulence in the detail */
        float d = sampleD(qd);
        /* second, much finer detail octave for crisp fractal edges */
        float d2 = sampleD(add(mul(qs, C.det_scale * 3.7f), V3(0.31f, 0.77f, 0.13f)));
        d = (1.f - C.d2w) * d + C.d2w * d2;
        float dm = lerpf(lerpf(1.f - d, d, sstep(0.05f, 0.4f, h)), d, C.billow);
        shape = remapc(shape, dm * C.ero, 1.f);
        if (shape <= 0.f) return 0.f;
    }
    /* sharp onset: real cumulus edges are crisp (droplets form at a threshold) */
    shape = powf(shape, C.sharp);
    return shape * C.sigma * (0.55f + 0.45f * sstep(0.f, 0.6f, h));
}

static inline float hg(float g, float cs) {
    float d = 1.f + g * g - 2.f * g * cs;
    return (1.f - g * g) / (12.566371f * d * sqrtf(d));
}
static inline float phase(float cs, float gscale) {
    return C.gmix * hg(C.g1 * gscale, cs) + (1.f - C.gmix) * hg(C.g2 * gscale, cs);
}

static float light_tau(v3 p) {
    static const float st[9] = {8.f, 16.f, 30.f, 55.f, 95.f, 160.f, 270.f, 450.f, 700.f};
    float tau = 0.f, t = 0.f;
    for (int i = 0; i < 9; i++) {
        float tm = t + st[i] * 0.5f;
        v3 q = add(p, mul(C.sun, tm));
        if (q.z > C.z1) break;
        tau += density(q, i < 6 ? 0 : 1) * st[i];
        t += st[i];
    }
    return tau;
}

static float tau_dir(v3 p, float dz) {
    float t1 = density(add(p, V3(0, 0, dz * 60.f)), 1) * 100.f;
    float t2 = density(add(p, V3(0, 0, dz * 220.f)), 1) * 250.f;
    return t1 + t2;
}

/* cumulus march; returns in-scatter L, transmittance T, weighted distance */
static void march_cumulus(v3 o, v3 d, float jit, v3 *L, float *T, float *dist) {
    *L = V3(0, 0, 0); *T = 1.f; *dist = 0.f;
    if (fabsf(d.z) <= 0.005f) return;
    float t0 = (C.z0 - o.z) / d.z, t1 = (C.z1 - o.z) / d.z;
    if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; }
    if (t0 < 0) t0 = 0;
    if (t1 > C.maxdist) t1 = C.maxdist;
    if (t0 >= t1) return;
    float cs = dot(d, C.sun);
    float ph[4], ext[4], en[4];
    float a = 1.f, b = 1.f, c = 1.f;
    for (int i = 0; i < 4; i++) { ph[i] = phase(cs, c); ext[i] = a; en[i] = b; a *= C.ms_a; b *= C.ms_b; c *= 0.5f; }
    float Tr = 1.f, wsum = 0.f, dsum = 0.f;
    v3 Ls = V3(0, 0, 0);
    float t = t0;
    int empty = 0, fine = C.fineonly > 0.f;
    while (t < t1 && Tr > 0.004f) {
        /* coarse steps through clear air; once a coarse sample lands in cloud, back up to
           the start of that interval and re-march it with fine steps (optical depth per
           step <~0.4), so silhouettes resolve as smooth edges instead of hit/miss speckle */
        float dtc = clampf(9.f + t * 0.0035f, 9.f, 45.f);
        float dtf = clampf(2.5f + t * 0.00035f, 2.5f, 9.f);
        if (!fine) {
            /* the un-eroded (lod 1) field bounds the detailed one from above, so testing it
               cannot skip cloud that the detailed field would show */
            float stepc = (empty > 4) ? dtc * 2.f : dtc;
            float s1 = density(add(o, mul(d, t + stepc * jit)), 1);
            if (s1 <= 0.f) { empty++; t += stepc; continue; }
            fine = 1; empty = 0;
            continue;
        }
        float dt = dtf;
        float tt = t + dt * jit;
        v3 p = add(o, mul(d, tt));
        float s = density(p, 0);
        if (s <= 0.f) {
            /* stay fine while still inside the coarse envelope */
            if (C.fineonly > 0.f || density(p, 1) > 0.f) empty = 0; else empty++;
            t += dt;
            if (empty * dt > dtc * 2.f) { fine = 0; empty = 0; }
            continue;
        }
        empty = 0;
        float tau = light_tau(p);
        float sun = 0.f;
        for (int i = 0; i < 3; i++) sun += en[i] * ph[i] * expf(-ext[i] * tau);
        /* diffuse multiple-scattering field of an optically thick cloud (diffusion theory:
           diffuse transmittance ~ 1/(1 + 0.75 (1-g) tau)), slight build-up near the surface */
        float dif = C.dif * (C.dif0 + (1.f - C.dif0) * (1.f - expf(-1.2f * tau))) / (1.f + C.kappa * tau);
        sun = sun * C.ms_gain + dif * 0.318310f;
        float h = (p.z - C.z0) / (C.z1 - C.z0);
        float vu = (0.4f + 0.6f * h) / (1.f + 0.25f * tau_dir(p, 1.f));
        float vd = (1.f - 0.5f * h) / (1.f + 0.25f * tau_dir(p, -1.f));
        v3 Lp = add(mul(C.Esun, sun), mul(add(mul(C.Lsky, 0.5f * vu), mul(C.Lgnd, 0.5f * vd)), C.amb_gain));
        float Ts = expf(-s * dt);
        float w = Tr * (1.f - Ts);
        Ls = add(Ls, mul(Lp, w)); /* albedo 1: S/sigma_t = Lp */
        wsum += w; dsum += w * tt;
        Tr *= Ts;
        t += dt;
    }
    *L = Ls; *T = Tr; *dist = wsum > 0 ? dsum / wsum : t0;
}

/* thin cirrus / cirrocumulus sheet */
static void cirrus(v3 o, v3 d, v3 *L, float *T, float *dist) {
    *L = V3(0, 0, 0); *T = 1.f; *dist = 0.f;
    if (C.ci_amount <= 0.f || d.z <= 0.01f) return;
    float t = (C.ci_z - o.z) / d.z;
    if (t > C.maxdist * 2) return;
    float x = o.x + d.x * t + C.ci_seed * 1000.f, y = o.y + d.y * t;
    float ca = cosf(C.ci_angle), sa = sinf(C.ci_angle);
    float rx = ca * x + sa * y, ry = -sa * x + ca * y;
    /* streaks: stretched, warped fbm */
    float wx = perlin3(rx / 6000.f, ry / 6000.f, 3.3f, 0, 41) * 4200.f;
    float wy = perlin3(rx / 5000.f + 9.1f, ry / 5000.f, 5.1f, 0, 42) * 2600.f;
    wx += perlin3(rx / 1500.f, ry / 1500.f, 8.3f, 0, 43) * 700.f;
    wy += perlin3(rx / 1300.f + 3.1f, ry / 1300.f, 2.1f, 0, 44) * 500.f;
    float sx = (rx + wx) / 8000.f, sy = (ry + wy) / 2000.f;
    float n = 0, amp = 0.5f, f = 1.f, tot = 0;
    for (int o2 = 0; o2 < 6; o2++) {
        n += amp * perlin3(sx * f, sy * f, 1.7f + o2, 0, 51 + o2);
        tot += amp; amp *= 0.55f; f *= 2.1f;
    }
    n = n / tot * 0.9f + 0.5f;
    float region = sstep(0.48f, 0.6f, perlin3(x / 16000.f, y / 11000.f, 7.7f, 0, 61) * 0.9f + 0.5f);
    float cell = 1.f - worley3(rx / 260.f, ry / 180.f, 0.5f, 0, 71);
    float m = powf(sstep(0.5f, 0.92f, n), 1.4f) * region * (0.7f + 0.3f * sstep(0.3f, 0.8f, cell));
    if (m <= 0.f) return;
    float mu = d.z;
    float tau = C.ci_tau * C.ci_amount * m / mu;
    float Tc = expf(-tau);
    float cs = dot(d, C.sun);
    float ph = 0.75f * hg(0.7f, cs) + 0.25f * hg(-0.2f, cs);
    v3 Lp = add(mul(C.Esun, ph * 1.3f), mul(C.Lsky, 0.5f * C.amb_gain));
    *L = mul(Lp, 1.f - Tc);
    *T = Tc;
    *dist = t;
}

int main(int argc, char **argv) {
    if (argc < 3 || !read_params(argv[1])) {
        fprintf(stderr, "usage: clouds params.txt out.raw\n");
        return 1;
    }
    C.sun = normz(C.sun);
    build_textures();
    int W = C.W, H = C.H, S = C.spp;
    int X0 = 0, Y0 = 0, OW = W, OH = H;
    if (C.crw > 0 && C.crh > 0) { X0 = C.crx; Y0 = C.cry; OW = C.crw; OH = C.crh; }
    float *out = (float *)calloc((size_t)OW * OH * 5, sizeof(float));
    int ss = (int)ceilf(sqrtf((float)S));
#pragma omp parallel for schedule(dynamic, 1)
    for (int r = Y0; r < Y0 + OH; r++) {
        for (int x = X0; x < X0 + OW; x++) {
            v3 Lacc = V3(0, 0, 0);
            float Tacc = 0.f, Aacc = 0.f;
            for (int s = 0; s < S; s++) {
                uint32_t hh = h3(x, r, s, 977u);
                float jx = ((s % ss) + u01(hh)) / ss;
                float jy = ((s / ss) + u01(hu(hh ^ 0x9e3779b9U))) / ss;
                float nx = ((x + jx) / W) * 2.f - 1.f;
                float ny = 1.f - ((r + jy) / H) * 2.f;
                float px = nx * C.tx, py = ny * C.ty;
                v3 d = normz(add(add(mul(C.cx, px), mul(C.cy, py)), mul(C.cz, -1.f)));
                float jit = u01(hu(hh ^ 0x85ebca6bU));
                v3 L1, L2; float T1, T2, d1, d2;
                march_cumulus(C.cam, d, jit, &L1, &T1, &d1);
                cirrus(C.cam, d, &L2, &T2, &d2);
                float ta1 = expf(-d1 / C.airdist), ta2 = expf(-d2 / C.airdist);
                /* cumulus in front of cirrus */
                v3 L = add(mul(L1, ta1), mul(L2, T1 * ta2));
                float T = T1 * T2;
                float A = (1.f - T1) * (1.f - ta1) + T1 * (1.f - T2) * (1.f - ta2);
                Lacc = add(Lacc, L); Tacc += T; Aacc += A;
            }
            size_t id = ((size_t)(r - Y0) * OW + (x - X0)) * 5;
            out[id + 0] = Lacc.x / S; out[id + 1] = Lacc.y / S; out[id + 2] = Lacc.z / S;
            out[id + 3] = Tacc / S; out[id + 4] = Aacc / S;
        }
    }
    FILE *f = fopen(argv[2], "wb");
    if (!f) return 2;
    fwrite(out, sizeof(float), (size_t)OW * OH * 5, f);
    fclose(f);
    return 0;
}
