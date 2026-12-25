"""Real-time volumetric cloud renderer (GPU ray-marching, OpenGL 4.3+).

Cloud types: cumulus, stratus, stratocumulus, altocumulus, cirrus,
cumulonimbus, nimbostratus.  Noise volumes are generated on the GPU with a
compute shader; the sky is ray-marched every frame in a fragment shader with
Beer-Lambert extinction, dual-lobe Henyey-Greenstein phase, powder effect and a
multiple-scattering approximation.  Clouds drift, billow upward, form and
dissolve over time, at a rate set per cloud type.

Run:   uv run clouds.py               (interactive)
       uv run clouds.py --type 6      (start with cumulonimbus)
       uv run clouds.py --screenshots out/   (render every type to PNG, exit)

Controls
  1-7 / Tab      choose cloud type (smoothly morphs)
  mouse drag     look around            W A S D  move     Q / E  down / up
  Shift          move faster            arrows   sun azimuth / elevation
  + / -          coverage               [ / ]    wind speed
  R              render scale           F        quality (march steps)
  , / .          slow / speed time      Space    pause
  V              vsync
  P              save screenshot        Esc      quit
"""

from __future__ import annotations

import argparse
import math
import os
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import overload


def _running_in_wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


# Under WSL2 the default Mesa driver is llvmpipe (CPU). Mesa's D3D12 Gallium
# driver forwards OpenGL to the Windows GPU driver; pick the NVIDIA adapter.
if _running_in_wsl():
    os.environ.setdefault("GALLIUM_DRIVER", "d3d12")
    os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")

import glfw  # noqa: E402
import moderngl  # noqa: E402
import numpy as np  # noqa: E402

# --------------------------------------------------------------------------
# Shaders
# --------------------------------------------------------------------------

NOISE_CS = """
#version 430
layout(local_size_x = 8, local_size_y = 8, local_size_z = 8) in;
layout(rgba8, binding = 0) writeonly uniform image3D uOut;
uniform int uSize;
uniform int uMode;   // 0 = base shape volume, 1 = detail volume

vec3 hash33(vec3 p3) {
    p3 = fract(p3 * vec3(.1031, .1030, .0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yxx) * p3.zyx);
}

// Tileable inverted Worley (cellular) noise.
float worley(vec3 p, float freq) {
    p *= freq;
    vec3 id = floor(p), f = fract(p);
    float md = 1.0;
    for (int z = -1; z <= 1; z++)
    for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++) {
        vec3 o = vec3(x, y, z);
        vec3 r = o + hash33(mod(id + o, freq)) - f;
        md = min(md, dot(r, r));
    }
    return 1.0 - sqrt(md);
}

float wfbm(vec3 p, float f) {
    return worley(p, f) * .625 + worley(p, 2.0 * f) * .25 + worley(p, 4.0 * f) * .125;
}

vec3 grad(vec3 c, float freq) {
    return normalize(hash33(mod(c, freq) + 71.7) * 2.0 - 1.0);
}

// Tileable gradient (Perlin) noise, roughly [-1, 1].
float gnoise(vec3 p, float freq) {
    p *= freq;
    vec3 i = floor(p), f = fract(p);
    vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float n000 = dot(grad(i + vec3(0,0,0), freq), f - vec3(0,0,0));
    float n100 = dot(grad(i + vec3(1,0,0), freq), f - vec3(1,0,0));
    float n010 = dot(grad(i + vec3(0,1,0), freq), f - vec3(0,1,0));
    float n110 = dot(grad(i + vec3(1,1,0), freq), f - vec3(1,1,0));
    float n001 = dot(grad(i + vec3(0,0,1), freq), f - vec3(0,0,1));
    float n101 = dot(grad(i + vec3(1,0,1), freq), f - vec3(1,0,1));
    float n011 = dot(grad(i + vec3(0,1,1), freq), f - vec3(0,1,1));
    float n111 = dot(grad(i + vec3(1,1,1), freq), f - vec3(1,1,1));
    return mix(mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
               mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y), u.z);
}

float pfbm(vec3 p, float f, int oct) {
    float s = 0.0, a = 1.0, n = 0.0;
    for (int i = 0; i < oct; i++) { s += gnoise(p, f) * a; n += a; a *= 0.5; f *= 2.0; }
    return s / n;
}

void main() {
    ivec3 g = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(g, ivec3(uSize)))) return;
    vec3 p = (vec3(g) + 0.5) / float(uSize);
    vec4 o;
    if (uMode == 0) {
        float perlin = clamp(pfbm(p, 4.0, 6) * 1.6 + 0.5, 0.0, 1.0);
        float w = wfbm(p, 4.0);
        float pw = clamp(mix(w, 1.0, perlin) * 0.5 + perlin * 0.5, 0.0, 1.0); // Perlin-Worley
        o = vec4(pw, w, wfbm(p, 8.0), wfbm(p, 16.0));
    } else {
        o = vec4(wfbm(p, 4.0), wfbm(p, 8.0), wfbm(p, 16.0), 1.0);
    }
    imageStore(uOut, g, o);
}
"""

FULLSCREEN_VS = """
#version 430
out vec2 vUV;
void main() {
    vec2 v = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    vUV = v;
    gl_Position = vec4(v * 2.0 - 1.0, 0.0, 1.0);
}
"""

CLOUD_FS = """
#version 430
in vec2 vUV;
out vec4 fragColor;

uniform sampler3D uBase;
uniform sampler3D uDetail;
uniform vec2  uRes;
uniform vec3  uCamPos;
uniform mat3  uCamRot;
uniform float uFovTan;
uniform vec3  uSunDir;
// animated noise-space offsets, in tiles (accumulated and wrapped on the CPU)
uniform vec3  uWeatherOff, uWeatherOff2;   // xz drift; z = life-cycle phase
uniform vec3  uBaseOff, uDetailOff;        // drift, and updraft in y
uniform int   uSteps;

// cloud-type parameters
uniform float uBottom, uTop;          // layer altitude (m)
uniform float uCoverage, uCovVar;     // mean coverage, spatial variation
uniform float uDensity;               // extinction scale (1/m)
uniform float uBaseTile, uDetailTile, uWeatherTile;   // noise tile sizes (m)
uniform float uDetailStr;             // erosion strength
uniform vec3  uGrad;                  // rise end, fall start, top taper
uniform float uAnvil;                 // anvil spread at top (cumulonimbus)
uniform float uShear;                 // horizontal skew with height (m)
uniform vec2  uStretch;               // horizontal anisotropy
uniform float uAmbient;
uniform float uHaze;                  // aerial-perspective distance (m)
uniform vec3  uCell;                  // single storm cell: x, z, radius (radius 0 = off)

const float MAXD = 80000.0;
const float PI = 3.14159265;

float saturate(float x) { return clamp(x, 0.0, 1.0); }
float remap(float x, float a, float b, float c, float d) {
    return c + (x - a) / max(b - a, 1e-5) * (d - c);
}

vec3 sunColor() {
    float e = max(uSunDir.y, 0.0);
    vec3 warm = vec3(1.0, 0.45, 0.18), white = vec3(1.0, 0.96, 0.9);
    return mix(warm, white, smoothstep(0.0, 0.45, e)) * 3.0 * smoothstep(-0.05, 0.05, uSunDir.y);
}

vec3 skyColor(vec3 rd) {
    float e = max(uSunDir.y, 0.0);
    float y = max(rd.y, 0.0);
    vec3 zen = mix(vec3(0.05, 0.08, 0.2), vec3(0.11, 0.30, 0.72), smoothstep(0.0, 0.4, e));
    vec3 hor = mix(vec3(0.85, 0.5, 0.35), vec3(0.62, 0.75, 0.92), smoothstep(0.0, 0.35, e));
    vec3 col = mix(hor, zen, pow(y, 0.5));
    float mu = dot(rd, uSunDir);
    vec3 sc = sunColor();
    col += sc * (pow(max(mu, 0.0), 6.0) * 0.12 + pow(max(mu, 0.0), 64.0) * 0.25);
    return col;
}

vec3 ambientColor(float h) {
    float e = max(uSunDir.y, 0.0);
    vec3 top = mix(vec3(0.15, 0.18, 0.3), vec3(0.45, 0.6, 0.9), smoothstep(0.0, 0.4, e));
    // under a closed deck the ambient light is grey, not sky-blue
    float overcast = smoothstep(0.75, 1.0, uCoverage) * (1.0 - step(0.001, uCell.z));
    top = mix(top, vec3(dot(top, vec3(0.33))) * 0.8, overcast);
    vec3 bot = top * vec3(0.4, 0.4, 0.45);
    return mix(bot, top, h) * uAmbient;
}

float gLod = 0.0;   // detail mip level for the current sample (set by the marcher)

float heightGrad(float h) {
    return smoothstep(0.0, uGrad.x, h) * (1.0 - smoothstep(uGrad.y, 1.0, h));
}

float cloudDensity(vec3 p, bool cheap) {
    float h = saturate((p.y - uBottom) / (uTop - uBottom));
    vec3 q = p;
    q.x += h * h * uShear;

    // weather map (large-scale coverage); moving through its third axis makes
    // clouds form and dissolve in place
    vec2 wuv = p.xz / uWeatherTile;
    float wm1 = textureLod(uBase, vec3(wuv, 0.21) + uWeatherOff, 0.0).g;
    float wm2 = textureLod(uBase, vec3(wuv * 0.37 + 0.5, 0.63) + uWeatherOff2, 0.0).r;
    float wm = smoothstep(0.25, 0.85, wm1 * 0.55 + wm2 * 0.45);
    vec3 bq = q / uBaseTile;
    bq.xz /= uStretch;
    bq += uBaseOff;
    vec4 n = textureLod(uBase, bq, max(gLod - 2.0, 0.0));
    float lowFbm = dot(n.gba, vec3(.625, .25, .125));
    float base = remap(n.r, lowFbm - 1.0, 1.0, 0.0, 1.0);
    float cov = uCoverage * mix(1.0 - uCovVar, 1.0, wm);
    cov *= 1.0 - uGrad.z * h;                         // narrower towers aloft
    float hg = heightGrad(h);
    float boost = 0.0;
    if (uCell.z > 0.0) {
        // isolated storm: broad tower, thin flat anvil sheared downwind
        vec2 dxz = p.xz - uCell.xy - vec2(h * h * uShear * 0.5, 0.0);
        float r = length(dxz) + (wm - 0.5) * uCell.z * 0.4 + (0.55 - lowFbm) * uCell.z * 0.9;
        float towerR = uCell.z * (1.15 - 0.35 * h);
        float tower = 1.0 - smoothstep(towerR * 0.55, towerR, r);
        boost = tower * 0.5;
        vec2 adx = vec2((dxz.x - uCell.z * 0.9) * 0.6, dxz.y);
        float ar = (length(adx) + (wm - 0.5) * uCell.z * 0.6 + (0.55 - lowFbm) * uCell.z) / (uCell.z * 2.4);
        float anvBot = mix(0.76, 0.9, saturate(ar));   // thick near the core, thin at the rim
        float anvil = uAnvil * (1.0 - smoothstep(0.7, 1.0, ar))
                    * smoothstep(anvBot, anvBot + 0.04, h) * (1.0 - smoothstep(0.94, 0.98, h));
        // small fair-weather cumulus around the storm (flat base, rounded top)
        float fh = h / 0.11;
        float field = uCoverage * 0.8 * smoothstep(0.6, 1.0, wm);
        field *= smoothstep(6000.0, 14000.0, length(p.xz));   // keep the view of the storm clear
        float stormPart = max(tower, anvil);
        cov = max(1.15 * stormPart, field * (1.0 - 0.6 * fh));
        hg = mix(smoothstep(0.0, 0.08, fh) * (1.0 - smoothstep(0.55, 1.0, fh)), hg, stormPart);
    }

    base += boost * 0.3 * (1.0 - base);              // solid storm core
    base *= hg;
    float d = saturate(remap(base, 1.0 - cov, 1.0, 0.0, 1.0));
    if (d <= 0.0 || cheap) return d * uDensity;

    vec3 dq = q / uDetailTile;
    dq.xz /= sqrt(uStretch);
    dq += uDetailOff;
    vec3 dn = textureLod(uDetail, dq, gLod).rgb;
    float hf = dot(dn, vec3(.625, .25, .125));
    hf = mix(1.0 - hf, hf, saturate(h * 6.0));       // wispy base, billowy tops
    d = saturate(remap(d, hf * uDetailStr, 1.0, 0.0, 1.0));
    return d * uDensity;
}

float hg(float c, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(1.0 + g2 - 2.0 * g * c, 1.5));
}
float phase(float c, float k) {
    return mix(hg(c, -0.25 * k), hg(c, 0.8 * k), 0.7);
}

float lightOD(vec3 p) {
    float path = min((uTop - uBottom) / max(uSunDir.y, 0.12), 4000.0);
    float ls = path / 12.0;
    float od = 0.0, t = 0.0;
    const float w[6] = float[6](1.0, 1.0, 2.0, 2.0, 3.0, 3.0);
    for (int i = 0; i < 6; i++) {
        float st = ls * w[i];
        t += st * 0.5;
        vec3 s = p + uSunDir * t;
        if (s.y > uTop || s.y < uBottom) break;
        od += cloudDensity(s, i > 2) * st;
        t += st * 0.5;
    }
    return od;
}

// screen-space dither to hide banding from the fixed step size
float ign(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }

vec3 aces(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec2 ndc = vUV * 2.0 - 1.0;
    ndc.x *= uRes.x / uRes.y;
    vec3 rd = normalize(uCamRot * vec3(ndc * uFovTan, -1.0));
    vec3 ro = uCamPos;

    vec3 sky = skyColor(rd);
    vec3 sc = sunColor();
    // a closed deck dims and greys the visible horizon / haze
    float overcast = smoothstep(0.85, 1.0, uCoverage) * (1.0 - step(0.001, uCell.z));
    float mu = dot(rd, uSunDir);
    float tGround = rd.y < 0.0 ? -ro.y / rd.y : 1e9;

    // background: sun disk or ground
    vec3 bg;
    if (rd.y >= 0.0) {
        bg = sky + sc * smoothstep(0.99985, 0.99992, mu) * 25.0;
    } else {
        vec3 gp = ro + rd * tGround;
        // cloud shadow on the ground
        float sod = 0.0;
        if (uSunDir.y > 0.02) {
            float tb = (uBottom - gp.y) / uSunDir.y, tt = (uTop - gp.y) / uSunDir.y;
            float seg = (tt - tb) / 8.0;
            for (int i = 0; i < 8; i++)
                sod += cloudDensity(gp + uSunDir * (tb + seg * (float(i) + 0.5)), true) * seg;
        }
        vec3 alb = vec3(0.12, 0.14, 0.09);
        vec3 gc = alb * (sc * max(uSunDir.y, 0.0) * exp(-sod * 0.6) + ambientColor(1.0) * 0.8);
        float fog = 1.0 - exp(-tGround / 25000.0);
        vec3 hz = skyColor(vec3(rd.x, 0.0, rd.z));
        hz = mix(hz, vec3(dot(hz, vec3(0.33))) * 0.45, overcast);
        bg = mix(gc, hz, fog);
    }

    // intersect the cloud slab
    float t0, t1;
    if (abs(rd.y) < 1e-6) {
        bool inside = ro.y > uBottom && ro.y < uTop;
        t0 = 0.0; t1 = inside ? MAXD : -1.0;
    } else {
        float ta = (uBottom - ro.y) / rd.y, tb = (uTop - ro.y) / rd.y;
        t0 = max(min(ta, tb), 0.0);
        t1 = max(ta, tb);
    }
    t1 = min(min(t1, tGround), MAXD);

    vec3 scat = vec3(0.0);
    float T = 1.0;
    if (t1 > t0) {
        float seg = t1 - t0;
        float dtBig = clamp(seg / float(uSteps), 40.0, 1200.0);
        float dtSmall = clamp(dtBig * 0.35, 15.0, 90.0);
        float t = t0 + dtBig * ign(gl_FragCoord.xy);
        vec3 horizon = skyColor(normalize(vec3(rd.x, 0.02, rd.z)));
        horizon = mix(horizon, vec3(dot(horizon, vec3(0.33))) * 0.45, overcast);
        bool inCloud = false;
        float pixAngle = 2.0 * uFovTan / uRes.y;
        int empty = 0;
        for (int i = 0; i < 6 * uSteps; i++) {
            if (T < 0.01 || t > t1) break;
            vec3 p = ro + rd * t;
            // pixel footprint vs. detail texel size -> mip level
            gLod = clamp(log2(t * pixAngle / (uDetailTile / 64.0)), 0.0, 6.0);
            if (!inCloud) {                         // coarse search for cloud
                if (cloudDensity(p, true) > 0.0) {
                    inCloud = true; empty = 0;
                    t = max(t - dtBig * 0.6, t0);
                } else {
                    t += dtBig;
                }
                continue;
            }
            float dt = dtSmall * (1.0 + t / 40000.0);
            float sigma = cloudDensity(p, false);
            if (sigma <= 1e-6) {
                if (++empty > 8) inCloud = false;
            } else {
                empty = 0;
                float h = saturate((p.y - uBottom) / (uTop - uBottom));
                float od = lightOD(p);
                // sky-light occlusion by the cloud mass above
                float up = uTop - p.y;
                float odUp = cloudDensity(p + vec3(0.0, up * 0.3, 0.0), true) * up * 0.6
                           + cloudDensity(p + vec3(0.0, up * 0.7, 0.0), true) * up * 0.4;
                // multiple-scattering approximation (Wrenninge octaves)
                vec3 S = vec3(0.0);
                float a = 1.0, b = 1.0, c = 1.0;
                for (int k = 0; k < 3; k++) {
                    S += b * phase(mu, c) * exp(-od * a);
                    a *= 0.35; b *= 0.55; c *= 0.5;
                }
                float powder = mix(1.0 - exp(-sigma * 400.0), 1.0, 0.5 + 0.5 * mu);
                vec3 L = sc * S * powder * 4.0 * PI * 0.25
                       + ambientColor(h) * mix(exp(-odUp * 0.08), 1.0, 0.25);
                float fog = 1.0 - exp(-t / uHaze);
                L = mix(L, horizon, fog);
                float tr = exp(-sigma * dt);
                scat += T * L * (1.0 - tr);
                T *= tr;
            }
            t += dt;
        }
    }

    if (T < 0.01) T = 0.0;          // early-terminated march: treat as opaque
    vec3 col = bg * T + scat;
    col = aces(col * 0.9);
    col = pow(col, vec3(1.0 / 2.2));
    fragColor = vec4(col, 1.0);
}
"""

BLIT_FS = """
#version 430
in vec2 vUV;
out vec4 fragColor;
uniform sampler2D uTex;
void main() { fragColor = texture(uTex, vUV); }
"""

# --------------------------------------------------------------------------
# Cloud types
# --------------------------------------------------------------------------
#   cam = (x, y, z, yaw_deg, pitch_deg); sun = (azimuth_deg, elevation_deg)
#   life = seconds for a cloud to form or dissolve; rise = updraft speed (m/s).
#   Both are faster than nature so the change is visible at 1x time.

_DEFAULTS = dict(anvil=0.0, cell=(0.0, 0.0, 0.0), ambient=1.0, haze=30000.0)

PRESETS: list[tuple[str, dict]] = [
    ("Cumulus", dict(
        bottom=1500, top=3600, coverage=0.58, cov_var=0.8, density=0.045,
        base_tile=9000, detail_tile=1300, weather_tile=16000, detail_str=0.4,
        grad=(0.08, 0.5, 0.45), shear=300, stretch=(1, 1), wind=10, life=80, rise=14,
        cam=(0, 200, 0, 0, 10), sun=(35, 35))),
    ("Stratus", dict(
        bottom=400, top=1100, coverage=1.0, cov_var=0.25, density=0.09,
        base_tile=16000, detail_tile=2500, weather_tile=40000, detail_str=0.25,
        grad=(0.15, 0.75, 0.0), shear=0, stretch=(2.5, 1.5), wind=6, life=200, rise=2,
        cam=(0, 60, 0, 0, 8), sun=(30, 30))),
    ("Stratocumulus", dict(
        bottom=900, top=1900, coverage=0.66, cov_var=0.25, density=0.04,
        base_tile=4200, detail_tile=900, weather_tile=25000, detail_str=0.45,
        grad=(0.15, 0.45, 0.3), shear=200, stretch=(1.4, 1), wind=8, life=120, rise=6,
        cam=(0, 120, 0, 0, 14), sun=(40, 25))),
    ("Altocumulus", dict(
        bottom=3800, top=4500, coverage=0.75, cov_var=0.45, density=0.04,
        base_tile=2200, detail_tile=500, weather_tile=18000, detail_str=0.4,
        grad=(0.2, 0.45, 0.35), shear=100, stretch=(1.3, 1), wind=12, life=90, rise=4,
        cam=(0, 150, 0, 0, 25), sun=(60, 20))),
    ("Cirrus", dict(
        bottom=8500, top=9700, coverage=0.55, cov_var=0.8, density=0.006,
        base_tile=9000, detail_tile=700, weather_tile=30000, detail_str=0.8,
        grad=(0.3, 0.55, 0.0), shear=3000, stretch=(10, 1), wind=30, life=150, rise=1,
        ambient=1.1, cam=(0, 100, 0, 0, 30), sun=(20, 30))),
    ("Cumulonimbus", dict(
        bottom=900, top=12500, coverage=0.75, cov_var=0.9, density=0.05,
        base_tile=11000, detail_tile=1800, weather_tile=12000, detail_str=0.35,
        grad=(0.02, 0.97, 0.0), anvil=1.0, shear=5000, stretch=(1, 1), wind=8, life=150, rise=35,
        cell=(0.0, -32000.0, 8000.0), haze=110000.0, cam=(0, 300, 0, 0, 16),
        sun=(-70, 28))),
    ("Nimbostratus", dict(
        bottom=600, top=4500, coverage=0.95, cov_var=0.6, density=0.05,
        base_tile=8000, detail_tile=1500, weather_tile=20000, detail_str=0.5,
        grad=(0.1, 0.7, 0.0), shear=500, stretch=(1.5, 1), wind=12, life=180, rise=5,
        ambient=0.85, cam=(0, 150, 0, 0, 6), sun=(30, 40))),
]
PRESETS = [(n, {**_DEFAULTS, **p}) for n, p in PRESETS]

PARAM_KEYS = ["bottom", "top", "coverage", "cov_var", "density", "base_tile",
              "detail_tile", "weather_tile", "detail_str", "grad", "anvil",
              "shear", "stretch", "wind", "life", "rise", "ambient", "cell", "haze"]

UNIFORM_NAMES = {
    "bottom": "uBottom", "top": "uTop", "coverage": "uCoverage",
    "cov_var": "uCovVar", "density": "uDensity", "base_tile": "uBaseTile",
    "detail_tile": "uDetailTile", "weather_tile": "uWeatherTile",
    "detail_str": "uDetailStr", "grad": "uGrad", "anvil": "uAnvil",
    "shear": "uShear", "stretch": "uStretch",
    "ambient": "uAmbient", "cell": "uCell", "haze": "uHaze",
}


@overload
def lerp(a: float, b: float, k: float) -> float: ...
@overload
def lerp(a: tuple[float, ...], b: tuple[float, ...], k: float) -> tuple[float, ...]: ...
def lerp(a, b, k):
    if isinstance(a, tuple):
        return tuple(x + (y - x) * k for x, y in zip(a, b))
    return a + (b - a) * k


def save_png(path: Path, w: int, h: int, rgb: bytes) -> None:
    stride = w * 3
    raw = b"".join(b"\x00" + rgb[y * stride:(y + 1) * stride] for y in reversed(range(h)))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    path.write_bytes(b"\x89PNG\r\n\x1a\n"
                     + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 6))
                     + chunk(b"IEND", b""))


# --------------------------------------------------------------------------
# Application
# --------------------------------------------------------------------------

class CloudApp:
    SCALES = (0.5, 0.75, 1.0)
    STEPS = (96, 128, 192, 256)

    def __init__(self, width: int, height: int, start_type: int, visible: bool = True):
        if not glfw.init():
            sys.exit("GLFW init failed")
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 4)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.VISIBLE, visible)
        self.win = glfw.create_window(width, height, "Volumetric Clouds", None, None)
        if not self.win:
            glfw.terminate()
            sys.exit("Could not create an OpenGL 4.3 window")
        glfw.make_context_current(self.win)
        glfw.swap_interval(1)
        self.vsync = True

        self.ctx = moderngl.create_context()
        self.renderer = self.ctx.info["GL_RENDERER"]
        print(f"OpenGL renderer: {self.renderer}  ({self.ctx.info['GL_VERSION']})")
        if "nvidia" not in self.renderer.lower():
            print("WARNING: not rendering on the NVIDIA GPU — expect low performance.")

        self._make_noise()
        self.cloud_prog = self.ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=CLOUD_FS)
        self.blit_prog = self.ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=BLIT_FS)
        self.cloud_vao = self.ctx.vertex_array(self.cloud_prog, [])
        self.blit_vao = self.ctx.vertex_array(self.blit_prog, [])
        self.cloud_prog["uBase"] = 0
        self.cloud_prog["uDetail"] = 1
        self.blit_prog["uTex"] = 2

        self.scale_i = 1
        self.steps_i = 1
        self.fbo: moderngl.Framebuffer | None = None
        self.fb_size = (0, 0)

        self.type_i = start_type
        name, p = PRESETS[start_type]
        self.params = {k: p[k] for k in PARAM_KEYS}
        self.target = dict(self.params)
        self.cam: list[float] = list(p["cam"])
        self.cam_target: list[float] | None = None
        self.sun_az: float
        self.sun_el: float
        self.sun_az, self.sun_el = p["sun"]
        self.sun_target: tuple[float, float] | None = None
        self.cov_offset = 0.0
        self.wind_mul = 1.0
        self.time_mul = 1.0
        self._reset_motion()
        self.paused = False

        self.dragging = False
        self.last_cursor = (0.0, 0.0)
        glfw.set_key_callback(self.win, self._on_key)
        glfw.set_mouse_button_callback(self.win, self._on_mouse)
        glfw.set_cursor_pos_callback(self.win, self._on_cursor)

    # -- resources -------------------------------------------------------
    def _make_noise(self):
        t0 = time.perf_counter()
        cs = self.ctx.compute_shader(NOISE_CS)
        self.base_tex = self._noise_volume(cs, 128, 0)
        self.detail_tex = self._noise_volume(cs, 64, 1)
        self.ctx.finish()
        print(f"Generated noise volumes on GPU in {time.perf_counter() - t0:.2f}s")

    def _noise_volume(self, cs, size, mode):
        tex = self.ctx.texture3d((size, size, size), 4, dtype="f1")
        tex.bind_to_image(0, read=False, write=True)
        cs["uSize"] = size
        cs["uMode"] = mode
        cs.run(size // 8, size // 8, size // 8)
        self.ctx.memory_barrier()
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        tex.repeat_x = tex.repeat_y = tex.repeat_z = True
        return tex

    def _ensure_fbo(self):
        w, h = glfw.get_framebuffer_size(self.win)
        s = self.SCALES[self.scale_i]
        size = (max(1, int(w * s)), max(1, int(h * s)))
        if self.fbo is None or size != self.fb_size:
            if self.fbo is not None:
                self.fbo.release()
                self.color.release()
            self.color = self.ctx.texture(size, 4, dtype="f1")
            self.color.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.fbo = self.ctx.framebuffer([self.color])
            self.fb_size = size
        return (w, h)

    # -- input -----------------------------------------------------------
    def select(self, i: int):
        self.type_i = i % len(PRESETS)
        name, p = PRESETS[self.type_i]
        self.target = {k: p[k] for k in PARAM_KEYS}
        self.cam_target = list(p["cam"])
        self.sun_target = p["sun"]
        self.cov_offset = 0.0
        print(f"-> {name}")

    def _on_key(self, win, key, sc, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(win, True)
        elif glfw.KEY_1 <= key <= glfw.KEY_9 and key - glfw.KEY_1 < len(PRESETS):
            self.select(key - glfw.KEY_1)
        elif key == glfw.KEY_TAB:
            self.select(self.type_i + (-1 if mods & glfw.MOD_SHIFT else 1))
        elif key == glfw.KEY_R:
            self.scale_i = (self.scale_i + 1) % len(self.SCALES)
        elif key == glfw.KEY_F:
            self.steps_i = (self.steps_i + 1) % len(self.STEPS)
        elif key == glfw.KEY_SPACE:
            self.paused = not self.paused
        elif key == glfw.KEY_V:
            self.vsync = not self.vsync
            glfw.swap_interval(1 if self.vsync else 0)
        elif key in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD):
            self.cov_offset = min(self.cov_offset + 0.03, 0.5)
        elif key in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT):
            self.cov_offset = max(self.cov_offset - 0.03, -0.6)
        elif key == glfw.KEY_RIGHT_BRACKET:
            self.wind_mul = min(self.wind_mul * 1.5, 40.0)
        elif key == glfw.KEY_LEFT_BRACKET:
            self.wind_mul = max(self.wind_mul / 1.5, 0.05)
        elif key == glfw.KEY_PERIOD:
            self.time_mul = min(self.time_mul * 2.0, 32.0)
        elif key == glfw.KEY_COMMA:
            self.time_mul = max(self.time_mul / 2.0, 0.125)
        elif key == glfw.KEY_P:
            self.screenshot(Path(f"clouds_{PRESETS[self.type_i][0].lower()}_{int(time.time())}.png"))

    def _on_mouse(self, win, button, action, mods):
        if button == glfw.MOUSE_BUTTON_LEFT:
            self.dragging = action == glfw.PRESS
            self.last_cursor = glfw.get_cursor_pos(win)

    def _on_cursor(self, win, x, y):
        if self.dragging:
            lx, ly = self.last_cursor
            self.cam[3] -= (x - lx) * 0.15
            self.cam[4] = max(-89.0, min(89.0, self.cam[4] - (y - ly) * 0.15))
            self.cam_target = None
        self.last_cursor = (x, y)

    def _rotation(self):
        yaw, pitch = math.radians(self.cam[3]), math.radians(self.cam[4])
        cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        return ry @ rx

    def _update(self, dt: float):
        k = 1.0 - math.exp(-dt * 2.5)
        for key in PARAM_KEYS:
            self.params[key] = lerp(self.params[key], self.target[key], k)
        if self.cam_target is not None:
            self.cam = [lerp(a, b, k) for a, b in zip(self.cam, self.cam_target)]
        if self.sun_target is not None:
            self.sun_az = lerp(self.sun_az, self.sun_target[0], k)
            self.sun_el = lerp(self.sun_el, self.sun_target[1], k)

        w = self.win
        rot = self._rotation()
        fwd, right = -rot[:, 2], rot[:, 0]
        fwd_h = np.array([fwd[0], 0.0, fwd[2]])
        if np.linalg.norm(fwd_h) > 1e-4:
            fwd_h /= np.linalg.norm(fwd_h)
        speed = 400.0 * (8.0 if glfw.get_key(w, glfw.KEY_LEFT_SHIFT) else 1.0) * dt
        move = np.zeros(3)
        if glfw.get_key(w, glfw.KEY_W): move += fwd
        if glfw.get_key(w, glfw.KEY_S): move -= fwd
        if glfw.get_key(w, glfw.KEY_D): move += right
        if glfw.get_key(w, glfw.KEY_A): move -= right
        if glfw.get_key(w, glfw.KEY_E): move[1] += 1
        if glfw.get_key(w, glfw.KEY_Q): move[1] -= 1
        if move.any():
            self.cam_target = None
            for i in range(3):
                self.cam[i] += move[i] * speed
            self.cam[1] = max(2.0, self.cam[1])
        sun_rate = 30.0 * dt
        if glfw.get_key(w, glfw.KEY_LEFT): self.sun_az -= sun_rate; self.sun_target = None
        if glfw.get_key(w, glfw.KEY_RIGHT): self.sun_az += sun_rate; self.sun_target = None
        if glfw.get_key(w, glfw.KEY_UP): self.sun_el = min(89.0, self.sun_el + sun_rate); self.sun_target = None
        if glfw.get_key(w, glfw.KEY_DOWN): self.sun_el = max(-5.0, self.sun_el - sun_rate); self.sun_target = None

        if not self.paused:
            self._advance(dt * self.time_mul)

    def _reset_motion(self):
        self.weather_off = np.zeros(3)
        self.weather_off2 = np.zeros(3)
        self.base_off = np.zeros(3)
        self.detail_off = np.zeros(3)

    def _advance(self, dt: float):
        """Drift, grow and dissolve the clouds by dt simulated seconds.

        Offsets are integrated in tile units, so changing the wind or cloud type
        never makes the sky jump, and wrapping them keeps float32 precision.
        """
        p = self.params
        wind = p["wind"] * self.wind_mul * dt * np.array([1.0, 0.25])
        stretch = np.array(p["stretch"])
        rise = p["rise"] * dt
        phase = 0.25 * dt / p["life"]      # the weather noise has 4 cells per tile

        wx, wz = wind * 0.6 / p["weather_tile"]
        bx, bz = wind / p["base_tile"] / stretch
        dx, dz = wind * 1.4 / p["detail_tile"] / np.sqrt(stretch)
        self.weather_off = (self.weather_off + (wx, wz, phase)) % 1.0
        self.weather_off2 = (self.weather_off2 + (wx * 0.37, wz * 0.37, phase * 0.6)) % 1.0
        self.base_off = (self.base_off + (bx, -rise / p["base_tile"], bz)) % 1.0
        self.detail_off = (self.detail_off + (dx, -1.5 * rise / p["detail_tile"], dz)) % 1.0

    # -- rendering -------------------------------------------------------
    def render(self):
        win_size = self._ensure_fbo()
        assert self.fbo is not None
        prog = self.cloud_prog
        for key, uname in UNIFORM_NAMES.items():
            v = self.params[key]
            if key == "coverage":
                v = max(0.0, min(1.0, v + self.cov_offset))
            if uname in prog:
                prog[uname] = v
        az, el = math.radians(self.sun_az), math.radians(self.sun_el)
        sun = (math.sin(az) * math.cos(el), math.sin(el), -math.cos(az) * math.cos(el))
        prog["uSunDir"] = sun
        prog["uCamPos"] = tuple(self.cam[:3])
        cam_rot = prog["uCamRot"]
        assert isinstance(cam_rot, moderngl.Uniform)
        cam_rot.write(self._rotation().T.astype("f4").tobytes())
        prog["uFovTan"] = math.tan(math.radians(65.0) / 2)
        prog["uRes"] = self.fb_size
        prog["uWeatherOff"] = tuple(self.weather_off)
        prog["uWeatherOff2"] = tuple(self.weather_off2)
        prog["uBaseOff"] = tuple(self.base_off)
        prog["uDetailOff"] = tuple(self.detail_off)
        prog["uSteps"] = self.STEPS[self.steps_i]

        self.base_tex.use(0)
        self.detail_tex.use(1)
        self.fbo.use()
        self.cloud_vao.render(moderngl.TRIANGLES, vertices=3)

        self.ctx.screen.use()
        self.ctx.viewport = (0, 0, *win_size)
        self.color.use(2)
        self.blit_vao.render(moderngl.TRIANGLES, vertices=3)

    def screenshot(self, path: Path):
        w, h = glfw.get_framebuffer_size(self.win)
        data = self.ctx.screen.read(viewport=(0, 0, w, h), components=3)
        save_png(path, w, h, data)
        print(f"Saved {path}")

    def run(self):
        if __doc__:  # None under python -OO
            print(__doc__.split("Controls", 1)[1].join(["Controls", ""]))
        last = time.perf_counter()
        fps_t, frames = last, 0
        while not glfw.window_should_close(self.win):
            now = time.perf_counter()
            dt = min(now - last, 0.1)
            last = now
            glfw.poll_events()
            self._update(dt)
            self.render()
            glfw.swap_buffers(self.win)
            frames += 1
            if now - fps_t > 0.5:
                fps = frames / (now - fps_t)
                fps_t, frames = now, 0
                glfw.set_window_title(
                    self.win,
                    f"Volumetric Clouds — [{self.type_i + 1}] {PRESETS[self.type_i][0]}  |  "
                    f"{fps:.0f} fps  |  scale {self.SCALES[self.scale_i]:.2f}  |  "
                    f"{self.STEPS[self.steps_i]} steps  |  time {self.time_mul:g}x  |  {self.renderer}")
        glfw.terminate()

    def render_all(self, out_dir: Path, sim_time: float = 0.0):
        out_dir.mkdir(parents=True, exist_ok=True)
        self.scale_i = len(self.SCALES) - 1
        for i, (name, p) in enumerate(PRESETS):
            self.params = {k: p[k] for k in PARAM_KEYS}
            self.cam = list(p["cam"])
            self.sun_az, self.sun_el = p["sun"]
            self._reset_motion()
            self._advance(sim_time)
            self.render()
            self.ctx.finish()
            frames = 20
            t0 = time.perf_counter()
            for _ in range(frames):
                self.render()
            self.ctx.finish()
            ms = (time.perf_counter() - t0) * 1000 / frames
            self.screenshot(out_dir / f"{i + 1}_{name.lower()}.png")
            print(f"   {name}: {ms:.1f} ms")
        glfw.terminate()


def main():
    ap = argparse.ArgumentParser(description="Volumetric cloud renderer")
    ap.add_argument("--type", type=int, default=1, help="initial cloud type 1-%d" % len(PRESETS))
    ap.add_argument("--size", default="1600x900", help="window size WxH")
    ap.add_argument("--screenshots", type=Path, help="render all types to this directory and exit")
    ap.add_argument("--time", type=float, default=0.0,
                    help="simulated seconds to advance before --screenshots (default 0)")
    args = ap.parse_args()
    w, h = (int(v) for v in args.size.lower().split("x"))
    app = CloudApp(w, h, (args.type - 1) % len(PRESETS), visible=args.screenshots is None)
    if args.screenshots:
        app.render_all(args.screenshots, args.time)
    else:
        app.run()


if __name__ == "__main__":
    main()
