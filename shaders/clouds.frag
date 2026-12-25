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
