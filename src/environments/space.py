"""Space environment: Mars, Earth, asteroid belt, star environment and the matching composites (atmosphere, stars, sun flare).

HOW IT WORKS
  Planets are *pre-lit*: a numba shader evaluates relief, shadows, clouds, ocean and city lights once per frame at (super-sampled) screen
  resolution, exactly where the camera looks, and maps the result on real displaced geometry as an emissive texture. That gives detail at every
  altitude, no path-tracing noise, and real planet bounce on everything else in the scene. Air is added after render() by atmosphere().
  All planet lengths scale with `radius` (scene units): a planet of any size at any distance looks the same as the real one.
COORDINATES  Metres, Y up. Planet-fixed frame: north = +Y, lon 0 = +Z, east = +X. rot (3x3) maps planet-fixed -> world; build it with face_rot().
SUN  sun_dir = unit vector pointing TOWARDS the sun, everywhere. SUN = irradiance (linear rgb) shared by env, planets, atmosphere and flare.
USE  rot = face_rot(cam.pos, c, lon, lat); mars_globe(sc, c, r, sd, cam, W, H, rot); asteroid_field(sc, t, cam, max(W, H)); sc.env_array(star_env(sd))
     o = render(sc, cam, W, H, spp); o = stars(o, cam); o = atmosphere(o, cam, c, r, 'mars', sd); o = sun(o, cam, sd, [(c, r, 'mars')]); post.finish(o['rgb'])
     A far Mars that only has to be a backdrop: mars_plate(cam, W, H, c, r, sd, rot) -> (rgb without air, coverage), no renderer needed (see backdrop() in scenes/s05_race.py).
     Keep planets nearer than 1e7 units (camera far clip): radius 1e6 works. shot_opening / shot_earth_limb / shot_race below are complete examples.
"""
import os, functools, zlib, numpy as np, numba as nb, cv2, mitsuba as mi
from ..core import geo as g
from ..core.timeline import rng, smooth, lerp
from ..rendering import render as R
from ..rendering.materials import Mat, ph, micro, srgb
A = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../assets')); CACHE = '/dev/shm/hs_cache'
SUN = np.array([1., .965, .915]) * 6.                      # grey 0.18 facing the sun -> radiance ~0.34
RKM = {'mars': 3389.5, 'earth': 6371.}; TOP = {'mars': 110., 'earth': 100.}; KIND = {'earth': 0, 'mars': 1}
_n = g.norm; noise3 = g.noise3

def _cached(name, fn):
    """numpy arrays -> /dev/shm/hs_cache/space_<name>.npz (atomic, shared by every process)."""
    p = f'{CACHE}/space_{name}.npz'
    if not os.path.exists(p):
        os.makedirs(CACHE, exist_ok=True); r = fn(); q = f'{p}.{os.getpid()}.npz'; np.savez(q, **r); os.replace(q, p)
    with np.load(p) as z: return {k: z[k] for k in z.files}

# =============================================================== shared numba helpers
_f = dict(cache=True, fastmath=True)
@nb.njit(**_f)
def _ss(x, a, b): x = min(max((x - a) / (b - a), 0.), 1.); return x * x * (3 - 2 * x)
@nb.njit(**_f)
def _nz(x, y, z, lam, s): return noise3(x / lam, y / lam, z / lam, s)
@nb.njit(**_f)
def _oct(x, y, z, l0, l1, gain, rd, s):
    """fbm of a point in km from wavelength l0 down to l1 (smooth octave fade = no popping when the camera moves). rd: 0 plain, 1 ridged, 2 billow."""
    t = 0.; a = 1.; l = l0; k = 0
    while l > l1 * .5 and k < 20:
        n = noise3(x / l + k * 7.3, y / l - k * 3.1, z / l + k * 1.7, s + k)
        if rd == 1: n = 1 - 2 * abs(n); n = n * abs(n)
        elif rd == 2: n = 2 * abs(n) - .5
        t += a * n * min(1., l / l1 * 2 - 1.); a *= gain; l *= .49; k += 1
    return t
@nb.njit(**_f)
def _bs(d, o, w, h, u, v):
    """Smooth (B-spline) sample of one pyramid level; wraps in longitude."""
    x = u * w - .5; y = min(max(v * h - .5, 0.), h - 1.); i = int(np.floor(x)); j = int(np.floor(y)); fx = x - i; fy = y - j; r = 0.
    ax = ((1 - fx) ** 3 / 6, (3 * fx ** 3 - 6 * fx * fx + 4) / 6, (-3 * fx ** 3 + 3 * fx * fx + 3 * fx + 1) / 6, fx ** 3 / 6)
    ay = ((1 - fy) ** 3 / 6, (3 * fy ** 3 - 6 * fy * fy + 4) / 6, (-3 * fy ** 3 + 3 * fy * fy + 3 * fy + 1) / 6, fy ** 3 / 6)
    for b in range(4):
        q = o + min(max(j + b - 1, 0), h - 1) * w; s = 0.
        for a in range(4): s += ax[a] * d[q + (i + a - 1) % w]
        r += ay[b] * s
    return r
@nb.njit(**_f)
def _tex(d, O, w0, h0, u, v, lod):
    """Trilinear pyramid lookup."""
    lod = min(max(lod, 0.), len(O) - 1.001); l = int(lod); f = lod - l; a = _bs(d, O[l], w0 >> l, h0 >> l, u, v)
    return a if f < .02 else a * (1 - f) + f * _bs(d, O[l + 1], w0 >> (l + 1), h0 >> (l + 1), u, v)
def _pyr(im, n=7):
    """(H,W) array -> flat pyramid + offsets."""
    o = []; L = []; k = 0; dt = im.dtype
    for _ in range(n): o.append(k); L.append(im.ravel()); k += im.size; im = cv2.resize(im.astype(np.float32), (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA); im = im.astype(dt)
    return np.concatenate(L), np.array(o, np.int64)

# =============================================================== MARS: global relief and tone (8192x4096), cached
_KM = 59.157                                               # km per degree
_VALLES = np.array([                                       # lon0 lat0 lon1 lat1 halfwidth0 halfwidth1 depth(km): the real canyon system
    (-101, -7.2, -92, -7.0, 14, 34, 3.6), (-92, -6.8, -79, -8.2, 42, 50, 7.2), (-90, -4.6, -80, -5.6, 26, 34, 5.2), (-79, -8.6, -71, -11, 74, 96, 7.6),
    (-71, -11.4, -58, -13.6, 58, 52, 7.4), (-58, -13.6, -50, -13.2, 60, 105, 6.6), (-50, -13.6, -40, -11.5, 120, 105, 4.6), (-40, -11.5, -33, -4, 90, 60, 3.2),
    (-77.5, -6.4, -69, -6.8, 58, 62, 6.8), (-75, -4.2, -69.5, -4.2, 46, 40, 6.6), (-78.4, -1.1, -73.8, -1.2, 34, 32, 5.6), (-66, -7.6, -59, -8.8, 14, 20, 2.0), (-64, 1, -60, -.4, 34, 30, 3.8),
    (-36, -3, -29, 6, 46, 40, 1.8), (-29, 6, -18, 16, 38, 60, 1.3), (-41, 1, -42, 14, 44, 70, 1.3), (-76, 14, -72, 23, 50, 60, 1.9), (-72, 23, -58, 24.5, 58, 80, 1.7), (-58, 24.5, -46, 21, 80, 130, .9)], float)
_VOLC = np.array([(-133.8, 18.65, 330, 21., 38, 2.4, 5.), (-104.1, 11.9, 250, 14.5, 26, 2.6, 0.), (-112.9, 1.5, 205, 12., 27, 3., 0.), (-120.1, -8.3, 250, 14.5, 58, 1.2, 0.), (147.2, 25., 135, 11., 9, .6, 0.),
                  (-109.6, 40.5, 640, 5., 50, .7, 0.), (-90.5, 13.5, 85, 5.5, 32, 2., 0.), (-97, 23.6, 60, 4., 12, .8, 0.), (150.3, 18.8, 78, 3.6, 12, .8, 0.)], float)  # lon lat radius height caldera_r caldera_d scarp
_BASIN = np.array([(70.5, -42.4, 1180, 7.8, 1.6), (-43.2, -49.7, 520, 4.8, 1.1), (88, 13.5, 700, 3.8, .5), (0, 0, 1, 0, 0)], float)
_DICH = np.array([(-180, -14), (-150, -12), (-120, -8), (-90, 20), (-66, 14), (-40, 2), (-20, 18), (0, 36), (30, 41), (60, 33), (82, 18), (100, 6), (125, -2), (150, -6), (180, -14)], float)

@nb.njit(parallel=True, **_f)
def _dem_base(W, H, VA, VO, BA, DI):
    out = np.zeros((H, W), np.float32); hi = np.zeros((H, W), np.float32); Rk = 3389.5
    for j in nb.prange(H):
        la = (.5 - (j + .5) / H) * np.pi; cl = np.cos(la); sl = np.sin(la); latd = np.degrees(la)
        for i in range(W):
            lo = ((i + .5) / W - .5) * 2 * np.pi; lond = np.degrees(lo); x = cl * np.sin(lo) * Rk; y = sl * Rk; z = cl * np.cos(lo) * Rk
            wa = _oct(x, y, z, 700., 60., .55, 0, 11); wb = _oct(x, y, z, 640., 60., .55, 0, 31)
            k = 0
            while k < len(DI) - 2 and lond > DI[k + 1, 0]: k += 1
            f = (lond - DI[k, 0]) / (DI[k + 1, 0] - DI[k, 0]); lb = DI[k, 1] * (1 - f) + DI[k + 1, 1] * f
            m = _ss(lb - latd + wa * 13, -5., 6.); hs = m
            rough = _oct(x, y, z, 420., 9., .52, 1, 51); soft = _oct(x, y, z, 520., 40., .5, 0, 71)
            h = -3.6 + 5.0 * m + soft * (.35 + .8 * m) + rough * (.10 + .62 * m)
            wr = 1 - abs(_oct(x + 60 * wa, y, z, 150., 60., .4, 0, 91)) * 7                         # wrinkle ridges on the lava plains
            h += .22 * max(wr, 0.) ** 2 * (1 - m)
            q = np.hypot((lond + 104) * cl / 42., (latd - 2) / 38.); th = np.exp(-q * q * 1.5); h += 5.2 * th; hs *= 1 - .85 * _ss(th, .25, .6)   # Tharsis rise, young surface
            h += .30 * m * _oct(x, y, z, 70., 6., .6, 1, 61)
            ar = np.arctan2(latd - 2, (lond + 104) * cl) + .10 * wa + .05 * wb; fo = 1 - abs(noise3(ar * 13, q * 3.1, 0., 45)) * 7; h -= .28 * _ss(fo, 0., 1.) * _ss(q, .22, .4) * (1 - _ss(q, .8, 1.25)) * _ss(noise3(ar * 5, q * 3, 3., 46), .05, .45)   # a few faint, bent radial fossae
            for b in range(3):
                a = np.radians(BA[b, 0]); c = np.radians(BA[b, 1]); r = np.arccos(min(max(sl * np.sin(c) + cl * np.cos(c) * np.cos(lo - a), -1.), 1.)) * Rk / BA[b, 2] * (1 + .1 * wa + .07 * wb)
                h -= BA[b, 3] * (1 - _ss(r, .55, 1.05)); h += BA[b, 4] * np.exp(-((r - 1.12) / .16) ** 2) * (1 + rough); hs *= 1 - .7 * (1 - _ss(r, .6, .85))
            for b in range(len(VO)):
                a = np.radians(VO[b, 0]); c = np.radians(VO[b, 1]); ca = sl * np.sin(c) + cl * np.cos(c) * np.cos(lo - a)
                r = np.arccos(min(max(ca, -1.), 1.)) * Rk
                if r < VO[b, 2] * 1.6:
                    r *= 1 + .07 * wa; q = r / VO[b, 2]; an = np.arctan2(la - c, (lo - a) * cl); fl = _oct(an * 420, r * .35, b * 99., 60., 7., .55, 1, 111) * .22 * (1 - _ss(q, .8, 1.3))
                    h = h + VO[b, 3] * max(1 - q, 0.) ** 1.25 + fl * _ss(r, VO[b, 4], VO[b, 4] * 1.6) + VO[b, 6] * (1 - _ss(q + .06 * wb, .93, 1.)) - VO[b, 6] * .55 * (1 - _ss(q, .3, .93))
                    cq = r * (1 + .12 * wb); h -= VO[b, 5] * (1 - _ss(cq, VO[b, 4] * .8, VO[b, 4])) + VO[b, 5] * .4 * (1 - _ss(np.hypot(r * np.cos(an) - VO[b, 4] * .35, r * np.sin(an)), VO[b, 4] * .3, VO[b, 4] * .42)); hs *= _ss(q, .9, 1.4)
            if -112 < lond < -8 and -26 < latd < 36:
                gl = _oct(x, y, z, 46., 6., .62, 1, 131); g2 = _oct(x, y, z, 150., 40., .5, 0, 151); dp = 0.; edge = 0.; near = 9.
                for b in range(len(VA)):
                    ax = VA[b, 0]; ay = VA[b, 1]; bx = VA[b, 2] - ax; by = VA[b, 3] - ay; px = lond - ax; py = latd - ay; t = min(max((px * bx + py * by) / (bx * bx + by * by), 0.), 1.)
                    d = np.hypot((px - t * bx) * cl, py - t * by) * _KM; hw = VA[b, 4] * (1 - t) + VA[b, 5] * t
                    if d < hw * 2.6 + 260:
                        hw *= 1.35; q = (d + g2 * 34 + gl * (7 + 10 * min(1., hw / 50))) / hw; wall = 1 - _ss(q, .22, 1.18); fl = 1 - _ss(q, .2, .6); near = min(near, max(d - hw * .8, 0.) / 210.)
                        e = VA[b, 6] * (.66 * wall + .26 * fl); w_ = max(1. - abs(dp - e) / 1.4, 0.); dp = max(dp, e) + .35 * w_ * w_ * (min(dp, e) > .01); edge = max(edge, wall)       # soft union, no crease where two troughs meet
                if near < 1.:                                                                # branching side valleys: meandering zero lines of two noise fields, they fade away from the trunk
                    b1 = 1 - abs(_oct(x + 22 * wa, y, z, 190., 22., .52, 0, 211)) * 6.5; b2 = 1 - abs(_oct(x, y + 18 * wb, z, 84., 12., .55, 0, 223)) * 5.; dp += (1 - near) ** 1.4 * (1 - _ss(edge, .2, .9)) * (2.3 * _ss(b1, 0., 1.) + 1.0 * _ss(b2, .1, 1.) * _ss(b1, -1.6, .4)) * (.6 + .8 * _ss(g2, -.2, .3))
                mesa = _ss(_oct(x, y, z, 85., 12., .5, 0, 171), .05, .3) * 2.1 * _ss(dp, 3.2, 6.)
                h += -dp + mesa + edge * (.35 * gl + .22 * _oct(x, y, z, 14., 5., .6, 2, 191)); hs *= 1 - .92 * _ss(dp, .3, 1.5)
            cap = _ss(latd + wa * 2.4, 78., 84.); sp = np.sin(7 * lo + (90 - latd) * 1.55 + 1.6 * wb); h += cap * (2.1 + .5 * _ss(sp, -.2, .7) + .1 * rough)
            cs = _ss(-latd + wb * 3, 82., 87.); h += cs * (1.4 + .35 * _ss(np.sin(5 * lo - (90 + latd) * 2.1 + 2 * wa), -.1, .6)); hs *= 1 - max(cap, cs)
            out[j, i] = h; hi[j, i] = hs
    return out, hi

@nb.njit(parallel=True, **_f)
def _dem_craters(dem, tone, C):
    """C: rows (lon, lat, radius km, freshness 0-1, seed) sorted big -> small. Bands in parallel, order preserved."""
    H, W = dem.shape; Rk = 3389.5; nb_ = 32; kpx = np.pi * Rk / H
    base = np.empty(len(C), np.float32)
    for c in range(len(C)): base[c] = dem[min(int((.5 - C[c, 1] / 180) * H), H - 1), int((C[c, 0] / 360 + .5) * W) % W]
    for b in nb.prange(nb_):
        j0 = b * H // nb_; j1 = (b + 1) * H // nb_
        for c in range(len(C)):
            r = C[c, 2]; ext = 2.6 * r; jc = (.5 - C[c, 1] / 180) * H; dj = ext / kpx + 1
            if jc + dj < j0 or jc - dj >= j1: continue
            la = np.radians(C[c, 1]); lo = np.radians(C[c, 0]); cx = np.cos(la) * np.sin(lo); cy = np.sin(la); cz = np.cos(la) * np.cos(lo); fr = C[c, 3]; s = int(C[c, 4]); D = 2 * r
            dep = (.2 * D if D < 7 else .36 * D ** .49) * (.12 + .88 * fr); flat = _ss(D, 12., 45.) * .62; rim = dep * (.22 + .1 * fr); pk = _ss(D, 28., 60.) * (1 - _ss(D, 140., 220.)) * dep * .38 * fr
            for j in range(max(int(jc - dj), j0), min(int(jc + dj) + 1, j1)):
                a = (.5 - (j + .5) / H) * np.pi; ca = max(np.cos(a), 1e-3); sa = np.sin(a); di = min(int(ext / (kpx * ca)) + 2, W // 2); ic = int((C[c, 0] / 360 + .5) * W)
                for ii in range(ic - di, ic + di):
                    i = ii % W; o = ((i + .5) / W - .5) * 2 * np.pi; x = ca * np.sin(o); y = sa; z = ca * np.cos(o); d2 = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2; q = np.sqrt(d2) * Rk / r
                    if q > 2.6: continue
                    w = noise3(x * Rk / (r * .8), y * Rk / (r * .8), z * Rk / (r * .8), s); q *= 1 + .16 * w * (1 - .4 * fr); h = dem[j, i]
                    if q < 1:
                        t = max((q - flat) / (1 - flat), 0.); p = -dep + (dep + rim) * t ** 1.7 + pk * max(1 - q / .24, 0.) ** 1.4 * (1 + w); k = .92 * (1 - .75 * _ss(q, .75, 1.)); mx = _ss(D, 35., 80.); h = h * (1 - k * mx) + (h * .15 + base[c] * .85) * k * mx + p
                        tone[j, i] += -.10 * (1 - _ss(q, .2, .8)) * (s % 5 == 0) + .02 * w
                    else:
                        e = np.exp(-(q - 1) * 3.1) * (1 - _ss(q, 1.9, 2.6)); h += rim * e * (1 + .5 * w);
                        if fr > .82: tone[j, i] += .07 * e * (1 + 2 * w)
                    dem[j, i] = h

def _mars_craters():
    r = rng('mars-craters'); A_ = 4 * np.pi * 3389.5 ** 2 / 1e6; n = int(1620 * A_ * .9); D = np.minimum(5.2 * r.random(n) ** (-1 / 1.85), 330); D = D[r.random(n) < np.where(D > 120, .55, 1)]; n = len(D)
    y = r.uniform(-1, 1, n); lon = r.uniform(-180, 180, n); C = np.c_[lon, np.degrees(np.arcsin(y)), D / 2, r.random(n) ** 1.6, r.integers(0, 1 << 20, n)]; return C[np.argsort(-C[:, 2])], r.random(n)

def _bake_mars():
    W, H = 8192, 4096; dem, hi = _dem_base(W, H, _VALLES, _VOLC, _BASIN, _DICH); C, u = _mars_craters()
    j = np.clip((.5 - C[:, 1] / 180) * H, 0, H - 1).astype(int); i = ((C[:, 0] / 360 + .5) * W).astype(int) % W; C = C[(u < .07 + .93 * hi[j, i] ** 1.5) & ~((C[:, 2] > 24) & (C[:, 0] > -108) & (C[:, 0] < -22) & (np.abs(C[:, 1] + 6) < 13))]
    tone = np.zeros((H, W), np.float32); _dem_craters(dem, tone, C)
    cav = dem - cv2.GaussianBlur(dem, (0, 0), 5); d, o = _pyr(np.clip(dem * 1000, -32000, 32000).astype(np.int16)); del dem
    # tone 0 dark basalt .. 1 bright dust, from the NASA Viking mosaic, un-pixelated by a warped lookup + relief-driven and wind-streak detail
    x = cv2.imread(f'{A}/textures/planets/mars_nasa_viking_1440.jpg').astype(np.float32)[..., ::-1] / 255; x = srgb(x).astype(np.float32); l = x @ np.array([.35, .5, .15], np.float32); a, b = np.percentile(l[90:630], [.4, 99.4]); l = np.clip((l - a) / (b - a), 0, 1.25)
    l[:62] = cv2.GaussianBlur(l[62:63], (0, 0), 30); l[-38:] = cv2.GaussianBlur(l[-39:-38], (0, 0), 30); l = l - .35 * (l - cv2.GaussianBlur(l, (0, 0), 1.6))    # polar streak artefacts out, baked light down
    ice = np.zeros((2048, 4096), np.float32); T_ = _mars_tone(l.astype(np.float32), cv2.resize(tone, (4096, 2048), interpolation=cv2.INTER_AREA), cv2.resize(cav, (4096, 2048), interpolation=cv2.INTER_AREA), cv2.resize(hi, (4096, 2048), interpolation=cv2.INTER_AREA), ice)
    t, to = _pyr((np.clip(T_, 0, 1.2) / 1.2 * 65535).astype(np.uint16), 6); c, _ = _pyr((np.clip(ice, 0, 1) * 65535).astype(np.uint16), 6); return dict(dem=d, demo=o, tone=t, toneo=to, ice=c)
@nb.njit(parallel=True, **_f)
def _mars_tone(L, cr, cav, hi, ice):
    H, W = cr.shape; h0, w0 = L.shape; out = np.empty((H, W), np.float32); Rk = 3389.5; F = L.ravel()
    for j in nb.prange(H):
        la = (.5 - (j + .5) / H) * np.pi; cl = np.cos(la); sl = np.sin(la); latd = np.degrees(la)
        for i in range(W):
            lo = ((i + .5) / W - .5) * 2 * np.pi; x = cl * np.sin(lo) * Rk; y = sl * Rk; z = cl * np.cos(lo) * Rk
            wx = _oct(x, y, z, 130., 8., .62, 0, 201); wy = _oct(x, y, z, 120., 8., .62, 0, 221); u = lo / (2 * np.pi) + .5 + wx * 13 / (Rk * 2 * np.pi * max(cl, .15)); v = (j + .5) / H + wy * 13 / (Rk * np.pi)
            t = _bs(F, 0, w0, h0, u - np.floor(u), v); s = lo * Rk * cl
            ws = .9 * noise3(x / 1500, y / 1500, z / 1500, 77); cw = np.cos(ws); sw = np.sin(ws); st = _oct((s * cw + y * sw) * .22 + 30 * wy, y * cw - s * sw + 14 * wx, 0., 130., 6., .55, 0, 241); mott = _oct(x, y, z, 60., 5., .62, 0, 261)       # wind streaks, mottling
            t += .055 * st + .10 * mott + cr[j, i] + min(max(cav[j, i], -.5), .5) * .16
            wn = _oct(x, y, z, 600., 10., .6, 0, 281); sp = np.sin(7 * lo + (90 - latd) * 1.55 + 1.6 * _oct(x, y, z, 640., 60., .55, 0, 31))
            n = _ss(latd + wn * 5, 77.5, 80.5) * (1 - .8 * _ss(-sp, .35, .75) * _ss(latd, 79., 82.) * (1 - _ss(latd, 87., 89.))); n = max(n, .55 * _ss(latd + wn * 9, 72., 77.) * _ss(mott, -.25, .2))
            so = max(_ss(-latd + wn * 9, 79., 82.), .5 * _ss(-latd + wn * 14, 70., 77.) * _ss(mott, -.2, .25)); ice[j, i] = max(n, so)
            t -= .35 * np.exp(-((latd + wn * 4 - 74) / 4.5) ** 2)                                                            # dark circumpolar erg
            out[j, i] = t
    return out
@functools.lru_cache(None)
def mars_maps(): return _cached('mars_v3', _bake_mars)

# =============================================================== ATMOSPHERE (single scattering + isotropic multi-scatter term)
@nb.njit(**_f)
def _dens(h, k):
    if k == 0: return np.exp(-h / 8.), np.exp(-h / 1.2), max(0., 1 - abs(h - 25.) / 15.)
    return np.exp(-((h - 44.) / 8.) ** 2) + .4 * np.exp(-((h - 62.) / 4.) ** 2), np.exp(-h / 10.5) * (1 - _ss(h, 40., 85.)), 0.
# rows: scatter0, scatter1, extinction0, extinction1, extinction2 (per km); g of species 1
_ATM = {'earth': (np.array([[6.1e-3, 13.6e-3, 27.5e-3], [3.996e-3] * 3, [6.1e-3, 13.6e-3, 27.5e-3], [8.396e-3] * 3, [.650e-3, 1.881e-3, .085e-3]]), np.array([.80, .80, .80])),
        'mars': (np.array([[1.1e-4, 1.35e-4, 1.8e-4], [.0104, .0086, .0062], [1.1e-4, 1.35e-4, 1.8e-4], [.0108, .0108, .0108], [0, 0, 0]]), np.array([.70, .745, .84]))}
@nb.njit(parallel=True, **_f)
def _tlut(Rk, top, k, S):
    nr, nm = 96, 256; T = np.empty((nr, nm, 3)); Hh = np.sqrt((Rk + top) ** 2 - Rk ** 2)
    for i in nb.prange(nr):
        rho = Hh * i / (nr - 1); r = np.sqrt(rho * rho + Rk * Rk)
        for j in range(nm):
            d0 = Rk + top - r; d = d0 + (rho + Hh - d0) * j / (nm - 1); mu = 1. if d < 1e-9 else min(max((Hh * Hh - rho * rho - d * d) / (2 * r * d), -1.), 1.); a = b = c = 0.; n = 80
            for q in range(n): t = (q + .5) / n * d; h = max(np.sqrt(r * r + t * t + 2 * r * mu * t) - Rk, 0.); x, y, z = _dens(h, k); a += x; b += y; c += z
            for w in range(3): T[i, j, w] = np.exp(-(a * S[2, w] + b * S[3, w] + c * S[4, w]) * d / n)
    return T
@nb.njit(**_f)
def _sunT(T, r, mu, Rk, top, sr):
    """Transmittance to the sun (soft over the solar disc radius sr, 0 behind the planet)."""
    Hh = np.sqrt((Rk + top) ** 2 - Rk ** 2); r = min(max(r, Rk + 1e-4), Rk + top); rho = np.sqrt(max(r * r - Rk * Rk, 0.)); mh = -rho / r; vis = _ss(mu - mh, -sr, sr); mu = max(mu, mh + 1e-5)
    dd = -r * mu + np.sqrt(max(r * r * (mu * mu - 1) + (Rk + top) ** 2, 0.)); d0 = Rk + top - r; y = min(max((dd - d0) / max(rho + Hh - d0, 1e-9), 0.), 1.) * (T.shape[1] - 1); x = rho / Hh * (T.shape[0] - 1)
    i = min(int(x), T.shape[0] - 2); j = min(int(y), T.shape[1] - 2); a = x - i; b = y - j; o0 = o1 = o2 = 0.
    for p, q, w in ((i, j, (1 - a) * (1 - b)), (i + 1, j, a * (1 - b)), (i, j + 1, (1 - a) * b), (i + 1, j + 1, a * b)): o0 += w * T[p, q, 0]; o1 += w * T[p, q, 1]; o2 += w * T[p, q, 2]
    return o0 * vis, o1 * vis, o2 * vis
@functools.lru_cache(None)
def _lut(kind): return _tlut(RKM[kind], TOP[kind], KIND[kind], _ATM[kind][0])
@nb.njit(**_f)
def _hit(o0, o1, o2, d0, d1, d2, r):
    b = o0 * d0 + o1 * d1 + o2 * d2; c = o0 * o0 + o1 * o1 + o2 * o2 - r * r; q = b * b - c
    if q < 0: return 1e30, -1e30, b
    s = np.sqrt(q); return -b - s, -b + s, b
@nb.njit(parallel=True, **_f)
def _air(D, o, L, Rk, top, k, S, G, T, sr, n, ms):
    """In-scatter (per unit sun irradiance) and view transmittance for every ray of D (h,w,3), origin o km, planet frame."""
    h_, w_ = D.shape[:2]; O = np.zeros((h_, w_, 3)); Q = np.ones((h_, w_, 3))
    for j in nb.prange(h_):
        for i in range(w_):
            d0, d1, d2 = D[j, i]; a, b, _ = _hit(o[0], o[1], o[2], d0, d1, d2, Rk + top); a = max(a, 0.)
            if b <= a: continue
            ga, gb, _ = _hit(o[0], o[1], o[2], d0, d1, d2, Rk)
            if ga > 0: b = min(b, ga)
            c = d0 * L[0] + d1 * L[1] + d2 * L[2]; dt = (b - a) / n; p0 = 3 / (16 * np.pi) * (1 + c * c) if k == 0 else (.35 * (1 - .75 ** 2) / (1 + .75 ** 2 - 1.5 * c) ** 1.5 + .65) / (4 * np.pi); od = np.zeros(3); I = np.zeros(3)
            for q in range(n):
                t = a + (q + .5) * dt; x = o[0] + d0 * t; y = o[1] + d1 * t; z = o[2] + d2 * t; r = np.sqrt(x * x + y * y + z * z); h = max(r - Rk, 0.); e0, e1, e2 = _dens(h, k); mu = (x * L[0] + y * L[1] + z * L[2]) / r
                tt = _sunT(T, r, mu, Rk, top, sr); tw = _ss(mu, -.22, .25)
                for w in range(3):
                    ex = (e0 * S[2, w] + e1 * S[3, w] + e2 * S[4, w]) * dt; g_ = G[w]; pm = (1 - g_ * g_) / (4 * np.pi * (1 + g_ * g_ - 2 * g_ * c) ** 1.5)
                    if k == 1: pm = .82 * pm + .18 * (1 - .36) / (4 * np.pi * (1 + .36 + 1.2 * c) ** 1.5)
                    sc = e0 * S[0, w] * (p0 + ms[w] * .08) * tt[w] + e1 * S[1, w] * (pm + ms[w] * .08) * tt[w] + (e0 * S[0, w] + e1 * S[1, w]) * ms[w] * .035 * tw * tw
                    tr = np.exp(-od[w]); I[w] += tr * sc * dt * ((1 - np.exp(-ex)) / ex if ex > 1e-6 else 1.); od[w] += ex
            if k == 0:                                                                 # night airglow, a thin green-ish shell near 90 km
                r0 = np.sqrt(max(o[0] ** 2 + o[1] ** 2 + o[2] ** 2 - (o[0] * d0 + o[1] * d1 + o[2] * d2) ** 2, 0.)); ag = 4.5e-5 * min(6 / np.sqrt(abs(1 - r0 / (Rk + 90.)) * 80 + .12), 9.) * (r0 < Rk + 95) * (1 if ga < 0 or ga > 1e29 else .25)
                I[0] += ag * .45; I[1] += ag; I[2] += ag * .42
            for w in range(3): O[j, i, w] = I[w]; Q[j, i, w] = np.exp(-od[w])
    return O, Q
_MS = {'earth': np.array([.22, .36, .58]), 'mars': np.array([1., .72, .42])}; _SR = {'earth': .00465, 'mars': .0031}

# =============================================================== MARS surface shader
@nb.njit(**_f)
def _cells(x, y, z, s, Rk, sd, dens):
    """Small craters: one octave of jittered 3-D cells of size s km projected on the sphere. Returns height km."""
    i = int(np.floor(x / s)); j = int(np.floor(y / s)); k = int(np.floor(z / s)); o = 0.
    for a in range(-1, 2):
        for b in range(-1, 2):
            for c in range(-1, 2):
                X = (i + a + .5) * s; Y = (j + b + .5) * s; Z = (k + c + .5) * s
                if abs(np.sqrt(X * X + Y * Y + Z * Z) - Rk) > s * .87: continue
                q = g._h(i + a, j + b, k + c, sd); u0 = (q & 1023) / 1023.; u1 = (q >> 10 & 1023) / 1023.; u2 = (q >> 20 & 1023) / 1023.; q = g._h(i + a, j + b, k + c, sd + 77); u3 = (q & 1023) / 1023.; u4 = (q >> 10 & 1023) / 1023.; u5 = (q >> 20 & 1023) / 1023.
                if u3 > dens: continue
                X = (i + a + u0) * s; Y = (j + b + u1) * s; Z = (k + c + u2) * s; l = np.sqrt(X * X + Y * Y + Z * Z)
                if abs(l - Rk) > s * .5: continue
                f = Rk / l; r = s * (.10 + .34 * u4 ** 2.2); t = np.sqrt((x - X * f) ** 2 + (y - Y * f) ** 2 + (z - Z * f) ** 2) / r
                if t < 2.4: o += r * .4 * (.25 + .75 * u5) * ((1.22 * t * t - 1) if t < 1 else .22 * np.exp(-(t - 1) * 3.2) * (1 - _ss(t, 1.8, 2.4)))
    return o
@nb.njit(parallel=True, **_f)
def _mars_h(D, F, dem, O, Rk):
    """Height km for unit dirs D (h,w,3), pixel footprint F km."""
    h_, w_ = F.shape; o = np.zeros((h_, w_), np.float32)
    for j in nb.prange(h_):
        for i in range(w_):
            x, y, z = D[j, i]; f = F[j, i]
            if f <= 0: continue
            u = np.arctan2(x, z) / (2 * np.pi) + .5; v = .5 - np.arcsin(min(max(y, -1.), 1.)) / np.pi; l = np.log2(max(f / 2.6, 1e-3)); a = _tex(dem, O, 8192, 4096, u, v, l) * .001; x *= Rk; y *= Rk; z *= Rk
            if f < 4:
                b = _tex(dem, O, 8192, 4096, u, v, 4.) * .001; ro = .35 + .65 * _ss(b, -3.2, .5) ; sl = min(abs(a - b) * .5, 1.); a += (_oct(x, y, z, 7.5, 2 * f, .5, 1, 301) * .05 * (ro + 1.6 * sl) + _oct(x, y, z, 11., 2 * f, .52, 0, 331) * .06 * ro)
                for q, s in enumerate((9., 4.2, 2.)):
                    if s * .3 > 1.5 * f: a += _cells(x, y, z, s, Rk, 401 + q, .55 * ro) * min(1., s * .3 / (1.5 * f) - 1)
            o[j, i] = a
    return o
@nb.njit(parallel=True, **_f)
def _mars_shade(D, Hk, F, V, L, dem, O, tone, TO, ice, T, Rk, top, sr, ex, E, fill, FD, ab=1.):
    """Pre-lit radiance (without view-path air). D unit dirs, V unit dirs to the camera, L to the sun, planet frame."""
    h_, w_ = F.shape; out = np.zeros((h_, w_, 3), np.float32)
    for jq in nb.prange(h_):
        j = np.int64(jq)
        for i in range(w_):
            f = F[j, i]
            if f <= 0: continue
            x, y, z = D[j, i]; i0 = i - 1 if i > 0 and F[j, i - 1] > 0 else i; i1 = i + 1 if i < w_ - 1 and F[j, i + 1] > 0 else i; j0 = j - 1 if j > 0 and F[j - 1, i] > 0 else j; j1 = j + 1 if j < h_ - 1 and F[j + 1, i] > 0 else j
            e = ex * (1 + .55 * max(np.log2(f / 2.6), 0.)); a = np.empty(3); b = np.empty(3); ha = 1 + Hk[j, i1] * e / Rk; hb = 1 + Hk[j, i0] * e / Rk; hc = 1 + Hk[j1, i] * e / Rk; hd = 1 + Hk[j0, i] * e / Rk
            for q in range(3): a[q] = D[j, i1, q] * ha - D[j, i0, q] * hb; b[q] = D[j1, i, q] * hc - D[j0, i, q] * hd
            n0 = a[1] * b[2] - a[2] * b[1]; n1 = a[2] * b[0] - a[0] * b[2]; n2 = a[0] * b[1] - a[1] * b[0]; l = np.sqrt(n0 * n0 + n1 * n1 + n2 * n2)
            if l < 1e-14: n0, n1, n2 = x, y, z
            else:
                s = 1 / l if n0 * x + n1 * y + n2 * z > 0 else -1 / l; n0 *= s; n1 *= s; n2 *= s
                if n0 * x + n1 * y + n2 * z < .25: n0 += x * .4; n1 += y * .4; n2 += z * .4; l = np.sqrt(n0 * n0 + n1 * n1 + n2 * n2); n0 /= l; n1 /= l; n2 /= l
            mus = x * L[0] + y * L[1] + z * L[2]; mu0 = n0 * L[0] + n1 * L[1] + n2 * L[2]; mv = max(n0 * V[j, i, 0] + n1 * V[j, i, 1] + n2 * V[j, i, 2], .04)
            u = np.arctan2(x, z) / (2 * np.pi) + .5; v = .5 - np.arcsin(min(max(y, -1.), 1.)) / np.pi; lod = np.log2(max(f / 5.2, 1e-3)); t = _tex(tone, TO, 4096, 2048, u, v, lod) / 65535 * 1.2; c = _tex(ice, TO, 4096, 2048, u, v, lod) / 65535
            sh = 1.
            if mu0 > 0 and mus < .75 and mus > -.05:                                   # cast shadows on the relief: march towards the sun
                h0 = Hk[j, i] * e; st = max(f * 1.2, 2.2); d = st * 1.2; lo_ = np.log2(max(f / 2.6, 1.)); occ = 1.
                for q in range(34):
                    X = x * (Rk + h0) + L[0] * d; Y = y * (Rk + h0) + L[1] * d; Z = z * (Rk + h0) + L[2] * d; r = np.sqrt(X * X + Y * Y + Z * Z)
                    if r - Rk > 24 * e: break
                    uu = np.arctan2(X, Z) / (2 * np.pi) + .5; vv = .5 - np.arcsin(min(max(Y / r, -1.), 1.)) / np.pi; hh = _tex(dem, O, 8192, 4096, uu, vv, lo_) * .001 * e; occ = min(occ, .5 + (r - Rk - hh) / (.012 * d + .12 * e)); d += st; st *= 1.13
                    if occ <= 0: break
                sh = max(min(occ, 1.), 0.)
            wx = x * Rk; wy = y * Rk; wz = z * Rk
            if f < 7: t += (.10 * _oct(wx, wy, wz, 14., 2 * f, .6, 0, 351) + .05 * _oct(wx * .3 + wy * .2, wy, wz * .3, 5., 2 * f, .6, 0, 371)) * _ss(7 - f, 0., 4.)
            t += .22 * (1 - (n0 * x + n1 * y + n2 * z)) * (1 if t < .5 else -1); t = min(max(.5 + (t - .5) * ab, 0.), 1.15); p = _ss(t, .0, .55); q_ = _ss(t, .45, 1.1); hue = noise3(wx / 900, wy / 900, wz / 900, 5)
            cr = .088 + p * .135 + q_ * .175; cg = .060 + p * .042 + q_ * (.108 + .02 * hue); cb = .050 + p * .006 + q_ * (.062 + .012 * hue)
            k = c * _ss(c + .3 * (n0 * x + n1 * y + n2 * z) - .3, .25, .6); cr += (.78 - cr) * k; cg += (.71 - cg) * k; cb += (.66 - cb) * k
            m = max(mu0, 0.); lam = (.45 * 2 * m / (m + mv) + .55 * m) * sh / np.pi * _ss(mu0, 0., .02); tr = _sunT(T, Rk + max(Hk[j, i], 0.), mus, Rk, top, sr * 1.5); sk = _ss(mus, -.16, .5) * (.55 + .45 * (n0 * x + n1 * y + n2 * z)) / np.pi
            nf = fill * (.03 + max(n0 * FD[0] + n1 * FD[1] + n2 * FD[2], 0.)) / np.pi
            out[j, i, 0] = cr * (E[0] * (lam * tr[0] + sk * .15) + nf * .8); out[j, i, 1] = cg * (E[1] * (lam * tr[1] + sk * .11) + nf * 1.); out[j, i, 2] = cb * (E[2] * (lam * tr[2] + sk * .08) + nf * 1.5)
    return out

# =============================================================== globe geometry shared by both planets
def face_rot(cam_pos, center, lon, lat, up=(0, 1, 0), roll=0.):
    """Rotation (3x3, planet -> world) that shows (lon, lat) at the sub-camera point with north towards `up`. Compute ONCE per shot and keep it while the camera moves."""
    z = _n(np.asarray(cam_pos, float) - np.asarray(center, float)); W_ = g.frame(z, up)[:3, :3]; P = g.R('x', lat) @ g.R('y', -lon); return W_ @ g.R('z', roll)[:3, :3] @ P[:3, :3]
def spin(rot, deg):
    """Extra rotation about the planet axis (e.g. deg = rate * t; the real rate is 0.004 deg/s)."""
    return rot @ g.R('y', deg)[:3, :3]
def _emissive(V, F, N, UV, tex, name):
    """Black surface with an emissive texture that is never light-sampled (no noise), but is still seen by bounces and reflections."""
    p = mi.Properties(); p['mesh_bsdf'] = mi.load_dict({'type': 'twosided', 'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': 0.}}})
    p['mesh_emitter'] = mi.load_dict({'type': 'area', 'sampling_weight': 0., 'radiance': {'type': 'bitmap', 'bitmap': mi.Bitmap(np.ascontiguousarray(tex, np.float32)), 'raw': True, 'wrap_mode': 'clamp'}})
    x = mi.Mesh(name, len(V), len(F), has_vertex_normals=True, has_vertex_texcoords=True, props=p); q = mi.traverse(x); q['vertex_positions'] = mi.Float(R._al(V, np.float32)); q['vertex_normals'] = mi.Float(R._al(N, np.float32))
    q['faces'] = mi.UInt32(R._al(F, np.uint32)); q['vertex_texcoords'] = mi.Float(R._al(UV, np.float32)); q.update(); return x
def _view(cam, W, H, ss, m, center, radius, Rk, rot):
    """Extended super-sampled camera rays in the planet frame. -> dirs (h,w,3), origin km, pixel angle, plate size"""
    w = int(round(W * (1 + 2 * m) * ss)); h = int(round(H * (1 + 2 * m) * ss)); t = 18. / cam.focal; L = max(W, H); x = ((np.arange(w) + .5) / ss - m * W - W / 2) / (L / 2) * t; y = -((np.arange(h) + .5) / ss - m * H - H / 2) / (L / 2) * t
    M = np.stack([cam.f, cam.r, cam.u]) @ rot; D = M[0] + x[None, :, None] * M[1] + y[:, None, None] * M[2]; D /= np.linalg.norm(D, axis=-1, keepdims=True); return D, (cam.pos - np.asarray(center, float)) @ rot / radius * Rk, 2 * t / L / ss
@nb.njit(parallel=True, **_f)
def _ground(D, o, ang, Rk, over):
    """Sphere hit (or closest point if the ray misses by < over km) -> unit positions, footprints km (<=0: nothing)."""
    h, w = D.shape[:2]; P = np.zeros((h, w, 3)); F = np.zeros((h, w))
    for j in nb.prange(h):
        for i in range(w):
            a, b, c = D[j, i]; t, t1, bb = _hit(o[0], o[1], o[2], a, b, c, Rk)
            if t > 1e29 or t < 0:
                if bb > 0: continue
                t = -bb
            x = o[0] + a * t; y = o[1] + b * t; z = o[2] + c * t; r = np.sqrt(x * x + y * y + z * z)
            if r > Rk + over: continue
            P[j, i, 0] = x / r; P[j, i, 1] = y / r; P[j, i, 2] = z / r; F[j, i] = t * ang / np.sqrt(max(-(a * x + b * y + c * z) / r, .06))
    return P, F
def _patch(cam, W, H, m, center, radius, Rk, rot, height, over, nphi=900, ns=260):
    """Displaced planet surface restricted to what the camera sees; uv = screen position in the plate."""
    c = np.asarray(center, float); e = cam.pos - c; dist = np.linalg.norm(e); B = g.frame(e)[:3, :3]; pm = np.arccos(min(radius / dist, 1.)) + np.arccos(Rk / (Rk + over)); t = 18. / cam.focal; L = max(W, H)
    def pt(ph, s, disp=None):
        q = pm * (1 - (1 - s) ** 1.7); d = (np.sin(q)[..., None] * (np.cos(ph)[..., None] * B[:, 0] + np.sin(ph)[..., None] * B[:, 1]) + np.cos(q)[..., None] * B[:, 2]); return d, c + d * radius * (1 + (0 if disp is None else disp[..., None] / Rk))
    def px(P): v = P - cam.pos; z = v @ cam.f; k = np.where(z > 1e-9 * radius, 1 / np.maximum(z, 1e-9 * radius), np.nan); return (v @ cam.r) * k / t * L / 2 + W / 2, H / 2 - (v @ cam.u) * k / t * L / 2
    a = np.linspace(0, 2 * np.pi, 720, endpoint=False); s = np.linspace(0, 1, 160); A2, S2 = np.meshgrid(a, s, indexing='ij'); _, P = pt(A2, S2); x, y = px(P)
    with np.errstate(invalid='ignore'): vis = (x > -m * W) & (x < W * (1 + m)) & (y > -m * H) & (y < H * (1 + m))
    if not vis.any(): return None
    va = vis.any(1); vs = np.flatnonzero(vis.any(0)); s0 = max(s[vs[0]] - 1 / 159, 0); s1 = min(s[vs[-1]] + 1 / 159, 1); full = va.all()
    if full: a0, a1 = 0, 2 * np.pi
    else:
        z = np.flatnonzero(~va); gaps = np.diff(np.r_[z, z[0] + 720]); gi = gaps.argmax() if gaps.max() > 1 else 0; k0 = z[gi]; k1 = z[gi] + gaps[gi]; a0, a1 = k0 * 2 * np.pi / 720, k1 * 2 * np.pi / 720
        run = np.sort(np.flatnonzero(va)); n_ = len(run); gp = np.diff(np.r_[run, run[0] + 720]); q = gp.argmax(); a0 = (run[(q + 1) % n_] - 1) * np.pi / 360; a1 = a0 + (720 - gp[q] + 2) * np.pi / 360
    a = np.linspace(a0, a1, nphi); s = np.linspace(s0, s1, ns); A2, S2 = np.meshgrid(a, s, indexing='ij'); d, _ = pt(A2, S2); hk = height(d @ rot, max(pm * (s1 - s0) / ns, 1e-9) * Rk); d, P = pt(A2, S2, hk); x, y = px(P)
    uv = np.stack([(x / W + m) / (1 + 2 * m), (y / H + m) / (1 + 2 * m)], -1).reshape(-1, 2); F = g.grid_faces(nphi, ns); F = F[np.isfinite(uv[F]).all((1, 2))]; q = uv[F]; F = F[((q > -.05) & (q < 1.05)).any(1).all(1)]; uv = np.nan_to_num(uv)
    n = np.cross(P.reshape(-1, 3)[F[:, 1]] - P.reshape(-1, 3)[F[:, 0]], P.reshape(-1, 3)[F[:, 2]] - P.reshape(-1, 3)[F[:, 0]]); F = F if (n * d.reshape(-1, 3)[F[:, 0]]).sum() > 0 else F[:, ::-1]; return P.reshape(-1, 3), F, d.reshape(-1, 3), uv
def _ball(center, radius, rot, tex, name):
    """Whole low-res globe just under the patch: bounce light, reflections and anything outside the frame."""
    nu, nv = 192, 96; u = np.linspace(0, 1, nu + 1); v = np.linspace(0, 1, nv + 1); U, V = np.meshgrid(u, v, indexing='ij'); lo = (U - .5) * 2 * np.pi; la = (.5 - V) * np.pi; d = np.stack([np.cos(la) * np.sin(lo), np.sin(la), np.cos(la) * np.cos(lo)], -1).reshape(-1, 3) @ rot.T
    F = g.grid_faces(nu + 1, nv + 1)[:, ::-1]; P = np.asarray(center, float) + d * radius; n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); F = F if (n * d[F[:, 0]]).sum() > 0 else F[:, ::-1]; return _emissive(P, F, d, np.c_[U.ravel(), V.ravel()], tex, name)
def _lldirs(w, h):
    lo = ((np.arange(w) + .5) / w - .5) * 2 * np.pi; la = (.5 - (np.arange(h) + .5) / h) * np.pi; lo, la = np.meshgrid(lo, la); return np.stack([np.cos(la) * np.sin(lo), np.sin(la), np.cos(la) * np.cos(lo)], -1)

def mars_globe(scene, center, radius, sun_dir, cam=None, W=540, H=960, rot=None, ss=1.6, E=None, relief=1.7, fill=.02, fill_dir=None, name='mars'):
    """Adds Mars. cam + W,H = the camera that will render (needed for full detail; without it only the low-res globe is added).
    rot = face_rot(...) orientation. relief = vertical exaggeration. fill = night-side fill irradiance (0 = physically black), fill_dir = direction towards that fill light (default: 65 deg off the camera axis, raking)."""
    Rk = RKM['mars']; m = mars_maps(); E = SUN if E is None else np.asarray(E, float); rot = np.eye(3) if rot is None else np.asarray(rot, float); L = _n(np.asarray(sun_dir, float)) @ rot; T = _lut('mars'); sr = _SR['mars']; c = np.asarray(center, float)
    e = _n((cam.pos if cam is not None else c + [0, 0, 1]) - c); fd = _n(np.asarray(fill_dir, float)) if fill_dir is not None else _n(e * .42 + (cam.r * -.8 + cam.u * .45 if cam is not None else np.array([-.9, .3, 0]))); fd = fd @ rot
    sh = lambda D, F, V, ex: _mars_shade(D, _mars_h(D, F, m['dem'], m['demo'], Rk), F, V, L, m['dem'], m['demo'], m['tone'], m['toneo'], m['ice'], T, Rk, TOP['mars'], sr, ex, E, fill, fd)
    D = _lldirs(768, 384); scene.light(name + '_ball', _ball(c, radius * .9935, rot, sh(D, np.full(D.shape[:2], 27.7), D, relief), name + '_ball'))
    if cam is not None:
        mg = .04; D, o, ang = _view(cam, W, H, ss, mg, c, radius, Rk, rot); ov = 26 * relief; P, F = _ground(D, o, ang, Rk, ov); tex = sh(P, F, -D, relief)
        pt = _patch(cam, W, H, mg, c, radius, Rk, rot, lambda d, f: _mars_h(d, np.full(d.shape[:2], f), m['dem'], m['demo'], Rk) * relief, ov)
        if pt is not None: scene.light(name + '_patch', _emissive(*pt[:3], pt[3], tex, name + '_patch'))
    return scene

@nb.njit(parallel=True, **_f)
def _mars_mist(D, F, T0):
    """Optical depth of the thin water-ice clouds: polar hood, equatorial cloud belt, plumes on the lee side of the big volcanoes."""
    h, w = F.shape; o = np.zeros((h, w), np.float32); Rk = 3389.5
    for j in nb.prange(h):
        for i in range(w):
            if F[j, i] <= 0: continue
            x, y, z = D[j, i] * Rk; la = np.degrees(np.arcsin(min(max(D[j, i, 1], -1.), 1.))); lo = np.degrees(np.arctan2(x, z)); a = _oct(x, y, z, 1500., 130., .55, 0, 701); s = _oct(x * .45 + 300 * a, y * 1.7, z * .45, 620., 14., .60, 0, 711); f = _oct(x, y * 1.3, z, 210., 9., .62, 1, 731)
            n = max(.5 + 1.1 * s + .35 * f, 0.); t = .95 * _ss(la + 13 * a, 50., 71.) * (.55 + .6 * n) + .55 * _ss(-la + 13 * a, 56., 76.) * (.5 + .6 * n)
            t += .20 * np.exp(-((la - 9 + 16 * a) / 13.) ** 2) * max(n - .42, 0.) * 1.7 + .055 * max(n - .35, 0.)
            for b in range(5):
                dx = (lo - T0[b, 0] + 180) % 360 - 180; dy = la - T0[b, 1]; dx *= np.cos(np.radians(la)); q = max(-dx - .5, 0.) / 9.; t += .55 * np.exp(-(dy - 1.5 * q + 1.5 * a) ** 2 / (2.2 + 5 * q) ** 2 * 1.) * np.exp(-q * 1.6) * _ss(-dx, -2.5, .5) * (.35 + .8 * n)
            o[j, i] = t
    return o
def mars_plate(cam, W, H, center, radius, sun_dir, rot, ss=1.5, E=None, relief=1.5, fill=.004, albedo=1.5, mist=1.):
    """Mars straight in screen space, without the renderer (it is pre-lit anyway): no noise, no kernel, about 1-3 s. For planets that are only backdrop. -> (linear rgb without air, coverage 0..1).
    relief = vertical exaggeration, albedo = contrast of the bright and dark regions, mist = amount of ice cloud."""
    Rk = RKM['mars']; m = mars_maps(); E = SUN if E is None else np.asarray(E, float); L = _n(np.asarray(sun_dir, float)) @ rot; c = np.asarray(center, float); fd = _n(cam.pos - c) @ rot; D, o, ang = _view(cam, W, H, ss, 0., c, radius, Rk, rot); P, F = _ground(D, o, ang, Rk, .01)
    x = _mars_shade(P, _mars_h(P, F, m['dem'], m['demo'], Rk), F, -D, L, m['dem'], m['demo'], m['tone'], m['toneo'], m['ice'], _lut('mars'), Rk, TOP['mars'], _SR['mars'], relief, E, fill, fd, albedo); mu = (P @ L)[..., None]; mv = np.maximum(-(P * D).sum(-1), .10)
    if mist: a = (1 - np.exp(-mist * _mars_mist(P, F, _VOLC) / (.35 + .65 * mv)))[..., None]; l = _ssv(mu, -.10, .45) * (.30 + .70 * np.clip(mu, 0, 1)) / np.pi; x = x * (1 - .75 * a) + a * E * np.array([.62, .64, .68]) * l
    r = lambda a: cv2.resize(a.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA); return r(x), r((F > 0).astype(np.float32))

# =============================================================== EARTH surface + volumetric cloud shader
@functools.lru_cache(None)
def earth_maps():
    P = f'{A}/textures/planets/earth_'; rd = lambda n: cv2.imread(P + n)[..., ::-1]; day, ngt, brc = rd('day_4096.jpg'), rd('night_4096.jpg'), rd('bump_roughness_clouds_4096.jpg'); L = [day[..., 0], day[..., 1], day[..., 2], np.clip(ngt.max(-1).astype(int) - 24, 0, 255).astype(np.uint8), brc[..., 0], brc[..., 1], brc[..., 2]]
    q = [_pyr(np.ascontiguousarray(x), 7) for x in L]; return np.stack([a for a, _ in q]), q[0][1]
@nb.njit(**_f)
def _hg(c, g_): return (1 - g_ * g_) / (4 * np.pi * (1 + g_ * g_ - 2 * g_ * c) ** 1.5)
@nb.njit(**_f)
def _uv(x, y, z): return np.arctan2(x, z) / (2 * np.pi) + .5, .5 - np.arcsin(min(max(y, -1.), 1.)) / np.pi
@nb.njit(**_f)
def _cloud(x, y, z, M, O, f, w1, w2, w3, cs, fine):
    """Coverage 0-1 at a unit direction. The 4K satellite map gives the weather systems, warped billow noise the cumulus structure below 10 km."""
    X = x * 6371; Y = y * 6371; Z = z * 6371; u, v = _uv(x + w1, y + w2, z + w3); u += cs; m = _tex(M[6], O, 4096, 2048, u - np.floor(u), v, np.log2(max(f / 9.8, 1e-3))) / 255.
    if m < .015: return 0.
    if fine and f < 22:
        a = _oct(X, Y, Z, 85., 2 * f, .66, 0, 801); b = _oct(X + 11 * a, Y - 6 * a, Z + 9 * a, 13., 2 * f, .60, 2, 821); q = _oct(X * .45 + Z * .3, Y * 1.5, Z * .45 - X * .3, 40., 2 * f, .62, 0, 841); t = max(m * 1.12 + (1.05 * a - .30 * b) * (1 - .88 * _ss(f, 2., 9.)) * (.80 - .45 * m) * min(1., m * 5) - .13, 0.) / .95; return min(t * t * (1.75 - .75 * min(t, 1.)) + .05 * _ss(m + .5 * q, .10, .60), 1.)
    return _ss(m * 1.1, .10, .82)
@nb.njit(**_f)
def _dots(x, y, z, s, f, q, sd):
    """Street-light clusters: jittered points on a cell grid of s km, more of them where the night map q is brighter."""
    i = int(np.floor(x / s)); j = int(np.floor(y / s)); k = int(np.floor(z / s)); o = 0.; r = max(.15 * s, .75 * f); w = min((.15 * s / r) ** 2, 1.)
    for a in range(-1, 2):
        for b in range(-1, 2):
            for c in range(-1, 2):
                h = g._h(i + a, j + b, k + c, sd); X = (i + a + (h & 1023) / 1023.) * s - x; Y = (j + b + (h >> 10 & 1023) / 1023.) * s - y; Z = (k + c + (h >> 20 & 1023) / 1023.) * s - z; d = (X * X + Y * Y + Z * Z) / (r * r)
                if d > 9: continue
                h = g._h(i + a, j + b, k + c, sd + 9); u = (h & 1023) / 1023.; v = (h >> 10 & 1023) / 1023.
                if u < q * 1.15 + .04: o += (.12 + 2.2 * v ** 5) * np.exp(-d)
    return o * w
@nb.njit(parallel=True, **_f)
def _earth_plate(D, o, ang, L, M, O, T, E, fill, Rk, top, sr, lights, wx, cs):
    """Radiance of ground + ocean + clouds + city lights for each ray (planet frame, km). Air is added later by atmosphere()."""
    h_, w_ = D.shape[:2]; out = np.zeros((h_, w_, 3), np.float32); hc = 13.; oc = np.array([.0045, .0145, .034])
    for jq in nb.prange(h_):
        j = np.int64(jq); col = np.empty(3); acc = np.empty(3); tr = np.empty(3); bs = np.empty(3)
        for i in range(w_):
            d0, d1, d2 = D[j, i]; s0, s1, bb = _hit(o[0], o[1], o[2], d0, d1, d2, Rk + hc)
            if s1 <= 0: continue
            s0 = max(s0, 0.); g0, g1, bb = _hit(o[0], o[1], o[2], d0, d1, d2, Rk); hitg = 0 < g0 < 1e29; te = g0 if hitg else s1; c = d0 * L[0] + d1 * L[1] + d2 * L[2]; acc[:] = 0; trans = 1.; col[:] = 0
            tm = te if hitg else -bb; x = (o[0] + d0 * tm) / Rk; y = (o[1] + d1 * tm) / Rk; z = (o[2] + d2 * tm) / Rk; r = np.sqrt(x * x + y * y + z * z); x /= r; y /= r; z /= r
            mv = max(-(d0 * x + d1 * y + d2 * z), .02); f = tm * ang / np.sqrt(max(mv, .08)); X = x * Rk; Y = y * Rk; Z = z * Rk; w1 = (noise3(X / 160, Y / 160, Z / 160, 701) * 9 + noise3(X / 42, Y / 42, Z / 42, 702) * 5) / Rk; w2 = (noise3(X / 160, Y / 160, Z / 160, 703) * 9 + noise3(X / 42, Y / 42, Z / 42, 704) * 5) / Rk; w3 = (noise3(X / 160, Y / 160, Z / 160, 705) * 9 + noise3(X / 42, Y / 42, Z / 42, 706) * 5) / Rk
            # ---- clouds, front to back
            n = int(min(max((te - s0) / 5., 14), 64)); dt = (te - s0) / n; jit = (g._h(i, j, 7, 3) & 1023) / 1023.; ph = .62 * _hg(c, .78) + .38 * _hg(c, -.12); ph2 = _hg(c, .35)
            for q in range(n):
                t = s0 + (q + jit) * dt; x_ = o[0] + d0 * t; y_ = o[1] + d1 * t; z_ = o[2] + d2 * t; r = np.sqrt(x_ * x_ + y_ * y_ + z_ * z_); hh = r - Rk
                if hh < .7 or hh > hc: continue
                x_ /= r; y_ /= r; z_ /= r; m = _cloud(x_, y_, z_, M, O, f, w1, w2, w3, cs, True) * wx
                if m <= .004: continue
                ht = 2.6 + 9.2 * m ** 1.3; p = _ss(hh, .7, 1.6) * (1 - _ss(hh, ht - 1.9, ht)); de = m * p
                if de <= .003: continue
                ms = x_ * L[0] + y_ * L[1] + z_ * L[2]; tl = 0.
                if ms > -.12:
                    for st in (1.2, 3.8, 9.):
                        a = x_ * r + L[0] * st; b = y_ * r + L[1] * st; e = z_ * r + L[2] * st; q_ = np.sqrt(a * a + b * b + e * e); m2 = _cloud(a / q_, b / q_, e / q_, M, O, f, w1, w2, w3, cs, st < 4) * wx; h2 = q_ - Rk; t2 = 2.6 + 9.2 * m2 ** 1.3; tl += m2 * (1 - _ss(h2, t2 - 1.9, t2)) * (1.8 if st < 2 else (3.2 if st < 5 else 4.5))
                tt = _sunT(T, r, ms, Rk, top, sr); si = 1.05 * de; at = np.exp(-si * dt); li = ph * np.exp(-1.0 * tl) + .55 * ph2 * np.exp(-.33 * tl) + .42 / (4 * np.pi) * np.exp(-.10 * tl) + .22 / (4 * np.pi); am = _ss(ms, -.13, .35) * (.35 + .65 * min(hh / ht, 1.)) / (4 * np.pi)
                for w in range(3): acc[w] += trans * (1 - at) * (E[w] * (li * tt[w] * 1.75 + am * (.16, .23, .36)[w]) + fill * .5)
                trans *= at
                if trans < .01: break
            # ---- surface
            if hitg and trans > .01:
                nn = _oct(X, Y, Z, 26., 2 * f, .60, 0, 721); n2 = _oct(X, Y, Z, 9., 2 * f, .55, 1, 741); wa = nn * 3.2 / Rk; wb = noise3(X / 13, Y / 13, Z / 13, 761) * 3 / Rk; u, v = _uv(x + wa, y + wb, z - wa); u -= np.floor(u); lod = np.log2(max(f / 9.8, 1e-3)); land = _ss(_tex(M[5], O, 4096, 2048, u, v, lod) / 255. + .30 * nn * (1 if f < 12 else 0), .30, .52)
                for w in range(3): q = _tex(M[w], O, 4096, 2048, u, v, lod) / 255.; bs[w] = ((q + .055) / 1.055) ** 2.4
                e_ = max(f, 7.) / Rk; cl = max(np.sqrt(1 - y * y), .05); ex, ez = z / cl, -x / cl; nx, ny, nz = -y * x / cl, cl, -y * z / cl                                    # east (ex,0,ez), north
                b0 = _tex(M[4], O, 4096, 2048, u, v, lod); bu = _tex(M[4], O, 4096, 2048, u + e_ / (2 * np.pi * cl), v, lod) - b0; bv = _tex(M[4], O, 4096, 2048, u, v - e_ / np.pi, lod) - b0; k = 7.0 / 255 / (e_ * Rk) * 7.; bu *= k; bv *= k
                rg = min(np.hypot(bu, bv) * 2.4 + .16, 1.); ep = max(f, .5); rh = _oct(X, Y, Z, 34., 2 * f, .56, 1, 781); bu += (_oct(X + ex * ep, Y, Z + ez * ep, 34., 2 * f, .56, 1, 781) - rh) / ep * 2.6 * rg; bv += (_oct(X + nx * ep, Y + ny * ep, Z + nz * ep, 34., 2 * f, .56, 1, 781) - rh) / ep * 2.6 * rg; bu *= land; bv *= land
                a = x - bu * ex - bv * nx; b = y - bv * ny; e = z - bu * ez - bv * nz; l = np.sqrt(a * a + b * b + e * e); a /= l; b /= l; e /= l; mus = x * L[0] + y * L[1] + z * L[2]; mu0 = a * L[0] + b * L[1] + e * L[2]
                tt = _sunT(T, Rk + .01, mus, Rk, top, sr); sd = 1.
                if mus > -.02: st = 4.2 / max(mus, .07); A_ = X + L[0] * st; B_ = Y + L[1] * st; C_ = Z + L[2] * st; q = np.sqrt(A_ * A_ + B_ * B_ + C_ * C_); sd = np.exp(-3.4 * _cloud(A_ / q, B_ / q, C_ / q, M, O, max(f, 1.), w1, w2, w3, cs, True) * wx)
                dry = bs[0] / max(bs[2], .02); amb = _ss(mus, -.12, .45) / np.pi; dl = max(mu0, 0.) * _ss(mus, -.03, .02) / np.pi * sd
                hx = L[0] - d0; hy = L[1] - d1; hz = L[2] - d2; l = np.sqrt(hx * hx + hy * hy + hz * hz); nh = max((hx * x + hy * y + hz * z) / l, 0.); vh = max(-(d0 * hx + d1 * hy + d2 * hz) / l, 0.); wind = .5 + .5 * noise3(X / 300, Y / 300, Z / 300, 791) + .35 * nn; al = max(.030 + .035 * wind, .012); fr = .02 + .98 * (1 - vh) ** 5; dd = al / (np.pi * (nh * nh * (al - 1) + 1) ** 2); al2 = al; k = np.sqrt(al2) / 2; sp = dd * fr * .25 / ((mv * (1 - k) + k) * (max(mus, .02) * (1 - k) + k)) * max(mus, 0.) * _ss(mus, -.02, .05) * sd; fs = .02 + .98 * (1 - mv) ** 5
                for w in range(3):
                    al_ = (.80 * bs[w] + .20 * bs[1]) * (1 + .05 * nn + .10 * n2 - .34 * rg * max(rh, -.6)); al_ = max(al_ ** 1.14 * (.80, .77, .68)[w], .004); ld = al_ * E[w] * (dl * tt[w] * 1.12 + amb * (.045, .065, .105)[w]); wa_ = (oc[w] + .10 * max(bs[w] - (.013, .043, .165)[w], 0.)) * E[w] * (max(mus, 0.) / np.pi * tt[w] * sd + amb * .12) + min(sp, 40.) * E[w] * tt[w] + fs * amb * E[w] * (.05, .085, .16)[w]
                    col[w] = ld * land + wa_ * (1 - land) + fill * (al_ * land + .01) * (.35, .6, 1.)[w] / np.pi
                if lights > 0 and mus < .12:
                    u, v = _uv(x + .55 * wa, y + .55 * wb, z - .55 * wa); q = _tex(M[3], O, 4096, 2048, u - np.floor(u), v, lod - .3) / 231.
                    if q > .01:
                        q = min(q, 1.); ro = max(1 - abs(_oct(X, Y, Z, 34., max(6 * f, 6.), .5, 0, 795)) * 14, 0.) ** 2; q = (q ** 1.25 * (_dots(X, Y, Z, 7.5, f, q, 811) * 1.7 + 1.5 * _dots(X, Y, Z, 3.1, f, q, 822) + .16 * ro + .012) + q ** 3 * .07) * (1 - _ss(mus, -.09, .07)) * lights * 5.5
                        warm = .5 + .5 * noise3(X / 25, Y / 25, Z / 25, 799); col[0] += q; col[1] += q * (.56 + .16 * warm); col[2] += q * (.20 + .28 * warm)
            for w in range(3): out[j, i, w] = acc[w] + trans * col[w]
    return out
def earth_globe(scene, center, radius, sun_dir, cam=None, W=540, H=960, rot=None, ss=1.5, E=None, fill=.0, lights=.10, weather=1., cloud_lon=0., name='earth'):
    """Adds Earth (land, ocean glint, ray-marched clouds with shadows, city lights). Same contract as mars_globe(). weather 0 = clear sky, 1 = satellite cover; cloud_lon = degrees the cloud map is rotated (pick the weather over a region, or drift it with t)."""
    Rk = RKM['earth']; M, O = earth_maps(); E = SUN if E is None else np.asarray(E, float); rot = np.eye(3) if rot is None else np.asarray(rot, float); L = _n(np.asarray(sun_dir, float)) @ rot; T = _lut('earth'); sr = _SR['earth']; c = np.asarray(center, float)
    def ball():                                                                                                     # nadir view of every point, low-res
        D = _lldirs(512, 256); im = np.empty(D.shape, np.float32); return _earth_ball(D, L, M, O, T, E, Rk, TOP['earth'], sr, im, cloud_lon / 360.)
    scene.light(name + '_ball', _ball(c, radius * .998, rot, ball(), name + '_ball'))
    if cam is not None:
        mg = .04; D, o, ang = _view(cam, W, H, ss, mg, c, radius, Rk, rot); tex = _earth_plate(D, o, ang, L, M, O, T, E, fill, Rk, TOP['earth'], sr, lights, weather, cloud_lon / 360.); pt = _patch(cam, W, H, mg, c, radius, Rk, rot, lambda d, f: np.full(d.shape[:2], 13.), 13.)
        if pt is not None: scene.light(name + '_patch', _emissive(*pt[:3], pt[3], tex, name + '_patch'))
    return scene
@nb.njit(parallel=True, **_f)
def _earth_ball(D, L, M, O, T, E, Rk, top, sr, im, cs):
    h_, w_ = D.shape[:2]
    for jq in nb.prange(h_):
        j = np.int64(jq)
        for i in range(w_):
            x, y, z = D[j, i]; u, v = _uv(x, y, z); mus = x * L[0] + y * L[1] + z * L[2]; tt = _sunT(T, Rk + .01, mus, Rk, top, sr); c = _ss(_tex(M[6], O, 4096, 2048, (u + cs) % 1., v, 3.) / 255., .1, .8) * .7; am = _ss(mus, -.12, .45)
            for w in range(3): q = _tex(M[w], O, 4096, 2048, u, v, 3.) / 255.; q = ((q + .055) / 1.055) ** 2.4; im[j, i, w] = E[w] / np.pi * ((q * (1 - c) + .75 * c) * (max(mus, 0.) * tt[w] + .06 * am) + am * (.03, .07, .16)[w])
    return im

# =============================================================== composites
def _cover(out, tp):
    """Foreground coverage 0-1 per pixel given the analytic planet distance tp (scene units)."""
    n = np.linalg.norm(out['nrm'], axis=-1); a = np.clip(n, 0, 1) - out['depth'] / np.maximum(tp, 1e-9); a = np.clip((a - .06) / .66, 0, 1); return a * a * (3 - 2 * a)
def _planet_t(D, cam, center, radius):
    o = cam.pos - np.asarray(center, float); b = D @ o; q = b * b - (o @ o - radius * radius); s = np.sqrt(np.maximum(q, 0)); return np.where(q > 0, np.maximum(-b - s, 1e-6 * radius), np.maximum(-b, 1e-6 * radius)), q > 0, b < 0
def atmosphere(out, cam, center, radius, kind, sun_dir, E=None, density=1., gain=1., fill=0., steps=44):
    """Aerial perspective + limb glow over everything that is not foreground. Call after render() (and after stars()), before sun(). gain < 1 holds back the forward-scatter glare when looking straight into the sun; fill = same night fill as the globe (keeps the dark limb from going to a black gap). Returns out with a new 'rgb'."""
    H, W = out['rgb'].shape[:2]; Rk = RKM[kind]; top = TOP[kind]; k = KIND[kind]; E = SUN if E is None else np.asarray(E, float); S, G = _ATM[kind]; S = S * density; T = _lut(kind) ** density; D = cam.rays(W, H); o = (cam.pos - np.asarray(center, float)) / radius * Rk; L = _n(np.asarray(sun_dir, float))
    I, Q = _air(D, o, L, Rk, top, k, S, G, T, _SR[kind], steps, _MS[kind]); tp, hit, _ = _planet_t(D, cam, center, radius); a = _cover(out, tp)
    b = np.sqrt(np.maximum((o @ o) - (D @ o) ** 2, 0)); px = 36. / cam.focal / max(W, H) * np.maximum(-(D @ o), 1); j, i = np.nonzero((np.abs(b - Rk) < 1.5 * px) & (D @ o < 0))
    if len(j):                                                                                                      # 3x3 supersampling along the limb
        t = 18. / cam.focal; l = max(W, H) / 2; q = np.array([-1, 0, 1]) / 3.; X = ((i[:, None] + .5 + np.tile(q, 3) - W / 2) / l * t)[..., None]; Y = (-(j[:, None] + .5 + np.repeat(q, 3) - H / 2) / l * t)[..., None]; d = _n(cam.f + X * cam.r + Y * cam.u); i2, q2 = _air(d, o, L, Rk, top, k, S, G, T, _SR[kind], steps, _MS[kind]); I[j, i] = i2.mean(1); Q[j, i] = q2.mean(1)
    a = a[..., None]; base = np.where((a < .02) & (np.linalg.norm(out['alb'], axis=-1, keepdims=True) < 1e-3), out.get('bg', out['raw']), out['rgb']); r = base * (1 - (1 - a) * (1 - Q)) + (1 - a) * (I * E * gain + (1 - Q) * fill * np.array([.030, .024, .021] if kind == 'mars' else [.010, .016, .028])); return {**out, 'rgb': r.astype(np.float32), 'bg': r.astype(np.float32), 'cover': a[..., 0]}

@functools.lru_cache(None)
def _catalog(n=26000):
    """Star directions, flux and colour. Magnitudes follow the real log N ~ 0.5 m law; density rises towards the galactic plane."""
    r = rng('stars'); d = _n(r.normal(size=(n * 3, 3))); G = _gal(); b = d @ G[2]; keep = r.random(len(d)) < .28 + .72 * np.exp(-np.abs(b) / .22); d = d[keep][:n]; n = len(d); m = np.log10(np.maximum(r.random(n), 1e-9)) / .50 + 7.2; f = 10 ** (-.4 * np.maximum(m, -1.2))
    T = np.clip(np.exp(r.normal(np.log(6800), .38, n)), 2900, 24000); x = np.log(T / 6500); c = np.stack([np.exp(-.62 * x), np.exp(-.08 * x), np.exp(.62 * x)], 1); c /= (c @ [.2126, .7152, .0722])[:, None]; return d, f, c
def _gal(): z = _n(np.array([.55, .62, -.56])); x = _n(np.cross([0, 1, 0], z)); return np.stack([x, np.cross(z, x), z])
@nb.njit(parallel=True, **_f)
def _milky(D, G):
    h, w = D.shape[:2]; o = np.empty((h, w, 3))
    for j in nb.prange(h):
        for i in range(w):
            x, y, z = D[j, i]; a = G[0, 0] * x + G[0, 1] * y + G[0, 2] * z; b = G[1, 0] * x + G[1, 1] * y + G[1, 2] * z; c = G[2, 0] * x + G[2, 1] * y + G[2, 2] * z; lon = np.arctan2(b, a)
            w1 = _oct(x, y, z, .8, .05, .55, 0, 601); cc = c + .07 * w1; core = np.exp(-(lon / .9) ** 2); band = np.exp(-(cc / (.10 + .09 * core)) ** 2); cl = .55 + .9 * max(_oct(x + 3, y, z, .35, .02, .62, 0, 621) + .25, 0.)
            du = _oct(x, y + 5, z, .42, .012, .60, 1, 641); dust = _ss(du + .9 * np.exp(-((c + .015 + .05 * w1) / .035) ** 2) - .35, 0., .9); v = band * cl * (.35 + 1.1 * core) * (1 - .88 * dust); hg = .035 + .03 * w1
            o[j, i, 0] = v * (1.0 + .25 * core - .1 * dust) + hg * .9; o[j, i, 1] = v * (.88 + .02 * core) + hg * .95; o[j, i, 2] = v * (.86 - .22 * core) + hg * 1.1
    return o
def star_env(sun_dir, W=2048, stars=1., milky=1., sun=True, E=None, sun_radius=.27, fill=(0, 0, 0)):
    """Equirect HDR (W/2, W, 3) for Scene.env_array(): importance-sampled soft-edged sun, stars, Milky Way. fill = optional uniform radiance (bounce card)."""
    G = _gal(); sm = lambda d: cv2.resize(_milky(d[::4, ::4], G), (d.shape[1], d.shape[0]), interpolation=cv2.INTER_CUBIC) * .0055 * milky + np.asarray(fill, float)
    im = R.envmap(W, sm, [(sun_dir, sun_radius, SUN if E is None else E)] if sun else ())
    if stars:
        d, f, c = _catalog(); th = np.arccos(np.clip(d[:, 1], -1, 1)); ph = np.arctan2(d[:, 0], -d[:, 2]) % (2 * np.pi); j = np.minimum((th / np.pi * (W // 2)).astype(int), W // 2 - 1); i = (ph / (2 * np.pi) * W).astype(int) % W; np.add.at(im, (j, i), (np.minimum(f, .8)[:, None] * c * 2.2 * stars * (W / 2048) ** 2 / np.maximum(np.sin(th), .05)[:, None]).astype(np.float32))
    return im
@nb.njit(**_f)
def _splat(im, X, Y, C, s):
    h, w = im.shape[:2]
    for q in range(len(X)):
        r = int(np.ceil(s[q] * 3.2)); i0 = int(X[q]); j0 = int(Y[q]); k = 1 / (2 * np.pi * s[q] ** 2)
        for j in range(max(j0 - r, 0), min(j0 + r + 1, h)):
            for i in range(max(i0 - r, 0), min(i0 + r + 1, w)):
                v = k * np.exp(-((i + .5 - X[q]) ** 2 + (j + .5 - Y[q]) ** 2) / (2 * s[q] ** 2))
                for c in range(3): im[j, i, c] += v * C[q, c]
def stars(out, cam, gain=2.6, milky=1., cam1=None, size=0., sat=1.):
    """Replaces the (soft) environment stars by crisp sub-pixel stars and a full-res Milky Way on sky pixels. cam1: camera at shutter close -> star trails. size > 0 lets the brighter stars grow, sat > 1 widens their colours (blue, white, amber)."""
    H, W = out['rgb'].shape[:2]; D = cam.rays(W, H); k = 2; bg = cv2.resize(_milky(D[::k, ::k], _gal()), (W, H), interpolation=cv2.INTER_CUBIC) * .0055 * milky; d, f, c = _catalog(); c = np.maximum(1 + (c - 1) * sat, .05); q = H / 960
    im = np.zeros((H, W, 3)); n = 1 if cam1 is None else 12
    for a in range(n):
        F, R_, U = (cam.f, cam.r, cam.u) if n == 1 else (lerp(cam.f, cam1.f, a / (n - 1)), lerp(cam.r, cam1.r, a / (n - 1)), lerp(cam.u, cam1.u, a / (n - 1))); z = d @ F; ok = z > .1; t = 18. / cam.focal; l = max(W, H) / 2; X = d @ R_ / np.where(ok, z, 1) / t * l + W / 2; Y = H / 2 - d @ U / np.where(ok, z, 1) / t * l; ok &= (X > -4) & (X < W + 4) & (Y > -4) & (Y < H + 4)
        s = (.52 + .30 * np.clip(f[ok] * 4, 0, 1.6) + size * np.clip(f[ok] - .05, 0, 1) ** .7) * max(q, .75) ** .8; _splat(im, X[ok], Y[ok], (np.minimum(f[ok], 1.1) ** .8)[:, None] * c[ok] * 1.5 * q ** 1.4 * gain / n, s)
    nn = np.clip(np.linalg.norm(out['nrm'], axis=-1, keepdims=True), 0, 1); sky = bg + im; pure = nn < .01; env = np.median(out['raw'][pure[..., 0]], axis=0) if pure.any() else 0.; r = np.where(pure, sky, np.maximum(out['rgb'] - (1 - nn) * env, 0) + (1 - nn) * sky); b = np.where(pure, sky, out.get('bg', out['raw'])); return {**out, 'rgb': r.astype(np.float32), 'bg': b.astype(np.float32)}

def sun(out, cam, sun_dir, planets=(), E=None, size=1., glare=1., spikes=1., ghosts=.5, tint=(1, .97, .92), seed=3):
    """Sun disc, lens glare, diffraction star and faint ghosts, scaled by how much of the disc is really visible.
    planets: [(center, radius, kind)] for limb occlusion / reddening. Foreground occlusion is read from the render. Call last."""
    H, W = out['rgb'].shape[:2]; s = _n(np.asarray(sun_dir, float)); z = s @ cam.f
    if z < .05: return out
    t = 18. / cam.focal; l = max(W, H) / 2; ppr = l / t; cx = s @ cam.r / z / t * l + W / 2; cy = H / 2 - s @ cam.u / z / t * l; r_ang = np.radians(.27); rp = r_ang * ppr * size; M = 1.6 * max(W, H)
    if not (-M < cx < W + M and -M < cy < H + M): return out
    q = np.arange(61) + .5; rr = np.sqrt(q / 61) * r_ang; an = q * 2.39996; b = g.frame(s)[:3, :3]; P = _n(s + (rr * np.cos(an))[:, None] * b[:, 0] + (rr * np.sin(an))[:, None] * b[:, 1]); vis = np.ones((61, 3))
    for c, rad, kind in planets: o = (cam.pos - np.asarray(c, float)) / rad * RKM[kind]; _, Q = _air(P[None], o, s, RKM[kind], TOP[kind], KIND[kind], *_ATM[kind], _lut(kind), _SR[kind], 64, _MS[kind]); h = np.array([_hit(*o, *p, RKM[kind])[0] for p in P]); vis *= Q[0] * ~((h > 0) & (h < 1e29))[:, None]
    zz = P @ cam.f; X = P @ cam.r / zz / t * l + W / 2; Y = H / 2 - P @ cam.u / zz / t * l; cov = np.clip(np.linalg.norm(out['nrm'], axis=-1), 0, 1); 
    for c, rad, kind in planets: cov = np.minimum(cov, _cover(out, _planet_t(cam.rays(W, H), cam, c, rad)[0]))
    ins = (X >= 0) & (X < W) & (Y >= 0) & (Y < H); vis[ins] *= (1 - cov[Y[ins].astype(int), X[ins].astype(int)])[:, None]; v = vis.mean(0); lum = v.mean(); r = np.array(out['rgb'], np.float32)
    Yg, Xg = np.mgrid[:H, :W].astype(np.float32); dx = Xg + .5 - cx; dy = Yg + .5 - cy; d = np.hypot(dx, dy) + 1e-3; th = np.arctan2(dy, dx); u = d / (max(W, H) / 1920) / (35. / 35.); sky = (1 - cov)[..., None]
    near = d < max(np.radians(.75) * ppr, rp * 1.6); r = np.where(near[..., None] & (cov < .5)[..., None], np.minimum(r, .6), r)                       # drop the env's square sun texels
    if lum < 1e-4: return {**out, 'rgb': r}
    rg = np.random.default_rng(seed); col = np.asarray(tint, float) * (.25 + .75 * v / max(v.max(), 1e-6)); disc = np.clip((rp - d) / 1.2 + .5, 0, 1); I = (disc * 36)[..., None] * sky * v * np.asarray(tint)
    U = u[..., None]; w3 = np.array([1.12, 1., .86]); g0 = 26 / (1 + (U / 9) ** 2) ** 1.32 + .55 * np.exp(-U / (95 * w3)) + .11 * np.exp(-U / (330 * w3)) + .022 * np.exp(-U / (900 * w3))
    tab = rg.normal(size=4096); tab = np.convolve(np.r_[tab, tab, tab], np.hanning(9) / 4, 'same')[4096:8192]; streak = np.interp((th / (2 * np.pi)) % 1 * 4096, np.arange(4096), tab, period=4096); tab2 = np.convolve(rg.normal(size=4096 * 3), np.hanning(61) / 16, 'same')[4096:8192]; st2 = np.interp((th / (2 * np.pi)) % 1 * 4096, np.arange(4096), tab2, period=4096)
    fine = np.clip(1 + .10 * streak + .22 * st2, .3, 2)[..., None]; g0 = g0 * (1 + (fine - 1) * _ssv(u, 8, 60)[..., None]); I = I + g0 * .55 * glare
    sp = np.zeros((H, W, 3), np.float32); n = 14
    for k in range(n):                                                                                              # 7-blade iris -> 14 spikes, uneven like a real lens
        a = np.pi * 2 * k / n + .13; dd = np.abs((th - a + np.pi) % (2 * np.pi) - np.pi); lat = np.where(dd < 1.2, np.sin(np.minimum(dd, 1.2)) * u, 1e3); LL = 190 * (.55 + .8 * rg.random()) * (1.35 if k % 2 == 0 else .8); wd = 1.05 + u * .006
        sp += (np.exp(-(lat / wd) ** 2) / (1 + u / 26) ** 1.1)[..., None] * np.exp(-U / (LL * w3 * np.array([1.1, 1, .9]))) * (.75 + .25 * np.cos(U / (15 * w3)))
    I = I + sp * 5.5 * spikes
    if ghosts and 0 < cx < W and 0 < cy < H:
        ax, ay = W / 2 - cx, H / 2 - cy
        for f, sz, c3, a in ((.55, 26, (.5, .8, 1), .010), (.82, 12, (1, .7, .35), .016), (1.28, 46, (.45, .9, .6), .006), (1.62, 20, (1, .5, .4), .010), (2.05, 96, (.5, .6, 1), .0045)):
            q = np.hypot(Xg - (cx + ax * f), Yg - (cy + ay * f)) / (sz * max(W, H) / 1920); I = I + ((1 - _ssv(q, .86, 1.04)) * (.45 + .55 * q ** 3))[..., None] * np.array(c3) * a * ghosts * 6
    E_ = 1. if E is None else np.asarray(E, float) / SUN; r = r + I * col * E_ * (lum ** .62 if lum < 1 else 1); return {**out, 'rgb': r.astype(np.float32)}
def _ssv(x, a, b): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)

# =============================================================== ASTEROIDS
# recipe: (scanned rock, aspect xyz, relief amp, crater count, largest crater, boulders, tone).  Broad shape, fracture faces and albedo pattern come from closed photogrammetry scans (Poly Haven, CC0); craters, chips, dust and rubble are added on top
_ROCKS = [('namaqualand_boulder_04', (1.15, .9, 1.), .05, 26, .24, 60, 0), ('namaqualand_boulder_06', (1.1, 1.1, 1.), .05, 34, .30, 70, 1), ('rock_07', (1., 1.35, 1.1), .06, 16, .20, 50, 2), ('moon_rock_05', (1.1, 1., .85), .08, 40, .30, 90, 1), ('moon_rock_03', (1., 1.2, 1.1), .08, 44, .34, 90, 0),
          ('namaqualand_boulder_06', (.85, 1.35, .9), .07, 20, .22, 60, 2), ('namaqualand_boulder_04', (.9, 1.3, .8), .06, 50, .36, 90, 1), ('moon_rock_07', (1.3, 1.1, 1.), .09, 30, .26, 80, 2), ('moon_rock_01', (1., 1.6, 1.3), .08, 36, .28, 80, 0), ('rock_07', (.85, 1.1, 1.3), .08, 30, .32, 90, 1),
          ('moon_rock_05', (.8, 1.2, 1.1), .09, 24, .24, 70, 2), ('namaqualand_boulder_04', (1.4, .85, .85), .05, 18, .20, 60, 1), ('moon_rock_03', (1.3, .85, .9), .10, 60, .38, 110, 1), ('moon_rock_07', (.9, 1.2, 1.4), .08, 40, .30, 90, 0)]
_TONE = [((.112, .096, .082), (.165, .146, .124)), ((.078, .076, .077), (.128, .122, .114)), ((.130, .086, .060), (.180, .138, .106))]   # (bare rock, dust): stony, basaltic, iron rich
@nb.njit(**_f)
def _facet(x, y, z, s, sd):
    """Broken blocky rock: every Voronoi block is a randomly tilted plane, so faces are flat and edges are sharp steps."""
    x /= s; y /= s; z /= s; i = int(np.floor(x)); j = int(np.floor(y)); k = int(np.floor(z)); b1 = 9.; b2 = 9.; o = 0.
    for a in range(-1, 2):
        for b in range(-1, 2):
            for c in range(-1, 2):
                q = g._h(i + a, j + b, k + c, sd); cx = i + a + (q & 1023) / 1023.; cy = j + b + (q >> 10 & 1023) / 1023.; cz = k + c + (q >> 20 & 1023) / 1023.; d = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2
                if d < b1:
                    b2 = b1; b1 = d; q = g._h(i + a, j + b, k + c, sd + 55); o = (x - cx) * ((q & 255) / 127.5 - 1) + (y - cy) * ((q >> 8 & 255) / 127.5 - 1) + (z - cz) * ((q >> 16 & 255) / 127.5 - 1) + .35 * ((q >> 24 & 255) / 127.5 - 1)
                elif d < b2: b2 = d
    e = np.sqrt(b2) - np.sqrt(b1); return s * (o - .16 * np.exp(-(e / .05) ** 2))
@nb.njit(parallel=True, **_f)
def _ast_fields(P, am, st, ax, C, lam1, sd):
    """Displacement parts at surface points P (unit scale): rock relief, crater relief, rockiness mask."""
    n = len(P); rk = np.empty(n); cr = np.zeros(n); rm = np.empty(n)
    for i in nb.prange(n):
        x, y, z = P[i]; w0 = noise3(x * 1.3, y * 1.3, z * 1.3, sd + 1); w1 = noise3(x * 1.3 + 9, y * 1.3, z * 1.3, sd + 2); w2 = noise3(x * 1.3, y * 1.3 + 9, z * 1.3, sd + 3); a = x + .35 * w0; b = y + .35 * w1; c = z + .35 * w2
        r1 = _oct(a, b, c, .95, lam1, .43, 1, sd + 10); r2 = _oct(a, b, c, .40, lam1, .48, 0, sd + 40); r3 = _oct(a + .1 * r1, b, c, .13, lam1, .48, 2, sd + 70); m = _ss(noise3(x * 1.7, y * 1.7, z * 1.7, sd + 5) + .35 * r2, -.30, .30); rm[i] = m
        s = (x * ax[0] + y * ax[1] + z * ax[2]) * 9 + 1.3 * r2 + .8 * w0; f = s - np.floor(s); la = _ss(f, 0., .78) - _ss(f, .84, 1.) - .5; s = (x * ax[1] + y * ax[2] + z * ax[0]) * 23 + 1.6 * r2; f = s - np.floor(s); la += .18 * (_ss(f, 0., .7) - _ss(f, .8, 1.) - .5)
        fa = _facet(a, b, c, .42, sd + 90) * .30 + (_facet(a, b, c, .17, sd + 91) * .32 + _facet(a + .02 * r2, b, c, .068, sd + 92) * .30) * (.25 + .75 * m); rk[i] = am * (.27 * r1 + .34 * r2 * (.4 + .6 * m) - .05 * r3 * m) + st * .20 * la * m + fa * min(am * 5., .55)
        for k in range(len(C)):
            d = np.sqrt((x - C[k, 0]) ** 2 + (y - C[k, 1]) ** 2 + (z - C[k, 2]) ** 2) / C[k, 3]
            if d < 2.2:
                d *= 1 + .14 * r2 + .10 * w1; cr[i] += C[k, 3] * C[k, 4] * ((1.18 * d ** 2.2 - 1) if d < 1 else .18 * np.exp(-(d - 1) * 3.4) * (1 - _ss(d, 1.6, 2.2)))
    return rk, cr, rm
def _vn(V, F):
    f = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); return _n(np.stack([sum(np.bincount(F[:, k], f[:, c], len(V)) for k in range(3)) for c in range(3)], 1))
@functools.lru_cache(None)
def _ico(n):
    import trimesh, scipy.sparse as sp
    m = trimesh.creation.icosphere(n); V, F = np.asarray(m.vertices), np.asarray(m.faces); i = F.ravel(); j = np.roll(F, -1, 1).ravel(); a = sp.csr_matrix((np.ones(len(i)), (i, j)), (len(V),) * 2); a = ((a + a.T) > 0).astype(float); return _n(V), F, sp.diags(1 / np.asarray(a.sum(1)).ravel()) @ a
def _uv_ok(m, col):
    """glTF V convention check by seam continuity (src/core/gltf.py currently delivers V upside down; this keeps working if that is fixed)."""
    k = np.round(m.V / 1e-5).astype(np.int64); _, inv = np.unique(k, axis=0, return_inverse=True); inv = inv.reshape(-1); o = np.argsort(inv, kind='stable'); s = np.flatnonzero(inv[o][1:] == inv[o][:-1]); a, b = o[s], o[s + 1]; h, w = col.shape[:2]
    e = [np.abs(np.subtract(*[col[(f(m.UV[q, 1]) % 1 * (h - 1)).astype(int), (m.UV[q, 0] % 1 * (w - 1)).astype(int), :3] for q in (a, b)])).mean() for f in (lambda v: v, lambda v: 1 - v)]; return m.UV if e[0] <= e[1] else m.UV * [1, -1] + [0, 1]
def _scan(name):
    import glob; from ..core import gltf
    m, mt = max(gltf.load(glob.glob(f'{A}/models/{name}/*.gltf')[0]).parts(), key=lambda p: len(p[0].F)); c = m.V[:, None][:0]; lo, hi = m.bounds(); V = (m.V - (lo + hi) / 2) / ((hi - lo).max() / 2); col = mt.color if isinstance(mt.color, np.ndarray) else np.full((4, 4, 3), .5); return g.Mesh(V, m.F, m.N, m.UV), col
def _cast(mesh, d, A_=None):
    """Star-shaped radius of a scan along unit directions d and the photo colour there. A_ (vertex averaging) closes open undersides by diffusion."""
    m, col = mesh; uv = _uv_ok(m, col); sc = mi.load_dict({'type': 'scene', 's': R.to_mi(g.Mesh(m.V, m.F, m.N, uv), Mat())}); f = lambda a: mi.Point3f(*a.T.astype(np.float32)); s = sc.ray_intersect(mi.Ray3f(f(d * 4), mi.Vector3f(*(-d).T.astype(np.float32)))); t = np.array(s.t); n = np.array(s.n).T; q = np.array(s.uv).T; ok = (t < 4) & ((n * d).sum(1) > .02)
    r = np.where(ok, 4 - t, np.nan); r = np.where(ok, r, np.nanmean(r) * .8)
    for k in range(260 if A_ is not None and not ok.all() else 0): r = np.where(ok, r, A_ @ r)
    h, w = col.shape[:2]; c = col[np.clip(np.nan_to_num(q[:, 1]) % 1 * h, 0, h - 1).astype(int), np.clip(np.nan_to_num(q[:, 0]) % 1 * w, 0, w - 1).astype(int), :3]; return r, np.where(ok[:, None], c, np.median(c[ok], 0))
def _grey(col): c = srgb(col[::9, ::9, :3].reshape(-1, 3)) @ [.2126, .7152, .0722]; return float(np.median(c[c > 1e-3]))     # typical luminance of a scan photo
def _photo(c, m):
    """Scan photo (sRGB) -> albedo multiplier: strong tonal pattern, a third of the hue. m = _grey(photo)"""
    c = srgb(c); l = c @ [.2126, .7152, .0722]; return np.clip((l / m) ** 1.15, .22, 3.2)[..., None] * np.clip(c / np.maximum(l, 1e-4)[..., None], .5, 1.8) ** .34
def _bake_rock(k):
    src, asp, am, nc, cmax, nbld, tone = _ROCKS[k]; nc = int(nc * 2.2); cmax *= .85; r_ = rng(f'rock{k}'); d, F, A_ = _ico(7); asp = np.asarray(asp, float); scan = _scan(src); r, _ = _cast(scan, d, A_)
    P = d * r[:, None] * asp; e = np.linalg.norm(P, axis=1).max(); P /= e; ci = r_.integers(0, len(d), nc); rad = np.minimum(.028 * (r_.random(nc) + 1e-3) ** (-1 / 1.7), cmax); rad[0] = cmax; C = np.c_[P[ci], rad, r_.uniform(.20, .38, nc) * (1 - .55 * np.clip(rad / .4, 0, 1))]
    N = _vn(P, F); Ns = N
    for _ in range(4): Ns = A_ @ Ns
    Ns = _n(Ns); rk, cr, rm = _ast_fields(P, am, .02, _n(r_.normal(size=3)), C, .012, 1000 + 131 * k); chip = sum(s * np.maximum(g.fbm(P + 3.1 * q, f, 3, .55, seed=k + 70 + q, ridged=True) - .30, 0) for q, (s, f) in enumerate(((-.045, 3.1), (-.020, 9.), (-.008, 26.)))); P1 = P + Ns * (rk * .75 + cr * (.35 + .65 * rm) + chip)[:, None]
    # dust: only the deep concavities fill up, everything else stays bare broken rock
    S = P1
    for _ in range(20): S = A_ @ S
    c1 = ((S - P1) * Ns).sum(1); w = np.clip((c1 - .001) / .012, 0, 1) * (.25 + .55 * (1 - rm)); w = A_ @ w; P2 = P1 + (S - P1) * (.62 * w)[:, None] + Ns * (g.fbm(P1, 60., 3, seed=k) * .0011)[:, None]; N2 = _vn(P2, F)
    rock, reg = map(np.asarray, _TONE[tone]); v = 1 + .34 * g.fbm(P2, 2.2, 5, .6, seed=k + 3) + .22 * g.fbm(P2, 21., 4, .6, seed=k + 5); cv = np.clip(c1 / .010, -1, 1); col = (rock * (1 - w[:, None]) + reg * w[:, None]) * (v * (1 + .30 * np.clip(-cv, 0, 1)) * (1 - .45 * np.clip(cv, 0, 1) * (1 - w)))[:, None]
    ms = [(P2, F, N2, col)]; pick = r_.random(len(P2)) * (.25 + w) * (N2 * d).sum(1).clip(0); nbld = int(nbld * 1.7); idx = np.argsort(-pick)[:nbld * 9]; idx = r_.permutation(idx)[:nbld]; sz = np.sort(np.minimum(.0105 * (r_.random(nbld) + 1e-3) ** (-1 / 1.75), .055))[::-1]
    for q, i in enumerate(idx):                                                                                     # half-buried boulders, power-law sizes
        s = sz[q]; b = _boulder(int(r_.integers(6)), 3 if s > .03 else 2); M = g.T(*(P2[i] + N2[i] * s * .20)) @ g.frame(N2[i]) @ g.R('z', r_.uniform(0, 360)) @ g.R('x', r_.uniform(-50, 50)) @ g.S(s * r_.uniform(.8, 1.25), s * r_.uniform(.7, 1.1), s * r_.uniform(.7, 1.)); bm = b.tf(M); ms.append((bm.V, bm.F, bm.N, np.broadcast_to(rock * r_.uniform(.8, 1.35), bm.V.shape) * (1 + .3 * g.fbm(bm.V, 30., 3, seed=q))[:, None]))
    o = np.cumsum([0] + [len(m[0]) for m in ms]); V = np.concatenate([m[0] for m in ms]); F = np.concatenate([m[1] + a for m, a in zip(ms, o)]); col = np.concatenate([m[3] for m in ms])
    # cube-map atlas (3x2 cells): uv from the direction, so colour can be finer than the vertices (mesh attributes are broken inside Mitsuba instances)
    dr = _n(V)
    from scipy.spatial import cKDTree
    n = 512; q = ((np.arange(n) + .5) / n - .5) / .47; ta = np.tan(q * np.pi / 4); TA, TB = np.meshgrid(ta, ta); tex = np.empty((2 * n, 3 * n, 3), np.float32); kd = cKDTree(dr); rv = np.linalg.norm(V, axis=1)
    for c in range(6):
        a = c % 3; D = np.empty((n * n, 3)); D[:, a] = 1 if c > 2 else -1; D[:, (a + 1) % 3] = TA.ravel(); D[:, (a + 2) % 3] = TB.ravel(); D = _n(D); ds, ix = kd.query(D, k=4, workers=2); wt = 1 / (ds + .002) * np.exp((rv[ix] - rv[ix].max(1, keepdims=True)) * 90); wt /= wt.sum(1, keepdims=True); cc = (col[ix] * wt[..., None]).sum(1); Q = D * (rv[ix] * wt).sum(1)[:, None]
        cc = cc * _photo(_cast(scan, _n(D / asp))[1], _grey(scan[1])) * (1 + .30 * g.fbm(Q, 60., 4, .72, seed=k + 21))[:, None]; tex[(c // 3) * n:(c // 3 + 1) * n, a * n:(a + 1) * n] = cc.reshape(n, n, 3)
    L = {7: P2}; Q = P2
    for lv in (6, 5, 4, 3):
        for _ in range(2 * 3 ** (6 - lv)): Q = A_ @ Q
        L[lv] = Q[:10 * 4 ** lv + 2]
    nb7 = len(P2); return dict(**{f'P{a}': b.astype(np.float32) for a, b in L.items()}, BV=V[nb7:].astype(np.float32), BF=(F[len(ms[0][1]):] - nb7).astype(np.int32), BS=sz.astype(np.float32), BN=np.array([len(m[1]) for m in ms[1:]]), tex=np.clip(tex, .010, .6).astype(np.float16))
@functools.lru_cache(None)
def _boulder(q, lv=3):
    """Angular 1280-face boulder: scanned silhouette re-cut by fracture planes."""
    d, F, A_ = _ico(lv); r_ = rng(f'boulder{q}'); r, _ = _cast(_scan(('moon_rock_05', 'rock_07', 'moon_rock_07', 'namaqualand_boulder_06', 'moon_rock_01', 'namaqualand_boulder_02')[q]), d, A_); N = _n(r_.normal(size=(9, 3))); c = d @ N.T; r = np.minimum(r / r.mean(), np.where(c > .1, r_.uniform(.72, 1.05, 9) / np.maximum(c, .1), 9).min(1))
    V = d * (r * (1 + .10 * g.fbm(d, 3.2, 3, seed=q, ridged=True)))[:, None]; return g.Mesh(V / np.linalg.norm(V, axis=1).max(), F).smooth(32)
@functools.lru_cache(None)
def _rock_raw(k): return _cached(f'rock_v13_{k}', lambda: _bake_rock(k))
@functools.lru_cache(None)
def _ico_f(lv): import trimesh; return np.asarray(trimesh.creation.icosphere(lv).faces)
@functools.lru_cache(64)
def asteroid_mesh(k, lv=7):
    """geo-style arrays (V, F, N, UV) of shape k (0..13), max radius 1. lv 7 = 327k faces + boulders, each level down = 1/4 of the faces."""
    m = _rock_raw(k); V = (m['P3'][:162] if lv == 2 else m[f'P{lv}']).astype(float); F = _ico_f(lv); N = _vn(V, F); nb_ = int((m['BS'] > 1.3 * 1.1 / 2 ** lv).sum()) if lv > 3 else 0
    if nb_: f = m['BF'][:m['BN'][:nb_].sum()]; b = g.Mesh(m['BV'][:f.max() + 1], f); bn = _vn(b.V, b.F); F = np.r_[F, f + len(V)]; V = np.r_[V, b.V]; N = np.r_[N, bn]
    # cube-map atlas (3x2 cells): uv from the direction, triangles split at cell borders
    d = _n(V); cd = _n(V[F].mean(1)); ax = np.abs(cd).argmax(1); sg = np.take_along_axis(cd, ax[:, None], 1)[:, 0] > 0; vi = F.ravel(); _, i, inv = np.unique(vi.astype(np.int64) * 6 + np.repeat(ax + 3 * sg, 3), return_index=True, return_inverse=True); v = d[vi[i]]; c = np.repeat(ax + 3 * sg, 3)[i]; ax = c % 3
    pk = lambda a: np.take_along_axis(v, a[:, None], 1)[:, 0]; w = np.maximum(np.abs(pk(ax)), 1e-3); at = lambda x: np.arctan(x) * 4 / np.pi; uv = np.stack([(ax + .5 + .47 * at(pk((ax + 1) % 3) / w)) / 3, (c // 3 + .5 + .47 * at(pk((ax + 2) % 3) / w)) / 2], 1)
    return V[vi[i]].astype(np.float32), inv.reshape(-1, 3).astype(np.uint32), N[vi[i]].astype(np.float32), uv.astype(np.float32)
@functools.lru_cache(None)
def _micro_n():
    """Two scales of scanned rock micro-normals in one tileable map."""
    a = cv2.imread(ph('rock_face')['nor']).astype(np.float32)[..., ::-1] / 127.5 - 1; b = cv2.imread(ph('aerial_rocks_02')['nor']).astype(np.float32)[..., ::-1] / 127.5 - 1; b = cv2.resize(b, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA); b = np.tile(b, (2, 2, 1))[:a.shape[0], :a.shape[1]]
    s = a[..., :2] / np.maximum(a[..., 2:], .3) * 1.5 + b[..., :2] / np.maximum(b[..., 2:], .3) * .8; n = np.concatenate([s, np.ones_like(s[..., :1])], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True); return mi.load_dict({'type': 'bitmap', 'bitmap': mi.Bitmap((n * .5 + .5).astype(np.float32)), 'raw': True, 'format': 'fp16', 'to_uv': mi.ScalarTransform3f().scale([9.3, 6.2])})
def _rock_col(k):
    """Baked albedo with more contrast and a darker mean: dusty rock in bare sun otherwise reads as clay."""
    x = np.asarray(_rock_raw(k)['tex'], np.float32); m = np.median(x.reshape(-1, x.shape[-1])[::97], 0); return np.clip(m * .66 * (np.maximum(x, 1e-3) / m) ** 1.45, .008, .5).astype(np.float32)
@functools.lru_cache(None)
def _rock_bsdf(k): return mi.load_dict({'type': 'twosided', 'bsdf': {'type': 'normalmap', 'normalmap': _micro_n(), 'bsdf': {'type': 'principled', 'base_color': {'type': 'bitmap', 'bitmap': mi.Bitmap(_rock_col(k)), 'raw': True, 'format': 'fp16'}, 'roughness': .93, 'specular': .22}}})
def _rock_obj(k, items, name):
    """items [(4x4, lod)] of shape k merged in one mesh (Mitsuba compiles one callable per instance, so hundreds of instances would explode the JIT)."""
    Vs, Fs, Ns, Us, o = [], [], [], [], 0
    for M, lv in items: V, F, N, U = asteroid_mesh(k, lv); M = np.asarray(M, float); Vs.append((V @ M[:3, :3].T + M[:3, 3]).astype(np.float32)); Ns.append(_n(N @ np.linalg.inv(M[:3, :3])).astype(np.float32)); Fs.append(F + np.uint32(o)); Us.append(U); o += len(V)
    V, F, N, U = map(np.concatenate, (Vs, Fs, Ns, Us)); p = mi.Properties(); p['mesh_bsdf'] = _rock_bsdf(k); x = mi.Mesh(name, len(V), len(F), has_vertex_normals=True, has_vertex_texcoords=True, props=p); q = mi.traverse(x)
    q['vertex_positions'] = mi.Float(R._al(V, np.float32)); q['vertex_normals'] = mi.Float(R._al(N, np.float32)); q['faces'] = mi.UInt32(R._al(F, np.uint32)); q['vertex_texcoords'] = mi.Float(R._al(U, np.float32)); q.update(); return x
def asteroid(scene, k, tf, name=None, lv=7):
    """One hero asteroid: shape k 0..13, tf 4x4 (scale = radius in metres)."""
    scene.n += 1; name = name or f'ast{scene.n}'; return scene.light(name, _rock_obj(k, [(tf, lv)], name))

# (tag, radius range m, distance-from-axis range m, spacing m along Z, spin deg/s range)
_BELT = [('grit', .2, 1.3, 0, 22, 4.5, 10, 60), ('small', 1.3, 4.5, 0, 46, 9., 4, 24), ('mid', 5., 17., 1, 120, 24., 1.5, 9), ('large', 24., 80., 45, 620, 105., .4, 2.2), ('giant', 130., 320., 760, 2100, 400., .1, .5)]
@functools.lru_cache(None)
def belt(z0=-150., z1=3400., clear=14., density=1., seed='belt'):
    """Deterministic rock list: dict(k, pos, radius, axis, rate, phase, vel, R0). Each 100% outside the `clear` m tube around the +Z axis for |t| < 60 s."""
    out = []
    for tag, r0, r1, a0, a1, dz, s0, s1 in _BELT:
        r = rng(f'{seed}-{tag}'); dz = dz / density; n = int((4600 + 400) / dz)
        for i in range(n):
            u = r.random(12); z = -400 + (i + u[0]) * dz; rad = r0 * (r1 / r0) ** (u[1] ** 1.7); q = clear + 1.5 + rad + a0 + (a1 - a0) * u[2] ** 1.8; an = u[3] * 2 * np.pi; ax = _n(r.normal(size=3)); v = r.normal(size=3) * [.4, .4, .7] * min(rad ** -.3, 1.5); dv = r.normal(size=4)
            if not z0 <= z <= z1: continue
            p = np.array([np.cos(an) * q, np.sin(an) * q, z]); v[:2] -= p[:2] / q * min(v[:2] @ p[:2] / q, 0) * 1.0                 # never drifts into the corridor
            out.append(dict(k=int(u[4] * len(_ROCKS)), pos=p, radius=rad, axis=ax, rate=(s0 + (s1 - s0) * u[5]) * (1 if u[6] > .5 else -1), phase=u[7] * 360, vel=v, R0=g.R(_n(dv[:3]), 360 * u[8]) @ g.S(1, .82 + .3 * u[9], .82 + .3 * u[10]), tag=tag))
    return out
def rock_tf(a, t): return g.T(*(a['pos'] + a['vel'] * t)) @ g.R(a['axis'], a['phase'] + a['rate'] * t) @ g.S(a['radius']) @ a['R0'] @ g.S(1 / 1.12)
def asteroid_field(scene, t=0., cam=None, H=960, z0=-150., z1=3400., clear=14., density=1., seed='belt', keep=lambda a: True, max_faces=2.4e6, name='belt', shift=(0, 0, 0), split=None, size=None, extra=None, fixed=False):
    """Adds the belt at time t: rocks from 0.2 m to 265 m radius (default seed), 15 m to ~3 km away, around a rock-free tube of radius `clear` along +Z (x=y=0).
    cam + H (long side of the frame in px) drive the level of detail: always pass them. For motion-blur sub-frames pass the SAME cam to all of them. Returns the rock list.
    shift = extra offset of every rock (e.g. (0, 0, -speed * t) to keep the camera near the origin). split (m): rocks nearer than this go into ONE instanced group (mv_g, instance mv_i), so that one built scene can be re-used for every sub-frame: params['mv_i.to_world'] = translation. One instance only: Mitsuba traces instances x shapes, dozens of them take minutes.
    size(P, radius) -> factor 0..1 per rock (0 = gone), extra = {shape: [(4x4, level)]} more near rocks, fixed = every shape is always in the scene, if need be as a grain of sand behind the camera, so that all frames share the compiled kernels."""
    shift = np.asarray(shift, float)
    L = [a for a in belt(z0, z1, clear, density, seed) if keep(a)]; n = np.array([a['radius'] for a in L]); P = np.array([a['pos'] + a['vel'] * t for a in L]) + shift; f_ = np.ones(len(L)) if size is None else np.asarray(size(P, n), float); n = np.maximum(n * f_, 1e-4)
    if cam is None: lv = np.where(n > 6, 6, 5).astype(float)
    else:
        v = P - cam.pos; d = np.maximum(np.linalg.norm(v, axis=1) - n * .8, .5); px = n / d * cam.focal / 18 * H / 2; half = np.arctan(18 / cam.focal) * 1.12; off = np.arccos(np.clip((v @ cam.f) / np.maximum(np.linalg.norm(v, axis=1), 1e-6), -1, 1)) - np.arcsin(np.clip(n / np.maximum(np.linalg.norm(v, axis=1), n + 1e-6), 0, 1)) > half
        lv = np.log2(np.maximum(px * .70, 1)); lv = np.where(off, np.minimum(lv, 5) - 2, lv); far = (off & (np.linalg.norm(v, axis=1) - n > 220)) | (px < .55) | (off & (n < 1.) & (d > 60)); lv = np.where(far | (f_ < .03), -9, lv)
    b = 0.
    while True:
        q = np.clip(np.ceil(lv - b), 2, 7).astype(int); f = 20. * 4. ** q * (lv > -5) * (1 + .25 * (q > 5))
        if f.sum() < max_faces or b > 3: break
        b += .25
    by = {}; mv = {}; Sh = g.T(*shift)
    for i, a in enumerate(L):
        if lv[i] > -5: (mv if split and d[i] < split else by).setdefault(a['k'], []).append((Sh @ rock_tf(a, t) @ g.S(f_[i]), int(q[i])))
    for k, it in (extra or {}).items(): (mv if split else by).setdefault(k, []).extend(it)
    if fixed: z = [(g.T(*(cam.pos - 30 * cam.f)) @ g.S(1e-3), 2)]; by, mv = ({k: X.get(k) or z for k in range(len(_ROCKS))} for X in (by, mv))
    for k, it in by.items(): scene.light(f'{name}{k}', _rock_obj(k, it, f'{name}{k}'))
    if mv: scene.extra.setdefault('mv_g', {'type': 'shapegroup'}).update({f'{name}_m{k}': _rock_obj(k, it, f'{name}_m{k}') for k, it in mv.items()}); scene.light('mv_i', {'type': 'instance', 'shapegroup': {'type': 'ref', 'id': 'mv_g'}})
    return L

flare = sun      # alias

# =============================================================== reference shots (pure functions of t; also the usage example)
def _finish_space(o, cam, planets, sd, **k):
    """stars -> atmosphere(s) -> sun, the order that keeps occlusion right."""
    o = stars(o, cam, k.get('star_gain', 2.6), k.get('milky', 1.))
    for c, r, kind in planets: o = atmosphere(o, cam, c, r, kind, sd, density=k.get('density', 1.), gain=k.get('air', 1.), fill=k.get('fill', 0.))
    return sun(o, cam, sd, planets, glare=k.get('glare', 1.), spikes=k.get('spikes', 1.), ghosts=k.get('ghosts', .4), tint=k.get('tint', (1, .97, .92)))
def shot_opening(t, W=540, H=960, spp=16):
    """0-5 s: low Mars orbit over Valles Marineris, the sun breaks over the limb. -> (render dict, camera)"""
    r = 1e6; c = np.zeros(3); a = 1.34 - .012 * t; k = np.degrees(np.arcsin(1 / a)); q = np.radians(k - 9.5 + .25 * t); cam = R.Camera((0, 0, r * a), (0, r * np.sin(q), r * a - r * np.cos(q)), 28, roll=-9 + .4 * t); th = np.radians(k - 1.2 + 5.2 * float(smooth(t, 0, 5)))
    sd = g.R('z', -13)[:3, :3] @ np.array([0, np.sin(th), -np.cos(th)]); rot = face_rot((0, 0, 1), c, -79 + .35 * t, -31, roll=16); fd = (.30, .94, .10)                # twilight fill, grazing in from the bright limb
    sc = R.Scene(); mars_globe(sc, c, r, sd, cam, W, H, rot, fill=3.4, fill_dir=fd, relief=2.6); sc.env_array(star_env(sd, 1024)); o = R.render(sc, cam, W, H, spp, depth=2); return _finish_space(o, cam, [(c, r, 'mars')], sd, air=.20, fill=1.2, spikes=.75, glare=.85), cam
def shot_earth_limb(t, W=540, H=960, spp=16):
    """Earth limb from 300 km above the Arabian Sea, looking north-west over Oman, Yemen and Arabia into a low sun (glint on the water)."""
    r = 1e6; alt = r * 300 / 6371; c = np.array([0, -r, 0.]); cam = R.Camera((0, alt, 0), (0, alt - .43 * r, r), 24, roll=-7); sd = _n(np.array([-.17, .31, .94])); rot = face_rot(cam.pos, c, 57.5 - .06 * t, 9., up=(0, 0, 1), roll=-22); sc = R.Scene(); earth_globe(sc, c, r, sd, cam, W, H, rot, cloud_lon=320, weather=.86); sc.env_array(star_env(sd, 1024))
    o = R.render(sc, cam, W, H, spp, depth=2); return _finish_space(o, cam, [(c, r, 'earth')], sd), cam
class LazyScene(R.Scene):
    """Scene made by fn() only when render() reaches it: many motion-blur sub-frames, but the geometry of just one in memory."""
    def __init__(s, fn): super().__init__(); s.fn = fn
    def build(s): import gc, drjit; gc.collect(); drjit.flush_malloc_cache(); return s.fn().build()
def shot_race(t, W=540, H=960, spp=32, subs=8, speed=110., shutter=.5 / 24, faces=8e5):
    """Flight corridor along +Z at `speed` m/s, Mars ahead. subs > 1 = true motion blur; faces = triangle budget for far and near rocks each."""
    cf = lambda t: R.Camera((-3.5 + 1.2 * np.sin(t * .7), 1.2 + .6 * np.sin(t * .9), speed * t), (-2. + .6 * np.sin(t * .7), 2.2, speed * t + 100), 32, roll=5 + 3 * np.sin(t * .6)); cam = cf(t); sd = _n(np.array([-.80, .42, -.10])); r = 1e6; c = np.array([2.2e5, 4.5e5, r / np.sin(np.radians(10.2))])
    rot = face_rot((0, 0, 0), c, -68, 2, roll=-18); base = R.Scene(); mars_globe(base, c, r, sd, cam, W, H, rot, relief=2.4); base.env_array(star_env(sd, 1024, fill=(.030, .026, .024))); fr = []
    near = lambda a: -40 < a['pos'][2] - speed * t < 420; asteroid_field(base, t, cam, max(W, H), keep=lambda a: not near(a), max_faces=faces, name='far')     # far rocks: one copy for the whole shutter
    def sub(u): sc = R.Scene(); sc.extra = dict(base.extra); asteroid_field(sc, u, cam, max(W, H), keep=near, max_faces=faces, name='near'); return sc
    for i in range(subs): u = t + shutter * ((i + .5) / subs - .5); fr.append((LazyScene(functools.partial(sub, u)), cf(u)))
    o = R.render(fr, cam, W, H, spp, depth=4); return _finish_space(o, cam, [(c, r, 'mars')], sd), cam
