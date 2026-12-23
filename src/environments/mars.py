"""MARS: surface, sky and colony exterior.  Everything is static except what `t` drives (dish, beacons, pad lights, dust, door).

Layout (metres, y=0 is the top of the landing-pad slabs; NOTE looking along +Z, +X is screen-LEFT)
  pad centre (0,0) r~10.8 | airlock door plane z=22, x=0 | hub (0,31) | greenhouse dome (13.2,32.5) | rover (-8.4,20.6)
Use (one dusk for the whole film):
      mars.set_look(**mars.LOOK_DUSK); s = Scene(); mars.build(s, t, cam=cam, door=0..1); ms = s.build(); out = render(ms, cam, W, H, spp, 6, volpath=True, dn=False)
      x = denoise(dict(out, raw=mars.relight(out['raw'], out, cam, ms, mars.lamps(t), t, gain=mars.LAMP_DUSK)))      practical lamps with soft shadows, before the denoiser
      x = mars.finish_fog(out, cam, t, rgb=x, **mars.HAZE_DUSK); x = mars.shafts(x, out, cam, ms, t); img = post.finish(mars.open_shadows(x, **mars.SHADOW_DUSK), **mars.GRADE_DUSK); mars.set_look()
Extra: mars.puffs (wheel dust); mars.bluff(s, mars.Bluff(pos, yaw)) = foreground ledge for elevated cameras; mars.hill = the slope behind it; cam.wide = True keeps one static landscape for a long camera move
      mars.glows([(mesh, radiance)]) = many small lamps in one mesh whose levels may change over t without a new kernel
"""
import os, glob, functools, hashlib, numpy as np, numba as nb, cv2, mitsuba as mi, drjit as dr
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter, map_coordinates
from ..core import geo as g, gltf
from ..core.geo import noise3
from ..core.timeline import rng, smooth, lerp
from ..rendering import materials as M
from ..rendering.materials import Mat, srgb
from ..rendering.render import to_mi, envmap
A = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../assets')); CACHE = '/dev/shm/hs_cache'
SRC = open(__file__).read()

#§look
SUN_AZ, SUN_EL = 61., 18.                      # azimuth from +Z towards +X (screen-left when looking +Z), elevation
SUN = np.array([np.sin(np.radians(SUN_AZ)) * np.cos(np.radians(SUN_EL)), np.sin(np.radians(SUN_EL)), np.cos(np.radians(SUN_AZ)) * np.cos(np.radians(SUN_EL))])
SUN_E = np.array([9.4, 7.75, 6.05])           # key irradiance (dust-reddened)
EXPOSURE = .19; GRADE = dict(contrast=1.12, sat=1.0, split=((.97, .99, 1.06), (1.02, 1., .97)), vignette=.16, bloom_s=.07)
LOOK = dict(dusk=0., fill=.75, tint=(1., 1., 1.), glow=1., pad=.60, cloud=1.)                 # dusk 0 afternoon haze .. 1 low sun (deep butterscotch, blue-white aureole); fill = sky light on the ground relative to the visible sky, tint = its colour bias, glow = greenhouse lamp gain, pad = slab roughness, cloud = strength of the high cirrus streaks
# ONE time of day for every exterior on Mars (colony, landing, habitat window): mars.set_look(**LOOK_DUSK); finish_fog(..., **HAZE_DUSK); relight(..., gain=LAMP_DUSK); post.finish(x, **GRADE_DUSK)
LOOK_DUSK = dict(az=40., el=10., E=(12.4, 8.5, 5.5), dusk=1., fill=1.45, tint=(.84, 1., 1.18), glow=1.1, pad=.85, cloud=.45)
HAZE_DUSK = dict(density=.85, air=.72); LAMP_DUSK = 1.; SHADOW_DUSK = dict(k=2.5, knee=.03)
GRADE_DUSK = dict(exposure=.34, contrast=1.36, sat=1.18, split=((.72, .95, 1.42), (1.03, 1., .95)), vignette=.22, bloom_s=.12, bloom_t=1.)
def set_look(az=61., el=18., E=(9.4, 7.75, 6.05), dusk=0., fill=.75, tint=(1., 1., 1.), glow=1., pad=.60, cloud=1.):
    """Time of day for the whole module (call before build/finish_fog). No arguments = the default used by the ground and landing shots."""
    global SUN, SUN_E; a, e = np.radians(az), np.radians(el); SUN = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)]); SUN_E = np.array(E, float); LOOK.update(dusk=float(dusk), fill=float(fill), tint=tuple(tint), glow=float(glow), pad=float(pad), cloud=float(cloud)); _env.cache_clear(); _pad.cache_clear(); _pad_mat.cache_clear()

#§layout
PAD_R = 10.8; HEX = 1.0
DOOR = dict(center=np.array([0., 1.62, 22.0]), floor_y=.44, width=1.5, height=2.36, normal=np.array([0., 0., -1.]), step_z=18.9)
LOGO_PANEL = dict(center=np.array([1.62, 2.55, 21.87]), normal=np.array([0., 0., -1.]), up=np.array([0., 1., 0.]), w=.86, h=.56)     # blank, for the client's own artwork
HUB = (0., 31.2, 4.0); DOME = (13.2, 32.6, 6.6); INF_A = (-12.4, 31.2, 11.0, 2.75, 86.); INF_B = (-21., 45., 12., 2.9, 28.); TOWER = (-4.6, 43.8, 4.7, 10.2); LAB = (10.5, 46.5, 9.5, 2.35, 62.)
ROVER = (-8.3, 20.4, 207.); MAST = (6.4, 38.6); TANKS = (8.3, 25.0)
def _caps(cx, cz, L, r, yaw): a = np.radians(yaw); d = np.array([np.sin(a), np.cos(a)]) * (L / 2 - r * .5); return [cx - d[0], cz - d[1], cx + d[0], cz + d[1], r]
# sand drifts: segment x0 z0 x1 z1 radius, height, falloff
FOOT = np.array([[0, 23.6, 0, 24.6, 2.0, .16, .7], [HUB[0], HUB[1], HUB[0], HUB[1] + .01, HUB[2], .42, .9], [DOME[0], DOME[1], DOME[0], DOME[1] + .01, DOME[2] + .1, .3, .8],
                 _caps(*INF_A) + [.62, .85], _caps(*INF_B) + [.6, 1.], [TOWER[0], TOWER[1], TOWER[0], TOWER[1] + .01, TOWER[2], .6, 1.1], _caps(*LAB) + [.35, .9],
                 [6.4, 25.0, 10.2, 25.0, .9, .1, .6], [3.6, 31.4, 7, 31.8, .9, .34, .7], [-6.5, 31.2, -3.5, 31.2, .9, .34, .7], [-1.6, 35, -2.8, 39.4, .9, .34, .7], [2.4, 34.6, 7.4, 43.4, .9, .3, .7]], float)
CRATERS = np.array([[34, -13, 5.2], [-27, -30, 7.], [-60, 12, 11.], [72, 78, 21.], [-96, 150, 42.], [230, 300, 85.], [-20, -64, 12.], [70, 40, 4.2], [-44, 62, 6.], [86, 104, 9.], [-34, 84, 3.2], [150, 40, 26.], [-330, 420, 120.], [420, 900, 190.], [21, -6, 1.6], [-19.5, 3, 1.3]], float)

#§cache
def _ver(*names):
    s = ''.join(p.split('\n', 1)[1] for p in SRC.split('\n#§')[1:] if p.split('\n', 1)[0].strip() in names); return hashlib.md5(s.encode()).hexdigest()[:10]
def _cached(key, fn):
    """dict of arrays <-> /dev/shm npz (atomic, safe with several processes)."""
    p = f'{CACHE}/mars_{key}.npz'; os.makedirs(CACHE, exist_ok=True)
    if os.path.exists(p):
        try: z = np.load(p, allow_pickle=False); return {k: z[k] for k in z.files}
        except Exception: pass
    d = fn(); q = f'{p[:-4]}.{os.getpid()}.tmp.npz'; np.savez(q, **d); os.replace(q, p)
    for o in glob.glob(f"{CACHE}/mars_{key.split('_')[0]}_*.npz"):          # keep only the newest version of each block (RAM disk is shared)
        if o != p and '.tmp.' not in o:
            try: os.remove(o)
            except OSError: pass
    return d
def _m32(V, F, N=None, UV=None):
    """Mesh without the float64 blow-up (big terrain/rock buffers)."""
    m = g.Mesh.__new__(g.Mesh); m.V = np.asarray(V, np.float32); m.F = np.asarray(F, np.int32); m.N = None if N is None else np.asarray(N, np.float32); m.UV = None if UV is None else np.asarray(UV, np.float32); return m

#§height
@nb.njit(cache=True, fastmath=True)
def _fb(x, z, f, o, s, rd=False):
    a = 1.; t = 0.; m = 0.; x = x * f; z = z * f
    for k in range(o):
        n = noise3(x, .37 + k * 1.7, z, s + k * 13)
        if rd: n = 1 - 2 * abs(n)
        t += a * n; m += a; a *= .5; x *= 2.03; z *= 2.03
    return t / m
@nb.njit(cache=True, fastmath=True)
def _ss(a, b, x):
    t = min(max((x - a) / (b - a), 0.), 1.); return t * t * (3 - 2 * t)
@nb.njit(cache=True, fastmath=True)
def _rip(p, a=.7):
    w = p - np.floor(p); t = w / a if w < a else (1 - w) / (1 - a); return t * t * (3 - 2 * t)
@nb.njit(parallel=True, cache=True, fastmath=True)
def _base(X, Z, FT, CR, fine):
    """-> height, gravel mask, crest mask (all float32)"""
    n = len(X); H = np.empty(n, np.float32); G = np.empty(n, np.float32); C = np.empty(n, np.float32)
    for i in nb.prange(n):
        x = X[i]; z = Z[i]; r0 = np.sqrt(x * x + z * z); rc = np.sqrt(x * x * .8 + (z - 26) ** 2); pad = _ss(10.6, 17.5, r0); lane = (1 - _ss(2.6, 6.5, abs(x))) * _ss(0, 6, z) * (1 - _ss(24, 30, z)); out = _ss(44, 150, rc); k = pad * (1 - .75 * lane)
        wx = x + 3 * _fb(x, z, 1 / 21., 2, 91); wz = z + 3 * _fb(x, z, 1 / 21., 2, 92)
        h = .95 * _fb(wx, wz, 1 / 31., 4, 1) * k + .30 * _fb(wx, wz, 1 / 6.5, 4, 2) * (.10 + .9 * k) + .055 * _fb(x, z, 1 / 1.1, 3, 3) * (.35 + .65 * k)
        gv = _ss(-.02, .24, _fb(wx, wz, 1 / 8.5, 3, 7) + .35 * _fb(x, z, 1 / 1.6, 2, 8)); cr = 0.
        m = _ss(-.05, .18, _fb(x, z, 1 / 12., 2, 5)) * k * (1 - .8 * gv) * (1 - _ss(400, 700, rc))
        if m > 0:
            q = _rip((x * .35 + z * .94) / .47 + 2.1 * _fb(x, z, 1 / 3.4, 2, 6)); h += m * .034 * (q - .5); cr = m * q
        m2 = _ss(0., .2, _fb(x, z, 1 / 75., 2, 15)) * _ss(34, 66, rc)
        if m2 > 0: q = _rip((x * .52 + z * .85) / 9.5 + 1.5 * _fb(x, z, 1 / 26., 2, 16), .72); h += m2 * .75 * q; cr = max(cr, m2 * q)
        if rc > 120:
            m3 = _ss(-.02, .2, _fb(x, z, 1 / 330., 2, 25)) * _ss(130, 330, rc)
            if m3 > 0: q = _rip((x * .45 + z * .89) / 95 + 1.4 * _fb(x, z, 1 / 190., 2, 26), .74); h += m3 * 8 * q; cr = max(cr, m3 * q * .8)
        h += out * (9 * _fb(wx, wz, 1 / 130., 5, 31) + 1.2 * _fb(x, z, 1 / 17., 4, 32))
        if rc > 200:
            q = _fb(x + 60 * _fb(x, z, 1 / 260., 3, 41), z + 60 * _fb(x, z, 1 / 260., 3, 42), 1 / 620., 6, 43, True); q = max(q - .28, 0.) / .72; h += _ss(200, 1000, rc) * 190 * q ** 1.6 * (.06 + .94 * _ss(-.08, .2, _fb(x, z, 1 / 1300., 2, 44)))
        if rc > 2000: h += _ss(2200, 5200, rc) * (120 + 380 * max(_fb(x, z, 1 / 2300., 7, 51, True) - .15, 0.))
        b = (r0 - 14.3 - 1.2 * _fb(x, z, 1 / 5., 2, 61)) / 1.15; h += .20 * np.exp(-b * b) * (1 - _ss(-6, 3, z) * (1 - _ss(4.5, 8.5, abs(x)))) * (.65 + .9 * _fb(x, z, 1 / 2.4, 3, 62))
        h += .05 * _ss(7.5, 11.2, r0) * (1 - _ss(12, 16, r0)) + .055 * pad
        if r0 < 13: h -= .034 * (1 - _ss(8., 11.5, r0))
        for c in range(len(CR)):
            dx = x - CR[c, 0]; dz = z - CR[c, 1]; R = CR[c, 2]; d2 = dx * dx + dz * dz
            if d2 < 16 * R * R:
                d = np.sqrt(d2) / R; d *= 1 + .22 * _fb(x, z, 1.3 / R, 3, 71 + c); rim = .075 * R
                h += (rim - (.19 * R + rim) * (1 - d * d) if d < 1 else rim * d ** -3.2 * (1 + .9 * _fb(x, z, 3 / R, 3, 72)) * (1 - _ss(2.2, 3.2, d)))
        for c in range(len(FT)):
            ax = x - FT[c, 0]; az = z - FT[c, 1]; bx = FT[c, 2] - FT[c, 0]; bz = FT[c, 3] - FT[c, 1]; u = min(max((ax * bx + az * bz) / (bx * bx + bz * bz + 1e-9), 0.), 1.); d = np.sqrt((ax - u * bx) ** 2 + (az - u * bz) ** 2) - FT[c, 4]
            if d < 6: e = np.exp(-max(d, 0.) / FT[c, 6]); h += FT[c, 5] * e * (.75 + 1.1 * _fb(x, z, 1 / 2.6, 3, 81)); gv *= 1 - .8 * e
        if fine > 0: h += fine * (.0035 * _fb(x, z, 1 / .30, 3, 85) + .0050 * gv * _fb(x, z, 1 / .045, 2, 86, True) + .0016 * _fb(x, z, 1 / .024, 2, 87))
        H[i] = h; G[i] = gv * pad; C[i] = cr
    return H, G, C
@functools.lru_cache(None)
def _marks():
    """Wheel tracks (polyline samples x z tx tz s) and boot prints (x z dirx dirz side)."""
    T = []
    for P in ([[-9.6, 23.], [-7.4, 18.6], [-9, 14.4], [-14.5, 9.5], [-18.6, 1], [-18, -9], [-12, -20], [1, -30], [16, -40], [27, -56], [34, -80], [60, -130]],
              [[-6.5, 17.2], [-1, 16.0], [5, 16.6], [10.5, 15.0], [16.4, 9.5], [19.2, 0], [20, -11], [27, -24], [46, -34], [74, -38], [120, -20]], [[12, 16.2], [18.4, 19.4], [21.6, 28], [21.8, 42], [23.5, 58], [30, 78], [44, 98], [78, 140]], [[-34, 24], [-20, 13.6], [-11, 7.6], [-4, 4.4], [3.5, 4.2], [10.5, 7.4], [19, 14.5], [32, 19]]):
        c = g.catmull(P, 4000); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; s = np.arange(0, d[-1], .06); c = np.c_[np.interp(s, d, c[:, 0]), np.interp(s, d, c[:, 1])]; t = g.norm(np.gradient(c, axis=0)); T.append(np.c_[c, t, s])
    r = rng('prints'); F = []
    for P, k in (([[.4, 7.6], [-.5, 12], [.3, 16], [.1, 18.6]], 3), ([[-6.6, 18.3], [-4, 17.4], [-1.2, 18.3]], 3), ([[1.2, 18.3], [4, 18.8], [6.2, 22.2], [6.0, 24]], 2), ([[1.8, 6], [4.6, 11.5], [5.2, 17], [6.8, 22.6]], 1), ([[-.5, 18], [-3.4, 13], [-9.4, 8.4], [-12.2, 3.5]], 1), ([[2.8, 21], [4.8, 27.2]], 1), ([[-3, 5], [-5.4, -1], [-4.2, -5.4], [-1.4, -8.4]], 1), ([[.2, 1.6], [-.3, 5], [.2, 8.4]], 3), ([[1.4, -.4], [3.4, -3.6], [2.4, -7.6], [-2.2, -7.4], [-5.2, -4.6], [-3.4, .4]], 2), ([[-1.6, 1.0], [-5.2, 3.4], [-9.6, 6.4]], 2), ([[2.2, 1.2], [6.4, 1.8], [10.4, -1.5]], 1), ([[-7.6, -3.4], [-5.6, -1.4], [-6.6, 2.6], [-3.4, 7.2], [-1.0, 11.4]], 2)):
        for j in range(k):
            c = g.catmull(np.array(P, float) + r.normal(0, .32, (len(P), 2)), 1500); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; s = np.arange(.2, d[-1], r.uniform(.56, .7)); s = s + r.normal(0, .035, len(s)); q = np.c_[np.interp(s, d, c[:, 0]), np.interp(s, d, c[:, 1])]; t = g.norm(np.gradient(q, axis=0)) if len(q) > 1 else np.array([[0, 1.]]); sd = np.where(np.arange(len(s)) % 2, 1., -1.); q = q + np.c_[t[:, 1], -t[:, 0]] * (sd * .12)[:, None]; a = np.arctan2(t[:, 0], t[:, 1]) + sd * .13 + r.normal(0, .06, len(s)); F.append(np.c_[q, np.sin(a), np.cos(a), sd])
    F = np.concatenate(F); return T, [cKDTree(c[:, :2]) for c in T], F, cKDTree(F[:, :2])
def _imprint(x, z):
    """-> dh, disturbed-soil mask from wheels and boots."""
    P = np.c_[x, z]; T, kt, F, kf = _marks(); dh = np.zeros(len(x)); mk = np.zeros(len(x)); sm = lambda a, b, v: smooth(v, a, b)
    for c, k in zip(T, kt):
        d, i = k.query(P, distance_upper_bound=2.7, workers=-1); q = np.flatnonzero(np.isfinite(d))
        if len(q) == 0: continue
        c = c[i[q]]; v = P[q] - c[:, :2]; lat = v[:, 0] * c[:, 3] - v[:, 1] * c[:, 2]; s = c[:, 4] + (v * c[:, 2:4]).sum(1); al = np.abs(lat); w = np.minimum(np.abs(al - 1.42), np.abs(al - 1.86)); u = np.where(al < 1.64, al - 1.42, al - 1.86); ins = 1 - sm(.135, .175, w)
        wob = np.clip(.75 + 1.1 * g.fbm(np.c_[P[q] / 1.7, np.zeros(len(q))], 1, 2, seed=9), 0, 1.2); tr = np.abs(((s + .55 * np.abs(u)) / .135) % 1 - .5) * 2; dh[q] += wob * (-.030 * ins + .012 * ins * sm(.3, .62, tr) + .012 * np.exp(-((w - .20) / .045) ** 2)); mk[q] = np.maximum(mk[q], np.clip(ins + .45 * np.exp(-((w - .2) / .09) ** 2), 0, 1) * np.clip(wob, 0, 1))
    d, i = kf.query(P, distance_upper_bound=.26, workers=-1); q = np.flatnonzero(np.isfinite(d))
    if len(q):
        c = F[i[q]]; v = P[q] - c[:, :2]; a = (v * c[:, 2:4]).sum(1); b = (v[:, 0] * c[:, 3] - v[:, 1] * c[:, 2]) * c[:, 4]; b = b - .012 * np.sin(a * 9)
        e = np.minimum(np.hypot((a - .055) / .112, b / .062) - 1, np.hypot((a + .095) / .072, b / .048) - 1) * .055; e = np.minimum(e, np.maximum(np.abs(a + .02) - .1, np.abs(b) - .038)); ins = 1 - sm(-.008, .010, e); bar = np.abs((a / .034) % 1 - .5) * 2
        dh[q] += -.024 * ins + .008 * ins * sm(.35, .65, bar) + .008 * np.exp(-((e - .022) / .014) ** 2); mk[q] = np.maximum(mk[q], np.clip(ins + .5 * np.exp(-(np.maximum(e, 0) / .03) ** 2), 0, 1) * .9)
    return dh, mk
def _ground(x, z, fine=0.):
    sh = np.shape(x); x = np.asarray(x, float).ravel(); z = np.asarray(z, float).ravel(); H, G, C = _base(x, z, FOOT, CRATERS, float(fine)); dh, mk = _imprint(x, z); return tuple(np.asarray(a).reshape(sh) for a in (H + dh, G, C, mk))
@functools.lru_cache(None)
def _hexes():
    """Landing-pad slabs: centre x z, top y, tilt x z."""
    r = rng('hex'); o = []; a = HEX; b = a * np.sqrt(3) / 2
    for i in range(-14, 15):
        for j in range(-14, 15):
            x = a * (i + .5 * (j % 2)); z = b * j; d = np.hypot(x, z); u = r.uniform()
            if d < PAD_R - .30: o.append([x, z, r.normal(0, .0035) - (.012 if u > .97 else 0), r.normal(0, .0022), r.normal(0, .0022)])
    return np.array(o)
def height(x, z):
    """World y of the walkable surface (sand, or landing-pad slab). Vectorised; scalars allowed."""
    h = _ground(x, z)[0]; x = np.asarray(x, float); z = np.asarray(z, float); q = np.c_[x.ravel(), z.ravel()]; Hx = _hexes(); d, i = cKDTree(Hx[:, :2]).query(q); v = q - Hx[i, :2]; e = np.maximum(np.abs(v[:, 0]), np.abs(v[:, 0]) * .5 + np.abs(v[:, 1]) * np.sqrt(3) / 2); top = np.where(e < HEX / 2 - .01, Hx[i, 2] + v[:, 0] * Hx[i, 3] + v[:, 1] * Hx[i, 4], -1e9)
    h = np.maximum(np.asarray(h).ravel(), top).reshape(x.shape); return float(h) if h.ndim == 0 else h

#§shade
FN = {}
class _Fn(mi.Texture):
    """World-space procedural texture: FN[key](si, active) -> Float or Color3f."""
    def __init__(s, p): mi.Texture.__init__(s, p); s.k = p['key']
    def eval_1(s, si, active=True): return FN[s.k](si, active)
    def eval(s, si, active=True): return mi.UnpolarizedSpectrum(FN[s.k](si, active))
    def eval_3(s, si, active=True): return mi.Color3f(FN[s.k](si, active))
    def mean(s): return mi.Float(.5)
    def is_spatially_varying(s): return True
    def to_string(s): return f'Fn[{s.k}]'
mi.register_texture('mars_fn', _Fn)
def _fn(key, f): FN.setdefault(key, f); return {'type': 'mars_fn', 'key': key}
def _t2(a): a = np.asarray(a, np.float32); return mi.Texture2f(mi.TensorXf(a[..., None] if a.ndim == 2 else a), wrap_mode=dr.WrapMode.Repeat)
def _img(n, k, size=1024):
    x = cv2.imread(f'{A}/textures/{n}/{n}_{k}_2k.jpg').astype(np.float32)[..., ::-1] / 255; return cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA)
@functools.lru_cache(None)
def _tx():
    lum = lambda n: (lambda l: l / l.mean())(srgb(_img(n, 'diff')) @ np.array([.3, .5, .2]))
    r = np.random.default_rng(5); n = 1024; fx = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None]); f = lambda e: (lambda a: ((a - a.mean()) / a.std()))(np.real(np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n))) * 1 / np.maximum(fx, 2 / n) ** e)))
    return dict(sand=_t2(lum('red_sand')), grav=_t2(lum('sandy_gravel')), nsand=_t2(_img('red_sand', 'nor_gl')), ngrav=_t2(_img('sandy_gravel', 'nor_gl')), noise=_t2(f(1.5)), crack=_t2(lum('cracked_red_ground')))
DUST, SAND, RUST, DARK, PALE, BASALT = (srgb(c) for c in ('#B69377', '#9B7961', '#7A5748', '#4E4440', '#AE9B88', '#5B4E4B'))
def _rot(p, a, s): c, n = np.cos(a) / s, np.sin(a) / s; return mi.Point2f(p.x * c + p.z * n, p.z * c - p.x * n)
def _tri(tex, si, scale, ac):
    """Triplanar world noise (~N(0,1))."""
    p = si.p / scale; n = si.sh_frame.n; w = mi.Vector3f(dr.abs(n.x) ** 4, dr.abs(n.y) ** 4, dr.abs(n.z) ** 4); w = w / dr.maximum(w.x + w.y + w.z, 1e-6)
    return tex.eval(mi.Point2f(p.z, p.y), ac)[0] * w.x + tex.eval(mi.Point2f(p.x, p.z), ac)[0] * w.y + tex.eval(mi.Point2f(p.x, p.y), ac)[0] * w.z
def _smr(a, b, x): t = dr.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def dust_weight(top=1., low=.8, hs=.55, base=0., scorch=0., scale=3., sharp=.85):
    _tx()
    """Dust cover 0..1 from world normal, height above ground and noise. hs = drift height in metres."""
    def f(si, ac=True):
        T = _tx()['noise']; n = _tri(T, si, scale, ac) * .17 + _tri(T, si, scale * .21, ac) * .08 + _tri(T, si, scale * .05, ac) * .04; ny = si.sh_frame.n.y; k = base + top * _smr(.15, .95, ny) + low * dr.exp(-dr.maximum(si.p.y, 0) / hs) * _smr(-.9, .1, ny) + n
        if scorch: k -= scorch * dr.exp(-(si.p.x * si.p.x + si.p.z * si.p.z) / 13.)
        return dr.clip(_smr(.5 - sharp / 2, .5 + sharp / 2, k) * .96, 0, 1)
    return _fn(f'dw{top}_{low}_{hs}_{base}_{scorch}_{scale}_{sharp}', f)
def _dust_bsdf():
    _tx()
    def c(si, ac=True): n = _tri(_tx()['noise'], si, .9, ac); return mi.Color3f(*[float(v) for v in DUST * .92]) * dr.clip(1 + .07 * n, .7, 1.3)
    return {'type': 'twosided', 'bsdf': {'type': 'principled', 'base_color': _fn('dustcol', c), 'roughness': .96, 'specular': .2}}
@functools.lru_cache(None)
def dusted(mat, **k):
    """Wrap any Mat (registry name or Mat) with world-space Mars dust: tops, ledges and the lowest half metre. Keeps UV scale."""
    m = M.get(mat) if isinstance(mat, str) else mat; r = Mat(raw={'type': 'blendbsdf', 'weight': dust_weight(**k), 'bsdf_0': m.raw or m._d(), 'bsdf_1': _dust_bsdf()}, emit=m.emit); r.uv = m.uv; return r
@functools.lru_cache(None)
def _ground_mat():
    _tx()          # textures must exist before drjit starts recording
    def col(si, ac=True):
        T = _tx(); p = si.p; s = T['sand'].eval(_rot(p, .3, 2.3), ac)[0]; s2 = T['sand'].eval(_rot(p, 1.4, .83), ac)[0]; q = T['grav'].eval(_rot(p, .9, 1.9), ac)[0]; k = T['crack'].eval(_rot(p, 2.2, 3.1), ac)[0]; G = mac_g.eval_1(si, ac); n = T['noise'].eval(_rot(p, .5, 4.7), ac)[0]
        d = lerp_(dr.power(dr.maximum(s * s2, .05), 1.1), dr.power(dr.maximum(q, .05), 1.25) * dr.power(dr.maximum(k, .05), .55), G); return mac_c.eval(si, ac) * dr.clip(d * (1 + .05 * n), .25, 2.2)
    def nor(si, ac=True):
        T = _tx(); p = si.p; a = T['nsand'].eval(mi.Point2f(p.x, p.z) / 2.3, ac); b = T['ngrav'].eval(mi.Point2f(p.x, p.z) / 1.9, ac); c = T['nsand'].eval(mi.Point2f(p.x, p.z) / .71, ac); G = mac_g.eval_1(si, ac); o = [lerp_(.5 + (a[i] - .5) * .38 + (c[i] - .5) * .30, (b[i] - .5) * 1.0 + .5, G) for i in range(2)]; return mi.Color3f(o[0], o[1], lerp_(a[2], b[2], G))
    lerp_ = lambda a, b, t: a + (b - a) * t; mac_c = mi.load_dict({'type': 'mesh_attribute', 'name': 'vertex_color'}); mac_g = mi.load_dict({'type': 'mesh_attribute', 'name': 'vertex_aux'})
    return Mat(raw={'type': 'twosided', 'bsdf': {'type': 'normalmap', 'normalmap': _fn('gn', nor), 'bsdf': {'type': 'principled', 'base_color': _fn('gc', col), 'roughness': .93, 'specular': .25}}})

#§terrain
def _macro(x, z, H, G, C, mk, slope):
    """Macro albedo per vertex: butterscotch dust, sand, rust and basalt."""
    P = np.c_[x.ravel(), z.ravel()]; f = lambda s, o, k: g.fbm(P / s, 1, o, seed=k).reshape(x.shape); mix = lambda a, b, t: a + (np.asarray(b) - a) * t[..., None]; S = lambda a, b, v: smooth(v, a, b); a = f(15, 4, 201); b = f(3.1, 4, 202); w = f(75, 3, 203); far = f(620, 4, 204); r0 = np.hypot(x, z)
    c = mix(np.broadcast_to(SAND, x.shape + (3,)), DUST, S(-.22, .26, a + .8 * w)); c = mix(c, RUST, .55 * S(.0, .3, b * .8 - .5 * a + w * .5)); c = mix(c, DARK, .50 * G * S(-.35, .15, b + .3 * a)); c = mix(c, DUST * 1.06, .5 * C)
    c = mix(c, DARK * 1.15, .55 * S(.0, .28, far) * S(60, 260, r0)); c = mix(c, RUST * .72, S(.42, .8, slope) * .8 * S(20, 60, r0)); c = mix(c, PALE, .35 * S(.12, .3, f(38, 3, 205)) * S(18, 40, r0))
    u, v = x * .55 - z * .835, x * .835 + z * .55; q = g.fbm(np.stack([u / 34, v / 150, u * 0], -1).reshape(-1, 3), 1, 5, seed=207).reshape(x.shape); q2 = g.fbm(np.stack([u / 210, v / 900, u * 0], -1).reshape(-1, 3), 1, 4, seed=208).reshape(x.shape)          # wind-blown dark basaltic sand lying in long streaks, bright dust between them
    c = mix(c, BASALT * (1 + .5 * b[..., None]), .80 * S(.02, .22, q + .5 * q2 - .30 * C) * S(30, 75, r0)); c = mix(c, DUST * 1.12, .45 * S(.06, .28, -q - .4 * q2) * S(30, 75, r0))
    c = c * (1 - .38 * mk[..., None]); th = np.arctan2(z, x); st = g.fbm(np.c_[np.cos(th.ravel()) * 5, np.sin(th.ravel()) * 5, r0.ravel() * .05], 1, 4, seed=206).reshape(x.shape); c = mix(c, DARK * .6, np.clip(.62 * np.exp(-(r0 / (4.6 + 7 * st)) ** 2), 0, 1)); return np.clip(c * .92, .01, .9)
def _patch(x, z, polar=False, fine=0., c0=(0., 20.)):
    """Grid heightfield from 1-D axes (or polar: angle, radius about c0). -> dict V N F-less grid arrays"""
    if polar: th, r = np.meshgrid(x, z, indexing='ij'); X = c0[0] + np.sin(th) * r; Z = c0[1] + np.cos(th) * r
    else: X, Z = np.meshgrid(x, z, indexing='ij')
    H, G, C, mk = _ground(X, Z, fine); H = H + _skirts(X, Z)
    if polar: Pu = np.stack([np.gradient(a, axis=0) for a in (X, H, Z)], -1); Pv = np.stack([np.gradient(a, axis=1) for a in (X, H, Z)], -1); N = np.cross(Pv, Pu); N = N * np.sign(N[..., 1:2])
    else: gx = np.gradient(H, x, axis=0); gz = np.gradient(H, z, axis=1); N = np.stack([-gx, np.ones_like(gx), -gz], -1)
    N = g.norm(N); c = _macro(X, Z, H, G, C, mk, 1 - N[..., 1]); return dict(V=np.stack([X, H, Z], -1).reshape(-1, 3).astype(np.float32), N=N.reshape(-1, 3).astype(np.float32), c=c.reshape(-1, 3).astype(np.float32), G=G.ravel().astype(np.float32), n=np.array(X.shape))
class _View:
    """Coarsely quantised camera so moving shots and motion-blur sub-frames reuse the same culled geometry."""
    def __init__(s, k): x, y, z, az, el, s.focal, s.wide = k; a, e = np.radians(az), np.radians(el); s.pos = np.array([x, y, z], float); s.f = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)]); s.r = g.norm(np.cross(s.f, [0, 1., 0])); s.u = np.cross(s.r, s.f)
def _qkey(cam):
    if cam is None: return None
    f = cam.f; return (*np.round(cam.pos).tolist(), round(np.degrees(np.arctan2(f[0], f[2])) / 6) * 6, round(np.degrees(np.arcsin(np.clip(f[1], -.98, .98))) / 6) * 6, float(np.floor(cam.focal / 4) * 4), bool(getattr(cam, 'wide', False)))
def _mi(m, mat, name):
    if mat.uv and m.UV is None: m = m.boxuv(mat.uv)
    return to_mi(m, mat, name)
def _faces(n, m):
    i, j = np.meshgrid(np.arange(n - 1, dtype=np.int32), np.arange(m - 1, dtype=np.int32), indexing='ij'); a = i * m + j; return np.concatenate([np.stack([a, a + 1, a + m + 1], -1).reshape(-1, 3), np.stack([a, a + m + 1, a + m], -1).reshape(-1, 3)])
def _visible(V, F, cam, margin=1.62, near=30., W=9, H=16):
    """Keep triangles inside a widened frustum or near the camera."""
    d = V - cam.pos.astype(np.float32); z = d @ cam.f.astype(np.float32); t = 18 / cam.focal * margin; k = max(W, H); ok = ((np.abs(d @ cam.r.astype(np.float32)) < z * t * W / k + near) & (np.abs(d @ cam.u.astype(np.float32)) < z * t * H / k + near) & (z > -near)); return F[ok[F].any(1)]
AX = dict(L0=(np.r_[-16.4, 16.4], np.r_[-16.4, 25.2], .05), L1=(np.r_[-66., 66.], np.r_[-46., 84.], .16))
def terrain(scene, cam=None, quality=1.):
    """Clip-map terrain added as Mitsuba meshes with per-vertex macro colour. With `cam`: extra 1 cm hero patch in front of it and frustum culling."""
    hero = None
    if cam is not None and cam.pos[1] < 9: f = g.norm(cam.f * [1, 0, 1]); L = np.ceil(4.6 + max(cam.pos[1] - 1.5, 0) * .7); c = np.round(cam.pos + f * (L * .78 + max(cam.pos[1] - 1.2, 0) * .8)); hero = (c[0], c[2], L)
    for i, x in enumerate(_terrain(hero, _qkey(cam), quality)): scene.extra[f'mars_t{i}'] = x
def _tmesh(p, F, i):
    """Compacted terrain piece -> Mitsuba mesh with macro colour and gravel attributes."""
    V = p['V']; u = np.zeros(len(V), bool); u[F] = True; r = np.cumsum(u) - 1; F = r[F].astype(np.int32); x = to_mi(_m32(V[u], F, p['N'][u], V[u][:, [0, 2]]), _ground_mat(), f'mars_t{i}'); x.add_attribute('vertex_color', 3, p['c'][u].ravel()); x.add_attribute('vertex_aux', 1, p['G'][u]); return x
@functools.lru_cache(1)
def _terrain(hero, vk, quality):
    out = []; cam = _View(vk) if vk else None
    v = _ver('layout', 'height', 'terrain', 'rocks') + f'{quality:.2f}'; P = []; hole = []
    if cam and 9 < cam.pos[1] < 60 and cam.f[1] < -.1:                    # elevated camera: one view-adapted fan (about 2 px cells from the bottom edge to the horizon) instead of nested grids
        y0 = float(cam.pos[1]); el = -np.arcsin(cam.f[1]); hv = np.arctan(18 / cam.focal); r0 = .86 * y0 / np.tan(min(el + hv, 1.5)); sp = np.arctan(.60 * np.tan(hv) / max(np.cos(el) - np.tan(hv) * np.sin(el), .3)) * 1.12; az = np.arctan2(cam.f[0], cam.f[2]); q = .0021 / quality; R1 = 150.
        r = np.r_[np.geomspace(r0, R1, int(np.log(R1 / r0) / q)), np.geomspace(R1, 7000, int(900 * quality))[1:]]; th = az + np.linspace(-sp, sp, int(2 * sp / q)); p = _cached(f"fan_{hashlib.md5(repr((v, y0, tuple(cam.pos), round(az, 3), len(r), len(th))).encode()).hexdigest()[:10]}", lambda: _patch(th, r, polar=True, fine=.7, c0=(cam.pos[0], cam.pos[2])))
        if not cam.wide: return [_tmesh(p, _visible(p['V'], _faces(*p['n']), cam, 1.25, near=5.), 0)]
        lo = lambda V: .12 + .002 * np.hypot(V[:, 0] - cam.pos[0], V[:, 2] - cam.pos[2])                              # cam.wide = True: one terrain for a whole camera move that ends here. The fan for the end pose, the plain grids around it, no culling.
        def inf(V): w = V[:, [0, 2]] - cam.pos[[0, 2]]; rr = np.hypot(*w.T); return np.minimum(rr - r0, sp * rr - np.abs((np.arctan2(w[:, 0], w[:, 1]) - az + np.pi) % (2 * np.pi) - np.pi) * rr) / (2 + .045 * rr)                 # 0 at the border of the finer piece, 1 well inside: both pieces dive under each other along a wide feather, so the low sun finds no step
        def inr(V): a, b, _ = AX['L1']; return np.minimum(np.minimum(V[:, 0] - a[0], a[1] - V[:, 0]), np.minimum(V[:, 2] - b[0], b[1] - V[:, 2])) / 6.
        def sink(p, own, over): V = p['V'].copy(); d = lo(V); V[:, 1] -= sum(((d + .05) * (1 - smooth(q(V), 0, .5)) for q in own), 0 * d) + sum((d * smooth(q(V), .5, 1) for q in over), 0 * d); return {**p, 'V': V.astype(np.float32)}
        out = [_tmesh(sink(p, [inf], []), _faces(*p['n']), 0)]
        for k, (a, b, d) in AX.items():
            if k == 'L1': x, z = (np.linspace(*q, int((q[1] - q[0]) / .22)) for q in (a, b)); P.append(_cached(f'L1w_{v}', lambda: _patch(x, z)))
        P.append(_cached(f'L2w_{v}', lambda: _patch(np.linspace(0, 2 * np.pi, 1500), np.geomspace(40, 7000, 600), polar=True)))
        for i, p in enumerate(P):
            F = _faces(*p['n']); ov = [inf, inr][:i + 1]; I = np.any([q(p['V']) > 1.25 for q in ov], 0); out.append(_tmesh(sink(p, [[inr], []][i], ov), F[~I[F].all(1)], i + 1))
        return out
    if hero:
        c = (hero[0], 0, hero[1]); L = hero[2]; n = int((870 if L < 9 else 1020) * quality)
        P.append(_patch(np.linspace(c[0] - L, c[0] + L, n), np.linspace(c[2] - L, c[2] + L, n), fine=1. if L < 9 else .9)); hole.append((c[0] - L, c[0] + L, c[2] - L, c[2] + L))
    for k, (a, b, d) in AX.items():
        d = d / quality; x = np.linspace(*a, int((a[1] - a[0]) / d)); z = np.linspace(*b, int((b[1] - b[0]) / d)); P.append(_cached(f'{k}_{v}', lambda: _patch(x, z, fine=.8 if k == 'L0' else 0.))); hole.append((*a, *b))
    P.append(_cached(f'L2_{v}', lambda: _patch(np.linspace(0, 2 * np.pi, int(1500 * quality)), np.geomspace(40, 7000, int(600 * quality)), polar=True)))
    for i, p in enumerate(P):
        F = _faces(*p['n']); V = p['V']
        if cam is not None: F = _visible(V, F, cam, near=30. if cam.pos[1] < 9 else 9.)
        for h in hole[:i]:                       # cut what a finer level covers (1-cell overlap, tucked just below it)
            e = 2.2 * (AX['L1'][2] if i > 1 + (len(P) > 3) else .05); I = (V[:, 0] > h[0] + e) & (V[:, 0] < h[1] - e) & (V[:, 2] > h[2] + e) & (V[:, 2] < h[3] - e); F = F[~I[F].all(1)]
            J = (V[:, 0] > h[0]) & (V[:, 0] < h[1]) & (V[:, 2] > h[2]) & (V[:, 2] < h[3]); V = V.copy(); V[J, 1] -= .012 if e < .2 else .05
        if len(F) == 0: continue
        out.append(_tmesh({**p, 'V': V}, F, i))
    return out
#§pad
def pad(scene):
    """Sintered-regolith landing slabs with real joints, wear and dust."""
    scene.extra['mars_pad'] = _pad()
@functools.lru_cache(1)
def _pad():
    def mk():
        o = []; hexo = np.array([[np.cos(a), np.sin(a)] for a in np.radians(np.arange(6) * 60 + 30)]) * (HEX / np.sqrt(3) - .011); r = rng('slab'); b = g.extrude(hexo, .14, .014, 2).rot('x', 90).move(y=-.07)
        for x, z, y, tx, tz in _hexes():
            m = b.rot('y', 60 * r.integers(6)); V = m.V.copy(); V[:, 1] += V[:, 0] * tx + V[:, 2] * tz + y; V += [x, 0, z]; m = g.Mesh(V, m.F).smooth(35); m = m.boxuv(1.7, r.uniform(0, 1, 2)); o.append(m)
        m = g.join(o); return dict(V=m.V, F=m.F, N=m.N, UV=m.UV)
    d = _cached('pad_' + _ver('layout', 'height', 'pad'), mk); return to_mi(_m32(d['V'], d['F'], d['N'], d['UV']), _pad_mat(), 'mars_pad')
def _hexq(p):
    """Per-hit slab maths: distance to the joint, per-slab random 0..1."""
    a, b, k3 = HEX, float(HEX * np.sqrt(3) / 2), float(np.sqrt(3) / 2); best = None
    for o in (0., 1.):
        j = dr.floor(p.z / b) + o; sh = .5 * dr.abs(j - 2 * dr.floor(j / 2)); cx = a * (dr.round(p.x / a - sh) + sh); dx, dz = dr.abs(p.x - cx), dr.abs(p.z - j * b); d = dr.maximum(dx, .5 * dx + k3 * dz); h = dr.sin(cx * 12.9898 + j * 78.233) * 43758.5453; h = h - dr.floor(h)
        if best is None: best = (d, h)
        else: k = d < best[0]; best = (dr.select(k, d, best[0]), dr.select(k, h, best[1]))
    return a / 2 - best[0], best[1]
def _padmask(n=3600, L=12.2):
    """Raster of boot and wheel marks in the dust film on the slabs (row = x, column = z)."""
    a = np.linspace(-L, L, n); o = np.zeros((n, n), np.uint8)
    for i in range(0, n, 300):
        X, Z = np.meshgrid(a[i:i + 300], a, indexing='ij'); X, Z = X.ravel(), Z.ravel(); q = np.flatnonzero(np.hypot(X, Z) < PAD_R + .9); dh, mk = _imprint(X[q], Z[q]); w = np.clip(.72 + 1.5 * g.fbm(np.c_[X[q], Z[q]] / .55, 1, 3, seed=77), .1, 1.15); m = np.zeros(len(X)); m[q] = (smooth(-dh, .0125, .0215) * .80 + .20 * mk) * w; o[i:i + 300] = np.clip(m.reshape(-1, n) * 255, 0, 255)          # lugs lift the dust, the gaps between them keep it
    return dict(m=o)
@functools.lru_cache(None)
def paint_wear():
    """Chipping of the pad markings: luminance rank (0..1, uniform) of a worn painted floor."""
    w = srgb(_img('concrete_floor_painted', 'diff', 1024)) @ np.array([.3, .5, .2]); w = np.argsort(np.argsort(cv2.GaussianBlur(w.astype(np.float32), (0, 0), .7).ravel())).reshape(w.shape) / w.size; return _t2(w)
def paint_keep(w, n, n2, n4, e):
    """0..1 paint left at a point: chips from w, whole patches gone where the coarse noises n (3.7 m) and n2 (.6 m) are low, bare along the joints (e = distance to the joint). About a quarter of the paint is missing."""
    return _smr(.25, .36, w + .13 * n2 + .10 * n + .05 * n4) * _smr(.012, .030, e + .006 * n4)
@functools.lru_cache(None)
def _pad_mat():
    _tx(); wt = paint_wear(); mk = mi.Texture2f(mi.TensorXf(_cached('padmask_' + _ver('layout', 'height') + 'b', _padmask)['m'][..., None].astype(np.float32) / 255), wrap_mode=dr.WrapMode.Clamp); c = srgb(_img('hangar_concrete_floor', 'diff', 2048)); l = c.mean(2, keepdims=True); tex = _t2((np.clip(l / l.mean(), .3, 1.8) ** 1.2)[..., 0]); BASE, WHITE, YELLOW = srgb('#6B645E'), np.array([.60, .575, .52]), np.array([.76, .625, .010]); ex = lambda x: mi.Color3f(*[float(v) for v in x])
    def col(si, ac=True):
        p = si.p; e, h = _hexq(p); T = _tx()['noise']; q = mi.Point2f(p.x * (.55 + .02 * 0), p.z * .55); v = tex.eval(q, ac)[0] * (.80 + .36 * h); n = T.eval(mi.Point2f(p.x, p.z) / 3.7, ac)[0]; n2 = T.eval(mi.Point2f(p.x, p.z) / .61, ac)[0]; n4 = T.eval(mi.Point2f(p.x, p.z) / .083, ac)[0]; r = dr.sqrt(p.x * p.x + p.z * p.z); c = ex(BASE) * v * dr.clip(1 + .06 * n4 + .05 * n2, .7, 1.3)
        band = lambda x, w: _smr(w + .012, w - .012, dr.abs(x)); lane = band(p.x, .10) * dr.select((r > 6.2) & (p.z > 0) & (p.z - 1.6 * dr.floor(p.z / 1.6) < .95), 1., 0.); wear = paint_keep(wt.eval(_rot(p, .7, 1.45), ac)[0], n, n2, n4, e); a8 = dr.atan2(p.x, p.z) * 4 / np.pi; a8 = (a8 - .5 - dr.round(a8 - .5)) * np.pi / 4 * r          # touchdown marking: broad white ring, brand-yellow inner ring, eight short ticks, dashed lane to the lock
        white = dr.maximum(dr.maximum(band(r - 8.55, .27), lane * dr.select(r > 9.1, 1., 0.)), band(a8, .11) * band(r - 7.35, .55)); c = c + (ex(WHITE) * dr.clip(v, .7, 1.15) - c) * (white * wear); c = c + (ex(YELLOW) * dr.clip(v, .7, 1.15) - c) * (band(r - 4.45, .24) * wear)
        th = dr.atan2(p.x, p.z); s1 = T.eval(mi.Point2f(th * 1.27324, r * .030 + .2), ac)[0]; s2 = T.eval(mi.Point2f(th * 3.81972 + .3, r * .055), ac)[0]          # blast streaks away from the touch-down point, the same as in the close view (s06_landing)
        s = .78 * dr.exp(-r * r / (7. + 3. * n + 1.2 * n2)) + .66 * _smr(.1, 1.7, s1 + .5 * s2) * dr.exp(-r * r / 40.); s = dr.clip(s, 0, .92); return c + (ex((.028, .024, .022)) - c) * s
    def du(si, ac=True):
        p = si.p; e, h = _hexq(p); T = _tx()['noise']; n = T.eval(mi.Point2f(p.x, p.z) / 7.3, ac)[0]; n2 = T.eval(mi.Point2f(p.x, p.z) / 1.3, ac)[0]; n3 = T.eval(mi.Point2f(p.x, p.z) / .23, ac)[0]; r2 = p.x * p.x + p.z * p.z; k = .22 + .17 * n + .09 * n2 + .05 * n3 + .50 * dr.exp(-e / .045) + .30 * _smr(78., 124., r2) - .30 * dr.exp(-r2 / 16.) + .12 * (h - .5) - .62 * mk.eval(mi.Point2f(p.z, p.x) / 24.4 + .5, ac)[0]; u, v = p.x * .949 + p.z * .316, p.z * .949 - p.x * .316; k += .62 * _smr(.35, 1.5, T.eval(mi.Point2f(u / 5.2, v / 21.), ac)[0] + .45 * n2 + .2 * n3) * _smr(2., 5., r2)          # tongues of sand that the wind draws across slabs and paint
        return dr.clip(k, .02, .97)
    pr = LOOK['pad']; rg = lambda si, ac=True: dr.clip(pr + .10 * _tx()['noise'].eval(mi.Point2f(si.p.x, si.p.z) / 1.9, ac)[0], .45, .97)
    base = {'type': 'twosided', 'bsdf': {'type': 'normalmap', 'normalmap': {'type': 'bitmap', 'bitmap': mi.Bitmap(np.ascontiguousarray(_img('hangar_concrete_floor', 'nor_gl', 2048))), 'raw': True}, 'bsdf': {'type': 'principled', 'base_color': _fn('padc', col), 'roughness': _fn('padr', rg), 'specular': .28 if pr < .8 else .12}}}
    return Mat(raw={'type': 'blendbsdf', 'weight': _fn('padd', du), 'bsdf_0': base, 'bsdf_1': _dust_bsdf()})

#§mesas
MESAS = [(3.5, 3300, 430, 330), (17, 4300, 820, 440), (26, 2500, 210, 215), (-9, 4600, 900, 400), (43, 3700, 560, 370), (59, 4700, 1000, 430), (73, 3100, 300, 260), (-27, 3600, 520, 330), (-46, 4400, 900, 420), (-70, 3300, 400, 300), (100, 4200, 700, 400), (135, 3600, 500, 340), (170, 4500, 900, 420), (205, 3400, 420, 300), (240, 4300, 800, 410)]
BUTTES = [(11.5, 1330, 120, 118, 10.), (15.5, 1500, 46, 96, 8.), (29.5, 1020, 58, 74, 6.5), (33, 1750, 210, 150, 12.), (47, 1240, 150, 104, 9.), (-3, 1450, 190, 128, 11.), (-19, 1120, 90, 92, 8.), (62, 1300, 150, 105, 9.), (-41, 1500, 200, 130, 11.), (81, 1100, 70, 80, 7.)]          # nearer, smaller outliers: a depth layer between the plain and the big mesas
def _mesa(k, az, D, R, H, B=26., n=480, m=120):
    """Eroded table mountain: talus apron, stepped cliff (bed thickness B), gullies, tilted cap with lower shoulders so no two outlines match."""
    c_ = B / 26.; a = np.radians(az); cx, cz = np.sin(a) * D, 20 + np.cos(a) * D; th = np.linspace(0, 2 * np.pi, n, endpoint=False); s = np.linspace(0, 1, m); f = lambda x, y, fr, o, sd, rd=False: g.fbm(np.stack([np.cos(x) * R * fr, y * fr, np.sin(x) * R * fr], -1).reshape(-1, 3), 1, o, seed=sd + k * 7, ridged=rd).reshape(x.shape)
    T, S_ = np.meshgrid(th, s, indexing='ij'); Hl = H * (1 - .30 * smooth(f(T, S_ * 0, 1 / (R * .75), 2, 9), .0, .09) - .22 * smooth(f(T, S_ * 0, 1 / (R * .4), 2, 10), .10, .16)); y = S_ * Hl; tl = .36 + .20 * f(T, y * 0, 1 / (380 * c_), 3, 1) + .16 * f(T, y * 0, 1 / (120 * c_), 3, 11, True); R0 = R * (1 + .75 * f(T, y * 0, 1 / (R * 1.1), 4, 2)) * (1 + .35 * np.cos(2 * T + k)); yw = y + 5 * c_ * f(T, y, 1 / (90 * c_), 3, 3) + .05 * H * np.cos(T + k * 2.1)
    bed = yw / B; fr = bed % 1; ib = np.floor(bed); hard = .35 + .65 * (np.sin(ib * 2.4 + 1 + k) > -.2); led = .50 + .40 * np.sin(ib * 1.7 + k * 1.3) ** 2; sb = B * (.22 + .75 * np.abs(np.sin(np.arange(64) * 2.9 + k)) ** 2); cs = np.r_[0, np.cumsum(sb)]; ii = np.clip(ib, 0, 62).astype(int); st = cs[ii] + sb[ii] * np.clip((fr - led) / (1 - led), 0, 1)          # cliff, then a ledge of varying depth (setbacks accumulate, nothing overhangs)
    off = -np.maximum(st - np.interp(tl * H / B, np.arange(65), cs), 0) * .75 + np.maximum(tl - S_, 0) * Hl * 1.5; cl = smooth(S_, tl - .03, tl + .04); gu = f(T, y * .12, 1 / (95 * c_), 5, 4, True); al = f(T, y * .05, 1 / (270 * c_), 3, 12, True); fl = f(T, y * .04, 1 / (30 * c_), 2, 13, True); off = off - c_ * ((1 - gu) * (46 * cl + 24 * (1 - cl) * S_ / np.maximum(tl, .1)) + 62 * smooth(1 - al, .45, 1.1) * smooth(S_, .05, .5) + 9 * (1 - fl) * cl)          # gullies, large alcoves between buttresses, narrow flutes on the cliffs
    off = off + 10 * c_ * f(T, y, 1 / (28 * c_), 4, 5) * (cl * hard + .15); r = np.maximum(R0 + off, 5 * c_)
    yy = y + 3 * c_ * f(T, y, 1 / (40 * c_), 3, 6) * cl; tilt = .07 * H * np.cos(T - k * 1.9) * S_ ** 2; q = np.r_[np.linspace(.985, .5, 44), np.linspace(.46, 0, 8)][None, :]; NQ = q.shape[1]; V = np.stack([cx + np.sin(T) * r, yy + tilt, cz + np.cos(T) * r], -1); w_ = .66 + .16 * f(T[:, :1], y[:, :1] * 0, 1 / (R * .5), 3, 14) + .11 * f(T[:, :1], y[:, :1] * 0, 1 / (75 * c_), 4, 15, True); w = .30 * smooth(q, w_ - .02, w_) + .45 * smooth(q, w_ + .035, w_ + .055) + .25 * smooth(q, w_ + .10, w_ + .12);          # lower shoulders are terraces with their own cliff, not ramps
    top = np.concatenate([V[:, -1:, :1] * q[..., None] + cx * (1 - q[..., None]), ((yy + tilt)[:, -1:] * w + .97 * H * (1 - w) + 16 * c_ * f(T[:, :NQ], y[:, :NQ] * 0 + q * 300 * c_, 1 / (120 * c_), 4, 8) * (1 - q ** 8))[..., None], V[:, -1:, 2:] * q[..., None] + cz * (1 - q[..., None])], -1); ty = top[..., 1]; vc = np.where(np.abs(np.gradient(ty, axis=1)) > .30 * R * np.abs(np.gradient(q[0])), np.clip(ty / 512 / c_, 0, .95), .985); V = np.concatenate([V, top], 1); V[..., 1] += _ground(cx, cz)[0].item() * .5 - 12 * c_
    M_ = V.shape[1]; nu = max(1, np.round(R / (90 * c_))); uv = np.stack([np.broadcast_to(th[:, None] / (2 * np.pi) * nu + k * .37, (n, M_)), np.concatenate([yy / 512 / c_, vc], 1)], -1); uv = np.concatenate([uv, uv[:1] + [nu, 0]]); V = np.concatenate([V, V[:1]]); return g.Mesh(V.reshape(-1, 3), g.grid_faces(n + 1, M_), None, uv.reshape(-1, 2))
def mesas(scene, cam=None): scene.extra['mars_mesas'] = _mesas(_qkey(cam))
@functools.lru_cache(1)
def _mesas(vk):
    cam = _View(vk) if vk else None
    def mk():
        o = []
        for k, a in enumerate(MESAS + BUTTES):
            m = _mesa(k, *a, **(dict(n=320, m=84) if k >= len(MESAS) else {})); m = g.orient(m); fn = g.norm(m.fn()); N = np.zeros_like(m.V); [np.add.at(N, m.F[:, i], fn) for i in range(3)]; o.append(g.Mesh(m.V, m.F, g.norm(N), m.UV))
        m = g.join(o); return dict(V=m.V.astype(np.float32), F=m.F.astype(np.int32), N=m.N.astype(np.float32), UV=m.UV.astype(np.float32))
    d = _cached('mesa_' + _ver('layout', 'mesas'), mk); F = d['F'] if cam is None or cam.wide else _visible(d['V'], d['F'], cam, near=300.)
    if cam is not None: F = F[(d['N'][F].sum(1) * (cam.pos.astype(np.float32) - d['V'][F[:, 0]])).sum(1) > -.25 * 3 * np.linalg.norm(cam.pos.astype(np.float32) - d['V'][F[:, 0]], axis=1)]          # far sides are never seen; the near shell alone casts the shadow
    return to_mi(_m32(d['V'], F, d['N'], d['UV']), _mesa_mat(), 'mars_mesas')
@functools.lru_cache(None)
def _mesa_mat(strata=0.):
    """strata 0..1: sharper level beds and fewer varnish streaks, for a mesa that stands close behind the subject."""
    H, W = 1024, 512; y, x = np.mgrid[:H, :W]; P = np.stack([np.cos(x / W * 2 * np.pi) * .16 * W / 5, np.sin(x / W * 2 * np.pi) * .16 * W / 5, y / 26.], -1).reshape(-1, 3); w = g.fbm(P / 3, 1, 4, seed=3).reshape(H, W); q = y / H * 512 + 13 * w; b = g.fbm(np.c_[q.ravel() / 47, np.zeros(H * W)], 1, 6, seed=4).reshape(H, W); n = g.fbm(P * [1, 1, .25], 1, 5, seed=5).reshape(H, W); st = g.fbm(P * [5., 5., .10], 1, 4, seed=6).reshape(H, W); b = b * (.35 + 1.1 * smooth(g.fbm(P * .35, 1, 3, seed=7).reshape(H, W), -.3, .3)) + .35 * (1 - .8 * strata) * st          # beds fade in and out, dark varnish streaks run down the cliffs
    c = lerp(RUST * .95, PALE * .9, smooth(b, -.25, .25)[..., None]); c = lerp(c, DARK, (.45 * smooth(-b + .9 * n, .02, .4))[..., None]); c = c * (1 + .5 * n)[..., None]
    if strata: q = y / H * 512 + 5 * w; f = lambda d, o, sd: g.fbm(np.c_[q.ravel() / d, np.full(H * W, .5)], 1, o, seed=sd).reshape(H, W); k = smooth(f(30, 3, 21), -.16, .16); l = smooth(f(8.5, 3, 22), -.02, .20); c = lerp(c, lerp(RUST * .55, PALE * 1.05, k[..., None]) * (1 - .45 * l + .5 * n)[..., None], .85 * strata)          # massive pale and dark beds, each split by thin shaded partings
    return Mat(color=np.clip(np.where(c <= .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055), 0, 1).astype(np.float32), rough=.95, uv=1.)

#§rocks
ROCKS = [('moon_rock_01', 0), ('moon_rock_03', 0), ('moon_rock_05', 0), ('moon_rock_07', 0), ('rock_07', 0), ('namaqualand_boulder_02', 1), ('namaqualand_boulder_04', 1), ('namaqualand_boulder_06', 1)]
def _lod(m, k):
    """Vertex-cluster decimation on a k^3 grid that keeps UV islands."""
    lo, hi = m.bounds(); q = np.floor((m.V - lo) / (hi - lo).max() * k).astype(np.int64); a = (q * [1, 4096, 4096 ** 2]).sum(1); _, ia = np.unique(a, return_inverse=True); n = ia.max() + 1; cnt = np.bincount(ia, minlength=n)[:, None]; av = lambda X: np.stack([np.bincount(ia, X[:, i], n) for i in range(3)], 1); Vp = av(m.V) / cnt; Np = g.norm(av(m.N))
    u = np.floor(m.UV * 14).astype(np.int64); b = ia.astype(np.int64) * 10 ** 6 + (u[:, 0] % 1000) * 1000 + u[:, 1] % 1000; _, ib0, ib = np.unique(b, return_index=True, return_inverse=True); c2 = np.bincount(ib)[:, None]; UV = np.stack([np.bincount(ib, m.UV[:, i]) for i in range(2)], 1) / c2; F = ib[m.F]; pf = ia[ib0][F]; F = F[(pf[:, 0] != pf[:, 1]) & (pf[:, 1] != pf[:, 2]) & (pf[:, 0] != pf[:, 2])]; return g.Mesh(Vp[ia[ib0]], F, Np[ia[ib0]], UV)
@functools.lru_cache(None)
def _rocklib():
    d = _cached('rocklib_' + _ver('rocks'), _mk_rocklib); return [[g.Mesh(d[f'V{i}_{l}'], d[f'F{i}_{l}'], d[f'N{i}_{l}'], d[f'U{i}_{l}']) for l in range(4)] for i in range(len(ROCKS))]
def _mk_rocklib():
    o = {}
    for i, (n, _) in enumerate(ROCKS):
        m = gltf.load(f'{A}/models/{n}/{n}_2k.gltf').parts()[0][0]; lo, hi = m.bounds(); c = (lo + hi) / 2; m = g.Mesh((m.V - [c[0], lo[1], c[2]]) / max(hi[0] - lo[0], hi[2] - lo[2]), m.F, m.N, m.UV)
        for l, k in enumerate((58, 26, 13, 6)):
            q = _lod(m, k) if len(m.F) > (12000, 0, 0, 0)[l] else m; o[f'V{i}_{l}'], o[f'F{i}_{l}'], o[f'N{i}_{l}'], o[f'U{i}_{l}'] = q.V, q.F, q.N, q.UV
    return o
@functools.lru_cache(None)
def _rockmat(i):
    import glob; RS = 768 if ROCKS[i][1] else 512; n = ROCKS[i][0]; p = f'{A}/models/{n}/textures/'; t = {k: next(iter(glob.glob(f'{p}*{k}*')), None) for k in ('diff', 'nor_gl', 'rough')}; c = srgb(cv2.resize(cv2.imread(t['diff'])[..., ::-1].astype(np.float32) / 255, (RS, RS), interpolation=cv2.INTER_AREA)); l = c @ [.3, .5, .2]; l = l / l.mean(); base = lerp(DARK * 1.0, RUST * .95, [.15, .45, .25, .6, .3, .45, .2, .35][i]); c = np.clip(lerp(base * l[..., None] ** 1.15, PALE * .8, .22 * smooth(l, 1.2, 2.4)[..., None]), .004, .8).astype(np.float32)
    b = {'type': 'principled', 'base_color': {'type': 'bitmap', 'bitmap': mi.Bitmap(c), 'raw': True}, 'roughness': .82, 'specular': .35}; nn = t['nor_gl']
    if nn: x = cv2.imread(nn, cv2.IMREAD_UNCHANGED); x = x[..., ::-1][..., -3:].astype(np.float32) / (65535 if x.dtype == np.uint16 else 255); b = {'type': 'normalmap', 'normalmap': {'type': 'bitmap', 'bitmap': mi.Bitmap(np.ascontiguousarray(cv2.resize(x, (RS, RS), interpolation=cv2.INTER_AREA))), 'raw': True}, 'bsdf': b}
    return Mat(raw={'type': 'blendbsdf', 'weight': dust_weight(top=.84, low=.34, hs=.35, base=.06, scale=.8 if not ROCKS[i][1] else 1.6, sharp=.6), 'bsdf_0': {'type': 'twosided', 'bsdf': b}, 'bsdf_1': _dust_bsdf()})
def _clear(x, z):
    """True where rocks may lie (off the pad, paths, tracks and buildings)."""
    ok = np.hypot(x, z) > 13.2; ok &= ~((np.abs(x) < 3.4) & (z > 0) & (z < 30)); ok &= np.hypot(x - ROVER[0], z - ROVER[1]) > 3.8
    for f in FOOT: a = f[:2]; b = f[2:4] - a; q = np.c_[x, z] - a; u = np.clip((q @ b) / (b @ b + 1e-9), 0, 1)[:, None]; ok &= np.linalg.norm(q - u * b, axis=1) > f[4] + .35
    T, kt, _, _ = _marks()
    for k in kt: ok &= k.query(np.c_[x, z], distance_upper_bound=2.3)[0] > 2.25
    return ok
BLOCKS = [(-16.7, -24.5, 1.25), (-13.2, -27.0, .62), (-6.0, -18.9, .95), (-5.2, -15.4, .50), (-25.6, 6.3, 1.0), (-23.2, -1.2, .55)]          # placed clusters for the colony view: x z size
def _rockfield():
    r = rng('rocks'); o = []
    def pop(n, R0, R1, s0, s1, al, cl, small=False, c=(0, 8), rmin=11.6):
        u = r.uniform(size=n * 4); R = np.sqrt(R0 ** 2 + u * (R1 ** 2 - R0 ** 2)); a = r.uniform(0, 2 * np.pi, n * 4); x = c[0] + R * np.sin(a); z = c[1] + R * np.cos(a); d = g.fbm(np.c_[x, z] / cl, 1, 3, seed=301) + .6 * g.fbm(np.c_[x, z] / (cl * .17), 1, 2, seed=302); p = smooth(d, -.12, .28) + .04; k = np.flatnonzero((r.uniform(size=n * 4) < p) & (_clear(x, z) if not small else np.hypot(x, z) >= rmin))[:n]
        n = len(k); sz = s0 * (1 - r.uniform(size=n) * (1 - (s0 / s1) ** al)) ** (-1 / al); big = sz > .9; i = np.where(big, r.integers(4, 8, n), r.integers(0, 8, n)); i = np.where((i == 5) & (sz < .5), 1, i); o.append(np.c_[x[k], z[k], sz, i, r.uniform(0, 360, n), r.normal(0, 13, n), r.normal(0, 13, n), r.uniform(.72, 1.35, n), r.uniform(.55, .95, n) * np.where(sz < .2, .60, 1.), r.uniform(.18, .46, n)])
    def put(X, Z, sz, sink, flat): m = len(X); i = np.where(sz > .7, r.integers(4, 8, m), r.integers(0, 8, m)); i = np.where((i == 5) & (sz < .5), 1, i); o.append(np.c_[X, Z, sz, i, r.uniform(0, 360, m), r.normal(0, 11, m), r.normal(0, 11, m), r.uniform(.75, 1.5, m), r.uniform(.50, .85, m) * flat, np.clip(r.normal(sink, .05, m), .12, .45)])
    def broken(x, z, S0, kids):
        n = len(x); put(x, z, S0, .22, 1.12)
        for lo, hi, m, far, sink in ((.14, .42, kids, 1.5, .24), (.04, .13, kids * 5, 2.6, .30)):
            j = np.repeat(np.arange(n), r.poisson(m, n)); w = np.abs(r.normal(0, 1, len(j))) * far * .6 + .5; a = r.uniform(0, 2 * np.pi, len(j)); X = x[j] + S0[j] * w * np.sin(a) * 1.25; Z = z[j] + S0[j] * w * np.cos(a) - S0[j] * .5 * w; c = _clear(X, Z); put(X[c], Z[c], np.maximum(S0[j] * r.uniform(lo, hi, len(j)), .02)[c], sink, .9)
    def fans(n, R0, R1, s0, s1, al, kids, seed_c):
        """Rock clusters: a parent block, its broken pieces close by and a thin apron of gravel. Everything sits deep in the sand."""
        q = r.uniform(size=n * 6); R = R0 * (R1 / R0) ** q; a = r.uniform(0, 2 * np.pi, n * 6); x, z = R * np.sin(a), 8 + R * np.cos(a); d = g.fbm(np.c_[x, z] / 24, 1, 3, seed=seed_c); k = np.flatnonzero((d > .02) & _clear(x, z))[:n]; x, z = x[k], z[k]; n = len(k); S0 = s0 * (1 - r.uniform(size=n) * (1 - (s0 / s1) ** al)) ** (-1 / al); broken(x, z, S0, kids)
    pop(170, 26, 230, .8, 3.4, 1.7, 40); pop(600, 60, 800, 1.2, 7., 1.6, 120); broken(*np.array(BLOCKS).T, 9); fans(70, 17, 120, .45, 1.9, 1.5, 6, 311); fans(150, 15, 90, .20, .55, 1.6, 4, 312); pop(2600, 12, 62, .035, .10, 2.2, 5); pop(24000, 11, 34, .018, .07, 2.3, 4.5, True); pop(9000, 11, 26, .018, .05, 2.3, 60, True); pop(900, 0, 11, .010, .034, 2., 3, True, (0, 0), 0)
    return dict(R=np.concatenate(o))
@functools.lru_cache(None)
def _skirt_tree(): R = _cached('rockfield_' + _ver('layout', 'height', 'rocks'), _rockfield)['R']; R = R[(R[:, 2] > .16) & (np.hypot(R[:, 0], R[:, 1]) < 170)]; return cKDTree(R[:, :2]), R[:, 2]
def _skirts(x, z):
    """Sand drifted against the stones: a low collar all round and a tail on the lee side of the wind."""
    sh = np.shape(x); P = np.c_[np.ravel(x), np.ravel(z)]; T, S_ = _skirt_tree(); h = np.zeros(len(P)); w = np.array([.35, .94]); m = np.flatnonzero(np.hypot(P[:, 0], P[:, 1]) < 172); d, i = T.query(P[m], k=3, distance_upper_bound=3.2, workers=-1)
    for j in range(3):
        k = np.flatnonzero(np.isfinite(d[:, j])); q = S_[i[k, j]]; v = (P[m[k]] - T.data[i[k, j]]) / q[:, None]; u = np.hypot(v[:, 0], v[:, 1]); a = v @ w; l = np.abs(v[:, 0] * w[1] - v[:, 1] * w[0]); e = .055 * np.exp(-(np.maximum(u - .40, 0) / .34) ** 2) + .075 * np.exp(-(l / (.30 + .05 * np.maximum(a, 0))) ** 2) * np.exp(-np.maximum(a - .2, 0) / 1.2) * smooth(a, -.1, .4); h[m[k]] = np.maximum(h[m[k]], e * q)
    return h.reshape(sh)
def _grit(cam, rad=7.5):
    """Granules 5-24 mm in front of a low camera; generated per world cell so they stay put when the camera moves."""
    f = g.norm(cam.f * [1, 0, 1]); c = cam.pos + f * rad * .72; o = []
    for i in range(int(c[0] - rad), int(c[0] + rad) + 1):
        for j in range(int(c[2] - rad), int(c[2] + rad) + 1):
            if np.hypot(i + .5 - c[0], j + .5 - c[2]) < rad and np.hypot(i + .5, j + .5) > PAD_R - .5:
                r = np.random.default_rng(abs(hash((i + 5000, j + 9000))) % 2 ** 32); n = 210; x, z = i + r.uniform(size=n), j + r.uniform(size=n); sz = .005 * (1 - r.uniform(size=n) * (1 - (5 / 26) ** 1.9)) ** (-1 / 1.9); o.append(np.c_[x, z, sz, r.integers(0, 5, n), r.uniform(0, 360, n), r.normal(0, 20, n), r.normal(0, 20, n), r.uniform(.72, 1.35, n), r.uniform(.7, 1.15, n), r.uniform(.05, .35, n), r.uniform(size=n)])
    if not o: return np.zeros((0, 10))
    o = np.concatenate(o); d = g.fbm(o[:, :2] / 2.6, 1, 3, seed=311) + .7 * g.fbm(o[:, :2] / .5, 1, 2, seed=312); return o[o[:, 10] < .22 + .78 * smooth(d, -.2, .25), :10]
def rocks(scene, cam=None, quality=1.):
    """Scanned rocks, half buried. Merged into one mesh per rock type (Scene.instance is unusably slow above ~100 instances)."""
    for i, x in _rocks(_qkey(cam), quality): scene.extra[f'mars_rock{i}'] = x
@functools.lru_cache(1)
def _rocks(vk, quality):
    out = []; cam = _View(vk) if vk else None
    R = _cached('rockfield_' + _ver('layout', 'height', 'rocks'), _rockfield)['R']; Y = _cached('rocky_' + _ver('layout', 'height', 'rocks'), lambda: dict(y=height(R[:, 0], R[:, 1])))['y']; lib = _rocklib()
    if cam is not None and cam.pos[1] < 4: q = _grit(cam); R = np.r_[R, q]; Y = np.r_[Y, _ground(q[:, 0], q[:, 1], 1.)[0]]
    C = np.array([-2., 1.5, 2.]) if cam is None else cam.pos; P = np.c_[R[:, 0], Y, R[:, 1]]; D = np.linalg.norm(P - C, axis=1); fpx = 960 * (1.35 if cam is None else cam.focal / 36 * 1.); px = R[:, 2] / np.maximum(D, .5) * fpx * quality
    if cam is not None: v = P - cam.pos; z = v @ cam.f; t = 18 / cam.focal * 1.62; keep = ((np.abs(v @ cam.r) < z * t * 9 / 16 + 6) & (z > -6)) | (D < 6) | cam.wide
    else: keep = np.ones(len(R), bool)
    L = np.select([px > 230, px > 60, px > 9, px > 1.6], [0, 1, 2, 3], 9)
    for i in range(len(ROCKS)):
        ms = []
        for l in range(4):
            k = np.flatnonzero((R[:, 3] == i) & (L == l) & keep)
            if len(k) == 0: continue
            m = lib[i][l]; a = np.radians(R[k, 4]); rx, rz = np.radians(R[k, 5]), np.radians(R[k, 6]); o = np.zeros(len(k)); e = o + 1; Ry = np.stack([np.cos(a), o, np.sin(a), o, e, o, -np.sin(a), o, np.cos(a)], 1).reshape(-1, 3, 3); Rx = np.stack([e, o, o, o, np.cos(rx), -np.sin(rx), o, np.sin(rx), np.cos(rx)], 1).reshape(-1, 3, 3); Rz = np.stack([np.cos(rz), -np.sin(rz), o, np.sin(rz), np.cos(rz), o, o, o, e], 1).reshape(-1, 3, 3)
            Q = Ry @ Rx @ Rz; S = np.stack([R[k, 2], R[k, 2] * R[k, 8], R[k, 2] * R[k, 7]], 1); h = m.V[:, 1].max() * S[:, 1]; V = np.einsum('nij,nvj->nvi', Q, m.V[None] * S[:, None]) + (P[k] - np.c_[o, h * R[k, 9], o])[:, None]; N = g.norm(np.einsum('nij,nvj->nvi', Q, m.N[None] / S[:, None])); nv = len(m.V)
            ms.append(_m32(V.reshape(-1, 3), (m.F[None] + np.arange(len(k))[:, None, None] * nv).reshape(-1, 3), N.reshape(-1, 3), np.tile(m.UV, (len(k), 1))))
        if ms: out.append((i, to_mi(g.join(ms), _rockmat(i), f'mars_rock{i}')))
    return out

#§bluff
TILE = 6.4
@functools.lru_cache(1)
def _slab():
    """Photo-scanned fractured bedrock (aerial_rocks_02): relief 0..1, detail luminance, high-passed normals, bare-rock mask. u = image column, v = row."""
    p = f'{A}/textures/aerial_rocks_02/aerial_rocks_02_'; im = lambda k: cv2.imread(f'{p}{k}_2k.jpg').astype(np.float32)[..., ::-1] / 255; W = lambda a, q: cv2.GaussianBlur(cv2.copyMakeBorder(a, 96, 96, 96, 96, cv2.BORDER_WRAP), (0, 0), q)[96:-96, 96:-96]
    c = srgb(im('diff')); l = c @ np.array([.42, .38, .20]); l = l / np.maximum(W(l, 30), .02); n = im('nor_gl'); h = n - W(n, 11); h = np.clip(np.stack([h[..., 0] + .5, h[..., 1] + .5, np.ones_like(l)], -1), 0, 1); m = W(smooth(c[..., 0] * 1.03 - c[..., 1], -.012, .022), 2.5); return W(im('disp')[..., 0], 2.), np.clip(l, .12, 2.6).astype(np.float32), h.astype(np.float32), m
@functools.lru_cache(None)
def _bluff_mat():
    _tx(); _, l, n, _ = _slab(); tl, tn = _t2(l), _t2(n); mc = mi.load_dict({'type': 'mesh_attribute', 'name': 'vertex_color'}); mg = mi.load_dict({'type': 'mesh_attribute', 'name': 'vertex_aux'}); L = lambda a, b, t: a + (b - a) * t
    def col(si, ac=True): T = _tx(); G = mg.eval_1(si, ac); return mc.eval(si, ac) * dr.clip(L(T['sand'].eval(_rot(si.p, .3, 1.7), ac)[0] * T['sand'].eval(_rot(si.p, 1.4, .61), ac)[0], dr.power(tl.eval(si.uv, ac)[0], 1.15), G), .15, 2.3)
    def nor(si, ac=True): T = _tx(); G = mg.eval_1(si, ac); a = T['nsand'].eval(_rot(si.p, .3, .9), ac); b = tn.eval(si.uv, ac); return mi.Color3f(*[L(.5 + (a[i] - .5) * .45, .5 + (b[i] - .5) * 1.25, G) for i in range(2)], 1.)
    return Mat(raw={'type': 'twosided', 'bsdf': {'type': 'normalmap', 'normalmap': _fn('bn', nor), 'bsdf': {'type': 'principled', 'base_color': _fn('bc', col), 'roughness': .86, 'specular': .3}}})
class Bluff:
    """Foreground bluff for elevated cameras. Local axes: a forward, b right (camera space, yaw from +Z), brink where a = a0 + slope * b. height(a, b) and point(a, b) give the walkable top."""
    def __init__(s, pos, yaw, y=18., a0=14.5, slope=.9, seed=0, relief=1.15, uv0=(.13, .52), turn=38., flats=()): s.flats = tuple(flats); s.o = np.asarray(pos, float) * [1, 0, 1]; w = np.radians(yaw); s.f = np.array([np.sin(w), 0, np.cos(w)]); s.r = np.array([-s.f[2], 0, s.f[0]]); s.yaw, s.y, s.a0, s.sl, s.sd, s.rl, s.uv0, s.turn = yaw, y, a0, slope, seed, relief, uv0, turn
    def inside(s, a, b): return (s.a0 + s.sl * b + 1.0 * np.sin(b * .9 + s.sd) + .5 * np.sin(b * 2.3 + 1) - a) / np.hypot(1, s.sl)
    def uv(s, a, b): c, q = np.cos(np.radians(s.turn)), np.sin(np.radians(s.turn)); return (a * c - b * q) / TILE + s.uv0[0], (a * q + b * c) / TILE + s.uv0[1]
    def height(s, a, b, full=False):
        """flats = [(a, b, radius)]: level, sand-covered standing places."""
        h, m, k = s._raw(a, b); a, b = np.asarray(a, float), np.asarray(b, float)
        for a0, b0, r in s.flats: w = 1 - smooth(np.hypot(a - a0, b - b0), .45 * r, r); h = h + (s._raw(a0, b0)[0] - h) * w; m, k = m * (1 - .9 * w), k * (1 - .9 * w)
        return (h, m, k) if full else h
    def _raw(s, a, b, blur=0., cliff=True, drift=0.):
        a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float)); P = np.stack([a, b, a * 0], -1).reshape(-1, 3); f = lambda k, o, sd, rd=False: g.fbm(P / k, 1, o, seed=700 + s.sd * 9 + sd, ridged=rd).reshape(a.shape); d = s.inside(a, b); base = .10 * b - .05 * a + .55 * f(4.6, 3, 1); H, _, _, bare = _slab(); n = len(H); H = gaussian_filter(H, blur / TILE * n, mode='wrap') if blur else H; u, v = s.uv(a, b); smp = lambda I: map_coordinates(I, [v.ravel() * n, u.ravel() * n], order=1, mode='grid-wrap').reshape(a.shape)
        rk = s.y + base + s.rl * (smp(H) - .60) + .25 * np.exp(-np.maximum(d, 0) / 1.5) + .012 * f(.16, 3, 5); sand = s.y + base + .03 * f(.9, 3, 7) + .009 * np.sin((a * .5 + b) * 24 + 5 * f(1.6, 2, 8)) - .10 + drift; m = smooth(rk - sand, -.02, .05); h = np.maximum(rk, sand) - (24 * (1 - smooth(d, -1.8, .15)) ** 1.5 if cliff else 0); return h, m, m * smp(bare)
    def point(s, a, b): return s.o + s.f * a + s.r * b + [0, float(s.height(a, b)), 0]
def bluff(scene, B, da=(8.5, 23.), db=(-6.5, 10.5), step=.028, clear=()):
    """Adds the bluff: scanned bedrock displaced into a fine height field with drift sand in the hollows, boulders along the brink, loose stones. clear = [(a, b)] spots kept free for people."""
    return _once(scene, 'bluff' + repr((sorted(vars(B).items(), key=lambda q: q[0]), da, db, step, clear)), lambda q: _bluff(q, B, da, db, step, clear))
def _bluff(scene, B, da, db, step, clear):
    a = np.arange(*da, step); b = np.arange(*db, step); A_, B_ = np.meshgrid(a, b, indexing='ij'); d = _cached('bluff_' + _ver('bluff') + hashlib.md5(repr((sorted(vars(B).items(), key=lambda q: q[0]), da, db, step)).encode()).hexdigest()[:6], lambda: dict(zip('hrk', B.height(A_, B_, True)))); h, rock, bare = d['h'], d['r'], d['k']; h = h - .32 * (1 - smooth(np.minimum(np.minimum(A_ - da[0], da[1] - A_), np.minimum(B_ - db[0], db[1] - B_)), 0, .5));          # the border dives under the hill around it
    X = B.o + B.f * A_[..., None] + B.r * B_[..., None]; X[..., 1] = h; N = np.cross(np.gradient(X, axis=1), np.gradient(X, axis=0)); N = g.norm(N); N = N * np.sign(N[..., 1:2]); n1 = g.fbm(np.stack([A_, B_, A_ * 0], -1).reshape(-1, 3) / 1.7, 1, 4, seed=721).reshape(h.shape)[..., None]
    k = rock[..., None]; st = (DARK * 1.45 + (RUST * 1.30 - DARK * 1.45) * smooth(n1, -.25, .22)); du = (.74 * smooth(N[..., 1], .74, .96) * (1 - .55 * bare))[..., None] * smooth(n1, -.5, .3); st = st + (DUST * .85 - st) * du; c = DUST * .88 * (1 + .30 * n1) * (1 - k) + st * k
    u = N[..., 1] > .12; F = _faces(*h.shape); F = F[u.ravel()[F].any(1)]; V = X.reshape(-1, 3); x = to_mi(_m32(V, F, N.reshape(-1, 3), np.stack(B.uv(A_, B_), -1).reshape(-1, 2)), _bluff_mat(), 'mars_bluff'); x.add_attribute('vertex_color', 3, np.clip(c, .01, .9).astype(np.float32).ravel()); x.add_attribute('vertex_aux', 1, rock.astype(np.float32).ravel()); scene.extra['mars_bluff'] = x
    r = rng(f'bluff{B.sd}'); nb = lambda b_: B.a0 + B.sl * b_ + np.sin(b_ * .9 + B.sd) + .5 * np.sin(b_ * 2.3 + 1)
    lib = _rocklib(); P = []
    for b_ in np.arange(-5.5, 10, .75): P.append((nb(b_) - r.uniform(-.35, .9), b_ + r.normal(0, .3), r.uniform(.35, 1.0) * (1.3 if r.uniform() < .2 else .75), int(r.integers(5, 8)), 0 if b_ > 0 else 1))
    for _ in range(26): b_ = r.uniform(-6, 10); P.append((nb(b_) - r.uniform(.6, 7), b_, r.uniform(.12, .42), int(r.integers(0, 5)), 1))
    for _ in range(900): b_ = r.uniform(-6.5, 10.5); z_ = .02 + r.exponential(.028); P.append((nb(b_) - r.exponential(3.2), b_, z_, int(r.integers(0, 5)), 3 if z_ < .07 else 2))
    P = [p for p in P if p[2] < .08 or all(np.hypot(p[0] - a_, p[1] - b_) > .55 + p[2] * .6 for a_, b_ in clear)]; Q = np.array([p[:2] for p in P]); Y = B.height(Q[:, 0], Q[:, 1]); X = B.o + B.f * Q[:, :1] + B.r * Q[:, 1:]; X[:, 1] = Y
    for i in range(len(ROCKS)):
        ms = [lib[i][l].tf(g.T(*(x - [0, sz * r.uniform(.10, .22), 0])) @ g.R('y', r.uniform(0, 360)) @ g.R('x', r.normal(0, 12)) @ g.R('z', r.normal(0, 12)) @ g.S(sz, sz * r.uniform(.75, 1.2), sz)) for (a_, b_, sz, j, l), x in zip(P, X) if j == i and da[0] - 1 < a_ < da[1] - .4]
        if ms: scene.add(g.join(ms), _rockmat(i))
    return scene
def _once(scene, key, fn):
    """Static foreground: built on the first frame, then only handed to the scene (its rocks merge with the others of the same kind)."""
    if key not in _DONE: q = type(scene)(); fn(q); _DONE.clear() if len(_DONE) > 3 else None; _DONE[key] = q.extra, [(g.join(ms), m) for m, ms in q.items.values()]
    e, it = _DONE[key]; scene.extra.update(e); [scene.add(x, m) for x, m in it]; return scene
_DONE = {}
def hill(scene, B, da=(-85., 32.), db=(-60., 75.), step=.2, patch=((8.5, 23.), (-6.5, 10.5))):
    """The butte that carries a Bluff, for cameras that see it from further back (the dive). Same bedrock, sand and texture as the detailed patch, which it meets at its border;
    a talus of uneven beds runs down into the rippled plain."""
    return _once(scene, 'hill' + repr((sorted(vars(B).items(), key=lambda q: q[0]), da, db, step, patch)), lambda q: _hill(q, B, da, db, step, patch))
def _hill(scene, B, da, db, step, patch):
    a, b = np.arange(*da, step), np.arange(*db, step); A_, B_ = np.meshgrid(a, b, indexing='ij'); X = B.o + B.f * A_[..., None] + B.r * B_[..., None]; P = np.stack([A_, B_, A_ * 0], -1).reshape(-1, 3)
    f = lambda k, o, q, rd=False: g.fbm(P / k, 1, o, seed=740 + q, ridged=rd).reshape(A_.shape); y0, G, C, mk = _ground(X[..., 0], X[..., 2]); w = f(23., 5, 0); (a0, a1), (b0, b1) = patch
    out = np.hypot(np.maximum(np.maximum(a0 - A_, A_ - a1), 0), np.maximum(np.maximum(b0 - B_, B_ - b1), 0)); e = np.minimum(np.minimum(A_ - a0, a1 - A_), np.minimum(B_ - b0, b1 - B_)); far = smooth(out, .8, 10)          # distance outside / inside the detailed patch
    # top: the bluff function, more and more drowned in drift sand further out
    top, m, bare = B._raw(A_, B_, .5 * step, False, .62 * smooth(f(10., 4, 12), -.22, .16) * far); tilt = .10 * B_ - .05 * A_; top = top + (4 * np.tanh(tilt / 4) - tilt) * far + 1.9 * w * far - 1.1 * smooth(e, .5, 1.5)
    # outline: the brink of the bluff, bending back to the right of it, ragged further out
    d = B.inside(A_, np.where(B_ > b1, b1 - .4 * (B_ - b1), np.maximum(B_, -9))) + 2.4 * f(5., 4, 1) * far; k = np.clip((d + 4.3 + 3 * far) / (4.4 + 3 * far), 0, 1) ** 1.35 * smooth(A_ + 9 * w, -78, -8) * smooth(B_ + 8 * w, -34, -5) * smooth(-B_ - 9 * w, -66, -20); k = np.clip(k - .9 * k * (1 - k) * (.55 * f(11., 4, 5, True) + .20 * f(3.2, 4, 6, True)) * (.3 + .7 * far), 0, 1); y = y0 + (top - y0) * k
    # flank: beds of uneven thickness that fade in and out
    u = y + 2.6 * f(15., 4, 7) + .45 * f(2.6, 4, 8); Y = np.cumsum(np.r_[-6., 1.1 + 3.4 * np.random.default_rng(5).uniform(size=24) ** 1.6]); i = np.clip(np.searchsorted(Y, u) - 1, 0, 23); lo, th = Y[i], np.diff(Y)[i]; flank = smooth(k, .05, .22) * (1 - smooth(k, .86, .97))
    y = y + (lo + th * smooth((u - lo) / th, .35, .95) - u) * smooth(f(8., 4, 11), -.35, .15) * .85 * flank + 1.2 * f(1.5, 4, 9, True) * k * (1 - k) - .35 * (1 - smooth(k, 0, .03)); X[..., 1] = y
    N = np.cross(np.gradient(X, axis=1), np.gradient(X, axis=0)); N = g.norm(N); N = N * np.sign(N[..., 1:2]); up = N[..., 1]; rock = np.maximum(m * smooth(k, .86, .97), smooth(1 - up, .06, .24) * smooth(k, .02, .12) * (1 - smooth(k, .90, 1.) * (1 - m))); n1 = g.fbm(P / 1.7, 1, 4, seed=721).reshape(A_.shape)[..., None]
    st = DARK * 1.45 + (RUST * 1.30 - DARK * 1.45) * smooth(n1, -.25, .22); st = st + (DUST * .85 - st) * ((.74 * smooth(up, .74, .96) * (1 - .55 * bare))[..., None] * smooth(n1, -.5, .3)); sand = DUST * .88 * (1 + .30 * n1); q = smooth(k, .03, .5)[..., None]; sand = sand * q + _macro(X[..., 0], X[..., 2], y0, G, C, mk, 1 - up) * (1 - q); c = sand + (st - sand) * rock[..., None]
    V = X.reshape(-1, 3); x = to_mi(_m32(V, _faces(*A_.shape), N.reshape(-1, 3), np.stack(B.uv(A_, B_), -1).reshape(-1, 2)), _bluff_mat(), 'mars_hill'); x.add_attribute('vertex_color', 3, np.clip(c, .01, .9).astype(np.float32).ravel()); x.add_attribute('vertex_aux', 1, rock.astype(np.float32).ravel()); scene.extra['mars_hill'] = x
    r = rng('hillrocks'); I = np.flatnonzero(((k > .04) & (k < .97) & (far > .4)).ravel()); I = I[r.integers(0, len(I), 1500)]; I = I[f(14., 3, 10).ravel()[I] > .02][:520]; lib = _rocklib(); sz = .22 * (1 - r.uniform(size=len(I)) * .985) ** -.55; T = r.integers(5, 8, len(I))
    for i in range(5, 8): ms = [lib[i][2].tf(g.T(*(V[n] - [0, .30 * s, 0])) @ g.R('y', r.uniform(0, 360)) @ g.R('x', r.normal(0, 14)) @ g.S(s * r.uniform(.8, 1.4), s * r.uniform(.6, .95), s)) for n, s, t_ in zip(I, sz, T) if t_ == i]; scene.add(g.join(ms), _rockmat(i))
    return scene

#§sky
def _ang(d): return np.degrees(np.arccos(np.clip(d @ SUN, -1, 1)))
def sky(d, disc=True, t=0.):
    """Scene-linear radiance for unit directions (...,3): butterscotch dust haze, blue-white forward-scatter aureole, small sun, thin ice clouds."""
    d = np.asarray(d, float); el = d[..., 1]; a = _ang(d); e = np.maximum(el, 0); hz = np.array([.74, .535, .365]); ze = np.array([.355, .250, .172]); m = np.exp(-e * 2.5)[..., None]; c = ze * (1 - m) + hz * m
    c = c * (.80 + .62 * np.exp(-a / 48.))[..., None] + np.array([.47, .43, .40]) * .34 * np.exp(-(a / 26.))[..., None] + np.array([.24, .47, .86]) * (.78 * np.exp(-(a / 11.) ** 1.3) + 1.5 * np.exp(-a / 2.6))[..., None]
    if LOOK['dusk']:                                                                    # low sun: brown-gold dust, pale blue forward-scatter glow round the sun as in the rover sunset pictures
        md = np.exp(-e * 3.1)[..., None]; q = np.array([.128, .096, .118]) * (1 - md) + np.array([.60, .345, .205]) * md; q = q * (.62 + .95 * np.exp(-a / 38.))[..., None] + np.array([.50, .39, .27]) * .24 * np.exp(-a / 24.)[..., None] + np.array([.17, .37, .72]) * (.95 * np.exp(-(a / 17.) ** 1.5) + 1.7 * np.exp(-a / 2.2))[..., None]; c = c + (q - c) * LOOK['dusk']
    q = d / np.maximum(el[..., None], .05); P = np.stack([q[..., 0] * .55 + t * .002, q[..., 2] * 1.7, np.zeros_like(el)], -1).reshape(-1, 3); n = g.fbm(P, 1., 5, seed=401).reshape(el.shape); w = g.fbm(P * .3, 1., 3, seed=402).reshape(el.shape); c = c * (1 + (.20 * n * smooth(w, -.15, .3) + .07 * w) * smooth(el, .03, .30))[..., None]
    ca, sa = np.cos(.62), np.sin(.62); Q = np.stack([(q[..., 0] * ca + q[..., 2] * sa) * .34 + t * .0015, (q[..., 2] * ca - q[..., 0] * sa) * 2.1, np.zeros_like(el)], -1).reshape(-1, 3); wv = g.fbm(Q * [1.1, .22, 1], 1., 3, seed=403); Q[:, 1] += 1.1 * wv; fi = g.fbm(Q * [1, 2.2, 1], 1., 6, seed=404).reshape(el.shape); cv = g.fbm(Q * [.55, .30, 1], 1., 3, seed=405).reshape(el.shape)
    ci = smooth(cv, -.12, .38) * np.clip(.42 + 1.5 * fi, 0, 1.3) * smooth(el, .10, .42) * LOOK['cloud']; c = c + (np.array([.155, .165, .175]) * (.55 + 1.2 * np.exp(-a / 40.))[..., None]) * ci[..., None]          # thin water-ice cirrus
    b = np.array([.21, .125, .075]) * .8; f = smooth(-el, 0., .10)[..., None]; c = c * (1 - f) + b * f
    if disc: c = c + np.array([1., .97, .93]) * 11 * np.exp(-(a / .30) ** 2)[..., None]
    return c
@functools.lru_cache(None)
def _env(): return envmap(2048, lambda d: sky(d, disc=False) * LOOK['fill'] * np.array(LOOK['tint']), [(SUN, .75, SUN_E)])          # fill held slightly under the visible sky for contrast
def light(scene): scene.env_array(_env()); return scene

#§fog
def finish_fog(out, cam, t=0., density=1., rgb=None, air=1.):
    """Dusty aerial perspective + clean analytic sky behind the geometry. -> HDR (H,W,3) ready for post.finish(). air scales the brightness of sky and haze."""
    x = np.asarray(out['rgb'] if rgb is None else rgb, np.float32); D = np.nan_to_num(out['depth'].astype(np.float32)); H, W = D.shape; R = cam.rays(W, H); hole = D <= 0; Dm = np.where(cv2.dilate(hole.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, cv2.dilate(D, np.ones((3, 3), np.uint8)), D)
    y0 = cam.pos[1]; dy = R[..., 1]; y1 = y0 + dy * Dm; hs = 420.; k = np.where(np.abs(dy * Dm) < 1e-2, np.exp(-y0 / hs), (np.exp(-y0 / hs) - np.exp(-np.clip(y1, -200, 9000) / hs)) / np.where(np.abs(dy) < 1e-5, 1e-5, dy) * hs / np.maximum(Dm, 1e-3)); tau = Dm * k / 1750.
    P = cam.pos + R * Dm[..., None]; n = g.fbm(np.stack([P[..., 0] / 60 - t * .05, P[..., 1] / 14, P[..., 2] / 60 + t * .03], -1).reshape(-1, 3), 1, 3, seed=501).reshape(H, W); g0 = np.exp(-np.maximum(np.minimum(y0, y1), 0) / 3.); tau = tau + smooth(Dm, 18, 220) * .16 * np.clip(.5 + 1.6 * n, 0, 1.6) * np.exp(-np.maximum(y1, 0) / 7.)
    T = np.exp(-(tau * density)[..., None] * np.array([.97, 1.0, 1.06])); Q = R.copy(); Q[..., 1] = np.maximum(Q[..., 1], .015); S = sky(g.norm(Q), disc=False) * air; L = S * np.array([.94, .93, .92]); o = x * T + L * (1 - T); s = sky(R, disc=True, t=t) * air; o = np.where(hole[..., None], s, o); dd, sh = dust_devils(R, D, cam, t); a = .72 * (1 - np.exp(-dd * density)[..., None]); return (o * (1 - a) + S * np.array([1.02, .90, .76]) * sh[..., None] * a).astype(np.float32)

#§relight
def _occ(ms, P, L, tmax=None):
    """1 where the segment P -> P + L * tmax is free, else 0 (numpy arrays, shadow rays against a built Mitsuba scene)."""
    P = np.ascontiguousarray(P, np.float32); L = np.broadcast_to(np.asarray(L, np.float32), P.shape); o = np.empty(len(P), np.float32); tmax = np.broadcast_to(np.float32(1e5 if tmax is None else tmax), (len(P),)); f = lambda a: mi.Float(np.ascontiguousarray(a))
    for i in range(0, len(P), 1 << 21): q = slice(i, i + (1 << 21)); r = mi.Ray3f(mi.Point3f(*(f(P[q, k]) for k in range(3))), mi.Vector3f(*(f(L[q, k]) for k in range(3)))); r.maxt = f(tmax[q]); o[q] = 1 - np.array(ms.ray_test(r), np.float32)
    return o
def _upsample(lo, Dl, D):
    """Depth-aware bilinear upsampling of a low-resolution layer."""
    H, W = D.shape; h, w = Dl.shape; y = np.clip((np.arange(H) + .5) * h / H - .5, 0, h - 1.001); x = np.clip((np.arange(W) + .5) * w / W - .5, 0, w - 1.001); y0, x0 = y.astype(int), x.astype(int); fy, fx = (y - y0)[:, None], (x - x0)[None]; o = 0; ws = 0; L, l = np.log(np.maximum(D, .1)), np.log(np.maximum(Dl, .1))
    for a in (0, 1):
        for b in (0, 1): i, j = np.ix_(y0 + a, x0 + b); k = (np.abs(1 - a - fy) * np.abs(1 - b - fx) + .02) / (.03 + np.abs(l[i, j] - L)); o = o + lo[i, j] * k[..., None]; ws = ws + k
    return (o / ws[..., None]).astype(np.float32)
def shafts(rgb, out, cam, ms, t=0., sigma=1 / 750., hs=11., n=36, far=520., gain=1., W=540):
    """Sun-lit dust hanging over the plain with true shadow shafts behind buildings and rocks (ray-marched single scattering).  ms = Scene.build()."""
    D = np.nan_to_num(out['depth'].astype(np.float32)); H0, W0 = D.shape; W = min(W, W0); h = round(W * H0 / W0); R = cam.rays(W, h); Df = np.where(D <= 0, 1e6, D).astype(np.float32); Dl = cv2.resize(Df, (W, h), interpolation=cv2.INTER_NEAREST); Dm = np.minimum(Dl, far); jit = np.random.default_rng(17).uniform(size=(h, W)); c = np.clip(R @ SUN, -1, 1); hg = lambda k: (1 - k * k) / (1 + k * k - 2 * k * c) ** 1.5 / (4 * np.pi); ph = .55 * hg(.72) + .45 * hg(.25)
    amb = sky(g.norm(np.stack([R[..., 0], np.maximum(R[..., 1], .1), R[..., 2]], -1)), disc=False) * .22; e = np.linspace(0, 1, n + 1) ** 1.6; acc = np.zeros((h, W, 3)); T = np.ones((h, W))
    for i in range(n):
        s0, s1 = e[i] * Dm, e[i + 1] * Dm; P = cam.pos + R * (s0 + (s1 - s0) * jit)[..., None]; y = P[..., 1]; m = y < 5 * hs; q = np.zeros((h, W)); v = np.zeros((h, W))
        if not m.any(): continue
        X = P[m]; q[m] = sigma * np.exp(-np.maximum(X[:, 1], 0) / hs) * np.clip(.75 + 1.5 * g.fbm(np.c_[X[:, 0] / 38 - t * .06, X[:, 1] / 9, X[:, 2] / 38], 1, 3, seed=511), .1, 2.2); v[m] = _occ(ms, X, SUN); dt = np.exp(-q * (s1 - s0)); acc += (T * (1 - dt))[..., None] * (SUN_E * (ph * v)[..., None] + amb); T *= dt
    acc = cv2.bilateralFilter(acc.astype(np.float32), 7, .05, 2.) if False else cv2.GaussianBlur(acc.astype(np.float32), (0, 0), .8); L = _upsample(np.concatenate([acc * gain, T[..., None]], -1), Dl, Df); return (rgb * L[..., 3:] + L[..., :3]).astype(np.float32)
def open_shadows(x, k=2.5, knee=.03):
    """Fill for the deepest shadows of the linear picture (monotonic gain 1 + k near black, none in the light); goes right before post.finish."""
    l = (x @ np.array([.2126, .7152, .0722], np.float32))[..., None]; return x * (1 + k * np.exp(-l / knee))
def washers():
    """Wall lights that stand on the sand and graze the big shells from below: [(lamp, aim point)]. outpost() draws the fixtures."""
    o = [((-9.4, 26.7), (-9.8, 2.0, 30.)), ((-15.2, 26.6), (-15., 2.0, 30.)), ((-8.4, 38.4), (-6.8, 3.6, 41.)), ((-1.2, 38.6), (-3.0, 3.6, 40.6)), ((-22.6, 38.4), (-21.6, 1.8, 41.6)), ((-17.6, 39.6), (-19.6, 1.8, 42.4))]
    for x, z, H, r, k in SHELLS: o += [((x + 6.4 * np.cos(b), z + 6.4 * np.sin(b)), (x, 5., z)) for b in (-2.3, -.8)]
    return [(np.array([x, float(height(x, z)) + .62, z]), np.array(q, float)) for (x, z), q in o]
def lamps(t=0.):
    """Practical lights of the settlement for relight(): (position, axis, cos inner, cos outer, intensity rgb, range). Axis None = omni. The sun owns every long shadow: all of these are small local pools."""
    W, C, A_ = np.array([1., .80, .56]), np.array([1., .93, .82]), np.array([1., .55, .16]); dn = np.array([0, -1., 0]); o = []; ad = lambda p, d, ci, co, I, r: o.append((np.asarray(p, float), None if d is None else g.norm(np.asarray(d, float)), np.cos(np.radians(ci)), np.cos(np.radians(co)), np.asarray(I, float), float(r)))
    for s in (-1, 1): ad((s * 1.9, 3.98, 21.62), (s * .35, -3.0, -2.3), 18, 62, C * 210, 11.5); ad((s * .7, 3.0, 21.45), (0, -1, -.25), 30, 75, W * 12, 6)
    for x, z, a in POSTS: a = np.radians(a); ad((x + .85 * np.sin(a), 4.2, z + .85 * np.cos(a)), (.25 * np.sin(a), -1, .25 * np.cos(a)), 22, 70, W * 120, 8.5)
    for p, q in washers(): ad(p, q - p, 14, 52, W * 9.5, 9)
    for i in range(14): a = 2 * np.pi * (i + .5) / 14; ad((KERB * np.sin(a), .80, KERB * np.cos(a)), None, 0, 0, A_ * 4.2 * (.5 + .5 * np.exp(-((t * .9 - i / 14) % 1) * 6)), 3.6)
    for p in bollards(): ad(p + [0, .62, 0], None, 0, 0, W * 1.5, 2.6)
    for a in np.arange(12) * np.pi / 6: ad((DOME[0] + 7.6 * np.cos(a), 1.7, DOME[1] + 7.6 * np.sin(a)), None, 0, 0, np.array([1., .93, .66]) * 3., 5.5)
    for x, z, L, r in TUNNELS: [ad((x + q * L, height(x + q * L, z + s * (r + 1.)) + 1.6, z + s * (r + 1.)), None, 0, 0, np.array([1., .90, .62]) * 5., 6.5) for q in (-.4, -.13, .13, .4) for s in (-1, 1)]
    for x, z, H, r, k in SHELLS: a = np.radians(37 * k); u = np.array([-np.sin(a), 0, -np.cos(a)]); y = height(x, z); ad(np.array([x, y + 2.6, z]) + u * (r * .8 + 2.3), u * .4 + dn, 35, 75, W * 24, 7)
    x, z = PLANT; [ad((x + q, height(x, z) + 9., z - 1.5), (0, -1, -.3), 30, 74, C * 170, 13) for q in (-10.5, 0, 11.5)]; x, z = BIGDISH; ad((x - 4., height(x, z) + .6, z - 6.), (4., 6.5, 6.), 20, 50, W * 60, 13)
    for x, z, k in LANDER: [ad((x + 7. * np.cos(b), height(x, z) + 1., z + 7. * np.sin(b)), (-np.cos(b), .55, -np.sin(b)), 20, 52, W * 40, 11) for b in (-2.5, -.8)]
    return o
def _primary(ms, cam, W, H, j):
    """First hit of one jittered ray per pixel -> position, shading normal towards the camera, hit mask (flat arrays)."""
    q = np.random.default_rng(900 + j).uniform(size=(2, H, W)); L = max(W, H); t = 18. / cam.focal; x = (np.arange(W)[None] + q[0] - W / 2) / (L / 2) * t; y = -(np.arange(H)[:, None] + q[1] - H / 2) / (L / 2) * t; R = g.norm(cam.f + x[..., None] * cam.r + y[..., None] * cam.u).reshape(-1, 3).astype(np.float32); f = lambda a: mi.Float(np.ascontiguousarray(a, np.float32)); o = cam.pos
    si = ms.ray_intersect(mi.Ray3f(mi.Point3f(*(float(v) for v in o)), mi.Vector3f(f(R[:, 0]), f(R[:, 1]), f(R[:, 2])))); ok = np.array(si.is_valid()); P = np.array(si.p, np.float32).T; N = np.array(si.sh_frame.n, np.float32).T; return P, np.where((N * R).sum(1, keepdims=True) > 0, -N, N), ok
def relight(rgb, out, cam, ms, lights=None, t=0., gain=1., aa=6):
    """Adds practical lighting (spots, markers, glow pools) with ray-traced soft shadows to a rendered frame, aa sub-samples per pixel. Call before finish_fog.
    Best: give it out['raw'] and denoise afterwards, then a few sub-samples are enough (every lamp head has a real size, which leaves a little noise)."""
    H, W = out['depth'].shape; E = np.zeros((H, W, 3), np.float32); L_ = lamps(t) if lights is None else lights; f = max(W, H) / 2 / (18. / cam.focal)
    for j in range(aa):
        P, N, ok = _primary(ms, cam, W, H, j); P, N, ok = P.reshape(H, W, 3), N.reshape(H, W, 3), ok.reshape(H, W); rg = np.random.default_rng(400 + j)
        for p, ax, ci, co, I, r in L_:
            v = p - cam.pos; z = v @ cam.f; ow = slice(0, H), slice(0, W)
            if z < -r: continue
            if z > 1.6 * r: x_, y_, q = W / 2 + v @ cam.r / z * f, H / 2 - v @ cam.u / z * f, 1.12 * r / (z - r) * f; ow = slice(int(np.clip(y_ - q, 0, H)), int(np.clip(y_ + q + 1, 0, H))), slice(int(np.clip(x_ - q, 0, W)), int(np.clip(x_ + q + 1, 0, W)))
            Pw = P[ow]; q = np.nonzero(ok[ow] & (np.abs(Pw[..., 0] - p[0]) < r) & (np.abs(Pw[..., 2] - p[2]) < r))
            if len(q[0]) == 0: continue
            Pq, Nq = Pw[q], N[ow][q]; hs = np.clip(.026 * r, .04, .30); v = (p + rg.uniform(-hs, hs, (len(Pq), 3))).astype(np.float32) - Pq; d = np.linalg.norm(v, axis=1); v = v / d[:, None]; k = np.maximum((v * Nq).sum(1), 0) * np.clip(1 - (d / r) ** 2, 0, 1) ** 2 / (d * d + .02)
            if ax is not None: k = k * smooth(-(v @ ax.astype(np.float32)), co, ci) ** 1.5
            m = k * I.max() > .004; Pq, Nq, v, d, k = Pq[m], Nq[m], v[m], d[m], k[m]; q = q[0][m] + ow[0].start, q[1][m] + ow[1].start
            if len(k): k = k * _occ(ms, Pq + Nq * .02 + v * .02, v, np.maximum(d - hs - .22, .01)); E[q] += (k[:, None] * I).astype(np.float32)
    return np.asarray(rgb, np.float32) + out['alb'] * E * gain / np.pi / aa
def puffs(rgb, out, cam, C, r, a, t=0., albedo=(.62, .43, .29), seed=0):
    """Soft dust billows: centres C (N,3), radii r, optical depth a. Lit by the sun (strong forward glow) and the sky."""
    D = np.nan_to_num(out['depth'].astype(np.float32)); H, W = D.shape; R = cam.rays(W, H).astype(np.float32); Df = np.where(D <= 0, 1e6, D); tau = np.zeros((H, W), np.float32); li = np.zeros((H, W), np.float32); f = max(W, H) / 2 / (18. / cam.focal)
    for i, (c, ri, ai) in enumerate(zip(np.asarray(C, float), r, a)):
        v = c - cam.pos; z = v @ cam.f
        if z < ri: continue
        px, py, pr = W / 2 + v @ cam.r / z * f, H / 2 - v @ cam.u / z * f, 2.4 * ri / z * f; x0, x1, y0, y1 = max(int(px - pr), 0), min(int(px + pr) + 2, W), max(int(py - pr), 0), min(int(py + pr) + 2, H)
        if x0 >= x1 or y0 >= y1: continue
        w = R[y0:y1, x0:x1]; s = w @ v.astype(np.float32); X = w * s[..., None] - v.astype(np.float32); q = (X ** 2).sum(-1) / ri ** 2; n = g.fbm((X / ri * 1.6 + [i * 3.1, seed, -t * .5]).reshape(-1, 3), 1, 4, seed=521).reshape(q.shape); k = ai * np.exp(-2.2 * q) * np.clip(.7 + 2.2 * n, 0, 2.5) * np.clip((Df[y0:y1, x0:x1] - s) / ri + .5, 0, 1) * smooth(cam.pos[1] + w[..., 1] * s + .3 * ri, 0, .5 * ri); tau[y0:y1, x0:x1] += k; li[y0:y1, x0:x1] += k * np.clip(.62 + .55 * (X @ SUN.astype(np.float32)) / ri + .5 * n, .12, 1.4)
    c = np.clip(R @ SUN, -1, 1); hg = lambda k: (1 - k * k) / (1 + k * k - 2 * k * c) ** 1.5 / (4 * np.pi); ph = .5 * hg(.6) + .5 * hg(.1); al = (1 - np.exp(-tau))[..., None]; amb = sky(np.array([[SUN[0], .5, SUN[2]]]) / np.linalg.norm([SUN[0], .5, SUN[2]]), disc=False)[0] * .55; L = (li / np.maximum(tau, 1e-5))[..., None]; col = np.asarray(albedo) * (SUN_E * ph[..., None] * 1.9 * L + amb * (.6 + .4 * L)); return (rgb * (1 - al) + col * al).astype(np.float32)

#§kit
def _inst(m, Ms):
    """Vectorised copies of a mesh at many 4x4 transforms -> one mesh."""
    m = m if m.N is not None else m.smooth(35); Ms = np.asarray(Ms, float).reshape(-1, 4, 4); n = len(Ms); Q = Ms[:, :3, :3]; V = np.einsum('nij,vj->nvi', Q, m.V) + Ms[:, None, :3, 3]; N = g.norm(np.einsum('nji,vj->nvi', np.linalg.inv(Q), m.N)); F = m.F[None] + np.arange(n)[:, None, None] * len(m.V); return g.Mesh(V.reshape(-1, 3), F.reshape(-1, 3), N.reshape(-1, 3), None if m.UV is None else np.tile(m.UV, (n, 1)))
class Kit:
    lod = 0                                    # 1 = distant copy: no bolts, coarser shells
    def __init__(s): s.d = {}; s.M = [np.eye(4)]
    def at(s, M): s.M.append(s.M[-1] @ M); return s
    def __enter__(s): return s
    def __exit__(s, *a): s.M.pop()
    def add(s, m, key, tf=None):
        if m is None: return s
        if isinstance(m, list): [s.add(a, k if key is None else key, tf) for a, k in m]; return s
        m = m if m.N is not None else m.smooth(35); m = m.tf(s.M[-1] if tf is None else s.M[-1] @ tf); s.d.setdefault(key, []).append(m); return s
    def out(s):
        o = {}
        for k, ms in s.d.items():
            uv = _mats()[k].uv; m = g.join([m.boxuv(uv) if m.UV is None and uv else m for m in ms]); o.update({f'{k}|V': m.V.astype(np.float32), f'{k}|F': m.F.astype(np.int32), f'{k}|N': m.N.astype(np.float32)}); o.update({f'{k}|U': m.UV.astype(np.float32)} if m.UV is not None else {})
        return o
def _circ(r, n=256): a = np.linspace(0, 2 * np.pi, n, endpoint=False); return np.c_[r * np.cos(a), r * np.sin(a)]
def wrap(C, s0, s1, z0, z1, t=.035, b=.012, step=.12):
    """Bevelled plate wrapped on a closed 2-D outline C (CCW), between arc lengths s0..s1 and z0..z1 (axis +Z), outer face at +t."""
    P = np.r_[C, C[:1]]; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; Lc = d[-1]; T_ = g.norm(np.roll(C, -1, 0) - np.roll(C, 1, 0)); N_ = np.c_[T_[:, 1], -T_[:, 0]]; N_ = np.r_[N_, N_[:1]]
    ax = lambda a, c, st: (lambda q: (np.r_[a, a, a + b * .3, a + b, q[1:-1], c - b, c - b * .3, c, c], np.r_[0, t - b, t - b * .3, t, np.full(len(q) - 2, t), t, t - b * .3, t - b, 0]))(np.linspace(a + b, c - b, max(2, int((c - a) / st) + 1)))
    u, hu = ax(s0, s1, step); v, hv = ax(z0, z1, 1e9); U, V_ = np.meshgrid(u, v, indexing='ij'); h = np.minimum(hu[:, None], hv[None]); m = U % Lc; p = np.stack([np.interp(m, d, P[:, i]) for i in (0, 1)], -1); n = g.norm(np.stack([np.interp(m, d, N_[:, i]) for i in (0, 1)], -1)); X = np.concatenate([p + n * h[..., None], V_[..., None]], -1); return g.Mesh(X.reshape(-1, 3), g.grid_faces(*U.shape)).smooth(45)
def ring(w, h, r, pw, pd, bev=.012, n=8):
    """Picture-frame sweep: rounded-rect centre line w*h, profile pw (in plane) x pd (along Z)."""
    q = g.rrect(w, h, r, n); return g.tube(np.c_[q, np.zeros(len(q))], 1., closed=True, profile=g.rrect(pw, pd, bev, 3), up=(0, 0, 1)).smooth(40)
def pipe(P, r, n=10, k=None, smoothp=True): c = g.catmull(P, k or max(8, len(P) * 8)) if smoothp else np.asarray(P, float); return g.tube(c, r, n)
def elbow(P, r, bend, n=12):
    """Rigid pipe run with filleted elbows through the points P."""
    P = np.asarray(P, float); o = [P[0]]
    for a, b, c in zip(P[:-2], P[1:-1], P[2:]): u = g.norm(a - b); v = g.norm(c - b); k = min(bend, .45 * np.linalg.norm(a - b), .45 * np.linalg.norm(c - b)); s = np.linspace(0, 1, 7)[:, None]; A_, C_ = b + u * k, b + v * k; o += list((1 - s) ** 2 * A_ + 2 * s * (1 - s) * b + s * s * C_)
    return g.tube(np.array(o + [P[-1]]), r, n)
def plate(pts, t, b=.008): return g.extrude(pts, t, b, 2)
def on(p, n, up=(0, 1, 0)): M_ = g.frame(n, up); M_[:3, 3] = p; return M_
@functools.lru_cache(None)
def _bolt(): return g.lathe([(0, 0), (.011, 0), (.011, .004), (.0085, .0068), (0, .0072)], 7, 'z').smooth(50)
LAB_ = {'a01': (0, 0, .5, .16), 'warn': (.5, 0, .5, .16), 'haz': (0, .16, 1, .05), 'h2': (0, .21, .25, .12), 'o2': (.25, .21, .25, .12), 'ch4': (.5, .21, .25, .12), 'h2o': (.75, .21, .25, .12), 'data': (0, .33, .25, .25), 'data2': (.25, .33, .25, .25), 'm1': (.5, .33, .25, .12), 'm2': (.75, .33, .25, .12), 'm3': (.5, .45, .25, .12), 'gh': (.75, .45, .25, .12), 'scr': (0, .58, .25, .25), 'exit': (.25, .58, .5, .12)}
def label(k, w, h):
    """Printed plate facing +Z using the shared label sheet."""
    u, v, du, dv = LAB_[k]; e = .003; return g.Mesh([[-w/2, -h/2, 0], [w/2, -h/2, 0], [w/2, h/2, 0], [-w/2, h/2, 0]], [[0, 1, 2], [0, 2, 3]], [[0, 0, 1]] * 4, [[u + e, v + dv - e], [u + du - e, v + dv - e], [u + du - e, v + e], [u + e, v + e]])
def _labelsheet(n=1024):
    from PIL import Image, ImageDraw, ImageFont
    W = (222, 218, 208); K = (30, 30, 32); im = Image.new('RGB', (n, n), W); d = ImageDraw.Draw(im); ft = lambda s: ImageFont.truetype('/usr/share/fonts/opentype/inter/InterDisplay-Bold.otf', s)
    def cell(k, bg, fg, lines, bar=None):
        u, v, w, h = (int(q * n) for q in LAB_[k]); d.rectangle([u, v, u + w, v + h], fill=bg); 
        if bar: d.rectangle([u, v, u + int(w * .07), v + h], fill=bar)
        tot = sum(s for _, s in lines) * 1.12; y = v + (h - tot) / 2
        for t, s in lines: d.text((u + w * .13, y), t, fill=fg, font=ft(s)); y += s * 1.12
    cell('a01', W, K, [('AIRLOCK 01', 70), ('EVA ACCESS  /  MAX 4 CREW', 24)], (226, 170, 20)); cell('warn', (226, 170, 20), K, [('CAUTION', 62), ('PRESSURE DIFFERENTIAL 56 kPa', 25)]); u = np.array(im); y, x = np.mgrid[:int(.05 * n), :n]; q = ((x + y) // 34) % 2; o = int(.16 * n); u[o:o + q.shape[0]] = np.where(q[..., None], np.array([205, 150, 16]), np.array(K)); im = Image.fromarray(u); d = ImageDraw.Draw(im)
    for k, t, c in (('h2', 'H2', (170, 40, 30)), ('o2', 'O2', (40, 96, 150)), ('ch4', 'CH4', (190, 90, 24)), ('h2o', 'H2O', (40, 120, 90))): cell(k, W, K, [(t, 66), ('CRYO / 0.8 MPa', 19)], c)
    for k, t, s_ in (('m1', 'HAB-A', 'CREW QUARTERS'), ('m2', 'HAB-C', 'OPERATIONS'), ('m3', 'LAB-2', 'GEOLOGY'), ('gh', 'GH-01', 'GREENHOUSE')): cell(k, W, K, [(t, 58), (s_, 19)], (60, 62, 66))
    r = np.random.default_rng(1)
    for k in ('data', 'data2'):
        u, v, w, h = (int(q * n) for q in LAB_[k]); d.rectangle([u, v, u + w, v + h], fill=(200, 197, 188) if k == 'data' else (52, 54, 58)); c = (50, 50, 54) if k == 'data' else (190, 188, 180); d.rectangle([u + 14, v + 14, u + w - 14, v + 52], fill=c)
        for j in range(9): y = v + 70 + j * 19; d.rectangle([u + 16, y, u + 16 + int(r.uniform(60, 200)), y + 7], fill=c)
    u, v, w, h = (int(q * n) for q in LAB_['scr']); d.rectangle([u, v, u + w, v + h], fill=(16, 40, 46)); [d.rectangle([u + 18, v + 30 + 26 * j, u + 18 + int(r.uniform(50, 200)), v + 42 + 26 * j], fill=(90, 220, 190) if j != 2 else (240, 180, 60)) for j in range(8)]; cell('exit', (30, 32, 34), W, [('KEEP CLEAR - DOOR SLIDES', 32)]); return np.asarray(im, np.float32) / 255
def _interior(n=512):
    """Blurred view into a lit cabin: 4 variants side by side (rows top->bottom)."""
    r = np.random.default_rng(3); o = []
    for k in range(4):
        y, x = np.mgrid[:n // 2, :n // 2] / (n / 2); c = np.stack([.95 - .35 * y, .70 - .34 * y, .43 - .26 * y], -1) * .55
        def box(x0, y0, x1, y1, col): c[(x > x0) & (x < x1) & (y > y0) & (y < y1)] = col
        box(.08, .05, .92, .12, (3.2, 2.7, 2.1)); [box(q, .2, q + r.uniform(.05, .16), r.uniform(.45, .9), np.array([.30, .22, .15]) * r.uniform(.3, 1.4)) for q in r.uniform(0, .9, 6)]; [box(q, w, q + .05, w + .04, r.uniform(.3, 1.6, 3)) for q, w in r.uniform(.1, .85, (14, 2))]; box(0, .8, 1, 1, (.14, .10, .07)); o.append(cv2.GaussianBlur(c.astype(np.float32), (0, 0), 3))
    return np.concatenate(o, 1)
def _film(n=512):
    """Crop rows and grow lights blurred through the greenhouse film (v = 0 crown .. 1 eaves, tiles along u)."""
    r = np.random.default_rng(8); y, x = np.mgrid[:n, :2 * n] / n; q = lambda sx, sy, sd: (lambda a: (a - a.mean()) / a.std())(gaussian_filter(np.random.default_rng(sd).normal(size=(n, 2 * n)), (sy, sx), mode='wrap')); lamp = np.exp(-((y - .34) / .07) ** 2) * (.55 + .45 * (np.sin(x * np.pi * 13) > -.75)); crop = smooth(y, .10, .22) * (.16 + .84 * smooth(np.cos(2 * np.pi * (y * 4.2 + .1)), -.35, .5)) * np.clip(.62 + .34 * q(9, 7, 1) + .28 * q(4, 4, 2), .05, 1.7)          # rows along the tunnel, seen through the film from above
    amb = .20 + .5 * np.exp(-((y - .45) / .3) ** 2)
    c = lamp[..., None] * np.array([3.4, 2.5, 1.75]) + crop[..., None] * np.array([.42, .60, .22]) + amb[..., None] * np.array([.50, .47, .38]); return cv2.GaussianBlur(c.astype(np.float32), (0, 0), 3.) * np.array([1.12, 1.00, .84], np.float32)
def _solar_tex(n=1024):
    im = np.zeros((n, n, 3), np.float32) + srgb('#101a2b'); r = np.random.default_rng(2); q = n // 8
    for i in range(8):
        for j in range(8): im[i * q:(i + 1) * q, j * q:(j + 1) * q] *= r.uniform(.6, 1.5) * np.array([1, r.uniform(.95, 1.1), r.uniform(.85, 1.15)])
    y, x = np.mgrid[:n, :n]; im[(x % q < 7) | (y % q < 7)] = .34; im[(x % (q // 3) == 0)] = .12; im[(y % 9 == 0)] *= 1.5; return np.where(im <= .0031308, im * 12.92, 1.055 * im ** (1 / 2.4) - .055)
@functools.lru_cache(None)
def _mats():
    W = M.worn; crk = g.fbm(np.stack(np.meshgrid(np.arange(512) / 40, np.arange(512) / 40), -1).reshape(-1, 2), 1, 4, seed=6, ridged=True).reshape(512, 512).astype(np.float32); D = lambda m, **k: dusted(m, **k); fab = lambda c, n, uv, **k: Mat(color=c, rough=.88, normal=_img(n, 'nor_gl', 512), uv=uv, **k); d = {}
    d['white'] = D(Mat(color=(.62, .60, .56), rough=W(.42), uv=.9), top=.62, low=.70, base=.08, sharp=1.05); d['ivory'] = D(Mat(color=(.50, .465, .40), rough=W(.5), uv=.9), top=.62, low=.70, base=.09, sharp=1.05); d['grey'] = D(Mat(color=(.235, .235, .24), rough=W(.5), uv=.7), top=.8, low=.8, base=.03); d['dark'] = D(Mat(color=(.035, .035, .037), rough=W(.55), uv=.5), top=.75, low=.7, base=.0)
    d['fabric'] = D(fab((.56, .525, .465), 'poly_wool_herringbone', .30), top=.52, low=.55, hs=.9, base=.14, scale=4., sharp=1.1); d['strap'] = D(fab((.27, .25, .22), 'cotton_jersey', .10), top=.7, low=.6, base=.08); d['bag'] = D(fab((.31, .235, .165), 'cotton_jersey', .22), top=.70, low=.35, base=.12, scale=1.2); d['regolith'] = D(M.Mat(color=np.clip(_img('brushed_concrete', 'diff', 1024) * srgb('#a87a5c') ** .45, 0, 1), rough=.9, normal=_img('brushed_concrete', 'nor_gl'), uv=1.6), top=.8, low=.6, base=.05)
    d['alu'] = D(Mat(color=(.56, .55, .53), metal=1., rough=W(.40, .2), uv=.4), top=.8, low=.7); d['steel'] = D(Mat(color=(.36, .35, .33), metal=1., rough=W(.34, .22), uv=.3), top=.75, low=.7); d['rubber'] = D('rubber', top=.7, low=.7); d['yellow'] = D(Mat(color=srgb('#E9B008') * .9, rough=W(.45), uv=.5), top=.75, low=.7, base=.04); d['orange'] = D(Mat(color=srgb('#C8501A'), rough=W(.5), uv=.5), top=.75, low=.7, base=.04)
    d['mli'] = D(Mat(color=(.70, .46, .20), metal=1., rough=.26, bump=crk * .02, uv=.7), top=.55, low=.6); d['foil'] = D(Mat(color=(.62, .61, .60), metal=1., rough=.24, bump=crk * .014, uv=.5), top=.6, low=.6); d['label'] = D(Mat(color=_labelsheet(), rough=.5), top=.5, low=.6, base=.0); d['cable'] = D(Mat(color=(.02, .02, .021), rough=.6), top=.45, low=.45)
    d['solar'] = D(Mat(color=_solar_tex(), rough=.30, metal=0., spec=.35, coat=1., coat_gloss=.97), top=.36, low=0., base=.0, scale=2.6, sharp=.9); d['winglass'] = Mat(color=(.02, .022, .024), rough=.04, coat=1., coat_gloss=1., alpha=.16); d['interior'] = Mat(color=(.02, .02, .02), emit={'type': 'bitmap', 'bitmap': mi.Bitmap(_interior() * 3.4), 'raw': True}, uv=1.)
    def al(si, ac=True): n = _tri(_tx()['noise'], si, 2.6, ac); return dr.clip(.11 + .55 * _smr(.30, 1.15, 1.05 * dr.exp(-dr.maximum(si.p.y - .7, 0) / 1.1) + .30 * _smr(.55, 1., si.sh_frame.n.y) + .16 * n) + .05 * n + .42 * (1 - dr.minimum(dr.abs(si.wi.z), 1)) ** 4, .07, .85)
    def gc(si, ac=True): k = dr.clip((al(si, ac) - .18) / .4, 0, 1); a = mi.Color3f(.028, .032, .033); b = mi.Color3f(*[float(v) for v in DUST * .75]); return a + (b - a) * k
    d['domeglass'] = Mat(raw={'type': 'mask', 'opacity': _fn('dga', al), 'nested': {'type': 'twosided', 'bsdf': {'type': 'principled', 'base_color': _fn('dgc', gc), 'roughness': .06, 'specular': .6, 'clearcoat': 1., 'clearcoat_gloss': .99}}})
    d['leafa'] = Mat(color=(.105, .180, .062), rough=.45, spec=.4, sheen=.2); d['leafb'] = Mat(color=(.060, .120, .045), rough=.42, spec=.45); d['leafc'] = Mat(color=(.200, .235, .100), rough=.5); d['stem'] = Mat(color=(.13, .12, .05), rough=.7); d['soil'] = Mat(color=(.05, .032, .022), rough=.95); d['tray'] = Mat(color=(.55, .55, .54), rough=.4); d['fruit'] = Mat(color=(.55, .05, .02), rough=.25, coat=.6)
    d['printed'] = D(M.Mat(color=np.clip(_img('brushed_concrete', 'diff', 1024) ** .70 * srgb('#efe2d2') ** .40, 0, 1), rough=.85, normal=_img('brushed_concrete', 'nor_gl'), uv=1.9), top=.55, low=.6, hs=1.2, base=.06, scale=4.); d['led_p'] = Mat(color=(.8, .8, .8), emit=(24., 15., 7.)); d['glow'] = Mat(color=(.5, .5, .5), rough=.15, coat=1., emit=(.62, .42, .24)); d['portlit'] = Mat(color=(.02, .02, .02), rough=.05, coat=1., emit={'type': 'bitmap', 'bitmap': mi.Bitmap(_interior() * np.array([1.05, .82, .60])), 'raw': True}, uv=1.); d['winlit'] = Mat(color=(.02, .02, .02), rough=.05, coat=1., emit={'type': 'bitmap', 'bitmap': mi.Bitmap(_interior() * np.array([2.3, 1.75, 1.20])), 'raw': True}, uv=1.); 
    op = lambda si, ac=True: dr.clip(.10 + .26 * (1 - dr.minimum(dr.abs(si.wi.z), 1)) ** 4 + .42 * _smr(.50, 1.05, si.uv.y + .10 * _tri(_tx()['noise'], si, 5., ac)) + .035 * _tri(_tx()['noise'], si, 1.1, ac), .05, .85); fc = lambda si, ac=True: (lambda k: mi.Color3f(.66, .68, .60) * (1 - k) + mi.Color3f(*[float(v) for v in DUST * 1.05]) * k)(_smr(.55, 1.15, si.uv.y + .10 * _tri(_tx()['noise'], si, 3., ac)))
    d['film'] = Mat(raw={'type': 'mask', 'opacity': _fn('film_o', op), 'nested': {'type': 'principledthin', 'base_color': _fn('film_c', fc), 'roughness': .85, 'eta': 1.25, 'diff_trans': 1.1, 'spec_trans': 0.}}, uv=1.)          # milky film: a good part of the light and of the view goes straight through, the rest is scattered to both sides
    d['drift'] = Mat(raw=_dust_bsdf()); d['led_dim'] = Mat(color=(.5, .5, .5), emit=(.55, .40, .25))
    d['grow'] = Mat(color=(.8, .8, .8), emit=(4.6, 3.35, 2.75)); d['grow_t'] = Mat(color=(.7, .7, .7), emit=(1.0, .76, .58)); d.update({k: Mat(raw={'type': 'principledthin', 'base_color': {'type': 'rgb', 'value': list(c)}, 'roughness': .6, 'eta': 1.25, 'diff_trans': 1.2, 'spec_trans': 0.}) for k, c in (('crop_a', (.30, .52, .14)), ('crop_b', (.13, .30, .09)), ('crop_c', (.55, .62, .22)))})          # crops of the film greenhouses, seen against the sun: light comes through the leaves
    d['led_w'] = Mat(color=(.8, .8, .8), emit=(6.4, 4.9, 3.3)); d['led_s'] = Mat(color=(.8, .8, .8), emit=(3.0, 2.3, 1.55)); d['redlamp'] = Mat(color=(.4, .02, .02), emit=(26., 1.4, .5)); d['cabin'] = Mat(color=(.62, .60, .56), rough=.5); d['screen'] = _scrmat(); return d
def bolts(K, P, N, s=1., key='steel', tf=None):
    if len(P) and not K.lod: K.add(_inst(_bolt(), [on(p, n) @ g.S(s) for p, n in zip(P, N)]), key, tf)

#§parts
def porthole(K, r, tf, seed=0, key='white'):
    """Round window, axis +Z, base at z=0: flange, bolts, chamfered bezel, glass, recessed lit cabin."""
    with K.at(tf):
        K.add(g.lathe([(r * 1.02, -.02), (r * 1.52, -.02), (r * 1.52, .028), (r * 1.48, .04), (r * 1.20, .04), (r * 1.17, .075), (r * 1.10, .085), (r * 1.02, .070), (r, .03)], 44, 'z', closed=True).smooth(40), key); K.add(g.torus(r * 1.015, .012, 44, 8, 'z').move(z=.058), 'rubber'); a = np.linspace(0, 2 * np.pi, 16, endpoint=False); bolts(K, np.c_[r * 1.35 * np.cos(a), r * 1.35 * np.sin(a), a * 0 + .04], [(0, 0, 1)] * 16, 1.1)
        K.add(g.lathe([(0, .045), (r * .6, .043), (r * 1.01, .034)], 32, 'z').smooth(60), 'winglass'); K.add(g.lathe([(r * 1.01, .03), (r * 1.01, -.34)], 32, 'z').smooth(60), 'cabin'); u = (seed % 4) / 4; e = r * 1.05; K.add(g.Mesh([[-e, -e, -.34], [e, -e, -.34], [e, e, -.34], [-e, e, -.34]], [[0, 1, 2], [0, 2, 3]], [[0, 0, 1]] * 4, [[u + .02, .98], [u + .23, .98], [u + .23, .02], [u + .02, .02]]), 'interior')
        if K.lod: t = np.linspace(0, 2 * np.pi, 37)[:-1]; K.add(g.Mesh(np.r_[[[0, 0, .05]], np.c_[r * np.cos(t), r * np.sin(t), t * 0 + .048]], [[0, i + 1, (i + 1) % 36 + 1] for i in range(36)], [[0, 0, 1]] * 37, np.r_[[[u + .125, .5]], np.c_[u + .125 + .11 * np.cos(t), .5 - .44 * np.sin(t)]]), 'portlit')          # seen steeply from far away: the lit cabin sits at the glass
def window(K, w, h, r, tf, seed=0, key='white'):
    with K.at(tf):
        K.add(ring(w + .10, h + .10, r + .05, .11, .11, .02).move(z=.02), key); K.add(ring(w + .01, h + .01, r, .02, .06, .006).move(z=.05), 'rubber'); q = g.rrect(w + .14, h + .14, r + .06, 4); bolts(K, np.c_[q[::2], np.full(len(q[::2]), .075)], [(0, 0, 1)] * len(q[::2]), .9); K.add(g.extrude(g.rrect(w, h, r), .012, .002).move(z=.03), 'winglass'); u = (seed % 4) / 4; K.add(g.Mesh([[-w/2, -h/2, -.30], [w/2, -h/2, -.30], [w/2, h/2, -.30], [-w/2, h/2, -.30]], [[0, 1, 2], [0, 2, 3]], [[0, 0, 1]] * 4, [[u + .02, .98], [u + .23, .98], [u + .23, .02], [u + .02, .02]]), 'interior')
        q = g.rrect(w, h, r); K.add(g.Mesh(np.r_[np.c_[q, q[:, 0] * 0 + .03], np.c_[q, q[:, 0] * 0 - .31]], (lambda n: np.r_[np.c_[np.arange(n), np.arange(n) + n, (np.arange(n) + 1) % n], np.c_[(np.arange(n) + 1) % n, np.arange(n) + n, (np.arange(n) + 1) % n + n]])(len(q))), 'cabin')
def rail(K, P, r=.019, posts=None, y0=None, key='alu'):
    K.add(elbow(P, r, .09), key)
    for q in posts or []: K.add(g.cyl(r * .9, q[1] - y0, 0, 10).move(q[0], (q[1] + y0) / 2, q[2]), key); K.add(g.cyl(.045, .012, .003, 14).move(q[0], y0 + .006, q[2]), 'steel')
def inflatable(K, L, r, tf, wins=(), seed=0, axis='z', re=1.45, hoop=.92, nl=22):
    """Restraint-webbed inflatable shell along local Z with quilting between straps, wrinkles, flanged ends."""
    na, nz = (264, int(L / .055)) if not K.lod else (132, int(L / .11)); a = np.linspace(0, 2 * np.pi, na, endpoint=False); e = 1.55; zz = np.linspace(-L / 2, L / 2, nz); n = max(3, round((L - 1.2) / hoop)); p = (L - 1.2) / n
    def rad(A_, Z, lift=0.):
        q = np.clip((np.abs(Z) - (L / 2 - e)) / e, 0, 1); rr = re + (r - re) * (1 - q ** 2.3) ** (1 / 2.3); f = 1 - q ** 3; h = np.abs(np.sin(np.pi * (Z + (L - 1.2) / 2) / p)); l = np.abs(np.sin(nl * A_ / 2)); return rr + f * (.115 * h ** .5 * (.55 + .45 * l ** .5) - .115) + (.055 * l ** .55 - .055) * (.3 + .7 * f) * np.minimum(rr / r, 1), h, l
    A_, Z = np.meshgrid(a, zz, indexing='ij'); R_, h, l = rad(A_, Z); P = np.stack([np.cos(A_) * r, np.sin(A_) * r, Z], -1); Q = P.reshape(-1, 3); w1 = g.fbm(Q * [1, 1, .35], 3.2, 4, seed=seed + 1, ridged=True).reshape(A_.shape); w2 = g.fbm(Q * [.4, .4, 1], 4.1, 4, seed=seed + 2, ridged=True).reshape(A_.shape); w3 = g.fbm(Q, .55, 3, seed=seed + 3).reshape(A_.shape); R_ = R_ + .016 * w1 * (1 - h) ** 1.5 * 1.6 + .013 * w2 * (1 - l) ** 1.5 * 1.6 + .05 * w3
    V = np.stack([np.cos(A_) * R_, np.sin(A_) * R_, Z], -1); m = g.Mesh(V.reshape(-1, 3), g.grid_faces(na, nz, True, False)); m = g.orient(m).smooth(60)
    with K.at(tf):
        K.add(m, 'fabric'); sp = g.rrect(.075, .016, .006, 2)
        for k in range(n + 1):
            z = -(L - 1.2) / 2 + k * p; t = np.linspace(0, 2 * np.pi, 132, endpoint=False); q, _, _ = rad(t, np.full(132, z)); q = q + .05 * g.fbm(np.c_[np.cos(t) * r, np.sin(t) * r, t * 0 + z], .55, 3, seed=seed + 3) + .014; K.add(g.tube(np.c_[np.cos(t) * q, np.sin(t) * q, t * 0 + z], 1., closed=True, profile=sp[:, ::-1] if False else sp, up=(np.cos(0), np.sin(0), 0)).smooth(40), 'strap')
        for j in range(nl):
            t = 2 * np.pi * j / nl; z = np.linspace(-L / 2 + .02, L / 2 - .02, 70); q, _, _ = rad(np.full(70, t), z); q = q + .05 * g.fbm(np.c_[np.full(70, np.cos(t) * r), np.full(70, np.sin(t) * r), z], .55, 3, seed=seed + 3) + .016 + .012 * np.abs(np.sin(np.pi * (z + (L - 1.2) / 2) / p)); K.add(g.tube(np.c_[np.cos(t) * q, np.sin(t) * q, z], 1., profile=g.rrect(.06, .014, .005, 2), up=(np.cos(t), np.sin(t), 0)).smooth(40), 'strap')
        for s_ in (-1, 1):
            K.add(g.lathe([(re - .35, 0), (re + .12, 0), (re + .14, .02), (re + .14, .10), (re + .11, .13), (re - .35, .13)], 72, 'z', closed=True).move(z=s_ * (L / 2 + .01) - .065).smooth(40), 'white'); K.add(g.cyl(re - .1, .1, .02, 64, 'z').move(z=s_ * (L / 2)), 'grey'); t = np.linspace(0, 2 * np.pi, 36, endpoint=False); bolts(K, np.c_[(re + .06) * np.cos(t), (re + .06) * np.sin(t), t * 0 + s_ * (L / 2 + .075)], [(0, 0, s_)] * 36, 1.6)
        for k, (ang, z, rw) in enumerate(wins): t = np.radians(ang); q = rad(np.array([t]), np.array([z]))[0][0] + .035; nrm = np.array([np.cos(t), np.sin(t), 0]); K.add(g.cyl(rw * 1.75, .16, .03, 40, 'z'), 'grey', on(nrm * (q - .06), nrm, (0, 1, 0)) if False else (lambda M_: M_)(_off(on(nrm * (q - .06), nrm), z))); porthole(K, rw, _off(on(nrm * q, nrm), z), seed + k)
def _off(M_, z): M_ = M_.copy(); M_[2, 3] += z; return M_
def corridor(K, a, b, r=1.12, y=1.45, legs=True):
    """Pressurised crawl-way between two (x,z) points with bellows, flanges and saddle."""
    a = np.array([a[0], y, a[1]], float); b = np.array([b[0], y, b[1]], float); L = np.linalg.norm(b - a); n = max(3, int(L / .24)); z = np.linspace(.12, L - .12, n * 10); pr = [(r + .055 * np.abs(np.sin(np.pi * n * (q - .12) / (L - .24))) ** .6, q) for q in z]; M_ = on(a, b - a)
    with K.at(M_):
        K.add(g.lathe(pr, 72, 'z').smooth(50), 'fabric')
        for q in (.06, L - .06): K.add(g.cyl(r + .17, .12, .02, 72, 'z').move(z=q), 'white'); t = np.linspace(0, 2 * np.pi, 30, endpoint=False); bolts(K, np.c_[(r + .11) * np.cos(t), (r + .11) * np.sin(t), t * 0 + (q + .06 if q > 1 else q + .06)], [(0, 0, 1)] * 30, 1.5)
        K.add(elbow([[-.35, r + .15, .1], [-.35, r + .15, L - .1]], .035, .1), 'foil'); K.add(elbow([[-.22, r + .13, .1], [-.22, r + .13, L - .1]], .022, .1), 'cable'); K.add(elbow([[-.15, r + .13, .1], [-.15, r + .13, L - .1]], .022, .1), 'cable')
def bags(K, P, rows=2, seed=0, skip=lambda x, z: False):
    """Courses of filled regolith bags along a ground polyline (x,z)."""
    r = rng(f'bags{seed}'); m = g.sphere(1, 12, 8) if K.lod else g.sphere(1, 20, 12); V = m.V; q = np.sign(V) * np.abs(V) ** .62; V = q * [.33, .115, .20]; V[:, 1] *= 1 - .25 * (np.abs(q[:, 0]) > .8); V = V + g.norm(V) * (.018 * g.fbm(V, 7, 3, seed=2))[:, None]; m = g.Mesh(V, m.F).smooth(60); P = np.asarray(P, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; Ms = []
    for k in range(rows):
        for s in np.arange(.3 + .31 * (k % 2), d[-1] - .2, .63):
            x, z = np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1]); x1, z1 = np.interp(s + .05, d, P[:, 0]), np.interp(s + .05, d, P[:, 1])
            if skip(x, z): continue
            Ms.append(g.T(x + r.normal(0, .025), .10 + .2 * k + r.normal(0, .012), z + r.normal(0, .025)) @ g.R('y', np.degrees(np.arctan2(-(z1 - z), x1 - x)) + r.normal(0, 7)) @ g.R('x', r.normal(0, 5)) @ g.R('z', r.normal(0, 4)) @ g.S(r.uniform(.93, 1.08), r.uniform(.9, 1.1), r.uniform(.93, 1.08)))
    if Ms: K.add(_inst(m, Ms), 'bag')
def capsule_path(cx, cz, L, r, yaw, n=80):
    a = np.radians(yaw); d = np.array([np.sin(a), np.cos(a)]); e = np.array([d[1], -d[0]]); t = np.linspace(0, 2 * np.pi, n); return np.array([[cx, cz] + d * (np.sign(np.sin(q)) * (L / 2 - r) * (abs(np.sin(q)) > .001) + np.sin(q) * r) + e * np.cos(q) * r for q in t])

#§airlock
def airlock(K):
    """Main lock. Local frame: front plane z=0 facing +Z_local (= world -Z), y=0 ground."""
    from shapely.geometry import Polygon, LineString, box as sbox
    W, H, y0 = 4.6, 3.6, .22; yc = y0 + H / 2; C = g.rrect(W, H, .8, 10); dy = DOOR['floor_y'] + DOOR['height'] / 2; dw, dh = DOOR['width'], DOOR['height']; mv = lambda m, x=0, y=0, z=0: m.move(x, y, z)
    with K.at(g.T(0, 0, 22) @ g.R('y', 180)):
        core = g.extrude(g.rrect(W - .1, H - .1, .75, 10), 4.2, .03).move(0, yc, -2.2); ch = g.box(2.5, 2.55, 3.5).move(0, DOOR['floor_y'] + 1.275, -2.1); hole = g.extrude(g.rrect(dw, dh, .26), 1.2).move(0, dy, -.4); K.add(g.diff(core, ch, hole), 'grey')
        Cs = np.c_[C[:, 0], C[:, 1]]; per = np.linalg.norm(np.roll(Cs, -1, 0) - Cs, axis=1).sum(); n = 14; e = np.linspace(0, per, n + 1) + .33
        for j, (z0, z1) in enumerate(((-1.55, -.32), (-2.85, -1.565), (-4.15, -2.865))):
            for i in range(n): K.add(wrap(Cs, e[i] + .007, e[i + 1] - .007, z0, z1, .045, .012), 'white' if (i * 5 + j * 3) % 9 else 'ivory', g.T(0, yc, 0))
        fr = g.diff(g.extrude(g.rrect(W + .12, H + .12, .84, 12), .30, .05, 4).move(0, yc, -.17), hole); K.add(fr, 'white')
        base = Polygon(g.rrect(W - .14, H - .14, .72, 10) + [0, yc]); dr_ = Polygon(g.rrect(dw + .62, dh + .62, .5, 8) + [0, dy]); f = base.difference(dr_)                         # face skin split into bolted panels
        cuts = [sbox(-9, 1.30, 9, 1.312), sbox(-9, 2.36, 9, 2.372), sbox(-9, 3.16, 9, 3.172), sbox(-.006, 3, .006, 9), sbox(-9, .40, 9, .41)]
        for c in cuts: f = f.difference(c)
        for i, q in enumerate(sorted(f.geoms, key=lambda q: (round(q.centroid.x, 2), q.centroid.y))):
            q = q.buffer(-.006).simplify(.002); P = np.array(q.exterior.coords)[:-1]
            if q.area < .02: continue
            K.add(g.extrude(P if Polygon(P).exterior.is_ccw else P[::-1], .04, .009, 2).move(z=-.005), ('white', 'ivory', 'white', 'grey')[i % 4]); b = np.array(q.buffer(-.045).exterior.coords); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(b, axis=0), axis=1))]; s = np.linspace(0, d[-1], max(5, int(d[-1] / .21)), endpoint=False); bolts(K, np.c_[np.interp(s, d, b[:, 0]), np.interp(s, d, b[:, 1]), s * 0 + .015], [(0, 0, 1)] * len(s), .8)
        K.add(ring(dw + .26, dh + .26, .39, .25, .30, .045, 10).move(0, dy, .06), 'grey'); K.add(ring(dw + .46, dh + .46, .48, .05, .24, .012, 10).move(0, dy, .06), 'yellow'); K.add(ring(dw + .04, dh + .04, .28, .05, .10, .02, 10).move(0, dy, .13), 'rubber'); q = g.rrect(dw + .26, dh + .26, .39, 5); q = np.concatenate([np.linspace(a, b, max(1, int(np.linalg.norm(b - a) / .2)), endpoint=False) for a, b in zip(q, np.roll(q, -1, 0))]); bolts(K, np.c_[q[:, 0], q[:, 1] + dy, q[:, 0] * 0 + .21], [(0, 0, 1)] * len(q), 1.25)
        for s in (-1, 1):
            K.add(g.box(.035, 1.5, .02, .008, 1).move(s * (dw / 2 + .135), dy + .1, .213), 'led_s'); K.add(elbow([[s * 1.30, 1.0, .02], [s * 1.30, 1.0, .12], [s * 1.30, 1.95, .12], [s * 1.30, 1.95, .02]], .02, .06), 'yellow'); [K.add(g.cyl(.045, .014, .004, 16, 'z').move(s * 1.30, y, .022), 'steel') for y in (1.0, 1.95)]
        with K.at(g.T(0, 0, 0)):                                                                                                                       # hood with down-light
            K.add(g.box(2.5, .07, .72, .025).rot('x', 7).move(0, 3.13, .36), 'grey'); K.add(g.box(2.1, .025, .10, .008, 1).move(0, 3.075, .45), 'led_w'); [K.add(plate([[0, 0], [.6, 0], [0, -.26]], .03).rot('y', -90).move(x, 3.09, .02), 'steel') for x in (-1.1, 0, 1.1)]
        K.add(label('a01', .84, .27).move(-1.64, 2.86, .018), 'label') if False else K.add(label('a01', 1.0, .32).move(.0, 3.44, .018), 'label'); K.add(label('warn', .5, .16).move(1.72, 2.16, .018), 'label'); K.add(label('data', .2, .2).move(1.52, 1.86, .018), 'label'); K.add(label('data2', .16, .16).move(1.86, 1.86, .018), 'label'); K.add(label('exit', .5, .12).move(1.72, 1.5, .018), 'label')
        with K.at(g.T(1.0 + .06, 1.52, .09)): K.add(g.box(.17, .32, .08, .014), 'dark'); K.add(label('scr', .125, .115).move(0, .07, .0412), 'screen'); [K.add(g.box(.026, .02, .012, .004, 1).move(-.04 + .04 * i, -.03 - .032 * j, .043), 'ivory') for i in range(3) for j in range(3)]
        px, pw, ph = -LOGO_PANEL['center'][0], LOGO_PANEL['w'], LOGO_PANEL['h']; K.add(g.box(pw + .06, ph + .06, .05, .012).move(px, LOGO_PANEL['center'][1] - .02 + .02, .04), 'grey'); K.add(g.box(pw, ph, .05, .008).move(px, LOGO_PANEL['center'][1], .055), 'white')
        for j in range(4): K.add(elbow([[-1.86 + .085 * j, .34, .06], [-1.86 + .085 * j, 1.18 + .07 * j, .06], [-1.62 + .11 * j, 1.62, .06], [-1.62 + .11 * j, 2.2, .06]], .022 - .004 * (j % 2), .1), ('foil', 'cable', 'steel', 'cable')[j]); 
        for y in (.62, 1.02, 1.9): K.add(g.box(.42, .035, .05, .008, 1).move(-1.68, y, .045), 'alu')
        for j in range(3): K.add(g.cyl(.052, .05, .01, 20, 'z').move(-1.98 + .0, 1.42 + .17 * j, .035), 'steel'); K.add(g.cyl(.036, .10, .008, 18, 'z').move(-1.98, 1.42 + .17 * j, .07), ('orange', 'alu', 'yellow')[j])
        K.add(g.box(.44, .56, .16, .02).move(1.74, .84, .08), 'grey'); K.add(g.box(.38, .24, .02, .006, 1).move(1.74, .96, .165), 'dark'); [K.add(g.box(.36, .012, .03, .004, 1).move(1.74, .66 + .026 * j, .165), 'alu') for j in range(5)]; K.add(pipe([[1.74, .56, .1], [1.76, .38, .16], [1.9, .16, .3], [2.3, .06, .5], [3.0, .10, .4], [3.6, .1, -.6]], .032), 'cable')
        for s in (-1, 1):                                                                                                                              # flood lights
            K.add(elbow([[s * 1.9, 3.55, -.3], [s * 1.9, 3.98, -.3], [s * 1.9, 4.02, .02]], .025, .08), 'steel')
            with K.at(g.T(s * 1.9, 4.0, .12) @ g.R('x', 28)): K.add(g.box(.44, .2, .14, .03), 'dark'); K.add(g.box(.38, .14, .012, .005, 1).move(z=.073), 'led_w'); [K.add(g.box(.012, .19, .06, .004, 1).move(-.18 + .06 * i, 0, -.09), 'dark') for i in range(7)]
        for x in (-1.0, .7): K.add(g.box(1.1, .42, .9, .05).move(x, y0 + H + .24, -1.8), 'ivory'); [K.add(g.box(.9, .02, .02, .005, 1).move(x, y0 + H + .12 + .05 * j, -1.34), 'dark') for j in range(6)]
        rail(K, [[-1.7, 3.8, -.6], [-1.7, 4.55, -.6], [1.7, 4.55, -.6], [1.7, 3.8, -.6]]) if False else None; K.add(g.cyl(.012, 1.9, 0, 8).move(-1.5, 4.7, -3.2), 'steel'); K.add(g.cyl(.05, .25, .01, 14).move(-1.5, 3.9, -3.2), 'steel')
        # chamber
        K.add(g.box(.16, .05, 2.6, .015, 1).move(-.8, 2.95, -2.0), 'led_w'); K.add(g.box(.16, .05, 2.6, .015, 1).move(.8, 2.95, -2.0), 'led_w'); K.add(g.diff(g.box(2.46, 2.52, 3.46), g.box(2.38, 2.44, 9)).move(0, 1.715, -2.1), 'cabin'); K.add(g.box(2.4, 2.46, .05).move(0, 1.715, -3.82), 'cabin'); K.add(ring(1.2, 2.0, .35, .16, .12, .03).move(0, 1.62, -3.76), 'grey'); K.add(g.box(2.4, .03, 3.4).move(0, DOOR['floor_y'] + .01, -2.1), 'dark')
        for s in (-1, 1): K.add(g.box(.34, .06, 2.0, .02).move(s * 1.0, .92, -2.2), 'orange'); [K.add(g.box(.06, .9, .5, .02).move(s * 1.16, 1.9, -1.2 - .7 * j), 'grey') for j in range(3)]
        porthole(K, .17, g.T(0, 2.05, -3.79), 2)
        # deck, stairs, rails
        D_, fy = 2.0, DOOR['floor_y']; 
        for x in (-1.72, 1.72): K.add(g.box(.07, .14, D_, .012).move(x, fy - .07, D_ / 2 + .02), 'steel')
        for z in (.06, D_ / 2, D_): K.add(g.box(3.5, .12, .06, .012).move(0, fy - .08, z), 'steel')
        K.add(_inst(g.box(3.4, .032, .006), [g.T(0, fy - .018, .06 + .032 * i) for i in range(int(D_ / .032))]), 'alu'); K.add(_inst(g.box(.006, .02, D_), [g.T(-1.68 + .12 * i, fy - .014, D_ / 2 + .02) for i in range(29)]), 'alu'); K.add(g.box(3.5, .045, .05, .008).move(0, fy - .015, D_ + .02), 'yellow')
        for x in (-1.68, 1.68):
            for z in (.35, D_ - .1): K.add(g.cyl(.04, fy + .2, .006, 14).move(x, fy / 2 - .12, z), 'steel'); K.add(g.cyl(.15, .03, .008, 24).move(x, .06, z), 'steel')
            rail(K, [[x, fy, .12], [x, fy + 1.05, .12], [x, fy + 1.05, D_ - .02], [x, fy, D_ - .02]], .021); K.add(elbow([[x, fy + .55, .12], [x, fy + .55, D_ - .02]], .014, .1), 'alu'); K.add(g.cyl(.021, 1.05, 0, 10).move(x, fy + .52, D_ / 2), 'alu')
        for j in range(3):
            y = fy - .13 * (j + 1); z = D_ + .19 + .29 * j; K.add(_inst(g.box(1.9, .026, .006), [g.T(0, y - .013, z - .13 + .03 * i) for i in range(10)]), 'alu'); K.add(g.box(1.96, .04, .03, .006, 1).move(0, y - .012, z + .15), 'yellow'); [K.add(g.box(.03, .05, .31, .006, 1).move(s * .97, y - .02, z), 'steel') for s in (-1, 1)]
        for s in (-1, 1): K.add(plate([[0, 0], [1.02, -.45], [1.02, -.56], [0, -.13]], .035).rot('y', -90).move(s * 1.01, fy, D_), 'steel'); K.add(elbow([[s * 1.01, fy - .02, D_ + .06], [s * 1.01, fy + .95, D_ + .06], [s * 1.01, fy + .5, D_ + .98], [s * 1.01, .02, D_ + .98]], .021, .08), 'alu')
        for s in (-1, 1): [K.add(g.cyl(.11, .5, .02, 24).move(s * 1.7, .2, -z), 'steel') for z in (.7, 3.7)]
def door_leaf(K, k):
    """Sliding hatch (k 0 closed .. 1 open)."""
    dy = DOOR['floor_y'] + DOOR['height'] / 2; dw, dh = DOOR['width'], DOOR['height']
    with K.at(g.T(0, 0, 22) @ g.R('y', 180) @ g.T(-k * (dw + .1), dy, -.24 - .10 * float(k > 0) * 0)):
        K.add(g.extrude(g.rrect(dw + .1, dh + .1, .3), .12, .02), 'ivory'); q = g.rrect(dw - .22, dh * .30, .10, 5)
        for y, h in ((-.80, .44), (.0, .0), (.86, .36)):
            if h: K.add(g.extrude(g.rrect(dw - .26, h, .09, 5), .05, .016).move(0, y, .07), 'white')
        K.add(g.box(dw - .02, .09, .05, .014).move(0, -.50, .075), 'steel'); K.add(g.box(dw - .02, .09, .05, .014).move(0, .60, .075), 'steel'); porthole(K, .19, g.T(0, .24, .06), 1, 'grey'); K.add(g.torus(.15, .017, 40, 10, 'z').move(0, -.22, .16), 'yellow'); [K.add(g.cyl(.011, .28, 0, 8).rot('z', a).move(0, -.22, .16), 'steel') for a in (0, 60, 120)]; K.add(g.cyl(.045, .12, .01, 20, 'z').move(0, -.22, .11), 'steel'); K.add(label('haz', dw - .1, .085).move(0, -1.10, .0625), 'label'); K.add(label('warn', .42, .13).move(-.34, -.22, .0625), 'label') if False else K.add(label('warn', .36, .115).move(-.46, .24, .0625), 'label'); K.add(label('data', .17, .17).move(.47, .24, .0625), 'label')

#§modules
def hub(K):
    x, z, r = HUB; H = 4.5; y0 = .35; C = _circ(r); per = 2 * np.pi * r; n = 18
    with K.at(g.T(x, y0, z) @ g.R('x', -90)):                                                                   # local z = world up, local -y = world +z
        K.add(g.cyl(r, H, .03, 128, 'z').move(z=H / 2), 'dark')
        for j, (a, b) in enumerate(((.02, 1.45), (1.465, 3.15), (3.165, H - .02))):
            for i in range(n):
                s0 = per * i / n; K.add(wrap(C, s0 + .008, s0 + per / n - .008, a, b, .05, .014), 'white' if (i * 7 + j * 5) % 11 not in (2, 6) else ('ivory' if j else 'grey')); q = [(s0 + .07 + (per / n - .14) * u, v) for u in np.linspace(0, 1, 6) for v in (a + .07, b - .07)] + [(s0 + u, a + (b - a) * v) for u in (.07, per / n - .07) for v in (.25, .5, .75)]; t = np.array([k[0] for k in q]) / r; nn = np.c_[np.cos(t), np.sin(t), t * 0]; bolts(K, nn * (r + .05) + np.c_[t * 0, t * 0, [k[1] for k in q]], nn, 1.3)
        for zz in (1.457, 3.157, 0.0, H): K.add(g.torus(r + .035, .03, 128, 8, 'z').move(z=zz), 'steel')
        for i in range(n):
            t = (i + .5) / n * 2 * np.pi; w = np.array([np.cos(t), np.sin(t), 0]); wx, wz = w[0], -w[1]
            if wz < .55 and i % 2 == 0 and not (abs(wx) < .4 and wz < -.6) and abs(wz) < .98: M_ = on(w * (r + .05) + [0, 0, 2.32], w, (0, 0, 1)); window(K, .74, .92, .2, M_, i)
        prof = [(r + .04, H), (r + .10, H + .05), (r + .10, H + .16), (r + .02, H + .22)] + [(r * np.cos(a) * .985, H + .22 + 1.25 * np.sin(a)) for a in np.linspace(.06, 1.32, 16)] + [(0.9, H + 1.47)]
        K.add(g.lathe(prof, 128, 'z').smooth(40), 'white')
        for i in range(12): t = 2 * np.pi * i / 12; c = np.array([[p[0] + .012, p[1] + .01] for p in prof[4:]]); K.add(g.tube(np.c_[c[:, 0] * np.cos(t), c[:, 0] * np.sin(t), c[:, 1]], 1., profile=g.rrect(.09, .05, .012, 2), up=(0, 0, 1)).smooth(40), 'grey')
        K.add(g.cyl(1.0, .5, .06, 64, 'z').move(z=H + 1.62), 'grey')
        for i in range(8): t = 2 * np.pi * (i + .5) / 8; w = np.array([np.cos(t), np.sin(t), 0]); window(K, .44, .30, .07, on(w * 1.0 + [0, 0, H + 1.64], w, (0, 0, 1)), i, 'white')
        K.add(g.lathe([(1.08, H + 1.86), (1.10, H + 1.92), (.7, H + 2.06), (0, H + 2.12)], 48, 'z').smooth(40), 'white')
        c = [[(r + .75) * np.cos(t), (r + .75) * np.sin(t), H + 1.05] for t in np.linspace(.3, 2.7, 24)]
    with K.at(g.T(x, 0, z)):
        for i in range(12): t = 2 * np.pi * (i + .3) / 12; K.add(g.cyl(.10, .6, .01, 18).move(3.6 * np.cos(t), .2, 3.6 * np.sin(t)), 'steel')
        for i, (a, w, h, d) in enumerate(((-62, .9, 1.2, .5), (-118, .7, .9, .45), (-140, .8, 1.5, .5), (-40, .6, .8, .4))): t = np.radians(a); nn = np.array([np.cos(t), 0, np.sin(t)]); M_ = on(nn * (r + .05 + d / 2) + [0, .55 + h / 2, 0], nn); K.add(g.box(w, h, d, .03), ('ivory', 'grey', 'white', 'grey')[i], M_); K.add(_inst(g.box(w * .8, .012, .03, .004, 1), [M_ @ g.T(0, -h * .32 + .035 * j, d / 2) for j in range(8)]), 'dark'); K.add(label(('o2', 'data', 'h2o', 'data2')[i], w * .4, w * .2 if i in (0, 2) else w * .4).move(0, h * .25, d / 2 + .003), 'label', M_)
        t = np.radians(-74); nn = np.array([np.cos(t), 0, np.sin(t)]); tt = np.array([-nn[2], 0, nn[0]]); A_ = nn * (r + .28)
        for s in (-1, 1): K.add(g.cyl(.022, 5.2, 0, 10).move(*(A_ + tt * .23 * s + [0, 2.9, 0])), 'alu')
        for j in range(17): K.add(g.tube(np.array([A_ - tt * .23, A_ + tt * .23]) + [0, .45 + .3 * j, 0], .014, 8), 'alu')
        for a in (-101, -52, -160): t = np.radians(a); nn = np.array([np.cos(t), 0, np.sin(t)]); K.add(elbow([nn * (r + .12) + [0, .1, 0], nn * (r + .12) + [0, 5.0, 0], nn * (r - .5) + [0, 5.35, 0]], .055, .2), 'foil'); [K.add(g.box(.2, .05, .16, .01, 1), 'steel', on(nn * (r + .1) + [0, y, 0], nn)) for y in (.8, 2.0, 3.45, 4.6)]
def tower(K):
    x, z, r, H = TOWER
    inflatable(K, H - .5, r, g.T(x, (H - .5) / 2 + .25, z) @ g.R('x', -90), wins=[(-90 + a, zz, .36) for zz in (-1.6, 1.35) for a in (-62, -34, -4, 26, 56)], seed=40, re=2.5, hoop=1.0, nl=26)
    with K.at(g.T(x, H - .1, z)):
        K.add(g.cyl(2.75, .16, .03, 72), 'grey'); q = [[2.6 * np.cos(t), .9, 2.6 * np.sin(t)] for t in np.linspace(0, 2 * np.pi, 48, endpoint=False)]; K.add(g.tube(q, .022, 8, closed=True), 'alu'); K.add(g.tube(np.array(q) * [1, .55, 1], .014, 8, closed=True), 'alu'); [K.add(g.cyl(.02, .85, 0, 8).move(p[0], .47, p[2]), 'alu') for p in q[::4]]; K.add(g.box(1.2, .8, .9, .06).move(-.7, .5, .3), 'ivory'); K.add(g.cyl(.55, .75, .05, 40).move(.9, .45, .5), 'white'); K.add(g.cyl(.03, 2.6, 0, 10).move(.3, 1.4, -1.2), 'steel'); K.add(g.box(.2, .3, .1, .02).move(.3, 2.1, -1.2), 'white'); K.add(g.box(.16, .26, .1, .02).move(.3, 2.5, -1.2), 'white')
def lab(K):
    x, z, L, r, yaw = LAB; y = r + .55; C = _circ(r); per = 2 * np.pi * r; n = 12; M_ = g.T(x, y, z) @ g.R('y', yaw)
    with K.at(M_):
        K.add(g.cyl(r, L, .03, 96, 'z'), 'dark'); e = np.linspace(-L / 2, L / 2, 6)
        for j in range(5):
            for i in range(n):
                s0 = per * i / n; K.add(wrap(C, s0 + .008, s0 + per / n - .008, e[j] + .008, e[j + 1] - .008, .045, .013), ('white', 'white', 'ivory', 'white', 'grey')[(i * 3 + j * 7) % 5 if (i + j) % 3 == 0 else 0]); q = [(s0 + u, v) for u in (.07, per / n / 2, per / n - .07) for v in np.linspace(e[j] + .07, e[j + 1] - .07, 5)]; t = np.array([k[0] for k in q]) / r; nn = np.c_[np.cos(t), np.sin(t), t * 0]; bolts(K, nn * (r + .045) + np.c_[t * 0, t * 0, [k[1] for k in q]], nn, 1.3)
        for s in (-1, 1): K.add(g.lathe([(r + .06, 0), (r + .06, .1), (r, .16), (1.5, .75), (1.3, .8), (1.3, 1.0), (0, 1.0)], 96, 'z').tf(np.diag([1, 1, s, 1.])).move(z=s * L / 2).smooth(35), 'white'); K.add(g.torus(1.32, .07, 72, 12, 'z').move(z=s * (L / 2 + .95)), 'steel')
        for k, (a, zz) in enumerate(((172, -2.8), (172, 0), (172, 2.8), (8, -1.9), (8, 1.9))): t = np.radians(a); nn = np.array([np.cos(t), np.sin(t), 0]); window(K, 1.0, .62, .16, on(nn * (r + .05) + [0, 0, zz], nn), k)
        for zz in np.linspace(-L / 2 + .8, L / 2 - .8, 4): K.add(g.box(3.0, .16, .22, .03).move(0, -r - .02, zz), 'steel'); [K.add(g.cyl(.07, .9, .01, 16).move(s * 1.35, -r - .4, zz), 'steel') for s in (-1, 1)]; [K.add(g.cyl(.22, .05, .01, 24).move(s * 1.35, -r - .5, zz), 'steel') for s in (-1, 1)]
        radiators(K, g.T(0, r + .1, 0), 5, 1.5)
def radiators(K, tf, n=5, w=1.25, h=1.9):
    with K.at(tf):
        for i in range(n):
            m = g.box(w - .05, h, .035, .01).move((i - (n - 1) / 2) * w, h / 2 + .32, 0) if True else None; K.add(m, 'white'); X = (i - (n - 1) / 2) * w; K.add(_inst(g.box(.02, h - .1, .012, .004, 1), [g.T(X - w / 2 + .12 + .125 * j, h / 2 + .32, .02) for j in range(int((w - .2) / .125) + 1)]), 'alu')
        for y in (.24, h + .38): K.add(g.cyl(.045, n * w + .1, .01, 14, 'x').move(0, y, 0), 'foil')
        for s in (-1, 1): K.add(g.cyl(.035, h + .5, .01, 12).move(s * n * w / 2, h / 2 + .1, 0), 'steel'); K.add(pipe([[s * n * w / 2, .24, 0], [s * (n * w / 2 + .15), .12, .2], [s * (n * w / 2 + .1), -.3, .6]], .03), 'foil')
def dome(K):
    """Geodesic glass greenhouse with planting inside."""
    x, z, R_ = DOME; r = rng('dome'); f = 4; p = (1 + 5 ** .5) / 2; I = g.norm(np.array([[0, 1, p], [0, -1, p], [0, 1, -p], [0, -1, -p], [1, p, 0], [-1, p, 0], [1, -p, 0], [-1, -p, 0], [p, 0, 1], [-p, 0, 1], [p, 0, -1], [-p, 0, -1]], float)); I = I @ g.R('x', np.degrees(np.arctan(1 / p)))[:3, :3].T; from scipy.spatial import ConvexHull; T_ = ConvexHull(I).simplices; V = []; F = []
    for t in T_:
        a, b, c = I[t]; b0 = len(V); idx = {}
        for i in range(f + 1):
            for j in range(f + 1 - i): idx[i, j] = b0 + len(idx); V.append(g.norm(a + (b - a) * i / f + (c - a) * j / f))
        for i in range(f):
            for j in range(f - i): F.append((idx[i, j], idx[i + 1, j], idx[i, j + 1])); 
            for j in range(f - i - 1): F.append((idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]))
    m = g.Mesh(V, F).weld(1e-5); V = m.V.copy(); c = V[m.F].mean(1); F = m.F[c[:, 1] > -.02]; used = np.unique(F); low = used[V[used, 1] < .13]; V[low, 1] = 0; V[low] = g.norm(V[low]); V = V * R_; yb = .72
    n_ = g.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])); F = np.where(((n_ * V[F].mean(1)).sum(1) < 0)[:, None], F[:, ::-1], F); E_ = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    with K.at(g.T(x, yb, z)):
        G = []
        for t in F: q = V[t]; c = q.mean(0); q = c + (q - c) * .955; nn = g.norm(np.cross(q[1] - q[0], q[2] - q[0])); nn = g.norm(nn + r.normal(0, .006, 3)); G.append(g.Mesh(q + nn * .02, [[0, 1, 2]], [nn] * 3))
        K.add(g.join(G), 'domeglass')
        for a, b in E_: A_, B_ = V[a], V[b]; u = g.norm(A_ + B_); d = g.norm(B_ - A_); K.add(g.tube(np.array([A_ + d * .1, B_ - d * .1]), 1., profile=g.rrect((.085, .115)[K.lod], .13, .018, 3), up=u).smooth(40), 'white'); K.lod or K.add(g.tube(np.array([A_ + d * .12, B_ - d * .12]) + u * .068, 1., profile=g.rrect(.05, .02, .004, 2), up=u).smooth(40), 'grey')
        nd = np.unique(F); K.add(_inst(g.cyl(.17, .15, .03, 28, 'z').smooth(35), [on(V[i], V[i]) for i in nd]), 'alu'); bp = []; bn = []
        for i in nd: u = g.norm(V[i]); M_ = on(V[i], u); a = np.radians(np.arange(6) * 60); bp += list((M_ @ np.c_[.115 * np.cos(a), .115 * np.sin(a), a * 0 + .075, a * 0 + 1].T).T[:, :3]); bn += [u] * 6
        bolts(K, bp, bn, 1.6)
        prof = []; k = 9
        for i in range(k): y = -yb - .15 + (yb + .15) * i / k; h = (yb + .15) / k; prof += [(R_ + .20 + .022 * np.sin(np.pi * q), y + h * q) for q in (.02, .25, .5, .75, .98)]
        K.add(g.lathe(prof + [(R_ + .2, .02), (R_ + .16, .06), (R_ - .25, .06), (R_ - .25, -yb - .1)], 160).smooth(50), 'regolith'); K.add(g.lathe([(R_ + .10, .06), (R_ + .10, .16), (R_ + .06, .19), (R_ - .10, .19), (R_ - .14, .16), (R_ - .14, .06)], 128, closed=True).smooth(35), 'white'); t = np.linspace(0, 2 * np.pi, 90, endpoint=False); bolts(K, np.c_[(R_ + .10) * np.cos(t), t * 0 + .11, (R_ + .10) * np.sin(t)], np.c_[np.cos(t), t * 0, np.sin(t)], 1.6)
        K.add(g.cyl(R_ - .2, .1, 0, 96).move(y=-yb + .1), 'tray'); plants(K, R_, -yb + .15)
def _leaf(L, w, droop, fold=.25, n=5, tip=1.):
    s = np.linspace(0, 1, n); wd = w * np.sin(np.pi * np.clip(s * .93 + .05, 0, 1)) ** .75 * (1 - .25 * s * tip); y = L * (np.sin(1.25 * s) * .62 - droop * s ** 2.2); z = L * s * .93; V = np.stack([np.stack([-wd, y + fold * wd, z], 1), np.stack([wd * 0, y, z], 1), np.stack([wd, y + fold * wd, z], 1)], 1).reshape(-1, 3); return g.Mesh(V, g.grid_faces(n, 3)).smooth(80)
def plants(K, R_, y0):
    r = rng('plants')
    def rosette(n, L, w, dr0, dr1, up=0.): return g.join([_leaf(L * r.uniform(.7, 1.1), w * r.uniform(.8, 1.15), r.uniform(dr0, dr1)).tf(g.R('y', i * 137.5 + r.normal(0, 9)) @ g.T(0, up * i / n, .01) @ g.R('x', -r.uniform(5, 55) * (1 - i / n) * .9)) for i in range(n)])
    def vine(H): c = np.c_[.05 * np.sin(np.linspace(0, 5, 9)), np.linspace(0, H, 9), .05 * np.cos(np.linspace(0, 4, 9))]; lv = g.join([_leaf(r.uniform(.22, .42), r.uniform(.07, .12), r.uniform(.3, .9), n=4).tf(g.T(0, H * (.04 + .96 * i / 86), 0) @ g.R('y', i * 137.5) @ g.R('x', r.uniform(-25, 25))) for i in range(86)]); return g.tube(c, .012, 6), lv
    def palm(H, n, L): return g.tube(np.c_[np.zeros(6), np.linspace(0, H, 6), .06 * np.sin(np.linspace(0, 3, 6))], np.linspace(.07, .045, 6), 9), g.join([_leaf(L * r.uniform(.7, 1.1), .062, r.uniform(.45, 1.15), .35, 7).tf(g.T(0, H, 0) @ g.R('y', i * 137.5) @ g.R('x', -r.uniform(-5, 50))) for i in range(n)])
    let = [rosette(18, .27, .075, .15, .7) for _ in range(4)]; vin = [vine(r.uniform(2.0, 3.1)) for _ in range(5)]; pal = [palm(1.9, 46, 1.05), palm(1.1, 40, .90), palm(2.6, 52, 1.10)]
    for i, (px, pz, k, s) in enumerate(((0, 0, 2, 1.45), (1.35, .8, 0, 1.2), (-1.1, 1.1, 1, 1.4), (.5, -1.5, 1, 1.25), (-1.4, -.8, 0, 1.1), (1.5, -.9, 2, .95), (-.3, 1.7, 0, .9))): st, lv = pal[k]; Mx = g.T(px, y0 + .45, pz) @ g.R('y', 70 * i) @ g.S(s); K.add(st, 'stem', Mx); K.add(lv, 'leafb' if i % 2 else 'leafa', Mx)
    K.add(g.lathe([(2.3, 0), (2.3, .5), (2.2, .52), (2.1, .46), (0, .46)], 64).move(y=y0).smooth(35), 'tray'); K.add(g.cyl(2.1, .04, 0, 48).move(y=y0 + .46), 'soil'); K.add(_inst(rosette(12, .3, .06, .1, .7), [g.T(q * np.cos(a), y0 + .47, q * np.sin(a)) @ g.R('y', np.degrees(a) * 3) for q, a in zip(r.uniform(.5, 2.0, 46), r.uniform(0, 6.28, 46))]), 'leafa')
    for rad_, tiers in ((3.55, (.55, 1.25, 1.95)), (5.15, (.5, 1.15))):                                          # curved hydroponic racks
        for a0 in np.arange(0, 360, 60) + (12 if rad_ < 4 else 34):
            t = np.radians(np.linspace(a0, a0 + 44, 14)); Pm = lambda a, y, d=0: np.array([(rad_ + d) * np.cos(a), y0 + y, (rad_ + d) * np.sin(a)])
            for ty in tiers:
                K.add(g.tube(np.array([Pm(a, ty) for a in t]), 1., profile=g.rrect(.42, .10, .02, 2), up=(0, 1, 0)).smooth(40), 'tray'); K.add(g.tube(np.array([Pm(a, ty + .052) for a in t[0:]]), 1., profile=g.rrect(.36, .012, .004, 2), up=(0, 1, 0)).smooth(40), 'soil'); K.add(g.tube(np.array([Pm(a, ty + .56) for a in t[1:-1]]), 1., profile=g.rrect(.05, .022, .006, 2), up=(0, 1, 0)).smooth(40), 'grow'); K.add(g.tube(np.array([Pm(a, ty + .585) for a in t[1:-1]]), 1., profile=g.rrect(.24, .02, .006, 2), up=(0, 1, 0)).smooth(40), 'tray'); aa = np.linspace(t[0] + .03, t[-1] - .03, 13)
                for j in range(4): q = [g.T(*Pm(a, ty + .055, d)) @ g.R('y', r.uniform(0, 360)) @ g.S(r.uniform(.8, 1.25)) for i, a in enumerate(aa) for d in (-.1, .1) if r.integers(4) == j]; K.add(_inst(let[j], q), ('leafa', 'leafc', 'leafa', 'leafb')[j]) if q else None
            for a in (t[0], t[6], t[-1]): [K.add(g.cyl(.018, tiers[-1] + .62, 0, 8).move(*(Pm(a, (tiers[-1] + .62) / 2, d))), 'alu') for d in (-.2, .2)]
    spots = [(4.35, a) for a in np.radians(np.arange(0, 360, 8))] + [(5.75, a) for a in np.radians(np.arange(3, 360, 9.5))]
    for i, (q_, a) in enumerate(spots):
        if i % 9 == 8: continue
        st, lv = vin[i % 5]; Mx = g.T(q_ * np.cos(a), y0, q_ * np.sin(a)) @ g.S(1, .62 if q_ > 5 else 1, 1) @ g.R('y', 40 * i) @ g.S(r.uniform(.85, 1.15)); K.add(st, 'stem', Mx); K.add(lv, 'leafb' if i % 3 else 'leafa', Mx); K.add(_inst(g.sphere(.035, 12, 8), [Mx @ g.T(*(r.normal(0, .1, 3) * [1, 0, 1] + [0, r.uniform(.4, 1.6), 0])) for _ in range(5)]), 'fruit')
    for a in range(0, 360, 45): t = np.radians(a); P = np.array([[q * np.cos(t), np.sqrt(max((R_ - .55) ** 2 - q * q, 0)) , q * np.sin(t)] for q in np.linspace(1.0, 5.0, 9)]); K.add(g.tube(P[2:6], 1., profile=g.rrect(.06, .03, .008, 2), up=(0, 1, 0)).smooth(40), 'grow'); K.add(g.tube(P[1:7] + [0, .05, 0], 1., profile=g.rrect(.20, .05, .01, 2), up=(0, 1, 0)).smooth(40), 'alu')
def tanks(K):
    x, z = TANKS; r, L = .68, 3.3
    with K.at(g.T(x, 0, z) @ g.R('y', 90)):
        for i, (k, key, lb) in enumerate(((-1.62, 'white', 'ch4'), (0., 'ivory', 'o2'), (1.62, 'white', 'h2o'))):
            a = np.linspace(0, np.pi / 2, 12); pr = [(r * np.sin(t), -L / 2 + r * .62 * (1 - np.cos(t))) for t in a]; pr += [(p[0], -p[1]) for p in pr[::-1]]
            with K.at(g.T(k, r + .42, 0)):
                K.add(g.lathe(pr, 72, 'z').smooth(40), key); [K.add(g.torus(r + .004, .012, 72, 8, 'z').move(z=q), 'steel') for q in (-1.05, 0, 1.05)]; [K.add(g.lathe([(r + .012, -.045), (r + .022, -.04), (r + .022, .04), (r + .012, .045)], 72, 'z').smooth(40).move(z=q), 'steel') for q in (-.72, .72)]
                for q in (-.72, .72): K.add(plate([[-.62, -.98], [.62, -.98], [.52, -.35], [.3, -.62], [0, -.70], [-.3, -.62], [-.52, -.35]], .09, .012).move(z=q), 'grey')
                nn = np.array([-1., .25, 0]); nn /= np.linalg.norm(nn); K.add(label(lb, .62, .30), 'label', on(nn * (r + .006), nn)) if False else None; K.add(label(lb, .56, .27).move(0, .08, 0), 'label', g.T(0, 0, L / 2 + .006) @ g.R('y', 0)); K.add(g.cyl(.10, .16, .01, 20).move(0, r + .05, .5), 'steel'); K.add(g.cyl(.16, .035, .008, 24).move(0, r + .13, .5), 'steel'); K.add(g.torus(.09, .012, 28, 8).move(0, r + .28, -.4), 'orange'); K.add(g.cyl(.02, .3, 0, 10).move(0, r + .14, -.4), 'steel'); K.add(elbow([[0, r + .02, -.4], [0, r + .2, -.4], [0, r + .2, -L / 2 - .25], [0, -r - .1, -L / 2 - .25], [1.2 - k * .2, -r - .1, -L / 2 - .25]], .035, .1), 'foil')
        for q in (-1.95, 1.95): K.add(g.box(4.9, .14, .12, .015).move(0, .16, q * .55), 'steel')
def mast(K):
    x, z = MAST; H = 13.5; leg = [np.array([.42 * np.cos(a), 0, .42 * np.sin(a)]) for a in np.radians((90, 210, 330))]; n = 18
    with K.at(g.T(x, 0, z)):
        K.add(g.cyl(.9, .3, .04, 40).move(y=.1), 'regolith')
        for l in leg: K.add(g.tube([l, l * .72 + [0, H, 0]], .032, 10), 'alu')
        for i in range(n):
            y0, y1 = H * i / n, H * (i + 1) / n; s0, s1 = 1 - .28 * i / n, 1 - .28 * (i + 1) / n
            for a in range(3): p, q = leg[a], leg[(a + 1) % 3]; K.add(g.tube([p * s0 + [0, y0, 0], q * s1 + [0, y1, 0]], .013, 6), 'alu'); K.add(g.tube([p * s1 + [0, y1, 0], q * s1 + [0, y1, 0]], .013, 6), 'alu')
        for a in (30, 150, 270): t = np.radians(a); K.add(g.tube(np.array([[.3 * np.cos(t), H * .8, .3 * np.sin(t)], [5.5 * np.cos(t), .1, 5.5 * np.sin(t)]]), .007, 6), 'steel')
        for h, a, s in ((11.2, -75, .5), (9.8, 160, .42), (8.2, -120, .36)): t = np.radians(a); nn = np.array([np.cos(t), .05, np.sin(t)]); M_ = on(nn * .55 + [0, h, 0], nn); K.add(_paraboloid(s, .32), 'white', M_); K.add(g.cyl(s * .55, .16, .02, 24, 'z').move(z=-.02), 'grey', M_); K.add(g.cyl(.05, .4, 0, 12, 'z').move(z=-.22), 'steel', M_)
        for i, a in enumerate((0, 120, 240)): t = np.radians(a); K.add(g.box(.16, 1.3, .1, .03).move(.42 * np.cos(t), H - .6, .42 * np.sin(t)), 'white')
        K.add(g.cyl(.014, 2.4, 0, 8).move(0, H + 1.2, 0), 'steel'); K.add(g.cyl(.25, .06, .01, 24).move(0, H, 0), 'grey'); [K.add(elbow([[.1 + .03 * j, .2, .1], [.1 + .03 * j, H - .5, .05]], .012, .1), 'cable') for j in range(3)]
def _paraboloid(r, depth, t=.012): s = np.linspace(0, 1, 14); return g.lathe([(r * q, depth * r * q * q * 1.5) for q in s] + [(r * q, depth * r * q * q * 1.5 - t) for q in s[::-1]], 56, 'z').smooth(40)
def dish(K, t):
    """Earth-link antenna on the hub-side pedestal; slews slowly with t."""
    with K.at(g.T(-3.4, 0, 38.2)):
        K.add(g.cyl(.42, 3.4, .03, 32).move(y=1.7), 'white'); K.add(g.cyl(.55, .3, .03, 32).move(y=3.5), 'grey')
        with K.at(g.T(0, 4.3, 0) @ g.R('y', 205 + 1.6 * t) @ g.R('x', -38)):
            K.add(_paraboloid(1.75, .26, .03), 'white'); [K.add(g.tube(np.array([[0, 0, -.04], [1.65 * np.cos(a), 1.65 * np.sin(a), .55]]) + [0, 0, -.06], 1., profile=g.rrect(.03, .09, .006, 2), up=(0, 0, 1)), 'grey') for a in np.linspace(0, 2 * np.pi, 10, endpoint=False)]; [K.add(g.tube([[1.2 * np.cos(a), 1.2 * np.sin(a), .32], [.08 * np.cos(a), .08 * np.sin(a), 1.35]], .018, 8), 'alu') for a in (.5, 2.6, 4.7)]; K.add(g.cyl(.12, .28, .03, 24, 'z').move(z=1.4), 'grey'); K.add(g.box(.7, .6, .5, .05).move(z=-.35), 'ivory')
def service(K):
    """Pipe racks, cable trays, light poles, crates, bottles, hoses between the modules."""
    r = rng('service')
    def tray(P, w=.34, n=5):
        P = np.array(P, float); c = g.catmull(np.c_[P[:, 0], P[:, 0] * 0 + .30, P[:, 1]], 60); K.add(g.tube(c, 1., profile=np.array([[-w/2, 0], [w/2, 0], [w/2, .09], [w/2 - .012, .09], [w/2 - .012, .012], [-w/2 + .012, .012], [-w/2 + .012, .09], [-w/2, .09]]), up=(0, 1, 0)).smooth(30), 'alu')
        for j in range(n): off = -w / 2 + .05 + (w - .1) * j / (n - 1); t = g.norm(np.gradient(c, axis=0)); s = np.cross((0, 1, 0), t); K.add(g.tube(c + s * (off + .012 * np.sin(np.arange(60) * .7 + j * 2))[:, None] + [0, .035, 0], r.uniform(.012, .024), 8), ('cable', 'cable', 'orange', 'cable', 'foil')[j % 5])
        for q in c[::7]: K.add(g.box(.5, .05, .06, .01, 1).move(q[0], .27, q[2]), 'steel'); [K.add(g.cyl(.02, .34, 0, 8).move(q[0] + s * .2, .12, q[2]), 'steel') for s in (-1, 1)]
    tray([[4.2, 29.0], [6.2, 28.0], [9.0, 27.4], [14, 24.2], [20, 22.6], [24, 22]]); tray([[-3.0, 27.9], [-5.2, 27.3], [-10, 26.6], [-17, 26.8], [-24, 28.5]]); 
    K.add(elbow([[10.4, .34, 25.0], [11.4, .34, 25.4], [11.4, .34, 27.8], [7.4, .34, 28.6], [3.2, .34, 28.7], [2.9, 1.4, 28.6]], .065, .25, 16), 'foil'); K.add(elbow([[10.4, .52, 24.8], [11.7, .52, 25.4], [11.7, .52, 28.1], [7.4, .52, 28.9], [3.2, .52, 28.9], [3.0, 1.7, 28.7]], .045, .25, 14), 'white')
    for q in ((11.5, 26.5), (9.4, 28.3), (7.4, 28.7), (5.2, 28.8)): K.add(g.box(.5, .06, .08, .01, 1).move(q[0], .26, q[1]), 'steel'); K.add(g.cyl(.05, .4, .005, 12).move(q[0], .08, q[1]), 'steel')
    for i, (x, z, a) in enumerate(((3.5, 19.6, 160), (-4.4, 18.9, 205), (12.2, 8.6, 120), (-12.6, 6.8, 240), (7.6, 21.2, 170))):       # light poles
        K.add(g.lathe([(.16, 0), (.16, .03), (.075, .10), (.05, .5), (.04, 4.2), (0, 4.2)], 20).move(x, -.02, z).smooth(40), 'grey')
        with K.at(g.T(x, 4.15, z) @ g.R('y', a)): K.add(elbow([[0, 0, 0], [0, .12, .1], [0, .16, .62]], .028, .08), 'grey'); K.add(g.box(.24, .06, .52, .02).move(0, .15, .85), 'dark'); K.add(g.box(.18, .012, .42, .004, 1).move(0, .117, .85), 'led_w')
    crate = lambda w, h, d, c, M_: [K.add(g.box(w, h, d, .025), c, M_)] + [K.add(g.box(w + .015, .05, d + .015, .012, 1).move(y=s * (h / 2 - .06)), 'dark', M_) for s in (-1, 1)] + [K.add(g.box(.045, h + .002, .045, .01, 1).move(sx * (w / 2 - .012), 0, sz * (d / 2 - .012)), 'alu', M_) for sx in (-1, 1) for sz in (-1, 1)] + [K.add(label('data2', .22, .22).move(-w * .2, 0, d / 2 + .003), 'label', M_), K.add(g.box(.24, .03, .03, .008, 1).move(w * .2, .05, d / 2 + .02), 'steel', M_)]
    for x, y, z, w, h, d, c, a in ((3.35, .36, 21.0, .95, .66, .7, 'ivory', 190), (4.4, .30, 21.4, .8, .52, .62, 'orange', 165), (3.5, .93, 21.05, .7, .46, .55, 'grey', 200), (-3.3, .34, 22.3, .9, .62, .7, 'grey', 178), (-3.9, .28, 21.2, .6, .5, .5, 'white', 150), (5.3, .34, 23.4, .9, .62, .7, 'white', 185), (13.4, .3, 11.0, .8, .55, .6, 'ivory', 120), (14.2, .27, 10.2, .6, .48, .5, 'orange', 80)): crate(w, h, d, c, g.T(x, y, z) @ g.R('y', a))
    for i in range(5): x = 5.9 + .27 * i - .1; K.add(g.lathe([(0, .02), (.10, .02), (.115, .05), (.115, 1.18), (.09, 1.28), (.045, 1.33), (.045, 1.40), (0, 1.40)], 24).move(x, .02, 22.9).smooth(40), ('white', 'orange', 'white', 'grey', 'white')[i]); K.add(g.cyl(.05, .09, .01, 14).move(x, 1.45, 22.9), 'steel')
    K.add(g.box(1.5, .05, .05, .01, 1).move(6.35, .95, 22.76), 'steel'); K.add(g.box(1.5, .05, .4, .01, 1).move(6.35, .04, 22.9), 'steel')
    for P, q in (([[2.9, .1, 21.6], [3.0, .04, 20.4], [2.2, .05, 19.4], [3.4, .06, 18.6], [4.6, .05, 19.6], [4.4, .08, 21.0]], .028), ([[-2.4, .4, 22.3], [-2.9, .06, 21.2], [-4.3, .05, 20.2], [-5.6, .06, 20.9], [-6.6, .5, 20.6]], .034)): c = g.catmull(P, 90); c[:, 1] = np.maximum(c[:, 1], height(c[:, 0], c[:, 2]) + q * .7); K.add(g.tube(c, q, 10), 'orange' if q < .03 else 'cable')
    with K.at(g.T(5.0, .5, 19.9) @ g.R('y', 40)): [K.add(g.cyl(.5, .04, .01, 40, 'x').move(s * .28, 0, 0), 'yellow') for s in (-1, 1)]; K.add(g.cyl(.34, .52, 0, 40, 'x'), 'cable'); K.add(g.coil(.35, .024, .5, 10, 30, 'y').rot('z', 90), 'cable')
    radiators(K, g.T(-9.2, .1, 25.2) @ g.R('y', 184), 5, 1.2, 1.7)
KERB = 11.24
def _kerb():
    """Angles of the kerb blocks round the landing pad; open at the lock lane and where the wheel track crosses."""
    a = 2 * np.pi * (np.arange(56) + .5) / 56; x, z = KERB * np.sin(a), KERB * np.cos(a); return a[~((np.abs(x) < 2.9) & (z > 0) | (np.hypot(np.abs(x) - 8.95, z - 6.6) < 1.9))]
def rim(K):
    """Kerb of cast blocks round the pad, knocked about a little, with a light line along the inner top edge (three segments are dead, two run dim) and sand blown against it."""
    r = rng('kerb'); A_ = _kerb(); b = g.extrude([(-.21, -.20), (-.21, .09), (-.115, .19), (-.10, .41), (.10, .41), (.115, .19), (.21, .09), (.21, -.20)], 1.185, .018, 2).rot('y', 90); li = g.join([g.box(.93, .030, .062, .008, 1).move(0, .413, -.072), g.box(.98, .014, .085, .004, 1).move(0, .407, -.070)]); slot = g.join([g.box(.20, .10, .45, .012, 1).move(q * .36, -.0, 0) for q in (-1, 1)]); w, y_, on_, off, dim, sl = [], [], [], [], [], []
    for i, a in enumerate(A_):
        M_ = g.T(KERB * np.sin(a) + r.normal(0, .012), r.normal(0, .010), KERB * np.cos(a) + r.normal(0, .012)) @ g.R('y', np.degrees(a) + r.normal(0, .8)) @ g.R('x', r.normal(0, .8)) @ g.R('z', r.normal(0, .5)); n = round(a / (2 * np.pi) * 56 - .5); (y_ if n % 7 in (0, 1) else w).append(M_); (off if n in (4, 25, 32, 41) else dim if n in (24, 37, 50) else on_).append(M_); sl.append(M_ @ g.T(0, .12, 0))
    K.add(_inst(b, w), 'ivory'); K.add(_inst(b, y_), 'yellow'); K.add(_inst(li, on_), 'led_s'); K.add(_inst(li, dim), 'led_dim'); K.add(_inst(li, off), 'grey'); K.add(_inst(slot, sl), 'dark'); K.add(_banks(), 'drift')
def _banks():
    """Sand piled against the kerb: knee-high drifts on the windward side (the wind comes from -Z), thin collars elsewhere, a few blocks nearly buried. The rim of the mesh dives deep: outside the end pose of the colony camera the coarse ground lies lower."""
    T, R = np.meshgrid(np.linspace(0, 2 * np.pi, 1700), np.r_[np.linspace(10.2, 11.02, 14), np.linspace(11.08, 11.40, 7), np.linspace(11.46, 14.2, 34)], indexing='ij'); X, Z = R * np.sin(T), R * np.cos(T); f = lambda s_, o, sd: g.fbm(np.stack([X / s_, Z / s_, 0 * X], -1).reshape(-1, 3), 1., o, seed=sd).reshape(X.shape); ax = lambda s_, o, sd: g.fbm(np.stack([np.sin(T) * KERB / s_, np.cos(T) * KERB / s_, 0 * T], -1).reshape(-1, 3), 1., o, seed=sd).reshape(X.shape)          # ax: noise that only depends on the angle
    A_ = _kerb(); d = np.abs((T[:, :1] - A_[None] + np.pi) % (2 * np.pi) - np.pi).min(1)[:, None]; on_ = smooth(d, .075, .050); wind = smooth(np.cos(T - np.radians(162)), -.35, .85); n = ax(3.4, 2, 701) + .10 * ax(.9, 1, 702)          # long swells only: the low sun rakes along the kerb and draws every short ridge
    H = on_ * (.05 + .30 * wind) * np.clip(.66 + 2.2 * n, .05, 1.65); L = .55 + 2.2 * H; o = R - 11.36; i = 11.12 - R; e = np.where(o > 0, np.clip(1 - o / L, 0, 1) ** 1.6, np.where(i > 0, .62 * np.clip(1 - i / (.7 * L), 0, 1) ** 1.6, 1. - .38 * smooth(-o / .24, 0, 1))); h = H * e * (1 + .30 * f(.42, 3, 703)) + .007 * np.sin((o * 1.1 + .22 * f(1.1, 2, 704)) * 2 * np.pi / .17) * smooth(H * e, .03, .12) * smooth(H * e, .34, .2)
    Y = height(X, Z) + h - .045 * smooth(h, .035, .0) - .30 * smooth(h, .010, .0); V = np.stack([X, Y, Z], -1).reshape(-1, 3); F = _faces(*X.shape); hh = h.ravel(); F = F[(hh[F] > 0).any(1)]; m = g.Mesh(V, F); u = m.fn()[:, 1].sum(); return g.Mesh(V, F if u > 0 else F[:, ::-1]).smooth(180)
def _static(lod=0):
    K = Kit(); K.lod = lod; rim(K); airlock(K); hub(K)
    corridor(K, (0, 26.1), (0, 27.4)); corridor(K, (4.0, 31.45), (6.75, 32.0)); corridor(K, (-6.85, 31.2), (-3.95, 31.2), y=1.75); corridor(K, (-1.0, 35.0), (-3.0, 39.5)); corridor(K, (1.9, 34.6), (6.4, 42.8), y=1.75) if False else None; corridor(K, (2.2, 34.5), (5.6, 43.6), y=1.8)
    for (x, z, L, r, yaw), w, s in ((INF_A, [(178, -2.6, .33), (178, .1, .33), (178, 2.8, .33)], 10), (INF_B, [(176, -3, .33), (176, 0, .33), (176, 3, .33)], 20)): inflatable(K, L, r, g.T(x, r - .12, z) @ g.R('y', yaw), [(a, q, k) for a, q, k in w] + [(4, q, k) for a, q, k in w], s)
    tower(K); lab(K); dome(K); tanks(K); mast(K); service(K)
    door_ = lambda x, z: (abs(x) < 2.6 and z < 30)
    bags(K, capsule_path(*INF_A[:3], INF_A[3] + .25, INF_A[4]), 3, 1, lambda x, z: x > -7.2); bags(K, capsule_path(*INF_B[:3], INF_B[3] + .3, INF_B[4]), 3, 2); t = np.linspace(0, 2 * np.pi, 120); bags(K, np.c_[TOWER[0] + (TOWER[2] + .1) * np.cos(t), TOWER[1] + (TOWER[2] + .1) * np.sin(t)], 4, 3); bags(K, np.c_[HUB[0] + 4.35 * np.cos(t), HUB[1] + 4.35 * np.sin(t)], 1, 4, lambda x, z: abs(x) < 1.7 or abs(z - 31.4) < 1.6); bags(K, [[-2.55, 22.4], [-2.6, 26.2]], 2, 5); bags(K, [[2.55, 22.6], [2.6, 26.2]], 2, 6); return K.out()
@functools.lru_cache(None)
def _scrmat(): return Mat(color=(.02, .02, .02), rough=.1, emit={'type': 'bitmap', 'bitmap': mi.Bitmap(srgb(_labelsheet()).astype(np.float32) * 2.2), 'raw': True}, uv=1.)
def rover(scene, tf=None, name='mars_rover', far=False):
    """NASA Space Exploration Vehicle with worn, dusty paint. Default: parked by the lock."""
    x, z, yaw = ROVER; f = _rover if tf is None else _rover.__wrapped__; tf = g.T(x, height(x, z) + 2.21, z) @ g.R('y', yaw) if tf is None else tf; scene.extra[name] = f(tuple(np.round(tf, 5).ravel().tolist()), far)          # a driving rover is never cached: old copies would shift every object id and cost a new kernel per frame
@functools.lru_cache(1)
def _rover(M_, far=False): d = _sev(); m = _m32(d['V'], d['F'], d['N'], d['U']); m = (_lod(m, 210) if far else m).tf(np.array(M_).reshape(4, 4)); return to_mi(m, _sevmat(far), 'mars_rover')
def _sev():
    """Cached NASA rover: mesh (UV corrected) + 1k albedo."""
    def mk(): m, mt = gltf.load(f'{A}/models/nasa/Space_Exploration_Vehicle.glb').parts()[0]; return dict(V=m.V.astype(np.float32), F=m.F.astype(np.int32), N=m.N.astype(np.float32), U=m.UV.astype(np.float32), c=cv2.resize(mt.color, (1024, 1024), interpolation=cv2.INTER_AREA).astype(np.float32))
    return _cached('sev_v1', mk)
@functools.lru_cache(None)
def _sevmat(clean=False):
    c = _sev()['c']; l = c.mean(2, keepdims=True); br = (c[..., :1] > c[..., 2:] * 1.6) & (l < .45) & (l > .1); c = np.where(br, l * np.array([1.0, .96, .92]), c); c = np.clip(c * .86 + .015, 0, 1).astype(np.float32); lm = l[..., 0]; return dusted(Mat(color=c, rough=np.clip(np.where(lm < .12, .16, .45) + .12 * (M.micro('smudge') - .5), .05, 1).astype(np.float32), uv=1.), **(dict(top=.34, low=.9, hs=.6, base=.0, sharp=.8) if clean else dict(top=.8, low=1.0, hs=.7, base=.04)))
def glows(items):
    """Many lamps in one mesh and one material: [(mesh, radiance)] -> (Mesh, Mat). The levels sit in a small texture, so blinking never changes the scene structure (no new kernel per frame)."""
    n = len(items); tab = np.array([e for _, e in items], np.float32)[None]; m = g.join([g.Mesh(q.V, q.F, (q if q.N is not None else q.smooth(40)).N, np.tile([[(i + .5) / n, .5]], (len(q.V), 1))) for i, (q, _) in enumerate(items)]); return m, Mat(color=(.5, .35, .15), emit={'type': 'bitmap', 'bitmap': mi.Bitmap(np.ascontiguousarray(tab)), 'raw': True, 'filter_type': 'nearest', 'wrap_mode': 'clamp'}, uv=1.)
def beacons(scene, t):
    """Blinking obstruction lights, pad edge markers (chase towards the lock)."""
    K = Kit(); red = np.array([9., .30, .12]) * (.15 + .85 * float((t * .8) % 1 < .22)); o = [(g.sphere(.10, 20, 12).move(MAST[0], 13.72, MAST[1]), red), (g.sphere(.085, 20, 12).move(TOWER[0] + .3, 12.8, TOWER[1] - 1.2), red)]
    for i in range(14):
        a = 2 * np.pi * (i + .5) / 14; X = g.T(KERB * np.sin(a), 0, KERB * np.cos(a)); K.add(g.lathe([(.055, -.1), (.055, .02), (.034, .06), (.030, .60), (.075, .63), (.075, .655), (0, .655)], 24).smooth(40), 'dark', X); K.add(g.lathe([(.080, .80), (.088, .81), (.088, .835), (.05, .86), (0, .865)], 24).smooth(40), 'grey', X); K.add([(g.cyl(.006, .16, 0, 6).move(.080 * np.cos(q), .73, .080 * np.sin(q)), 'dark') for q in np.arange(4) * np.pi / 2 + .4], None, X); on_ = .5 + .5 * np.exp(-((t * .9 - i / 14) % 1) * 6); o.append((g.cyl(.060, .145, .012, 20).move(y=.728).smooth(40).tf(X), np.array([8.5, 3.9, .9]) * on_))
    scene.add(*glows(o)); return K
@functools.lru_cache(1)
def _static_mi(lod=0):
    d = _cached(('colony_', 'colonyfar_')[lod] + _ver('layout', 'height', 'kit', 'parts', 'airlock', 'modules'), lambda: _static(lod)); mt = _mats(); ks = sorted({k.split('|')[0] for k in d}); f = lambda k: _m32(d[k + '|V'], d[k + '|F'], d[k + '|N'], d.get(k + '|U')); return {k: (to_mi(f(k), mt[k], f'mars_{k}') if mt[k].emit is None else f(k)) for k in ks}
def colony(scene, t=0., door=0., lod=0):
    for k, x in _static_mi(lod).items():
        if isinstance(x, g.Mesh): scene.add(x, _mats()[k])
        else: scene.extra[f'mars_c_{k}'] = x
    for i in range(4):                                                                  # soft grow light inside the greenhouse (the visible tubes alone leave the planting dark)
        w = np.radians(45 + 90 * i); scene.light(f'mars_grow{i}', {'type': 'point', 'position': [DOME[0] + 2.7 * float(np.cos(w)), 4.1, DOME[1] + 2.7 * float(np.sin(w))], 'intensity': {'type': 'rgb', 'value': [q * LOOK['glow'] for q in (18., 16., 13.5)]}})
    K = beacons(scene, t); dish(K, t); door_leaf(K, float(door)); [scene.add(m, k_m) for k, ms in K.d.items() for k_m in [_mats()[k]] for m in ms]

#§outpost
SOLAR = [(29.6 + 9.6 * j, 2. + 9.4 * i) for i in range(5) for j in range(5)] + [(-35. - 9.6 * j, 14. + 9.4 * i) for i in range(4) for j in range(4)]          # table centres x z; the rows stand far enough apart to walk between them and not to shade each other
SHELLS = [(14.5, 68., 14.5, 3.7, 0), (-8.5, 64., 11.5, 3.4, 1), (3., 86., 17., 4.1, 2)]                                                                     # printed towers: x z height radius seed
TUNNELS = [(41., 52.5, 27., 3.3), (43.5, 61.5, 27., 3.3), (46., 70.5, 27., 3.3)]                                                                            # greenhouses: x z length radius (axis along X)
POSTS = ((3.5, 19.6, 160), (-4.4, 18.9, 205), (12.2, 8.6, 120), (-12.6, 6.8, 240), (7.6, 21.2, 170))                                                          # lamp posts: x z heading of the arm
BIGDISH = (25., 86.); LANDER = [(47., 108., .8), (18., 126., 1.)]; PLANT = (-3., 104.)
def _yard(x, z, r=2.): a = np.linspace(0, 2 * np.pi, 9)[:-1]; return height(x + r * np.cos(a), z + r * np.sin(a))
def solar(K):
    """Low-tilt arrays: 5 x 2 framed modules per table."""
    r = rng('solar'); W, L_ = 1.66, 2.25; a_, b_ = .745, 1.035
    def glass(X, Z): u, v = r.normal(0, .010, 2); q = np.array([[-a_, -b_], [a_, -b_], [a_, b_], [-a_, b_]]); return g.Mesh(np.c_[X + q[:, 0], .029 + abs(u) * a_ + abs(v) * b_ + q[:, 0] * u + q[:, 1] * v, Z + q[:, 1]], [[0, 2, 1], [0, 3, 2]], [g.norm(np.array([-u, 1., -v]))] * 4, np.array([[0, 0], [.75, 0], [.75, 1], [0, 1]]) + r.integers(0, 8, 2) / 8)          # every module sits a little differently, so each mirrors its own bit of sky; its lowest corner stays above the frame
    fr = g.box(1.62, .05, 2.20, .008); top = g.join([fr.move((i - 2) * W, 0, (j - .5) * L_) for i in range(5) for j in range(2)])
    for x, z in SOLAR:
        y = _yard(x, z, 3.).max() + 1.35; A_ = g.T(x, y, z) @ g.R('y', 4 + r.normal(0, .4)) @ g.R('x', -13 + r.normal(0, 1.0)); K.add(top, 'alu', A_); K.add(g.join([glass((i - 2) * W, (j - .5) * L_) for i in range(5) for j in range(2)]), 'solar', A_); [K.add(g.box(5 * W, .08, .07, .01), 'steel', A_ @ g.T(0, -.07, q)) for q in (-1.3, 1.3)]; K.add(g.cyl(.075, 5 * W + .3, .01, 16, 'x'), 'alu', A_ @ g.T(0, -.16, 0))
        for q in (-3.2, 0, 3.2): K.add(g.cyl(.07, 2.6, .01, 14), 'steel', A_ @ g.R('x', 3) @ g.T(q, -1.45, 0))
        K.add(g.box(.5, .7, .25, .03), 'grey', A_ @ g.R('x', 3) @ g.T(3.2, -.7, .3))
def shell(K, x, z, H, r0, sd):
    """Printed habitat tower: layered, faintly twisted basalt-composite shell with tall lit slots between the ribs."""
    y0 = _yard(x, z, r0).min() - .3; h = np.linspace(0, 1, 330); prof = lambda q: r0 * (.90 + .62 * q - .98 * q ** 2.) * np.where(q > .93, np.sqrt(np.clip(1 - ((q - .93) / .0701) ** 2, 0, 1)) * .35 + .65, 1); rr = prof(h); rr = rr + .022 * np.abs(np.sin(np.pi * h * H / .36)) ** .6; n = 9
    with K.at(g.T(x, y0, z) @ g.R('y', 37 * sd)):
        a = np.linspace(0, 2 * np.pi, 145); A_, Q = np.meshgrid(a, h, indexing='ij'); Rr = rr[None] + .10 * np.abs(np.sin(n / 2 * (A_ + .7 * Q))) ** .5 * smooth(Q, .04, .2) * smooth(-Q, -.95, -.8) - .05; V = np.stack([Rr * np.cos(A_), Q * H, Rr * np.sin(A_)], -1); K.add(g.orient(g.Mesh(V.reshape(-1, 3), g.grid_faces(145, 330))).smooth(50), 'printed'); K.add(g.cyl(rr[-1] + .22, .34, .06, 56).move(y=H), 'white'); K.add(g.lathe([(rr[-1] + .05, H + .16), (rr[-1] * .75, H + .62), (0, H + .85)], 48).smooth(50), 'glow')
        K.add(g.cyl(r0 * 1.12, .7, .08, 72).move(y=.2), 'white'); K.add(g.torus(float(prof(np.array([.52]))[0]) + .10, .11, 96, 8).move(y=.52 * H), 'grey')
        for i in range(n):
            for lev, (q, hh, w) in enumerate(((.31, .27 * H, .62), (.70, .21 * H, .52))):
                t = (2 * i + 1) * np.pi / n - .7 * q; e = 1e-3; dr_ = float(prof(np.array([q + e]))[0] - prof(np.array([q - e]))[0]) / (2 * e * H); nn = g.norm(np.array([np.cos(t), -dr_, np.sin(t)]))
                if (i * 7 + lev * 5 + sd * 3) % 7 == 0: continue
                v = np.linspace(-1, 1, 23); yy = q * H + v * hh / 2; tt = t - .7 * (v * hh / 2 / H); Rv = prof(yy / H) + .115; hw = w / 2 * np.clip(1 - np.abs(v) ** 6, .25, 1); L_, R_ = (np.stack([(Rv + .0) * np.cos(tt + s_ * hw / Rv), yy, (Rv + .0) * np.sin(tt + s_ * hw / Rv)], 1) for s_ in (-1, 1)); u = ((i + lev) % 4) / 4
                K.add(g.Mesh(np.r_[L_, R_], np.r_[np.c_[np.arange(22), np.arange(22) + 1, np.arange(22) + 23], np.c_[np.arange(22) + 1, np.arange(22) + 24, np.arange(22) + 23]], [nn] * 46, np.r_[np.c_[np.full(23, u + .06), .92 - .84 * (v + 1) / 2], np.c_[np.full(23, u + .19), .92 - .84 * (v + 1) / 2]]), 'winlit'); K.add(g.tube(np.r_[L_, R_[::-1]], .06, 7, closed=True), 'white'); K.add(g.tube([L_[7], R_[7]], .035, 6), 'white'); K.add(g.tube([L_[15], R_[15]], .035, 6), 'white')
        with K.at(g.T(0, 0, -r0 * .86) @ g.R('y', 180)): K.add(g.box(2.6, 2.9, 2.4, .25).move(0, 1.6, .4), 'white'); K.add(g.box(1.3, 2.1, .08, .02).move(0, 1.45, 1.62), 'winlit'); K.add(g.box(2.0, .08, .3, .02).move(0, 2.75, 1.7), 'led_w')
def tunnel(K, x, z, L, r, sd):
    """Film greenhouse on hoops: translucent skin, beds of different crops in rows along the tunnel, grow lights above them."""
    y0 = np.median(_yard(x, z, 8.)) + .1; n = 13; a = np.linspace(0, np.pi, 40)
    with K.at(g.T(x, y0, z)):
        X, A_ = np.meshgrid(np.linspace(-L / 2, L / 2, 90), a, indexing='ij'); q = r - .05 * np.abs(np.sin(np.pi * (X + L / 2) / (L / n))); V = np.stack([X, .45 + q * np.sin(A_) * 1.05, q * np.cos(A_)], -1); K.add(g.orient(g.Mesh(V.reshape(-1, 3), g.grid_faces(90, 40), None, np.stack([(X / L + .5) * 2 + .37 * sd, 1 - np.sin(A_) * .96], -1).reshape(-1, 2))).smooth(60), 'film')
        K.add(g.box(L - .3, .10, 2 * r - .2, .02).move(y=.42), 'soil'); xs = np.linspace(-L / 2 + 1.1, L / 2 - 1.1, int(L / .07)); w = np.linspace(-1, 1, 13); rg = np.random.default_rng(90 + sd)
        for j in range(5):
            cz = (j - 2) * 1.16; X, U = np.meshgrid(xs, w, indexing='ij'); q = np.c_[X.ravel(), U.ravel() * .5 + 9 * j, np.full(X.size, sd * 7.)]; bush = g.fbm(q, 2.6, 4, seed=31).reshape(X.shape); leaf = g.fbm(q, 8.5, 2, seed=32).reshape(X.shape); e = rg.integers(0, len(xs), 3); kind = np.searchsorted(np.sort(e), np.arange(len(xs)))
            for c in range(4):          # beds of one crop each: lettuce low and pale, tall dark vines, herbs
                m = np.flatnonzero(kind == c)
                if len(m) < 12: continue
                m = m[4:-4]; tall, wd, key = ((.55, .44, 'crop_c'), (1.35, .34, 'crop_b'), (.80, .42, 'crop_a'))[(c + j + 2 * sd) % 3]; H_ = tall * np.maximum(1 - np.abs(U[m]) ** 3, 0) * (1 + 1.0 * bush[m] + .8 * leaf[m]); V = np.stack([X[m] + .10 * leaf[m], .46 + H_, cz + U[m] * wd * (1 + .7 * bush[m]) + .10 * leaf[m]], -1); B = g.Mesh(V.reshape(-1, 3), _faces(len(m), 13)); K.add(g.Mesh(B.V, B.F if B.fn()[:, 1].sum() > 0 else B.F[:, ::-1]).smooth(180), key)
        K.add(g.join([g.box(L - 1.6, .04, .06, .01, 1).move(0, 2.75, z_) for z_ in (-1.16, 1.16)]), 'grow_t')
        for z_ in (-1.74, -.58, .58, 1.74): K.add(g.box(L - 1.2, .06, .34, .01, 1).move(0, .475, z_), 'ivory')          # lamp line above a pale walkway between the beds
        for i in range(n + 1): K.add(g.tube(np.c_[a * 0 - L / 2 + L * i / n, .45 + 1.05 * (r + .03) * np.sin(a), (r + .03) * np.cos(a)], .055 if i % 3 else .09, 8), 'white')
        for t in (.35, .75, np.pi / 2, np.pi - .75, np.pi - .35): K.add(g.cyl(.030, L, 0, 8, 'x').move(0, .45 + 1.05 * (r + .05) * np.sin(t), (r + .05) * np.cos(t)), 'dark')
        for s_ in (-1, 1): K.add(g.box(L + .6, 1.3, .3, .06).move(0, .1, s_ * (r + .06)), 'regolith'); o = np.r_[np.c_[r * np.cos(a), .45 + 1.05 * r * np.sin(a)], [[-r, -.5], [r, -.5]]]; K.add(plate(o, .25, .03), 'ivory', g.T(s_ * (L / 2 + .1), 0, 0) @ g.R('y', 90)); K.add(g.box(.5, 2.3, 1.5, .08).move(s_ * (L / 2 + .3), 1.3, 0), 'grey'); K.add(g.box(.06, .1, .9, .02).move(s_ * (L / 2 + .58), 2.62, 0), 'led_w'); K.add(g.cyl(.55, .5, .05, 28, 'x').move(s_ * (L / 2 + .3), 3.1, 0), 'dark')
def bigdish(K, x, z, r=5.2):
    y0 = _yard(x, z).min()
    with K.at(g.T(x, y0, z)):
        K.add(g.lathe([(2.4, -.4), (2.3, .5), (1.25, 1.0), (1.0, 4.8), (1.3, 5.2), (1.3, 5.8), (0, 5.8)], 48).smooth(35), 'white'); K.add(g.torus(1.32, .05, 48, 8).move(y=5.3), 'steel'); K.add(g.cyl(.03, 4.4, 0, 8).move(1.35, 2.6, .4), 'alu')
        with K.at(g.T(0, 7.2, 0) @ g.R('y', 214) @ g.R('x', -40)):
            K.add(_paraboloid(r, .30, .05), 'white'); [K.add(g.tube(np.array([[0, 0, -.35], [r * .55 * np.cos(a), r * .55 * np.sin(a), .22], [r * .97 * np.cos(a), r * .97 * np.sin(a), 1.95]]), 1., profile=g.rrect(.07, .2, .01, 2), up=(0, 0, 1)), 'grey') for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]; K.add(g.torus(r, .05, 72, 6, 'z').move(z=.45 * r), 'alu'); [K.add(g.tube([[r * .62 * np.cos(a), r * .62 * np.sin(a), .8], [.2 * np.cos(a), .2 * np.sin(a), r * .85]], .05, 8), 'alu') for a in (.5, 2.6, 4.7)]; K.add(g.cyl(.42, .5, .05, 24, 'z').move(z=r * .86), 'grey'); K.add(g.box(2.0, 1.7, 1.5, .1).move(z=-1.), 'ivory')
def lander(K, x, z, s_, sd):
    """Uncrewed cargo lander on its own small pad, foil-wrapped and unmarked."""
    y0 = _yard(x, z, 3.).max()
    with K.at(g.T(x, y0, z) @ g.R('y', 25 + 50 * sd) @ g.S(s_)):
        K.add(g.cyl(8., .3, .04, 72).move(y=-.02), 'regolith'); K.add(g.lathe([(0, 2.0), (2.5, 2.0), (2.7, 2.3), (2.7, 4.6), (2.5, 4.9)], 48).smooth(35), 'mli'); K.add(g.lathe([(2.62, 4.9), (2.75, 5.0), (2.75, 8.6), (2.45, 9.6), (1.7, 10.6), (.8, 11.2), (0, 11.35)], 72).smooth(40), 'white'); [K.add(g.torus(2.76, .035, 72, 6).move(y=q), 'grey') for q in (6.2, 7.4, 8.6)]
        for i in range(4):
            a = np.pi / 2 * i + .4; c, d = np.cos(a), np.sin(a); K.add(g.tube([[2.5 * c, 4.2, 2.5 * d], [5.0 * c, .5, 5.0 * d]], .16, 12), 'white'); [K.add(g.tube([[2.6 * np.cos(a + q), 2.4, 2.6 * np.sin(a + q)], [4.7 * c, .9, 4.7 * d]], .08, 10), 'steel') for q in (-.4, .4)]; K.add(g.lathe([(0, .30), (.5, .28), (.85, .12), (.85, .06), (0, .02)], 28).move(5. * c, .12, 5. * d).smooth(40), 'foil'); K.add(g.sphere(.75, 28, 18).move(1.9 * np.cos(a + .78), 3.4, 1.9 * np.sin(a + .78)), 'foil'); K.add(g.lathe([(.22, 2.0), (.30, 1.7), (.62, .95), (.58, .95), (.26, 1.7), (.18, 2.0)], 32).move(1.2 * c, 0, 1.2 * d).smooth(40), 'steel'); K.add(g.box(.5, .35, .06, .02), 'winlit', on(np.array([2.76 * np.cos(a + .5), 7.9, 2.76 * np.sin(a + .5)]), (np.cos(a + .5), 0, np.sin(a + .5))))
def isru(K, x, z):
    """Propellant plant: spheres, columns, compressor skids, pipe bridge."""
    y0 = np.median(_yard(x, z, 6.)); r = rng('isru')
    with K.at(g.T(x, y0, z)):
        for i, (px, pz, q) in enumerate(((-6, 0, 2.6), (0, .6, 2.6), (6.2, 0, 2.2))): K.add(g.sphere(q, 56, 36).move(px, q + 1.2, pz), 'white'); K.add(g.torus(q + .02, .06, 56, 8).move(px, q + 1.2, pz), 'steel'); [K.add(g.tube([[px + q * .8 * np.cos(a), q + .9, pz + q * .8 * np.sin(a)], [px + q * .95 * np.cos(a), -.4, pz + q * .95 * np.sin(a)]], .12, 10), 'steel') for a in np.arange(6) * np.pi / 3]; K.add(elbow([[px, 2 * q + 1.1, pz], [px, 2 * q + 1.9, pz], [px, 2 * q + 1.9, pz + 4.4], [px, .6, pz + 4.4]], .13, .5), 'foil')
        for px, h, q in ((10.5, 9.5, .85), (12.8, 7.6, .7), (-10.5, 8.2, .8)): K.add(g.lathe([(q * 1.3, -.4), (q * 1.3, .4), (q, .8), (q, h), (q * .6, h + .5), (0, h + .6)], 32).move(px, 0, 1.).smooth(40), 'ivory'); [K.add(g.torus(q + .02, .05, 32, 8).move(px, v, 1.), 'steel') for v in np.arange(1.6, h, 1.5)]; K.add(g.torus(q + .55, .03, 32, 6).move(px, h - .2, 1.), 'alu'); K.add(g.cyl(q + .5, .06, .01, 32).move(px, h - 1.2, 1.), 'grey'); K.add(g.box(.16, .16, .16, .03).move(px, h + .9, 1.), 'led_w')
        for k in range(4): K.add(g.cyl(.14, 26, .01, 12, 'x').move(0, 3.0 + .32 * (k % 2), 5. + .4 * k), ('foil', 'white', 'steel', 'orange')[k])
        [K.add(g.box(.16, 3.4, 1.9, .03).move(px, 1.4, 5.6), 'steel') for px in np.arange(-12, 13, 4.)]; [K.add(g.box(2.4, 1.7, 1.6, .08).move(px, .8, 8.4), c) for px, c in ((-9, 'ivory'), (-5.6, 'grey'), (-1, 'white'), (3.5, 'ivory'), (8, 'grey'))]
PATHS = [[[2.6, 17.5], [2.9, 12.4]], [[-2.6, 17.5], [-2.9, 12.4]], [[19.6, 21], [23.2, 29], [23.4, 42], [25.4, 58], [31.5, 77]], [[-7.6, 53.6], [-2.6, 58.6], [8.4, 63], [22.2, 72], [36, 92]]]
def bollards():
    """Low path markers (x y z)."""
    o = []
    for P in PATHS: c = g.catmull(np.array(P, float), 400); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; q = np.linspace(0, d[-1], int(d[-1] / (1.7 if len(P) < 3 else 4.)) + 1); o.append(np.c_[np.interp(q, d, c[:, 0]), np.interp(q, d, c[:, 1])])
    o = np.concatenate(o); return np.c_[o[:, 0], height(o[:, 0], o[:, 1]), o[:, 1]]
RELAY = 2                                                                                   # index in BUTTES
def relay(K):
    """Radio relay on the nearest butte: a scale cue between the colony and the big mesas."""
    az, D, R, H, B = BUTTES[RELAY]; V = _mesa(len(MESAS) + RELAY, az, D, R, H, B, 320, 84).V; a = np.radians(az); c = np.array([np.sin(a) * D, 20 + np.cos(a) * D]); q = V[np.hypot(V[:, 0] - c[0], V[:, 2] - c[1]) < 12]; y = float(q[:, 1].min()); h = 34.; leg = [np.array([2. * np.cos(t), 0, 2. * np.sin(t)]) for t in np.radians((90, 210, 330))]
    with K.at(g.T(c[0], y - 1., c[1])):
        for l in leg: K.add(g.tube([l, l * .35 + [0, h, 0]], .34, 8), 'dark')
        for i in range(9):
            s0, s1 = 1 - .65 * i / 9, 1 - .65 * (i + 1) / 9
            for j in range(3): K.add(g.tube([leg[j] * s0 + [0, h * i / 9, 0], leg[(j + 1) % 3] * s1 + [0, h * (i + 1) / 9, 0]], .20, 6), 'dark')
        K.add(_paraboloid(2.6, .30, .05), 'white', g.T(0, h * .72, -1.2) @ g.R('y', 200)); K.add(_paraboloid(1.9, .30, .05), 'white', g.T(0, h * .5, -1.2) @ g.R('y', 150)); K.add(g.cyl(.12, 6, 0, 8).move(0, h + 3, 0), 'white'); K.add(g.box(5, 2.6, 3.2, .2).move(5.5, 1.6, 0), 'ivory'); K.add(g.box(1.2, .9, .1, .02).move(5.5, 1.9, -1.62), 'led_w'); K.add(g.sphere(.55, 14, 9).move(0, h + 6.2, 0), 'redlamp')
def _outpost():
    K = Kit(); K.lod = 1; solar(K); relay(K); [shell(K, *q) for q in SHELLS]; [tunnel(K, *q, i) for i, q in enumerate(TUNNELS)]; bigdish(K, *BIGDISH); [lander(K, *q, i) for i, q in enumerate(LANDER)]; isru(K, *PLANT)
    for p, q in washers(): d = g.norm(q - p); M_ = on(p - d * .10, d); K.add(g.box(.62, .40, .16, .035), 'grey', M_); K.add(ring(.60, .38, .05, .05, .10, .008).move(z=.10), 'yellow', M_); K.add(g.box(.52, .30, .02, .006, 1).move(z=.085), 'led_dim', M_); K.add([(g.box(.56, .014, .09, .004, 1).move(0, -.15 + .06 * i, -.12), 'dark') for i in range(6)], None, M_); y = np.degrees(np.arctan2(d[0], d[2])); K.add([(g.box(.04, .62, .10, .012, 1).move(s * .35, -.28, 0), 'dark') for s in (-1, 1)] + [(g.box(.95, .07, .60, .02).move(0, -.60, 0), 'ivory')], None, g.T(*(p - d * .10)) @ g.R('y', y))          # flood light on a yoke and a concrete foot, seen from behind by the wide camera
    B = bollards(); K.add(_inst(g.cyl(.05, .55, .01, 12).move(y=.25), [g.T(*p) for p in B]), 'dark'); K.add(_inst(g.cyl(.065, .10, .01, 12).move(y=.55), [g.T(*p) for p in B]), 'led_p'); K.add(_inst(g.cyl(.09, .03, .008, 12).move(y=.62), [g.T(*p) for p in B]), 'grey'); return K.out()
@functools.lru_cache(1)
def _outpost_mi():
    d = _cached('outpost_' + _ver('layout', 'height', 'mesas', 'kit', 'parts', 'outpost'), _outpost); mt = _mats(); ks = sorted({k.split('|')[0] for k in d}); return {k: to_mi(_m32(d[k + '|V'], d[k + '|F'], d[k + '|N'], d.get(k + '|U')), mt[k], f'mars_o_{k}') for k in ks}
def outpost(scene):
    """Second line of the settlement behind the core modules: solar field, printed towers, film greenhouses, big dish, propellant plant, cargo landers."""
    scene.extra.update({f'mars_o_{k}': x for k, x in _outpost_mi().items()})

DEVILS = [(575., 1190., 11., 260., 0.), (-640., 1500., 9., 210., 2.1), (1500., 420., 13., 300., 4.)]       # x z base-radius height phase
def dust_devils(R, D, cam, t):
    """Optical depth and self-shading (H,W) of slow distant dust devils. They wander and twist with t."""
    o = np.zeros(D.shape); sh = np.ones(D.shape)
    for x, z, r, h, ph in DEVILS:
        x = x + 5. * t; q = np.array([x, 0, z]) - cam.pos * [1, 0, 1]; d = np.linalg.norm(q); f = q / d; s = np.array([f[2], 0, -f[0]]); k = R @ f; ok = (k > .2) & ((D <= 0) | (D > d)); y = np.where(ok, R[..., 1] / np.maximum(k, .2) * d + cam.pos[1], -1); w = np.where(ok, (R @ s) / np.maximum(k, .2) * d, 1e6); v = np.clip(y / h, 0, 1.2); c = 26 * np.sin(v * 2.6 + ph + .25 * t) * v + 5 * np.sin(v * 9 - 1.6 * t + ph); rr = r * (.55 + 2.3 * v ** 1.4); u = (w - c) / rr; m = ok & (np.abs(u) < 2.6) & (y > -5) & (v < 1.15)
        if m.any(): n = g.fbm(np.c_[u[m] * 1.1 + 3 * np.sin(t * .9 + v[m] * 5), v[m] * 9 - t * .35, np.full(m.sum(), ph)], 1, 4, seed=601); o[m] += .95 * np.exp(-u[m] ** 2) * (1 - smooth(v[m], .45, 1.1)) * np.clip(.75 + 1.3 * n, 0, 2) * smooth(y[m], -4, 6); sh[m] = np.clip(.80 + .30 * u[m] * np.sign(s @ SUN) + .25 * n, .45, 1.3)
    return o, sh

#§build
def _trim():
    import gc, ctypes; gc.collect(); dr.flush_malloc_cache()
    try: ctypes.CDLL('libc.so.6').malloc_trim(0)
    except OSError: pass
def build(scene, t=0., cam=None, door=0., quality=1., colony_=True, rock=True, rover_=True, outpost_=True):
    """Whole Mars set at time t. cam: enables hero ground patch + culling (recommended). door 0..1 opens the lock."""
    light(scene); terrain(scene, cam, quality); pad(scene); mesas(scene, cam)
    if rock: rocks(scene, cam, quality)
    if colony_: colony(scene, t, door, int(cam is not None and cam.pos[1] > 9))          # elevated views: no bolts, coarser shells
    if outpost_: outpost(scene)
    if rover_: rover(scene, far=cam is not None and cam.pos[1] > 9)
    _trim(); return scene
