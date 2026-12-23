"""Riyadh at golden sunset. Hero street along Z through the origin, Kingdom Centre 450 m down the street (towards -Z).

Layout (metres, Y up): the origin lies in the kerb-side lane of the +Z-bound carriageway (Saudi traffic keeps right, so the kerb,
pavement and shops are at x < -2.6 and the median / opposite carriageway at x > 13). `s` runs along the road, s = -z on the straight.
API: build(scene, t) - geometry, sky and sun;  shoot(scene, cam, W, H, spp) - render() with less memory;  finish_fog(out, cam, t=t) - visible sky,
haze from depth and lamp glare;  SUN - unit vector to the sun;  hero_cam() / aerial_cam(k) - framed cameras;  traffic(t) - car transforms."""
import os, hashlib, functools, numpy as np, cv2, mitsuba as mi
from ..core import geo as g
from ..core.timeline import rng, smooth
from ..rendering import materials as M
from ..rendering.materials import Mat, srgb, A
from ..rendering.render import Camera
from ..core.geo import Mesh, T, R, S, join

SUN_AZ, SUN_EL = 7.6, 5.4                              # degrees; azimuth from -Z towards +X
def _dir(az, el): a, e = np.radians(az), np.radians(el); return np.array([np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)])
SUN = _dir(SUN_AZ, SUN_EL)
SUN_E = np.array([18.0, 8.7, 2.9])                      # irradiance of the sun disc (scene-linear)
TOWER = np.array([-27., 0., -452.])
CACHE = '/dev/shm/hs_cache'; _SRC = open(__file__).read().split('# ---- end of cached' + ' geometry')[0]      # geometry cache key, fixed at import

# ------------------------------------------------------------------ road frame
CX, SB = 16.2, 190.                                    # centreline x on the straight, start of the bend
@functools.lru_cache(None)
def _road():
    """Arc-length sampled centreline: straight along -Z, then a long sweep to the right of the tower."""
    z = np.arange(1600, -3000.1, -2.); q = np.maximum(0, -SB - z); x = CX + np.where(q < 260, .00085 * q ** 2, .00085 * 260 ** 2 + 2 * .00085 * 260 * (q - 260))
    P = np.c_[x, z]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; s = s - 1600.; d = g.norm(np.gradient(P, axis=0)); return s, P, d
def road(lat, s):
    """(lateral offset from the centreline (+ = right when looking at the tower), arc length s) -> world xz and unit heading."""
    S_, P, d = _road(); s = np.asarray(s, float); p = np.stack([np.interp(s, S_, P[:, i]) for i in (0, 1)], -1); h = g.norm(np.stack([np.interp(s, S_, d[:, i]) for i in (0, 1)], -1))
    r = np.stack([-h[..., 1], h[..., 0]], -1); return p + r * np.asarray(lat, float)[..., None], h
def road_tf(lat, s, y=0., fwd=1, extra=None):
    """4x4 placing a +Z-facing object on the road; fwd=+1 drives towards the tower, -1 towards the camera."""
    p, h = road(lat, s); h = h * fwd; m = np.eye(4); m[:3, 0] = [h[1], 0, -h[0]]; m[:3, 2] = [h[0], 0, h[1]]; m[:3, 3] = [p[0], y, p[1]]; return m if extra is None else m @ extra
LANES_IN = (-16.2, -12.6, -9.0, -5.4)                  # lateral centres, traffic towards +Z (the first one holds the hero bike)
LANES_OUT = (5.4, 9.0, 12.6, 16.2)                     # traffic towards the tower
KERB, MED = 18.8, 3.0                                  # half road width, half median width

# ------------------------------------------------------------------ vectorised primitives (explicit normals, UV in metres)
@functools.lru_cache(None)
def _tmpl():
    from scipy.spatial import ConvexHull
    c, n, k = [], [], []
    for a in range(3):
        for sg in (-1, 1):
            for u in (-1, 1):
                for v in (-1, 1): e = np.zeros(3); e[a] = sg; e[(a + 1) % 3] = u; e[(a + 2) % 3] = v; q = np.zeros(3); q[a] = sg; c.append(e); n.append(q); k.append(a)
    c, n = np.array(c), np.array(n); H = ConvexHull(c - (1 - np.abs(n)) * c * .2); F = H.simplices.copy(); fn = np.cross((c - (1 - np.abs(n)) * c * .2)[F[:, 1]] - (c - (1 - np.abs(n)) * c * .2)[F[:, 0]], (c - (1 - np.abs(n)) * c * .2)[F[:, 2]] - (c - (1 - np.abs(n)) * c * .2)[F[:, 0]])
    f = (fn * H.equations[:, :3]).sum(1) < 0; F[f] = F[f][:, ::-1]; flat = np.array([(np.array(k)[t] == k[t[0]]).all() and (n[t] == n[t[0]]).all() for t in F]); return c, n, np.array(k), F, F[flat]
def bx(lo, hi, ch=0., cull=''):
    """Many boxes at once from corner arrays (n,3). ch>0 = chamfer with interpolated normals (reads as a rounded edge). cull: hidden faces to drop, e.g. '-z+y'."""
    lo = np.atleast_2d(np.asarray(lo, float)); hi = np.atleast_2d(np.asarray(hi, float)); lo, hi = np.broadcast_arrays(lo, hi)
    if len(lo) == 0: return None
    c, n, k, F, Ff = _tmpl(); ce = (lo + hi) / 2; h = np.abs(hi - lo) / 2; chv = np.minimum(ch, .45 * h.min(1))[:, None, None] if ch > 0 else 0
    if cull and ch <= 0: c, n, k, Ff = _culled(cull)
    V = ce[:, None] + c[None] * h[:, None] - (1 - np.abs(n))[None] * c[None] * chv; f = F if ch > 0 else Ff; m = len(c)
    UV = np.where((k == 0)[None, :, None], V[..., [2, 1]], np.where((k == 1)[None, :, None], V[..., [0, 2]], V[..., [0, 1]]))
    return Mesh(V.reshape(-1, 3), (f[None] + np.arange(len(V))[:, None, None] * m).reshape(-1, 3), np.broadcast_to(n, V.shape).reshape(-1, 3), UV.reshape(-1, 2))
@functools.lru_cache(None)
def _culled(cull):
    c, n, k, F, Ff = _tmpl(); keep = np.ones(24, bool)
    for q in (cull[i:i + 2] for i in range(0, len(cull), 2)): keep &= ~((k == 'xyz'.index(q[1])) & (n.sum(1) == (1 if q[0] == '+' else -1)))
    m = np.cumsum(keep) - 1; return c[keep], n[keep], k[keep], m[Ff[keep[Ff].all(1)]]
def B(x0, x1, y0, y1, z0, z1, ch=0., cull=''):
    """Broadcasting shorthand for bx."""
    a = np.broadcast_arrays(*(np.asarray(v, float) for v in (x0, x1, y0, y1, z0, z1))); a = [v.reshape(-1) for v in a]; return bx(np.stack(a[0::2], 1), np.stack(a[1::2], 1), ch, cull)
def cb(x, y, z, ch=0.): return bx([-x / 2, -y / 2, -z / 2], [x / 2, y / 2, z / 2], ch)
def quads(P4, N=None, UV=None):
    """(n,4,3) CCW corner arrays."""
    P4 = np.asarray(P4, float); n = len(P4); N = g.norm(np.cross(P4[:, 1] - P4[:, 0], P4[:, 3] - P4[:, 0]))[:, None].repeat(4, 1) if N is None else N
    UV = np.stack([np.linalg.norm(P4[:, 1] - P4[:, 0], axis=1)[:, None] * [0, 1, 1, 0], np.linalg.norm(P4[:, 3] - P4[:, 0], axis=1)[:, None] * [0, 0, 1, 1]], -1) if UV is None else UV
    i = np.arange(n)[:, None] * 4; return Mesh(P4.reshape(-1, 3), np.concatenate([i + [0, 1, 2], i + [0, 2, 3]]), N.reshape(-1, 3), UV.reshape(-1, 2))
def beams(a, b, w, h, up=(0, 1, 0)):
    """Boxes along segments a->b (n,3), width w (sideways), height h (along up)."""
    a, b = np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float)); d = b - a; L = np.linalg.norm(d, axis=1); z = d / np.maximum(L, 1e-9)[:, None]; up = np.broadcast_to(np.asarray(up, float), z.shape)
    up = np.where((np.abs((z * up).sum(1)) > .99)[:, None], [1., 0, 0], up); x = g.norm(np.cross(up, z)); y = np.cross(z, x); m = bx(np.stack([np.full(len(a), -w / 2), np.full(len(a), -h / 2), np.zeros(len(a))], 1), np.stack([np.full(len(a), w / 2), np.full(len(a), h / 2), L], 1)); k = np.repeat(np.arange(len(a)), 24)
    Q = np.stack([x, y, z], 2); return Mesh(a[k] + np.einsum('nij,nj->ni', Q[k], m.V), m.F, np.einsum('nij,nj->ni', Q[k], m.N), m.UV)
class Parts(dict):
    """material name -> [Mesh] with UVs in metres."""
    def put(s, mat, m, tf=None):
        if m is None or len(m.F) == 0: return s
        if m.N is None: m = m.smooth(35)
        if m.UV is None: m = m.boxuv(1.)
        s.setdefault(mat, []).append(m if tf is None else m.tf(tf)); return s
    def merge(s, o, tf=None):
        for k, v in o.items():
            for m in v: s.put(k, m, tf)
        return s
    def pack(s): return Parts({k: [join(v)] for k, v in s.items()})

# ------------------------------------------------------------------ emissive atlas (lit rooms, shop fronts, lamps, car lights)
AC, AR = 16, 10
def _cell(i): i = np.asarray(i); return (i % AC) / AC, (i // AC) / AR
@functools.lru_cache(None)
def atlas(px=128):
    """HDR radiance atlas, row 0 at the top. rows 0-2 offices, 3-4 homes, 5 shop fronts (2 cells wide), 6 car lights, 7 flat colours, 8-9 four abstract LED screens (4 x 2 cells)."""
    r = rng('atlas'); im = np.zeros((AR * px, AC * px, 3), np.float32); warm, cool = np.array([1., .62, .3]), np.array([1., .86, .66])
    def soft(c, s): return cv2.GaussianBlur(c, (0, 0), s)
    for i in range(80):
        y0, x0 = (i // AC) * px, (i % AC) * px; Y, X = np.mgrid[:px, :px] / px; off = i < 48; col = (cool + (warm - cool) * r.uniform(.15, 1.)) if off else warm * r.uniform(.85, 1.1, 3); b = r.uniform(.22, 1.) ** 1.3
        c = (.10 + .30 * np.exp(-((Y - .22) / .35) ** 2))[..., None] * col * b                                   # wall wash falling off below the ceiling
        vp = r.uniform(.3, .7); c = c * (.75 + .25 * (np.abs(X - vp) < .27)[..., None])                         # back wall / side walls
        if off:
            for k in range(3): yy = int(px * (.05 + .055 * k)); cv2.line(c := np.ascontiguousarray(c, np.float32), (int(px * (vp - .45 + .1 * k)), yy), (int(px * (vp + .45 - .1 * k)), yy), tuple(float(v) for v in col * (2.2 - .6 * k)), 3 - k if k < 2 else 1, cv2.LINE_AA)
            c = np.ascontiguousarray(c, np.float32)
            for k in range(r.integers(1, 5)): xx = int(r.uniform(0, 1) * px); hh = int(r.uniform(.1, .28) * px); cv2.rectangle(c, (xx, px - hh), (xx + int(r.uniform(.05, .3) * px), px), tuple(float(v) for v in col * r.uniform(.01, .06)), -1)
            if r.random() < .4: h = int(px * r.uniform(.2, .75)); st = (.55 + .45 * (np.arange(h) % 5 < 3))[:, None, None]; c[:h] = c[:h] * .25 + st * col * .28 * b                          # venetian blind
        else:
            c = np.ascontiguousarray(c, np.float32); q = r.uniform(.12, .4); fold = (.5 + .35 * np.sin(X * 90 + 3 * np.sin(X * 11)))[..., None] * col * .42 * b; m = (X < q) | (X > 1 - q * r.uniform(.3, 1)); c[m] = fold[m]
            cv2.circle(c, (int(px * r.uniform(.4, .6)), int(px * .2)), 4, tuple(float(v) for v in warm * 4), -1, cv2.LINE_AA); xx = int(px * r.uniform(.2, .6)); cv2.rectangle(c, (xx, int(px * .72)), (xx + int(px * .3), px), (.03, .02, .012), -1)
        im[y0:y0 + px, x0:x0 + px] = np.clip(soft(np.ascontiguousarray(c, np.float32), .8) * (1.2 if off else 2.2), 0, 14)
    for i in range(8):                                                                                           # shop fronts
        w = 2 * px; c = np.zeros((px, w, 3), np.float32); Y, X = np.mgrid[:px, :w] / px; col = [warm, cool, warm, np.array([1., .8, .55])][i % 4]; c += (.22 + .5 * np.exp(-((Y - .12) / .3) ** 2))[..., None] * col
        for k in range(9): cv2.circle(c, (int((k + .5) / 9 * w), int(px * (.08 + .03 * (k % 2)))), 3, tuple(float(v) for v in col * 7), -1, cv2.LINE_AA)
        for k in range(r.integers(5, 10)):                                                                        # shelving, displays, people-sized silhouettes
            xx, ww = int(r.uniform(0, 1) * w), int(r.uniform(.1, .45) * px); yy = int(px * r.uniform(.38, .75)); cv2.rectangle(c, (xx, yy), (xx + ww, px), tuple(float(v) for v in (r.uniform(.03, .30) * .75 + .25 * r.uniform(.02, .35, 3)) * col), -1)
            for q in range(yy, px, 9): cv2.line(c, (xx, q), (xx + ww, q), tuple(float(v) for v in col * .34), 1)
        im[5 * px:6 * px, i * w:(i + 1) * w] = soft(c, .8) * 1.2
    def dr(i, f): y0, x0 = 6 * px, i * px; c = np.zeros((px * 4, px * 4, 3), np.float32); f(c, px * 4); im[y0:y0 + px, x0:x0 + px] = cv2.resize(c, (px, px), interpolation=cv2.INTER_AREA)
    W_, Rr, Am = (1., .95, .86), (1., .045, .02), (1., .38, .05); k_ = lambda c, a: tuple(float(v) * a for v in c); pt = lambda q, n: [np.array([[int(x * n), int(y * n)] for x, y in q])]
    def head(c, n):
        cv2.circle(c, (int(.36 * n), int(.56 * n)), int(.13 * n), k_(W_, 1.2), -1, cv2.LINE_AA); cv2.circle(c, (int(.36 * n), int(.56 * n)), int(.085 * n), k_(W_, 60), -1, cv2.LINE_AA); cv2.circle(c, (int(.68 * n), int(.5 * n)), int(.10 * n), k_(W_, 1.), -1, cv2.LINE_AA); cv2.circle(c, (int(.68 * n), int(.5 * n)), int(.06 * n), k_(W_, 34), -1, cv2.LINE_AA)
        cv2.polylines(c, pt([(.06, .80), (.5, .84), (.86, .70), (.95, .28)], n), False, k_(W_, 22), int(.045 * n), cv2.LINE_AA)
    def tail(c, n):
        c[:] = k_(Rr, .12); cv2.polylines(c, pt([(.1, .78), (.12, .26), (.95, .2)], n), False, k_(Rr, 20), int(.1 * n), cv2.LINE_AA); cv2.polylines(c, pt([(.3, .72), (.95, .66)], n), False, k_(Rr, 13), int(.08 * n), cv2.LINE_AA)
    def bar(c, n): cv2.rectangle(c, (0, int(.3 * n)), (n, int(.7 * n)), k_(Rr, 11), -1)
    def led(c, n): cv2.polylines(c, pt([(.10, .72), (.16, .34), (.93, .24)], n), False, k_((.92, .97, 1.), 24), int(.07 * n), cv2.LINE_AA); [cv2.rectangle(c, (int(x * n), int(.48 * n)), (int((x + .13) * n), int(.66 * n)), k_((.95, .98, 1.), 34), -1) for x in (.30, .50, .70)]      # slim LED unit: light guide over three projectors
    def hal(c, n): X, Y = np.meshgrid((np.arange(n) + .5) / n, (np.arange(n) + .5) / n); c += (np.exp(-(((X - .45) / .22) ** 2 + ((Y - .5) / .24) ** 2) ** 2) * (7 + 38 * np.exp(-(((X - .45) / .09) ** 2 + ((Y - .5) / .10) ** 2))) * (.8 + .2 * (np.sin(X * 95) > 0)))[..., None].astype(np.float32) * np.float32([1., .74, .42])      # halogen reflector: yellower, dimmer, fluted
    dr(0, head); dr(1, tail); dr(2, bar); dr(3, led); dr(4, hal)
    flat = [(9, 8.6, 7.8), (7, 4.4, 2.0), (5, .3, .12), (6, 2.1, .25), (.42, .07, .05), (.04, .20, .24), (.62, .24, .06), (.05, .20, .10), (.44, .05, .05), (.62, .38, .12), (.22, .14, .24), (1.4, 1.2, .95), (.5, .45, .4), (2.2, 1.35, .6), (.25, .22, .2), (26, 16.5, 7.8)]
    for i, c in enumerate(flat): im[7 * px:8 * px, i * px:(i + 1) * px] = c if not 4 <= i <= 10 else np.float32(c) * ((.45 + 1.5 * np.exp(-(1 - np.arange(px) / px) / .16))[:, None] * np.where(np.arange(px) * 30 / px % 1 < .28, .35, 1.)[None])[..., None]      # 4-10: slatted shop boards lit from below
    for i in range(4): im[8 * px:, i * 4 * px:(i + 1) * 4 * px] = _art(i, 4 * px, 2 * px)
    return im
@functools.lru_cache(4)
def _pano(name): return cv2.resize(cv2.imread(f'{A}/hdri/{name}_4k.hdr', cv2.IMREAD_UNCHANGED)[..., ::-1], (4096, 2048), interpolation=cv2.INTER_AREA).astype(np.float32)      # CC0 photograph shown on the screens
def _art(i, w, h):
    """What the LED walls show: the client's mark on plain brand yellow (0), otherwise landscape photographs without lettering, dimmed for dusk, with the seams and tone steps of LED cabinets."""
    if i == 0:
        from ..core import brandlogo as BL; q = BL.panel(w / h, w * 2, cover=.62) if BL.available() else np.zeros((h * 2, w * 2, 3)) + BL.rgb(BL.COL['yellow']); q = np.where(q <= .04045, q / 12.92, ((q + .055) / 1.055) ** 2.4).astype(np.float32); q = cv2.resize(q, (w, h), interpolation=cv2.INTER_AREA); q[..., 1] *= .86 + .14 * q[..., 2]; return q * 1.18      # just above sunset-lit stone; green held back in the yellow so that it keeps its hue through the film curve
    Y, X = np.mgrid[:h, :w].astype(np.float32) / h; k = lambda x: 1 / (1 + np.exp(np.clip(-x * h * .5, -40, 40))); f, yaw, pit, name, tint = ((.55, 262., -7., 'qwantani_sunset', (1.05, .95, .98)), (.62, 110., -12., 'industrial_sunset_02', (.98, 1., .80)), (.62, 128., -2., 'kloppenheim_06', (1.06, .96, .92)), (.40, 128., -9., 'qwantani_sunset', (1.05, .95, .98)))[i]
    im = _pano(name); q = g.norm(np.stack([(X - w / h / 2) * f, (.5 - Y) * f, -np.ones_like(X)], -1)) @ (R('y', -yaw) @ R('x', pit))[:3, :3].T.astype(np.float32); u, v = (np.arctan2(q[..., 0], -q[..., 2]) / (2 * np.pi) % 1) * im.shape[1], np.arccos(np.clip(q[..., 1], -1, 1)) / np.pi * im.shape[0]
    o = cv2.remap(im, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP); l = cv2.GaussianBlur(o.max(-1), (0, 0), h * .12); o = o / (o + .55 * np.median(o.max(-1)) + .45 * l[..., None]); o = o ** 1.7 * np.float32(tint) * .62
    a, b = X * 6, Y * 6; ca = np.random.default_rng(i).normal(1, .035, (7, 13)); o = o * ca[np.minimum(b.astype(int), 6), np.minimum(a.astype(int), 12)][..., None].astype(np.float32); o = o * (1 - .30 * (np.minimum(np.minimum(a % 1, 1 - a % 1), np.minimum(b % 1, 1 - b % 1)) < .022))[..., None]
    m = np.minimum(np.minimum(X, w / h - X), np.minimum(Y, 1 - Y)); return o * k(m - .012)[..., None]
FLAT = lambda i: 7 * AC + i
def auv(cell, u, v, wide=1, tall=1):
    """atlas coordinates; u,v in 0..1 with v up."""
    a, b = _cell(cell); e = .5 / 128; return np.stack([a + (np.clip(u, e, 1 - e)) * wide / AC, b + (1 - np.clip(v, e, 1 - e)) * tall / AR], -1)
@functools.lru_cache(None)
def _emi_bsdf(): return Mat(color=(.10, .115, .13), metal=1., rough=.07).bsdf()
def _emi_props(weight):
    """Glass that also emits the atlas; the low light-sampling weight leaves most samples to the sky and sun."""
    p = mi.Properties(); p['mesh_bsdf'] = _emi_bsdf(); p['mesh_emitter'] = mi.load_dict({'type': 'area', 'radiance': {'type': 'bitmap', 'bitmap': mi.Bitmap(atlas()), 'raw': True}, 'sampling_weight': weight}); return p

# ------------------------------------------------------------------ facade kit. Wall space: u along the wall, y up, n outwards
def wall_tf(p0, p1, y=0.):
    """Wall from plan point p0 to p1 (xz); outside is on the right-hand side u x y."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); u = g.norm(p1 - p0); m = np.eye(4); m[:3, 0] = [u[0], 0, u[1]]; m[:3, 2] = [-u[1], 0, u[0]]; m[:3, 3] = [p0[0], y, p0[1]]; return m
def _uneven(on, c, u0, y0, kind):
    """Breaks up the regular runs of lit panes: some rooms lose panes to closed blinds, some runs shift or grow, a few single rooms join in (own generator, the building's random sequence is untouched)."""
    if kind != 'office': return on, c
    q = np.random.default_rng(int(abs(u0).sum() * 31 + abs(y0).sum() * 7 + len(u0)) % 2 ** 32); n = len(on); cell = np.zeros(n, int); cell[on] = c; run = (u0 // q.uniform(3.5, 9.)).astype(int) * 1009 + np.round(y0 * 10).astype(int); _, j = np.unique(run, return_inverse=True); a = q.random(j.max() + 1)[j]; k = on & (a < .72) & (q.random(n) < .86) | (a > .962) & (q.random(n) < .8) | (q.random(n) > .992)
    _, fl = np.unique(np.round(y0, 2), return_inverse=True); fr = np.bincount(fl, k) / np.bincount(fl); _, j2 = np.unique((u0 // 3.1).astype(int) * 1009 + fl, return_inverse=True); k &= q.random(j2.max() + 1)[j2] < .30 / np.maximum(fr[fl], .30)      # a floor lit from end to end would read as one bright bar
    new = k & ~on; cell[new] = q.integers(0, 48, j.max() + 1)[j][new]; return (k, cell[k]) if k.any() else (on, c)
def panes(P, tf, u0, u1, y0, y1, n, mat, r, lit=0., kind='office', jit=.0022):
    """Individually set glass panes: each has its own small tilt and pillow so reflections break up like a real curtain wall."""
    u0, u1, y0, y1 = (np.asarray(v, float).reshape(-1) for v in np.broadcast_arrays(u0, u1, y0, y1)); k = len(u0)
    if k == 0: return
    V = np.stack([np.stack([u0, y0], 1), np.stack([u1, y0], 1), np.stack([u1, y1], 1), np.stack([u0, y1], 1)], 1); V = np.concatenate([V, np.full((k, 4, 1), n)], 2)
    t = r.normal(0, jit, (k, 1, 2)); pil = r.normal(0, jit * .6, (k, 1, 1)); sg = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])[None]; N = g.norm(np.concatenate([t + pil * sg, np.ones((k, 4, 1))], 2))
    if lit > 0:
        fl = np.unique(np.round(y0, 2), return_inverse=True)[1]; pf = np.clip(r.gamma(1.8, lit / 1.8, fl.max() + 1), 0, .7); grp = (u0 // (6. if kind == 'office' else 3.)).astype(int); q = r.random((fl.max() + 1, grp.max() - grp.min() + 1)); on = q[fl, grp - grp.min()] < pf[fl]
        if on.any():
            c = r.integers(0, 48, on.sum()) if kind == 'office' else r.integers(48, 80, on.sum()); on, c = _uneven(on, c, u0, y0, kind); uv = np.stack([auv(c, np.full(len(c), a), np.full(len(c), b)) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))], 1); P.put('emis', quads(V[on], N[on], uv), tf)
        V, N = V[~on], N[~on]
    if len(V) and lit > 0:                                                     # rooms without light: blinds and curtains drawn to different heights
        q = np.random.default_rng(int(abs(V[:, 0, :2]).sum() * 97) % 2 ** 32); c = q.random(len(V)); f = q.choice([.22, .4, .6, 1.], len(V), p=[.3, .3, .2, .2]) if kind == 'office' else q.choice([.35, 1.], len(V), p=[.35, .65])
        for nm, m in (('blind', c < .15), ('blind_d', (c >= .15) & (c < .34))):
            if m.any(): a = V[m].copy(); y_ = a[:, 2, 1] - f[m] * (a[:, 2, 1] - a[:, 0, 1]); a[:, 0, 1] = a[:, 1, 1] = y_; P.put(nm, quads(a), tf); V[m, 2, 1] = V[m, 3, 1] = np.maximum(y_, V[m, 0, 1] + 1e-3)
    if len(V): P.put(mat, quads(V, N), tf)
LIT = 1.15                                                                      # share of lit rooms (dusk)
def facade(P, p0, p1, y0, y1, style, r, o):
    """One wall between plan points. style -> real relief: mullions, fins, piers, spandrels, balconies, screens."""
    tf = wall_tf(p0, p1, y0); L = float(np.linalg.norm(np.subtract(p1, p0))); H = y1 - y0; fh = o.get('fh', 4.); nf = max(1, int(round(H / fh))); fh = H / nf; ys = np.arange(nf) * fh; gl = o['glass']; fr = o['frame']; st = o['stone']; lit = LIT * o.get('lit', .12); near = o.get('near', False); ch = .012 if near else 0.
    bar = lambda *a: B(*a, cull='-z+x-x' if len(np.unique(np.asarray(a[0]))) == 1 else '-z+y-y' if np.ndim(a[2]) == 0 and np.ndim(a[3]) == 0 else '-z')
    bay = o.get('bay', 1.5); nb = max(1, int(round(L / bay))); us = np.linspace(0, L, nb + 1); U0, Y0 = np.meshgrid(us[:-1], ys, indexing='ij'); du = L / nb
    if style == 'curtain':
        sp = .95; mech = np.array([i in o.get('mech', ()) for i in range(nf)]); ok = ~mech[None].repeat(nb, 0)
        panes(P, tf, U0[ok], U0[ok] + du, Y0[ok] + sp, Y0[ok] + fh, 0, gl, r, lit); panes(P, tf, U0[ok], U0[ok] + du, Y0[ok], Y0[ok] + sp, .0, o.get('spand', 'glass_spandrel'), r)
        P.put(fr, bar(us - .035, us + .035, 0, H, -.02, .11, ch), tf); P.put(fr, bar(0, L, ys - .04, ys + .04, -.02, .09, ch), tf); P.put(fr, bar(0, L, ys + sp - .03, ys + sp + .03, -.02, .07, ch), tf)
        if o.get('fins'): k = o['fins']; P.put(fr, bar(us[::k] - .05, us[::k] + .05, 0, H, .0, o.get('find', .42), ch), tf)
        if o.get('sills'): P.put(fr, bar(0, L, ys - .07, ys + .07, 0, .5, ch), tf)
        for y in ys[mech]: yy = y + np.arange(0, fh, .3); P.put('louvre', bar(0, L, yy, yy + .05, -.05, .16), tf); P.put('dark', bar(0, L, y, y + fh, -.35, -.06), tf)
    elif style == 'fins':
        panes(P, tf, U0, U0 + du, Y0 + .5, Y0 + fh, -.35, gl, r, lit); P.put(st, bar(0, L, ys, ys + .5, -.5, -.18, ch), tf); P.put(st, bar(us - .11, us + .11, 0, H, -.4, .42, ch * 2), tf); P.put(fr, bar(0, L, ys + .5, ys + .56, -.35, -.25), tf)
    elif style == 'grid':
        pw = o.get('pier', .5); sp = o.get('sp', 1.15); dp = o.get('deep', .45); panes(P, tf, U0 + pw / 2, U0 + du - pw / 2, Y0 + sp, Y0 + fh, -dp, gl, r, lit, o.get('kind', 'office'))
        P.put(st, bar(us - pw / 2, us + pw / 2, 0, H, -dp - .1, .06, ch * 2), tf); P.put(st, bar(0, L, ys, ys + sp, -dp - .1, 0, ch * 2), tf); um = U0 + du / 2; P.put(fr, bar(um - .03, um + .03, Y0 + sp, Y0 + fh, -dp, -dp + .07), tf); P.put(fr, bar(U0 + pw / 2, U0 + du - pw / 2, Y0 + sp, Y0 + sp + .06, -dp, -dp + .09), tf)
        P.put(st, bar(U0 + pw / 2 - .05, U0 + du - pw / 2 + .05, Y0 + sp - .08, Y0 + sp, -.1, .13, ch), tf)
        if o.get('acs'): q = np.random.default_rng(int(L * 91 + H * 7)).random(U0.shape) < o['acs']; a, b = U0[q] + pw / 2 + .25, Y0[q] + .12; P.put('plant_white', B(a, a + .92, b, b + .72, .04, .42, .02), tf); P.put('dark', B(a + .12, a + .66, b + .10, b + .62, .42, .435), tf); P.put('galv', B(a, a + .92, b - .06, b, 0., .46), tf); P.put('blind', B(a + .98, a + 1.03, b + .3, b + 1.1, .0, .05), tf)
    elif style == 'ribbon':
        sp = 1.55; panes(P, tf, U0, U0 + du, Y0 + sp, Y0 + fh, -.3, gl, r, lit); P.put(st, bar(0, L, ys, ys + sp, -.4, .12, .03 if near else 0), tf); P.put(fr, bar(us - .03, us + .03, 0, H, -.3, -.18), tf); P.put('dark', bar(0, L, ys + sp - .02, ys + sp + .05, -.32, .02), tf); P.put('dark', bar(us[::3] - .008, us[::3] + .008, 0, H, .115, .123), tf)
    elif style == 'resi':
        sp = .3; w = .9; P.put(st, bar(us - w / 2, us + w / 2, 0, H, -.5, 0, ch * 2), tf); P.put(st, bar(0, L, ys + fh - .75, ys + fh, -.5, 0, ch * 2), tf); panes(P, tf, U0 + w / 2, U0 + du - w / 2, Y0 + .02, Y0 + fh - .75, -.42, gl, r, lit * 1.5, 'home'); um = U0 + du / 2; P.put(fr, bar(um - .04, um + .04, Y0, Y0 + fh - .75, -.42, -.34), tf)
        b = r.random(nb) < .72; b = b[:, None] & (Y0 > .5); a, y = U0[b], Y0[b]; dp = 1.45; P.put(st, bar(a + .15, a + du - .15, y - .22, y, 0, dp, .02), tf); P.put(fr, bar(a + .15, a + du - .15, y + 1.02, y + 1.08, dp - .1, dp - .04), tf); P.put(gl, bar(a + .2, a + du - .2, y + .08, y + 1.02, dp - .08, dp - .06), tf)
        P.put(fr, bar(np.r_[a + .15, a + du - .2], np.r_[a + .2, a + du - .15], np.r_[y, y], np.r_[y, y] + 1.05, 0, dp - .04), tf); q = r.random(len(a)) < .35; P.put('plant_white', bar(a[q] + .4, a[q] + 1.2, y[q] + .02, y[q] + .7, .1, .45, .03), tf)
    elif style == 'screen':
        lt = o.get('lattice', st); panes(P, tf, U0, U0 + du, Y0 + .6, Y0 + fh, -.75, gl, r, lit); P.put(lt, bar(0, L, ys, ys + .6, -.9, -.55), tf); P.put(lt, bar([0, L - .5], [.5, L], 0, H, -.9, .1, ch), tf); c = 1.5; seg = []
        for d in (1, -1):
            for q in np.arange(-H, L + H, c):
                t0, t1 = max(0, (0 - q) if d > 0 else (q - L)), min(H, (L - q) if d > 0 else q)
                if t1 - t0 > .3: seg.append(((q + d * t0, t0, 0), (q + d * t1, t1, 0)))
        if seg: P.put(lt, beams([a for a, _ in seg], [b for _, b in seg], .16, .13, (0, 0, 1)), tf)
        P.put(lt, bar(0, L, ys[::3], ys[::3] + .14, -.1, .09), tf); P.put(lt, bar(us[::max(1, int(6 / du))] - .07, us[::max(1, int(6 / du))] + .07, 0, H, -.75, .07), tf)
    elif style == 'retail':
        k = max(1, int(round(L / 6.))); us = np.linspace(0, L, k + 1); du = L / k; u = us[:-1]; top = min(4.1, H - 1.2); c = r.integers(0, 8, k) * 2 + 5 * AC; on = r.random(k) < .8
        for i in range(k):
            if on[i]: q = np.array([[u[i] + .35, .35, -.55], [u[i] + du - .35, .35, -.55], [u[i] + du - .35, top, -.55], [u[i] + .35, top, -.55]])[None]; P.put('emis', quads(q, None, np.stack([auv(np.array([c[i]]), np.array([a]), np.array([b]), 2) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))], 1)), tf)
            else: panes(P, tf, [u[i] + .35], [u[i] + du - .35], [.35], [top], -.55, gl, r)
        P.put(st, bar(us - .35, us + .35, 0, H, -.8, .05, .025), tf); P.put(st, bar(0, L, top + .9, H, -.8, .02, .03), tf); P.put(st, bar(0, L, 0, .35, -.8, -.35, .02), tf); m = np.concatenate([u + du * q for q in (.27, .5, .73)]); P.put(fr, bar(m - .03, m + .03, .35, top, -.55, -.45, .008), tf); P.put(fr, bar(u, u + du, 2.6, 2.66, -.55, -.46), tf)
        P.put(fr, bar(u + .4, u + du - .4, top, top + .9, -.6, -.1, .02), tf); q = r.random(k) < .75; a = u[q]; col = r.integers(4, 12, len(a))                                        # slatted boards over the shops (no lettering)
        if len(a): V = np.stack([np.stack([a + .7, a * 0 + top + .15, a * 0 - .06], 1), np.stack([a + du - .7, a * 0 + top + .15, a * 0 - .06], 1), np.stack([a + du - .7, a * 0 + top + .75, a * 0 - .06], 1), np.stack([a + .7, a * 0 + top + .75, a * 0 - .06], 1)], 1); P.put('emis', quads(V, None, np.stack([auv(FLAT(np.minimum(col, 10)), np.full(len(a), x), np.full(len(a), y)) for x, y in ((.1, .1), (.9, .1), (.9, .9), (.1, .9))], 1)), tf)
        P.put(fr, bar(u + .2, u + du - .2, top + .92, top + 1.02, -.1, 1.5, .02), tf); P.put(st, bar(0, L, H - .25, H, -.3, .3, .04), tf)
def rect(w, d, ch=0., n=1):
    """Plan polygon (walking with the outside on the u x y side): front +z left to right."""
    if ch <= 0: return np.array([[-w / 2, d / 2], [w / 2, d / 2], [w / 2, -d / 2], [-w / 2, -d / 2]])
    c = g.rrect(w, d, ch, n + 1); return np.c_[c[:, 0], c[:, 1]][::-1]
def circle(rx, rz, n): a = np.linspace(0, 2 * np.pi, n, endpoint=False); return np.c_[rx * np.sin(a), rz * np.cos(a)]
def prism(P, mat, pl, y0, y1, tf=None):
    V = np.r_[np.c_[pl[:, 0], np.full(len(pl), y0), pl[:, 1]], np.c_[pl[:, 0], np.full(len(pl), y1), pl[:, 1]]]; n = len(pl); P.put(mat, g.orient(g.loft(np.stack([V[:n], V[n:]]))).smooth(20), tf)
def roof(P, pl, y, r, o, rich=True):
    """Roof slab, parapet with coping, plant room, chillers, tanks, ducts, mast."""
    lo, hi = pl.min(0), pl.max(0); w, d = hi - lo; c = (lo + hi) / 2; prism(P, 'roofing', pl * .995 + c * .005, y - .3, y + .05); k = len(pl); st = o['stone']; ph = o.get('par', 1.3)
    for i in range(k):
        a, b = pl[i], pl[(i + 1) % k]; L = np.linalg.norm(b - a); tf = wall_tf(a, b, y); P.put(st, B(-.02, L + .02, 0, ph, -.3, .03, .02), tf); P.put(o['frame'], B(-.05, L + .05, ph, ph + .1, -.38, .1, .02), tf)
    if not rich or min(w, d) < 9: return
    pw, pd = w * r.uniform(.26, .42), d * r.uniform(.24, .40); h = r.uniform(3.2, 5.5); plan4 = len(pl) == 4; cx, cz = c[0] + r.uniform(-.1, .1) * w, c[1] + r.uniform(-.1, .1) * d; P.put('louvre' if r.random() < .5 else st, B(cx - pw / 2, cx + pw / 2, y, y + h, cz - pd / 2, cz + pd / 2, .05)); yy = y + np.arange(.6, h - .3, .28); P.put('louvre', B(cx - pw / 2 - .06, cx + pw / 2 + .06, yy, yy + .07, cz - pd / 2 - .06, cz + pd / 2 + .06)); P.put('steel_grey', B(cx - pw / 2 - .15, cx + pw / 2 + .15, y + h, y + h + .15, cz - pd / 2 - .15, cz + pd / 2 + .15, .03))
    P.put('steel_grey', B(cx - pw * .38, cx + pw * .1, y + h, y + h + 1.1, cz - pd * .3, cz + pd * .3, .05)); P.put('dark', B(cx + pw * .16 + np.arange(3) * pw * .1, cx + pw * .2 + np.arange(3) * pw * .1, y + h, y + h + .7, cz - .3, cz + .3)); P.put('kerb', B(np.linspace(lo[0] + 2, hi[0] - 2, 5) - .3, np.linspace(lo[0] + 2, hi[0] - 2, 5) + .3, y + .05, y + .11, lo[1] + 1.2, hi[1] - 1.2)) if plan4 else None
    for sgn in (-1, 1):
        n = int(r.integers(2, 6)); x = np.linspace(lo[0] + .14 * w, hi[0] - .14 * w, n); z = c[1] + sgn * .36 * d; s = min(1.6, w / n * .33); P.put('plant_white', B(x - s, x + s, y + .35, y + 2.2, z - s * .6, z + s * .6, .05)); P.put('dark', B(x - s * .8, x + s * .8, y + .6, y + 1.7, z - s * .6 - .02, z + s * .6 + .02)); P.put('steel_grey', B(x - s, x + s, y, y + .35, z - .1, z + .1))
        for q in x: P.put('dark', g.cyl(s * .45, .16, .02, 20).move(q, y + 2.26, z))
    for _ in range(r.integers(1, 4)): P.put('plant_white', g.cyl(.9, 2.1, .08, 24).move(c[0] + r.uniform(-.38, .38) * w, y + 1.25, c[1] + r.choice([-1, 1]) * .24 * d))
    P.put('steel_grey', B(lo[0] + .15 * w, hi[0] - .15 * w, y + .4, y + .8, c[1] - .28 * d, c[1] - .28 * d + .5, .03))
    if plan4 and min(w, d) > 20 and y < 110: clutter(P, lo, hi, y, o, (cx - pw / 2, cx + pw / 2, cz - pd / 2, cz + pd / 2))
    if o.get('mast'): hh = o['mast']; P.put('steel_grey', g.cyl(.28, hh, .05, 12, r2=.07).move(cx, y + h + hh / 2, cz)); P.put('emis', _glow(g.sphere(.3, 10, 6).smooth(60), FLAT(2)).move(cx, y + h + hh, cz))
def clutter(P, lo, hi, y, o, ph):
    """What collects on a Gulf roof: rows of split-unit condensers with pipework, water tanks on stands, dishes, cable trays, duct, vents, stair head, patched membrane, dirt along the parapet."""
    w, d = hi - lo; r = np.random.default_rng(int(w * 131 + d * 977 + y * 17)); X = lambda a: lo[0] + a * w; Z = lambda a: lo[1] + a * d; put = P.put; dish = _dish()
    for _ in range(7): a, b, u, v = r.uniform(.05, .7), r.uniform(.05, .75), r.uniform(1.5, .3 * w), r.uniform(1.2, .22 * d); put(('blind_d', 'galv', 'louvre', 'dark')[r.integers(0, 3)] if r.random() < .25 else 'patch_roof', B(X(a), min(X(a) + u, X(.96)), y + .04, y + .056, Z(b), min(Z(b) + v, Z(.96))))
    for a0, a1, b0, b1 in ((.0, 1., .0, .035), (.0, 1., .965, 1.), (.0, .03, .0, 1.), (.97, 1., .0, 1.)): put('patch_roof', B(X(a0) + .3, X(a1) - .3, y + .045, y + .062, Z(b0) + .3, Z(b1) - .3))
    for bx_, side in ((.05, 1), (.83, -1)):                                    # condenser rows on rails, one pipe bundle each
        n = int(r.integers(6, 11)); z = Z(np.linspace(.12, .88, n)) + r.normal(0, .12, n); x = X(bx_) + r.normal(0, .06, n) + (0 if side > 0 else .12 * w - 1.1); ok = r.random(n) < .86; x, z = x[ok], z[ok]; h = r.choice([.78, .95, 1.35], len(x)); put('plant_white', B(x, x + .42, y + .22, y + .22 + h, z - .45, z + .45, .02)); fx = x + (.42 if side > 0 else 0.)
        for q, hh, zz in zip(fx, h, z): [put('dark', g.cyl(.29, .03, .0, 18, 'x').move(q, y + .22 + c, zz + .06)) for c in ((.42,) if hh < 1 else (.38, .98))]
        put('galv', B(x - .1, x + .5, y + .10, y + .20, [z.min() - .7], [z.min() - .6])); put('kerb', B([x.min() - .05, x.max() + .37], [x.min() + .05, x.max() + .47], y + .05, y + .22, z.min() - .7, z.max() + .7)); e = (x.mean() + .9 * side + .2); put('blind_d', B(e + np.arange(3) * .11, e + np.arange(3) * .11 + .07, y + .16, y + .23, z.min() - .5, z.max() + .5)); put('kerb', B(e - .1, e + .42, y + .04, y + .15, np.arange(z.min(), z.max(), 1.6), np.arange(z.min(), z.max(), 1.6) + .14))
        put('blind_d', B(np.minimum(x + .42 * (side > 0), e), np.maximum(x + .42 * (side > 0), e), y + .19, y + .23, z - .3, z - .24))
    zc = Z(.05) if r.random() < .5 else Z(.95) - 2.; n = int(r.integers(2, 5)); x0 = X(r.uniform(.22, .45))      # tanks in a bund
    for i in range(n): x = x0 + i * 2.1; put('grp', g.lathe([(0, 0), (.86, 0), (.90, .08)] + [(q, h_) for k in range(5) for q, h_ in ((.90, .12 + k * .32), (.94, .20 + k * .32), (.94, .30 + k * .32), (.90, .38 + k * .32))] + [(.88, 1.78), (.55, 2.02), (.25, 2.08), (.25, 2.16), (0, 2.16)], 26).smooth(35).move(x, y + .45, zc + 1.)); put('blind_d', B(x + .7, x + .78, y + .1, y + .75, zc + 1.7, zc + 1.78))
    put('kerb', B(x0 - 1.1, x0 + n * 2.1 - 1., y + .3, y + .45, zc - .05, zc + 2.05, .02)); put('galv', B(x0 - 1. + np.arange(n * 2) * 1.05, x0 - .9 + np.arange(n * 2) * 1.05, y, y + .3, zc, zc + 2.)); put('blind_d', beams([[x0 - 1., y + .78, zc + 1.74]], [[x0 + n * 2.1, y + .78, zc + 1.74]], .06, .06))
    for _ in range(int(r.integers(4, 8))): q = r.uniform(.8, 1.5); a, b = r.uniform(.2, .8), r.choice([r.uniform(.05, .16), r.uniform(.84, .95)]); put('blind_d' if r.random() < .6 else 'galv', dish.scale(q / 2), T(X(a), y + .95, Z(b)) @ R('y', 28 + r.normal(0, 6)) @ R('x', -52)); put('galv', g.cyl(.035, 1., 0, 8).move(X(a), y + .5, Z(b)))
    b0 = r.uniform(.2, .3); put('galv', beams([[X(.07), y + .32, Z(b0)], [X(.5), y + .32, Z(b0)]], [[X(.5), y + .32, Z(b0)], [X(.5), y + .32, Z(.45)]], .42, .09)); a = np.arange(X(.09), X(.49), 1.9); put('dark', B(a, a + .06, y, y + .3, Z(b0) - .24, Z(b0) + .24)); b1 = r.uniform(.68, .78); put('galv', beams([[X(.55), y + .85, Z(.55)], [X(.55), y + .85, Z(b1)]], [[X(.55), y + .85, Z(b1)], [X(.93), y + .85, Z(b1)]], .85, .60)); a = np.arange(X(.58), X(.92), 1.5); put('dark', B(a, a + .03, y + .53, y + 1.17, Z(b1) - .45, Z(b1) + .45)); put('dark', B(a[::2] + .7, a[::2] + .78, y, y + .55, Z(b1) - .36, Z(b1) + .36))
    for _ in range(9): a, b, q = r.uniform(.12, .88), r.uniform(.1, .9), r.uniform(.10, .2); put('galv', g.lathe([(q, 0), (q, .55), (q * 1.9, .6), (q * 1.9, .68), (0, .95)], 14).smooth(35).move(X(a), y + .03, Z(b)))
    a, b = r.choice([.2, .68]), r.choice([.18, .74]); x, z = X(a), Z(b); put(o['stone'], B(x, x + 3.2, y, y + 2.75, z, z + 2.7, .04)); put('kerb', B(x - .15, x + 3.35, y + 2.75, y + 2.9, z - .15, z + 2.85, .02)); put('blind_d', B(x + .5, x + 1.5, y + .08, y + 2.15, z + 2.7, z + 2.74)); put('galv', B(x + .35, x + 1.65, y + 2.3, y + 2.36, z + 2.7, z + 3.4)); put('emis', quads(np.array([[[x + .85, y + 2.2, z + 2.75], [x + 1.15, y + 2.2, z + 2.75], [x + 1.15, y + 2.28, z + 2.75], [x + .85, y + 2.28, z + 2.75]]]), None, np.broadcast_to(auv(FLAT(15), .5, .5), (1, 4, 2)))); lad = x + 2.4; put('galv', B([lad, lad + .4], [lad + .04, lad + .44], y, y + 3.5, z + 2.74, z + 2.78)); put('galv', B(lad, lad + .44, y + .3 + np.arange(10) * .3, y + .33 + np.arange(10) * .3, z + 2.74, z + 2.78))
    # loose equipment on the open part of the roof, placed without overlaps
    used = [ph, (x - .5, x + 3.6, z - .5, z + 3.8), (x0 - 1.4, x0 + n * 2.1 - .6, zc - .4, zc + 2.4), (lo[0], hi[0], Z(.14) - 1.3, Z(.14) + 1.3), (lo[0], hi[0], Z(.86) - 1.3, Z(.86) + 1.3)]; xs, zs = x, z
    for i in range(170):
        kd = i % 6; u, v = ((3.4, 1.3), (2.3, 2.4), (1.3, 1.3), (5.5, .6), (1.5, 1.2), (1.9, 1.9))[kd]; turn = r.random() < .5; u, v = (v, u) if turn else (u, v); a, b = r.uniform(lo[0] + 1.2, hi[0] - 1.2 - u), r.uniform(lo[1] + 1.2, hi[1] - 1.2 - v); q = (a - .35, a + u + .35, b - .35, b + v + .35)
        if any(q[0] < e[1] and q[1] > e[0] and q[2] < e[3] and q[3] > e[2] for e in used) or len(used) > 34: continue
        used.append(q); m = T(a + u / 2, y, b + v / 2) @ R('y', (90 if turn else 0) + r.normal(0, 1.5) + 180 * (r.random() < .5))
        if kd == 0:                                                            # three split condensers on rails
            for e in (-1.1, 0, 1.1): h = r.choice([.8, .95, 1.3]); put('plant_white', B(e - .45, e + .45, .22, .22 + h, -.2, .2, .02), m); put('dark', g.cyl(.29, .03, 0, 18, 'z').move(e - .06, .22 + h / 2, .205), m); put('galv', B(e + .30, e + .34, .3, .9, .2, .22), m)
            put('kerb', B([-1.7, -1.7], [1.7, 1.7], .05, .22, [-.18, .10], [-.10, .18]), m); put('blind_d', B(-1.7, 1.7, .10, .17, np.array([-.5, -.4]), np.array([-.44, -.34])), m)
        elif kd == 1:                                                          # solar water heater: tilted collectors, barrel tank
            put('glass_dark', g.box(2.0, .07, 1.7, .01), m @ T(0, .85, .15) @ R('x', 32)); put('galv', g.box(2.1, .05, 1.8, .01), m @ T(0, .80, .15) @ R('x', 32)); put('grp', g.cyl(.27, 2.1, .06, 20, 'x').move(0, 1.55, -.75).smooth(40), m); put('galv', B([-.9, .84, -.9, .84], [-.84, .9, -.84, .9], .05, [1.4, 1.4, .4, .4], [-.8, -.8, .85, .85], [-.74, -.74, .91, .91]), m)
        elif kd == 2: put('kerb', B(-.6, .6, .05, .35, -.6, .6, .03), m); put('galv', g.lathe([(.34, .35), (.34, .75), (.58, .82), (.60, 1.0), (.42, 1.16), (0, 1.22)], 24).smooth(35), m)      # mushroom extract fan
        elif kd == 3: put('galv', beams([[-2.7, .32, -.1], [-2.7, .32, .1]], [[2.7, .32, -.1], [2.7, .32, .1]], .11, .11), m); put('blind_d', beams([[-2.7, .27, .25]], [[2.7, .27, .25]], .06, .06), m); e = np.arange(-2.5, 2.6, 1.25); put('kerb', B(e - .08, e + .08, .05, .26, -.3, .35, .01), m)
        elif kd == 4: h = r.uniform(.4, .9); put('kerb', B(-.6, .6, .18, .18 + h, -.45, .45, .02), m); put('blind', B([-.65] * 3, [.65] * 3, .05, .17, [-.45, -.06, .33], [-.33, .06, .45]), m)      # pallet of tiles
        else: put('grp', dish.scale(.92), m @ T(0, 1.5, 0) @ R('y', r.normal(0, 8)) @ R('x', -48)); put('galv', g.cyl(.05, 1.5, 0, 10).move(0, .75, 0), m); put('kerb', B(-.5, .5, .05, .22, -.5, .5, .02), m)
    x, z = xs, zs
    for a, b, hh in ((x + .4, z + .4, 5.2), (x + 2.8, z + .5, 3.6), (X(.93), Z(.07), 4.4)): put('galv', B(a - .025, a + .025, y, y + 2.8 + hh, b - .025, b + .025)); put('galv', B(a - .7, a + .7, y + 2. + hh, y + 2.03 + hh, b - .015, b + .015)); put('galv', B(a + np.linspace(-.6, .6, 5) - .01, a + np.linspace(-.6, .6, 5) + .01, y + 1.75 + hh, y + 2.3 + hh, b - .01, b + .01))
@functools.lru_cache(None)
def _dish(): q = np.linspace(0, 1, 7); m = g.lathe(np.r_[np.c_[q, .30 * q ** 2], np.c_[q[::-1] * .985, .30 * q[::-1] ** 2 + .03]], 22).smooth(50); return join([m, g.tube([(0, .06, .98), (0, .62, .1)], .018, 6), g.cyl(.07, .16, .01, 10).move(0, .62, .06).smooth(40)]).tf(R('x', 90))
def _glow(m, cell): m = m if m.N is not None else m.smooth(40); return Mesh(m.V, m.F, m.N, auv(np.full(len(m.V), cell), np.full(len(m.V), .5), np.full(len(m.V), .5)))
def volume(P, pl, y0, y1, style, r, o, sides=None):
    k = len(pl)
    for i in range(k):
        if sides is None or i in sides: facade(P, pl[i], pl[(i + 1) % k], y0, y1, style, r, o)
def building(seed, w, d, h, style, o, plan='rect', podium=7.5, pstyle='retail', setb=0., steps=()):
    """Complete building centred at the origin of its own frame, main front towards +z."""
    r = rng(f'bld{seed}'); P = Parts(); o = dict(dict(glass='glass_blue', frame='alu', stone='limestone', lit=.12, fh=4.), **o); mk = lambda w, d: rect(w, d) if plan == 'rect' else rect(w, d, min(w, d) * .22, 5) if plan == 'round' else rect(w, d, min(w, d) * .2, 1) if plan == 'chamfer' else circle(w / 2, d / 2, max(20, int(np.pi * (w + d) / 2 / 3.)))
    y = 0.
    if podium: pp = rect(w + 2 * setb, d + 2 * setb); volume(P, pp, 0, podium, pstyle, r, dict(o, near=True)); prism(P, 'dark', pp * .97 if setb else pp * .96, .1, podium - .2); roof(P, pp, podium, r, o, False); y = podium
    vols = [(1., 1., h)] if not steps else steps; W, D = w, d
    for a, b, top in vols:
        pl = mk(w * a, d * b); volume(P, pl, y, top, style, r, o); prism(P, 'dark', pl * (1 - 1.9 / min(w * a, d * b)), y, top - .2)
        if plan in ('rect',) and style in ('curtain', 'ribbon', 'fins') : e = .16 if style == 'curtain' else .5; q = np.array([[-w * a / 2, d * b / 2], [w * a / 2, d * b / 2], [w * a / 2, -d * b / 2], [-w * a / 2, -d * b / 2]]); P.put(o['frame'] if style == 'curtain' else o['stone'], B(q[:, 0] - e, q[:, 0] + e, y, top, q[:, 1] - e, q[:, 1] + e, .03))
        roof(P, pl, top, r, dict(o, par=o.get('par', 1.3) if top == vols[-1][2] else 1.1), top == vols[-1][2]); y = top
    return P.pack()

# ------------------------------------------------------------------ Kingdom Centre
KH, KY0, KYB = 302., 198., 288.5                       # height, vertex of the opening, underside of the skybridge
kW = lambda y: 40.5 - 9.2 * (np.asarray(y, float) / KH) ** 1.25                      # half width
kD = lambda y: 17.5 - 6.5 * (np.asarray(y, float) / KH) ** 1.1                       # half depth
kz = lambda q, y: kD(y) * np.maximum(1 - np.abs(q) ** 2.15, 0) ** .74 + .55          # lens plan, blunt tips
kO = lambda y: 27.6 * np.sqrt(np.clip((np.asarray(y, float) - KY0) / (KYB - KY0), 0, None)) ** 1.02   # half width of the parabolic opening
def kingdom():
    """302 m lens-plan tower with parabolic opening and 56 m skybridge; front towards +z."""
    P = Parts(); r = rng('kingdom'); nq = 56; q = np.sin(np.linspace(-1, 1, nq + 1) * np.pi / 2 * .93) / np.sin(np.pi / 2 * .93); fh = 3.95; nf = int(round((KH - 16.) / fh)); ys = np.linspace(16., KH, nf + 1); fh = ys[1] - ys[0]
    pt = lambda q, y, off=0.: np.stack([q * kW(y), y, kz(q, y) + off], -1); tag = lambda k, v: np.stack(np.broadcast_arrays(float(k), np.reshape(v, (-1, 1)) * np.ones(4)), -1)      # uv of a pane = (KG_KIND index, random number)
    def nrm(q, y): e = 1e-3; a = pt(np.clip(q + e, -1, 1), y) - pt(np.clip(q - e, -1, 1), y); b = pt(q, y + .5) - pt(q, y - .5); return g.norm(np.cross(a, b))
    gone = lambda x, y: ((np.abs(x) < kO(y)) & (y > KY0)); mech = {17, 18, 45, 46}
    for bk in (0, 1):
        FL = np.diag([-1., 1, -1, 1]) if bk else np.eye(4)
        for kind, (a, b) in dict(v=(.32, 1.), s=(0., .32)).items():
            Q0, Y0 = np.meshgrid(q[:-1], ys[:-1] + a * fh, indexing='ij'); Q1, Y1 = np.meshgrid(q[1:], ys[:-1] + b * fh, indexing='ij'); fl = np.broadcast_to(np.arange(nf), Q0.shape); run = np.broadcast_to((np.arange(len(q) - 1) // 3)[:, None], Q0.shape); Q0, Y0, Q1, Y1, fl, run = (v.reshape(-1) for v in (Q0, Y0, Q1, Y1, fl, run)); busy = .012 + .11 * r.random(nf) ** 3; room = r.random((len(q) // 3 + 1, nf))
            C = np.stack([np.stack([Q0, Y0], 1), np.stack([Q1, Y0], 1), np.stack([Q1, Y1], 1), np.stack([Q0, Y1], 1)], 1); X = C[..., 0] * kW(C[..., 1]); out = gone(X, C[..., 1]); full = ~out.any(1); part = out.any(1) & ~out.all(1)
            V = pt(C[full][..., 0], C[full][..., 1]); k = len(V); N = nrm(C[full][..., 0], C[full][..., 1]); N = g.norm(N + r.normal(0, .0050, (k, 1, 3)) + r.normal(0, .0010, (k, 4, 3))); m_ = np.isin(fl[full], list(mech)); X = X[full].mean(1); yc = C[full][..., 1].mean(1)
            on = (room[run[full], fl[full]] < .62 * busy[fl[full]]) & (r.random(k) < .75) & (kind == 'v') & ~m_ & (np.abs(X) < .70 * kW(yc)) & ((yc < KY0 - 12) | (np.abs(X) > kO(yc) + 7)); kd = np.where(m_, 4, np.where(on, 5, int(kind == 's')))      # lit rooms stay well inside the silhouette
            P.put('kglass', quads(V, N, np.stack([kd[:, None] * np.ones(4), r.random((k, 1)) * np.ones(4)], -1)), FL)
            T3, K3 = [], []                                                                                                   # panes cut by the parabola
            for c, f_ in zip(C[part], fl[part]):
                x = c[:, 0] * kW(c[:, 1]); f = np.where(c[:, 1] > KY0, np.abs(x) - kO(c[:, 1]), np.maximum(KY0 - c[:, 1], 0) + .01); o = []
                for i in range(4):
                    j = (i + 1) % 4
                    if f[i] >= 0: o.append(c[i])
                    if (f[i] >= 0) != (f[j] >= 0): t = f[i] / (f[i] - f[j]); o.append(c[i] * (1 - t) + c[j] * t)
                for i in range(1, len(o) - 1): T3.append([o[0], o[i], o[i + 1]]); K3.append(4 if f_ in mech else int(kind == 's'))
            if T3: t3 = np.array(T3); P.put('kglass', Mesh(pt(t3[..., 0], t3[..., 1]).reshape(-1, 3), np.arange(len(t3) * 3).reshape(-1, 3), nrm(t3[..., 0], t3[..., 1]).reshape(-1, 3), np.c_[np.repeat(K3, 3), np.full(len(K3) * 3, .5)]), FL)
        # joints: flat strips on the glass (relief is invisible from the street); horizontals one floor apart, verticals barely there
        def lines(a, b, w, k, up):                                                                                     # a, b: ends (q, y)
            ok = ~gone(a[:, 0] * kW(a[:, 1]), a[:, 1]) & ~gone(b[:, 0] * kW(b[:, 1]), b[:, 1]); a, b = a[ok], b[ok]; n = nrm((a[:, 0] + b[:, 0]) / 2, (a[:, 1] + b[:, 1]) / 2); o = np.array(up) * w / 2; A_, B_ = (pt(c[:, 0], c[:, 1]) + n * .07 for c in (a, b)); P.put('kglass', quads(np.stack([A_ - o, B_ - o, B_ + o, A_ + o] if up[1] else [A_ - o, A_ + o, B_ + o, B_ - o], 1), n[:, None].repeat(4, 1), tag(k, np.full(len(n), .5))), FL)
        yy = ys[::2]; yy = np.r_[yy, KH] if yy[-1] != KH else yy; Q, I = np.meshgrid(q[1:-1], np.arange(len(yy) - 1), indexing='ij'); lines(np.stack([Q.ravel(), yy[I.ravel()]], 1), np.stack([Q.ravel(), yy[I.ravel() + 1]], 1), .10, 3, (1, 0, 0))
        Q, Y = np.meshgrid(np.arange(nq), ys[1:-1] + .16 * fh, indexing='ij'); lines(np.stack([q[Q.ravel()], Y.ravel()], 1), np.stack([q[Q.ravel() + 1], Y.ravel()], 1), .34, 2, (0, 1, 0))
    # blunt lens tips: vertical metal blade each side
    yv = np.linspace(8, KH + 1.5, 60)
    for sx in (-1, 1): P.put('k_metal', g.loft([np.c_[sx * (kW(min(y, KH)) + np.array([-.35, .45, .6, .45, -.35])), np.full(5, y), np.array([-.85, -.6, 0, .6, .85])] for y in yv]).smooth(30))
    # reveal of the opening: brushed cladding panels with joints, plus a bright trim on both faces
    t = np.linspace(-1, 1, 97); x = 27.6 * np.sign(t) * np.abs(t); y = KY0 + (KYB - KY0) * np.abs(t) ** (2 / 1.02); zz = kz(np.clip(x / kW(y), -1, 1), y); A_, B_ = np.c_[x, y, zz], np.c_[x, y, -zz]
    P.put('k_metal', quads(np.stack([B_[:-1], A_[:-1], A_[1:], B_[1:]], 1)))
    P.put('dark', beams(A_[::4] + [0, .04, 0], B_[::4] + [0, .04, 0], .06, .06)); P.put('alu', beams(A_[:-1], A_[1:], .5, .5)); P.put('alu', beams(B_[:-1], B_[1:], .5, .5))
    # skybridge: 56 m clad box girder with ribbon window and shallow arched soffit
    X = np.linspace(-29.5, 29.5, 41); zb = 4.7; yb = KYB + 1.1 * (1 - (X / 29.5) ** 2) - .3; yt = KH - .2 + 0 * X; seg = lambda y0, y1, z0, z1: (X[:-1], X[1:], (y0[1:] + y0[:-1]) / 2 if np.ndim(y0) else y0, y1, z0, z1)
    P.put('k_metal', B(*seg(yb, KYB + 4.6, -zb, zb), .04)); P.put('k_metal', B(*seg(KYB + 7.6, KH - .2, -zb, zb), .04)); P.put('dark', B(-29, 29, KYB + 4.6, KYB + 7.6, -zb + .5, zb - .5))
    for sg in (1, -1): P.put('emis', quads(np.array([[[a, KYB + 4.7, zb - .35], [b, KYB + 4.7, zb - .35], [b, KYB + 7.5, zb - .35], [a, KYB + 7.5, zb - .35]] for a, b in zip(X[1:-2], X[2:-1])]), None, np.stack([auv(rng('sb').integers(0, 48, 38), np.full(38, a), np.full(38, b)) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))], 1)), np.eye(4) if sg > 0 else np.diag([-1., 1, -1, 1]))
    P.put('alu', B(X - .12, X + .12, KYB + .6, KH, -zb - .14, zb + .14, .02)); P.put('alu', B(-29.5, 29.5, [KYB + 4.5, KYB + 7.55, KH - .3], [KYB + 4.7, KYB + 7.75, KH + .15], -zb - .2, zb + .2, .03)); P.put('steel_grey', B(-26, 26, KH + 1., KH + 1.06, [-zb, zb - .06], [-zb + .06, zb], 0)); P.put('steel_grey', B(np.arange(-26, 27, 2.), np.arange(-26, 27, 2.) + .05, KH, KH + 1.06, zb - .06, zb))
    for sx in (-1, 1): xs = sx * np.linspace(28.2, 31, 6); P.put('k_metal', B(sx * 27.7, sx * 31.2, KH - .6, KH + .4, -4.6, 4.6, .1)); P.put('emis', _glow(g.sphere(.5, 12, 8), FLAT(2)).move(sx * 29.6, KH + 1.1, 0))
    # core behind the glass
    for yy0, yy1 in zip(np.r_[8, ys[:48:6]], np.r_[ys[:48:6], KY0 - 1]):
        if yy1 > yy0: qq = np.linspace(-1, 1, 40); zc = kz(qq, yy1) - 1.; pl = np.r_[np.c_[qq * (kW(yy1) - 1.2), zc], np.c_[qq[::-1] * (kW(yy1) - 1.2), -zc[::-1]]]; prism(P, 'dark', pl, yy0, min(yy1, KY0 - 1))
    # podium: long low mall wings, curved front, stone frame with tall glazed bays and entrance canopy
    o = dict(glass='glass_blue', frame='alu', stone='granite_beige', lit=.35, near=True, bay=4.2, fh=8., sp=1.6, pier=1.1, deep=1.1); a = np.linspace(-1, 1, 25); fz = 27 + 17 * np.sqrt(1 - .82 * a ** 2); front = np.c_[a * 62, fz]; pl = np.r_[front, front[::-1] * [1, -1]]
    for i in range(len(pl)): facade(P, pl[i], pl[(i + 1) % len(pl)], 0, 16., 'grid', r, dict(o, bay=max(4., np.linalg.norm(pl[(i + 1) % len(pl)] - pl[i]))))
    prism(P, 'dark', pl * .955, .2, 15.8); roof(P, pl, 16., r, dict(o, stone='granite_beige', par=1.6), False)
    P.put('k_metal', B(-17, 17, 7.6, 8.2, 40, 55, .12)); P.put('granite_beige', B(np.linspace(-15.5, 15.5, 6) - .45, np.linspace(-15.5, 15.5, 6) + .45, 0, 7.6, 53, 53.9, .06)); P.put('emis', quads(np.array([[[-16, 7.58, 41], [16, 7.58, 41], [16, 7.58, 54], [-16, 7.58, 54]]])[:, ::-1], None, auv(FLAT(11), np.full((1, 4), .5), np.full((1, 4), .5))))
    for sx in (-1, 1):
        for zz_ in (-14, 0, 14): x = sx * 50; P.put('plant_white', B(x - 3, x + 3, 16.3, 18.6, zz_ - 2.4, zz_ + 2.4, .06)); P.put('dark', g.cyl(1.1, .2, .02, 24).move(x - 1.4, 18.7, zz_)); P.put('dark', g.cyl(1.1, .2, .02, 24).move(x + 1.4, 18.7, zz_))
    return P.pack()

# ------------------------------------------------------------------ materials
@functools.lru_cache(None)
def _noise(n=512, seed=3, f=(3, 9, 40)):
    r = np.random.default_rng(seed); fy = np.fft.fftfreq(n)[:, None]; fx = np.fft.fftfreq(n)[None]; o = 0
    for w, k in zip((1, .6, .35), f): a = np.real(np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n))) * np.exp(-((fx * n / k) ** 2 + (fy * n / k) ** 2)))); o = o + w * a / a.std()
    return ((o - o.min()) / (o.max() - o.min())).astype(np.float32)
@functools.lru_cache(None)
def streaks(tint, amt=.35, seed=1, n=512, lin=False):
    """Stone/plaster: panel joints, blotches and vertical rain-dust streaks (tile = `uv` metres)."""
    a = _noise(n, seed); r = np.random.default_rng(seed); s = cv2.GaussianBlur(np.tile(r.normal(size=(n, n)).astype(np.float32), (3, 1)), (3, 0), 1, sigmaY=70)[n:2 * n] if False else np.real(np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n))) * np.exp(-((np.fft.fftfreq(n)[None] * 6) ** 2 + (np.fft.fftfreq(n)[:, None] * 160) ** 2))))
    s = (s - s.min()) / (s.max() - s.min()); v = 1 - amt * (.6 * a + .7 * s - .45); g_ = r.normal(0, .03, (n, n)); c = np.clip(np.asarray(tint)[None, None] * (v + g_)[..., None], 0, 1); return c.astype(np.float32) if lin else np.where(c <= .0031308, 12.92 * c, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055).astype(np.float32)      # tint is linear, Mat expects sRGB
def panel_bump(n=512, k=(2, 4), w=3):
    a = np.ones((n, n), np.float32)
    for i in range(k[0]): a[:, max(0, i * n // k[0]):i * n // k[0] + w] = 0
    for j in range(k[1]): a[j * n // k[1]:j * n // k[1] + w] = 0
    return a
def _paving():
    ph = M.ph('concrete_pavement'); rd = lambda k, f: cv2.resize(cv2.imread(ph[k], f), (1024, 1024), interpolation=cv2.INTER_AREA); t = mi.ScalarTransform3f().scale([1 / 2.6, 1 / 2.6]); c = rd('diff', 1)[..., ::-1] / 255. * [1.02, .96, .88]; big = _noise(1024, 33)
    return Mat(uv=1., raw={'type': 'twosided', 'b': {'type': 'normalmap', 'normalmap': tex(rd('nor', 1)[..., ::-1], t), 'bsdf': {'type': 'blendbsdf', 'weight': tex(np.clip(big * 1.6 - .5, 0, 1), mi.ScalarTransform3f().scale([1 / 23., 1 / 23.])),
        'a': {'type': 'principled', 'base_color': tex(c, t, False), 'roughness': tex(rd('rough', 0), t)}, 'b': {'type': 'principled', 'base_color': tex(c * .84, t, False), 'roughness': tex(np.clip(rd('rough', 0) / 255. * .75, 0, 1), t)}}}})
def _precast(tint, seed, n=1536):
    """Clean precast cladding over a 14.4 m tile: slabs of 1.8 x .8 m in half bond, 15 mm joints, slabs a shade apart, a breath of dust under the courses."""
    r = np.random.default_rng(seed); kx, ky = 8, 18; y, x = np.mgrid[:n, :n] / n; row = (y * ky).astype(int); u = (x * kx + .5 * (row % 2)) % kx; t = r.normal(0, .035, (ky, kx))[row, u.astype(int)]; fx, fy = u % 1 * 14.4 / kx, y * ky % 1 * 14.4 / ky; j = (np.minimum(np.minimum(fx, 14.4 / kx - fx), np.minimum(fy, 14.4 / ky - fy)) < .009).astype(np.float32); j = cv2.GaussianBlur(j, (0, 0), .6)
    f = np.fft.fftfreq(n) * n; s = np.real(np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n))) * np.exp(-((f[None] / 70) ** 2 + (f[:, None] / 5.) ** 2)))); s = s / s.std(); big = _noise(n, seed + 3, (2, 5, 14)); v = 1 + t - .05 * np.clip(s, 0, 2) - .10 * (big - .5) + r.normal(0, .015, (n, n))
    c = np.clip(np.asarray(tint)[None, None] * (v * (1 - .5 * j))[..., None], 0, 1); return Mat(color=(1.055 * np.maximum(c, 1e-5) ** (1 / 2.4) - .055).astype(np.float32), rough=np.clip(.66 + .2 * (big - .5), .1, 1), bump=(1 - j) * .010, uv=14.4)
PAL = {  # name: (linear colour, metallic, roughness) - merged into ONE material (tracing cost grows with the number of BSDFs)
    'glass_blue': ((.30, .37, .43), 1, .055), 'glass_bronze': ((.36, .29, .22), 1, .06), 'glass_green': ((.25, .34, .32), 1, .055), 'glass_dark': ((.15, .165, .185), 1, .05), 'glass_silver': ((.47, .50, .52), 1, .07), 'glass_spandrel': ((.13, .155, .18), 1, .16),
    'alu': ((.50, .51, .53), 1, .36), 'alu_white': ((.62, .61, .58), 0, .42), 'alu_bronze': ((.20, .145, .10), 1, .4), 'alu_dark': ((.06, .062, .068), 1, .42), 'steel_grey': ((.30, .31, .32), .7, .5), 'louvre': ((.23, .235, .24), .8, .5), 'dark': ((.022, .022, .024), 0, .7), 'plant_white': ((.50, .49, .46), 0, .6), 'pole': ((.36, .365, .37), .9, .42),
    'sign_blue': ((.02, .10, .33), 0, .3), 'sign_green': ((.01, .17, .08), 0, .3), 'sign_white': ((.72, .72, .70), 0, .4), 'sign_red': ((.5, .02, .02), 0, .35), 'court': ((.045, .15, .075), 0, .7), 'clay': ((.27, .095, .055), 0, .8), 'hedge': ((.058, .080, .030), 0, .8), 'frond': ((.074, .080, .040), 0, .8), 'frond_dry': ((.17, .115, .058), 0, .85), 'dates': ((.42, .15, .025), 0, .45), 'tar': ((.010, .010, .011), 0, .30), 'stud': ((.62, .60, .54), 0, .25), 'iron': ((.09, .08, .072), .7, .5),
    'car_w': ((.66, .66, .65), 0, .16), 'car_s': ((.42, .43, .44), .8, .3), 'car_g': ((.10, .105, .115), .6, .28), 'car_b': ((.02, .045, .12), .3, .25), 'car_r': ((.24, .012, .014), .2, .25), 'satin_black': ((.018, .018, .02), 0, .45), 'rubber': ((.022, .021, .02), 0, .8), 'steel': ((.56, .55, .53), 1, .26), 'dome': ((.56, .50, .39), 0, .34), 'crane': ((.60, .36, .03), 0, .42), 'gold': ((.72, .45, .12), 1, .25), 'blind': ((.235, .215, .18), 0, .24), 'blind_d': ((.095, .088, .080), 0, .2), 'grp': ((.40, .385, .345), 0, .42), 'galv': ((.36, .37, .38), .8, .46), 'grc': ((.245, .215, .178), 0, .8), 'brand_y': ((.97, .57, .0), 0, .22), 'skin': ((.24, .13, .08), 0, .6)}
LEAF = ('frond', 'frond_dry', 'hedge')                                          # palette entries that go to the translucent 'leaf' material
def _bucket(n): return 'leaf' if n in LEAF else 'palette' if n in PAL else n
PALN = {n: i for i, n in enumerate(PAL)}
KG_RES = (.045, .062, .090)                                                    # what is left of the traced mirror image in the Kingdom Centre glass, see _kglass()
def _palette():
    n = 64; c, m, r = np.zeros((1, n, 3), np.float32), np.zeros((1, n, 1), np.float32), np.zeros((1, n, 1), np.float32)
    for i, (a, b, q) in enumerate(PAL.values()): c[0, i] = a; m[0, i] = b; r[0, i] = q
    t = lambda a: {'type': 'bitmap', 'bitmap': mi.Bitmap(a), 'raw': True, 'filter_type': 'nearest'}
    return Mat(uv=1., raw={'type': 'twosided', 'b': {'type': 'principled', 'base_color': t(c), 'metallic': t(m), 'roughness': t(r), 'specular': .5}})
def _leaf():
    """Thin leaves: no gloss, about a third of the light comes through (a low sun behind them glows instead of glinting)."""
    c = np.zeros((1, 64, 3), np.float32); c[0, :len(PAL)] = [a for a, *_ in PAL.values()]; return Mat(uv=1., raw={'type': 'principledthin', 'base_color': {'type': 'bitmap', 'bitmap': mi.Bitmap(c), 'raw': True, 'filter_type': 'nearest'}, 'roughness': .85, 'diff_trans': .75, 'spec_trans': 0., 'eta': 1.12, 'flatness': 0.})
def _paluv(name, n): return np.tile(np.float32([(PALN[name] + .5) / 64, .5]), (n, 1))
MATS = {}
def mat(name):
    if name not in MATS: MATS[name] = _mk(name)
    return MATS[name]
def _mk(n):
    ph = M.ph; stone = lambda c, uv=3.6, rough=.62, seed=1, k=(3, 6): Mat(color=streaks(tuple(c), seed=seed), rough=np.clip(rough + .25 * (_noise(seed=seed + 5) - .5), .1, 1), bump=panel_bump(k=k) * .012, uv=uv)
    d = {'palette': _palette, 'leaf': _leaf, 'kglass': lambda: Mat(color=KG_RES, metal=1., rough=.075, uv=1.),
         'k_metal': lambda: Mat(color=(.60, .615, .63), metal=1., rough=.34, bump=panel_bump(k=(2, 2)) * .01, uv=3.),
         
         'limestone': lambda: stone((.50, .405, .295)), 'sandstone': lambda: _precast((.41, .385, .35), 2), 'granite_beige': lambda: stone((.47, .40, .32), rough=.45, seed=4, k=(3, 5)), 'white_stone': lambda: stone((.63, .59, .52), rough=.55, seed=6), 'concrete': lambda: stone((.36, .345, .325), rough=.75, seed=7, uv=5., k=(2, 3)), 'granite_dark': lambda: stone((.10, .095, .092), rough=.3, seed=8, uv=3., k=(3, 5)), 'precast': lambda: stone((.545, .48, .39), rough=.7, seed=9, uv=6., k=(2, 4)),
         'roofing': lambda: Mat(color=streaks((.33, .29, .24), .5, 11), rough=.9, uv=14.),
         'asph_far': lambda: Mat(color=streaks((.085, .078, .072), .45, 12), rough=.8, uv=22.), 'paving': lambda: _paving(), 'sand': lambda: Mat(color=streaks((.40, .322, .24), .5, 13), rough=.95, uv=26.), 'soil': lambda: Mat(color=streaks((.16, .105, .065), .6, 14), rough=.95, uv=2.),
         'kerb_y': lambda: Mat(color=streaks((.62, .43, .05), .9, 15), rough=.6, uv=1.7), 'kerb_k': lambda: Mat(color=streaks((.045, .043, .04), .9, 16), rough=.65, uv=1.7), 'kerb': lambda: Mat(color=streaks((.42, .39, .34), .7, 17), rough=.8, uv=1.9), 
         'trunk': lambda: Mat(color=streaks((.20, .135, .08), .9, 18), rough=.9, uv=.9), }
    if n in d: return d[n]()
    return M.get(n)
def add(scene, P, tf=None):
    """Loose Parts -> Scene (look-dev of single assets)."""
    for k, ms in P.items():
        if k == 'emis': continue
        mt = mat(_bucket(k))
        for m in ms: scene.add(Mesh(m.V, m.F, m.N, _paluv(k, len(m.V)) if k in PAL else m.UV / (mt.uv or 1.)), mt, tf)

# ------------------------------------------------------------------ vehicles (no brands)
CAR = dict(
    sedan=dict(L=4.86, W=.925, wb=(1.44, -1.40), r=.335, top=[(-2.43, .84), (-2.40, 1.00), (-2.30, 1.075), (-1.95, 1.10), (-1.72, 1.15), (-1.05, 1.395), (-.6, 1.45), (-.1, 1.44), (.32, 1.35), (1.02, 1.00), (1.25, .965), (2.0, .855), (2.30, .775), (2.40, .715), (2.43, .66)], belt=[(-2.43, .8), (-2.2, .97), (-1., .965), (.9, .90), (1.4, .86), (2.1, .74), (2.43, .56)],
               dlo=[(.86, .955), (.30, 1.335), (-.1, 1.385), (-.6, 1.395), (-1.0, 1.345), (-1.62, 1.10), (-1.52, 1.0)], ws=(1.0, .74, .31, .58), rw=(-1.08, .56, -1.70, .70), doors=(.98, -.33, -1.22), clad=.27),
    suv=dict(L=4.95, W=.975, wb=(1.46, -1.42), r=.385, top=[(-2.47, .95), (-2.45, 1.15), (-2.38, 1.35), (-2.2, 1.66), (-2.0, 1.76), (-1.2, 1.815), (-.4, 1.82), (.05, 1.77), (.42, 1.64), (1.12, 1.17), (1.3, 1.13), (2.05, 1.06), (2.34, .99), (2.44, .91), (2.475, .82)], belt=[(-2.47, .9), (-2.3, 1.10), (-1., 1.10), (.9, 1.06), (1.4, 1.02), (2.1, .94), (2.47, .72)],
             dlo=[(.93, 1.115), (.38, 1.60), (.0, 1.70), (-1.0, 1.735), (-1.75, 1.69), (-2.02, 1.50), (-2.06, 1.17)], ws=(1.10, .79, .42, .64), rw=(-2.12, .62, -2.38, .74), doors=(1.02, -.28, -1.20), clad=.42),
    hatch=dict(L=4.35, W=.90, wb=(1.32, -1.27), r=.33, top=[(-2.17, .85), (-2.15, 1.05), (-2.08, 1.2), (-1.82, 1.42), (-1.5, 1.52), (-.8, 1.575), (-.1, 1.57), (.3, 1.48), (.98, 1.07), (1.2, 1.03), (1.8, .935), (2.06, .84), (2.15, .75), (2.175, .68)], belt=[(-2.17, .82), (-2.0, 1.03), (-1., 1.0), (.9, .94), (1.3, .9), (1.9, .81), (2.17, .58)],
               dlo=[(.86, .985), (.28, 1.44), (-.1, 1.505), (-.8, 1.51), (-1.35, 1.44), (-1.78, 1.16), (-1.72, 1.06)], ws=(.97, .72, .28, .58), rw=(-1.82, .58, -2.1, .68), doors=(.94, -.30, -1.12), clad=.36),
    pickup=dict(L=5.32, W=.94, wb=(1.66, -1.52), r=.39, top=[(-2.66, 1.0), (-2.64, 1.13), (-2.5, 1.17), (-1.02, 1.18), (-.90, 1.30), (-.78, 1.70), (-.5, 1.79), (.2, 1.79), (.55, 1.66), (1.24, 1.19), (1.4, 1.15), (2.25, 1.08), (2.52, 1.0), (2.62, .92), (2.66, .84)], belt=[(-2.66, .9), (-2.45, 1.12), (-1., 1.13), (.9, 1.08), (1.5, 1.04), (2.3, .95), (2.66, .72)],
                dlo=[(1.03, 1.14), (.50, 1.58), (.15, 1.67), (-.4, 1.685), (-.70, 1.65), (-.78, 1.45), (-.80, 1.19)], ws=(1.20, .79, .54, .64), rw=(-.76, .62, -.93, .70), doors=(1.10, .10, -.74), clad=.44, big=1.28, bed=(-2.52, -1.02)),
    van=dict(L=5.30, W=.95, wb=(1.70, -1.45), r=.345, sc=.88, tumble=.10, pw=5., top=[(-2.65, .95), (-2.64, 1.6), (-2.58, 1.96), (-2.4, 2.06), (-1., 2.10), (.6, 2.08), (1.0, 2.0), (1.25, 1.84), (1.98, 1.22), (2.2, 1.11), (2.48, .97), (2.60, .84), (2.65, .72)], belt=[(-2.65, .9), (-2.4, 1.13), (0, 1.13), (1.6, 1.10), (2.3, .94), (2.65, .62)],
             dlo=[(1.76, 1.17), (1.18, 1.75), (.85, 1.84), (-1.2, 1.86), (-2.30, 1.82), (-2.36, 1.22)], ws=(1.94, .80, 1.18, .72), rw=(-2.48, .70, -2.60, .78), doors=(1.62, .45, -.95), clad=.32),
    bus=dict(L=11.6, W=1.26, wb=(3.7, -3.1), r=.49, sc=.45, tumble=.05, pw=9., nose=26., top=[(-5.8, 1.3), (-5.79, 2.5), (-5.72, 2.95), (-5.5, 3.10), (0, 3.12), (5.2, 3.10), (5.55, 2.95), (5.72, 2.4), (5.79, 1.6), (5.8, 1.0)], belt=[(-5.8, 1.1), (-5.5, 1.30), (5.4, 1.30), (5.8, .95)],
             dlo=[(5.3, 1.34), (5.3, 2.62), (-5.3, 2.62), (-5.3, 1.34)], ws=(5.5, 1., 5.3, 1.), rw=(-5.5, 1., -5.6, 1.), doors=(4.6, 0., -2.), clad=.36, hy=.98, ty=1.35))
PAINTS = dict(white=((.74, .74, .73), 0., .22), pearl=((.60, .585, .55), .1, .32), silver=((.46, .47, .48), .75, .33), black=((.012, .012, .014), 0., .28), grey=((.12, .125, .135), .6, .32), champagne=((.42, .345, .25), .6, .34), blue=((.02, .05, .14), .4, .3), red=((.27, .012, .014), .2, .3),
              sand=((.50, .40, .26), .3, .30), bronze=((.16, .085, .045), .6, .32), burgundy=((.10, .008, .016), .3, .28), teal=((.015, .10, .12), .3, .30), blue2=((.03, .13, .38), .2, .28), orange=((.52, .12, .015), .1, .28), olive=((.075, .085, .05), .2, .40), coach=((.62, .60, .55), 0., .30))
def _drop(pre):
    """Remove cache files of older versions of this module."""
    import glob; [os.remove(q) for q in glob.glob(f'{CACHE}/{pre}{"?" * 12}.npz')]
AT = 1536                                                                       # skin atlas px; charts: side / top / front+rear in metres
def _uvc(chart, a, b, sc=1.):
    """chart coords in metres -> atlas uv (v down); sc shrinks vehicles larger than a chart."""
    k = 1 / 6.0; a, b = np.asarray(a) * sc, np.asarray(b) * sc; oy = {'side': 0., 'top': 2.0, 'front': 4.05, 'rear': 4.05}[chart]; ox = {'side': 2.75, 'top': 2.75, 'front': 1.15, 'rear': 3.55}[chart]; oy2 = {'side': 1.95, 'top': 3.0, 'front': 6.0, 'rear': 6.0}[chart]
    return np.stack([(np.asarray(a) + ox) * k, (oy2 - np.asarray(b)) * k], -1)
def car_skin(kind):
    """Painted detail layer: glass, trims, grille, shut lines (bump). Returns mask, colour, rough, metal, height."""
    C = CAR[kind]; ss = 2; n = AT * ss; mask = np.zeros((n, n), np.float32); col = np.full((n, n, 3), .02, np.float32); ro = np.full((n, n), .3, np.float32); me = np.zeros((n, n), np.float32); hg = np.ones((n, n), np.float32)
    K = C.get('sc', 1.); P = lambda ch, p: (np.array([_uvc(ch, a, b, K) for a, b in p]) * n * 16).astype(np.int32)[None]
    def fill(ch, p, c, r=.3, m=0., k=1.):
        q = P(ch, p); cv2.fillPoly(mask, q, k, cv2.LINE_AA, 4); cv2.fillPoly(col, q, c, cv2.LINE_AA, 4); cv2.fillPoly(ro, q, r, cv2.LINE_AA, 4); cv2.fillPoly(me, q, m, cv2.LINE_AA, 4)
    def line(ch, p, w, c=None, r=.3, m=0., h=None, closed=False):
        q = P(ch, p); t = max(1, int(w * K * n / 6.))
        if c is not None: [cv2.polylines(l, q, closed, v, t, cv2.LINE_AA, 4) for l, v in ((mask, 1.), (col, c), (ro, r), (me, m))]
        if h is not None: cv2.polylines(hg, q, closed, h, t, cv2.LINE_AA, 4)
    gls, blk, chrm = (.012, .013, .015), (.018, .018, .019), (.6, .6, .61); L = C['L'] / 2; sm = lambda p, k=40, cl=False: g.catmull(p, k, cl); W = C['W']; f = C['doors']; H = max(b for _, b in C['top']); by = np.interp(0, *zip(*C['belt'])); s2 = lambda p: [(-a, b) for a, b in p]; dn = lambda a: cv2.resize(a, (AT, AT), interpolation=cv2.INTER_AREA); big = C.get('big', 1.28 if kind == 'suv' else 1.)
    def lamps(hy, ty):                                                         # housings of the lamps, seen when they are off or beside the glowing core
        for s_ in (-1, 1): fill('front', [(s_ * .46, hy + .06), (s_ * (W - .06), hy + .085), (s_ * (W - .05), hy - .02), (s_ * .52, hy - .075)], (.30, .31, .32), .08, .8); line('front', [(s_ * .46, hy + .06), (s_ * (W - .06), hy + .085), (s_ * (W - .05), hy - .02), (s_ * .52, hy - .075)], .014, blk, .3, closed=True); fill('rear', [(s_ * .44, ty + .07), (s_ * (W - .04), ty + .09), (s_ * (W - .04), ty - .09), (s_ * .50, ty - .07)], (.13, .006, .006), .08); fill('side', [(-L, ty + .09), (-L + .26, ty + .06), (-L + .22, ty - .06), (-L, ty - .09)], (.13, .006, .006), .08)
    if kind == 'bus':                                                          # city bus: glazed band with pillars, doors, dark skirt, one accent stripe
        fill('side', [(-5.62, 1.32), (5.72, 1.32), (5.62, 2.66), (-5.55, 2.66)], gls, .04)
        for x in np.arange(-4.4, 5., 1.5): line('side', [(x, 1.32), (x, 2.66)], .05, (.03,) * 3, .3)
        fill('side', [(-5.8, 0), (5.8, 0), (5.8, .34), (-5.8, .34)], blk, .55); line('side', [(-5.7, 1.18), (5.7, 1.18)], .10, (.03, .10, .12), .3); line('side', [(-5.7, .74), (5.7, .74)], .012, (.01,) * 3, .6, h=0.)
        for x in (4.55, .1, -4.3): fill('side', [(x - .6, .36), (x + .6, .36), (x + .6, 2.6), (x - .6, 2.6)], gls, .05); [line('side', [(x + o, .36), (x + o, 2.6)], .04, (.02,) * 3, .4) for o in (-.6, 0, .6)]
        fill('front', [(-1.12, 1.10), (1.12, 1.10), (1.10, 2.62), (-1.10, 2.62)], gls, .035); fill('front', [(-1.05, 2.70), (1.05, 2.70), (1.0, 2.96), (-1.0, 2.96)], blk, .2); fill('front', [(-1.3, 0), (1.3, 0), (1.3, .42), (-1.3, .42)], blk, .5); fill('rear', [(-1.0, 1.75), (1.0, 1.75), (.98, 2.65), (-.98, 2.65)], gls, .05); fill('rear', [(-1.3, 0), (1.3, 0), (1.3, .45), (-1.3, .45)], blk, .5); [line('rear', [(-.85, y), (.85, y)], .03, blk, .5) for y in np.arange(.6, 1.25, .09)]
        for x in (-3.6, -.6, 2.4): fill('top', [(x - 1., -.8), (x + 1., -.8), (x + 1., .8), (x - 1., .8)], (.30, .30, .30), .5); line('top', [(x - 1., -.8), (x + 1., -.8), (x + 1., .8), (x - 1., .8)], .05, blk, .6, closed=True); [line('top', [(x - .9, o), (x + .9, o)], .06, (.06,) * 3, .6) for o in np.arange(-.6, .7, .3)]
        lamps(C['hy'], C['ty']); return dn(mask), dn(col), dn(ro), dn(me), dn(hg)
    tp = _smtop(C); z0, w0, z1, w1 = C['ws']; y0, y1 = tp(z0) + .02, tp(z1) - .05; oval = lambda x, h, a, b, n=20: [(x + a * np.cos(q), h + b * np.sin(q)) for q in np.linspace(0, 2 * np.pi, n, endpoint=False)]
    def cabin(ch, m):                                                          # what is seen through the windscreen, drawn in (x, height 0..1 up the glass); m maps it to a chart
        hs = y1 - y0; wd = lambda h: (w0 + (w1 - w0) * h) * .93; f_ = lambda q, c: fill(ch, [m(x, h) for x, h in q], c, .03)
        f_([(-wd(.03), .03), (wd(.03), .03), (wd(.97), .97), (-wd(.97), .97)], (.050, .042, .036)); f_([(-wd(.5) * .72, .47), (wd(.5) * .72, .47), (w1 * .66, .86), (-w1 * .66, .86)], (.50, .37, .25))            # tailgate glass, the low sun beyond it
        for x in (-.37, .37): f_(oval(x, .60, .105, .075 / hs), (.02,) * 3); f_([(x - .25, .02), (x + .25, .02), (x + .20, .52), (x - .20, .52)], (.024,) * 3)
        x = .37; f_([(x - .24, .05), (x + .24, .05), (x + .21, .34), (x + .08, .46), (x - .08, .46), (x - .21, .34)], (.085, .080, .078)); f_(oval(x, .46 + .10 / hs, .082, .118 / hs), (.10, .058, .038)); f_(oval(x, .46 + .165 / hs, .090, .075 / hs), (.30, .29, .28) if kind in ('pickup', 'hatch') else (.012,) * 3)      # driver on the left: shirt, face, hair or white headcloth
        f_([(-wd(0) * .98, .0), (wd(0) * .98, .0), (wd(.12) * .96, .13), (-wd(.12) * .96, .13)], (.018,) * 3)
        line(ch, [m(*q) for q in oval(x, .20, .19, .13 / hs, 30)], .022, (.012,) * 3, .4, closed=True); fill(ch, [m(a, b) for a, b in ((-.10, .90), (.10, .90), (.09, .985), (-.09, .985))], (.012,) * 3, .3)
    # side: glass, pillars, chrome surround, shut lines, sill cladding, handles
    d = C['dlo']; dl = np.r_[sm(d, 60), np.array(d[-1:] + d[:1])]; fill('side', dl, gls, .035)
    if kind != 'van':
        lo_, hi_ = d[0][1], max(b for _, b in d); q = lambda a, c: fill('side', [(z_, lo_ + (hi_ - lo_) * h) for z_, h in a], c, .035); q([(f[0] - .52, .12), (f[2] + .15, .12), (f[2] + .22, .84), (f[1] + .35, .86)], (.13, .10, .075))
        for z_ in (f[1] + .10, f[2] + .22): q(oval(z_, .60, .07, .19), (.02,) * 3); q([(z_ - .10, .0), (z_ + .20, .0), (z_ + .10, .50), (z_ - .06, .50)], (.022,) * 3)
        z_ = f[1] + .30; q(oval(z_, .62, .10, .25), (.06, .04, .03)); q([(z_ - .20, .0), (z_ + .26, .0), (z_ + .12, .40), (z_ - .10, .42)], (.05,) * 3)
    line('side', dl, .010, (.01,) * 3, .3, closed=True); line('side', dl, .022, chrm if kind != 'hatch' else blk, .2, 1. if kind != 'hatch' else 0, closed=True)
    line('side', [(f[1] + .03, by - .0), (f[1] - .01, H)], .075, blk, .12); line('side', [(f[2] - .12, by), (f[2] - .02, H - .1)], .05, blk, .15) if kind != 'sedan' else None
    seam = dict(w=.011, c=(.004, .004, .004), r=.6, h=0.)
    line('side', sm([(f[0], by + .02), (f[0] + .03, .62), (f[0] - .06, .28)]), **seam); line('side', [(f[1], by + .02), (f[1] - .01, .28)], **seam); line('side', sm([(f[2] - .28, by + .05), (f[2] - .20, .85), (f[2] + .10, .62), (f[2] + .16, .28)]), **seam); line('side', [(f[0] - .06, .28), (f[2] + .16, .28)], **seam)
    fill('side', [(-L, 0), (L, 0), (L, C['clad'] - .02), (-L, C['clad'])], blk, .55); line('side', [(-L + .1, C['clad'] + .035), (L - .1, C['clad'] + .015)], .012, chrm if kind == 'suv' else blk, .25, 1.)
    for q in (f[1] + .14, f[2] - .06): fill('side', sm([(q, by - .10), (q + .10, by - .085), (q + .20, by - .10), (q + .10, by - .125)], 24, True), chrm, .15, 1.); line('side', [(q, by - .13), (q + .2, by - .13)], .03, h=.3)
    line('side', sm([(-1.95, by - .13), (0, by - .16), (1.9, by - .24)]), .05, h=.75)                             # character line
    line('side', sm([(-1.72, .92), (-1.60, .97), (-1.48, .92), (-1.60, .80)], 24, True), .008, (.004,) * 3, .6, h=0.) if kind != 'suv' else None
    # top: windscreen, backlight, bonnet, sunroof
    z0, w0, z1, w1 = C['ws']; fill('top', s2([(-w0, 0)]) and [(z0 + .04, -w0), (z0 + .13, 0), (z0 + .04, w0), (z1, w1), (z1 - .05, 0), (z1, -w1)], gls, .03); cabin('top', lambda x, h: (z0 + .06 + (z1 - z0 - .08) * h, x)); line('top', [(z0 + .05, -w0 - .02), (z0 + .14, 0), (z0 + .05, w0 + .02)], .05, blk, .6)
    z2, w2, z3, w3 = C['rw']; fill('top', [(z2, -w2), (z2 + .05, 0), (z2, w2), (z3, w3), (z3 - .04, 0), (z3, -w3)], gls, .035); fz = L - .24
    for s_ in (-1, 1): line('top', sm([(z0 + .1, s_ * (W - .13)), (1.6, s_ * (W - .12)), (fz - .12, s_ * (W - .24)), (fz, s_ * .4)]), **seam); line('top', [(z1 - .15, s_ * w1 * .97), (z2 + .1, s_ * w1 * .97)], .02, blk, .4, h=.4); line('top', sm([(z0 + .3, s_ * .38), (fz - .15, s_ * .30)]), .05, h=.8)
    line('top', [(fz, -.42), (fz + .02, 0), (fz, .42)], **seam); fill('top', [(z1 - .28, -w1 * .72), (z1 - .28, w1 * .72), (z1 - 1.05, w1 * .72), (z1 - 1.05, -w1 * .72)], gls, .05)
    if kind == 'sedan': [line('top', [(z3 - .08, s_ * .70), (-L + .12, s_ * .68)], **seam) for s_ in (-1, 1)]
    # front: grille, lamps housings, intakes, blank plate
    k = big; gt = .735 if big == 1 else .80; g0 = [(-.44, gt * k), (.44, gt * k), (.40, .56 * k), (.26, .50 * k), (-.26, .50 * k), (-.40, .56 * k)]; fill('front', g0, (.012,) * 3, .5); line('front', g0, .024, chrm, .15, 1., closed=True)
    for y in np.arange(.53, gt - .01, .036): line('front', [(-.42, y * k), (.42, y * k)], .010, (.10, .10, .105), .3, 1., h=.4)
    for s_ in (-1, 1): fill('front', [(s_ * .88, .40 * k), (s_ * .60, .42 * k), (s_ * .54, .30 * k), (s_ * .86, .28 * k)], blk, .5); line('front', [(s_ * .84, .42 * k), (s_ * .58, .44 * k)], .012, chrm, .2, 1.)
    fill('front', [(-.55, .40 * k), (.55, .40 * k), (.48, .27 * k), (-.48, .27 * k)], (.012,) * 3, .6); fill('front', [(-1, 0), (1, 0), (1, .22 * k), (-1, .22 * k)], blk, .55); fill('front', [(-.26, .47 * k), (.26, .47 * k), (.26, .385 * k), (-.26, .385 * k)], (.62, .62, .6), .4); line('front', [(-.26, .47 * k), (.26, .47 * k), (.26, .385 * k), (-.26, .385 * k)], .008, blk, .4, closed=True); c = np.array(C['ws']); fill('front', [(-w0, by + .09), (w0, by + .09), (w1, H - .08), (-w1, H - .08)], gls, .03); cabin('front', lambda x, h: (x, y0 + (y1 - y0) * h))
    # rear
    ry = C['top'][1][1]; fill('rear', [(-w3, ry + .1), (w3, ry + .1), (w2, H - .09), (-w2, H - .09)], gls, .035) if kind != 'sedan' else None; pl = [(-.27, ry - .16), (.27, ry - .16), (.27, ry - .275), (-.27, ry - .275)]; fill('rear', [(-.34, ry - .12), (.34, ry - .12), (.30, ry - .30), (-.30, ry - .30)], blk, .4); fill('rear', pl, (.62, .62, .6), .4)
    fill('rear', [(-1, 0), (1, 0), (.95, .36), (-.95, .36)], blk, .5); line('rear', [(-.9, .60), (.9, .60)], **seam); line('rear', [(-.62, ry), (-.6, .62), (.6, .62), (.62, ry)], **seam)
    for s_ in (-1, 1): fill('rear', [(s_ * .55, .33), (s_ * .78, .33), (s_ * .76, .27), (s_ * .57, .27)], chrm, .2, 1.); fill('rear', [(s_ * .60, .43), (s_ * .82, .44), (s_ * .82, .41), (s_ * .60, .40)], (.25, .008, .008), .25)
    if 'bed' in C: z0, z1 = C['bed']; q = [(z0, -W + .16), (z1, -W + .16), (z1, W - .16), (z0, W - .16)]; fill('top', q, (.02, .02, .021), .55); line('top', q, .02, h=0., closed=True); [line('top', [(z, -W + .16), (z, W - .16)], .02, (.008,) * 3, .6) for z in np.linspace(z0, z1, 4)[1:-1]]
    lamps(*_lamp_y(kind)); return dn(mask), dn(col), dn(ro), dn(me), dn(hg)
def _lamp_y(kind): C = CAR[kind]; o = .115 if C.get('big', 1.28 if kind == 'suv' else 1.) == 1 else .20; return C.get('hy', _smtop(C)(C['L'] / 2 - .30) - o), C.get('ty', (C['top'][1][1] if kind != 'van' else 1.2) - o)
def tex(a, tf=None, raw=True):
    """8-bit bitmap texture object (shareable between materials, small in memory)."""
    a = np.asarray(a); a = a if a.ndim == 3 else a[..., None]; a = a if a.dtype == np.uint8 else (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8); d = {'type': 'bitmap', 'bitmap': mi.Bitmap(np.ascontiguousarray(a)), 'raw': raw, 'format': 'auto'}
    return mi.load_dict({**d, **({'to_uv': tf} if tf is not None else {})})
KIND, PN = list(CAR), list(PAINTS)
@functools.lru_cache(None)
def car_paint():
    """One BSDF for the whole fleet: body style selects a third of the skin atlas in v, paint is chosen by the integer part of u."""
    f = f"{CACHE}/riyadh_skin_{hashlib.md5(_SRC.encode()).hexdigest()[:12]}.npz"
    if not os.path.exists(f): _drop('riyadh_skin_'); L = [(np.clip(np.concatenate(a), 0, 1) * 255 + .5).astype(np.uint8) for a in zip(*[car_skin(k) for k in KIND])]; np.savez(f'{f}.{os.getpid()}.npz', *L); os.replace(f'{f}.{os.getpid()}.npz', f)
    z = np.load(f); mk, col, ro, me, hg = (z[q] for q in z.files); hg = cv2.resize(hg, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA).astype(np.float32) / 255; n = len(PN); c, m, r = (np.zeros((1, n, k), np.float32) for k in (3, 1, 1)); dust = np.clip((_noise(512, 21) - .35) * .5, 0, .2)
    for i, (a, b, q) in enumerate(PAINTS.values()): c[0, i] = a; m[0, i] = b; r[0, i] = q
    t = lambda a: {'type': 'bitmap', 'bitmap': mi.Bitmap(a), 'raw': True, 'filter_type': 'nearest', 'to_uv': mi.ScalarTransform3f().scale([1 / n, 1])}
    return Mat(uv=1., raw={'type': 'twosided', 'b': {'type': 'bumpmap', 'arbitrary': {'type': 'bitmap', 'bitmap': mi.Bitmap(cv2.GaussianBlur(hg, (0, 0), .6)[..., None].astype(np.float32)), 'raw': True}, 'scale': .006, 'bsdf': {'type': 'blendbsdf', 'weight': tex(mk),
        'a': {'type': 'principled', 'base_color': t(c), 'metallic': t(m), 'roughness': t(r), 'clearcoat': 1., 'clearcoat_gloss': .96, 'specular': .5}, 'b': {'type': 'principled', 'base_color': tex(col), 'metallic': tex(me), 'roughness': tex(ro), 'specular': .7}}}})
def _clipuv(m):
    """Cut a patch exactly along the unit square of its UVs (triangle by triangle), so that a lamp gets a straight outline."""
    out = []
    for f in m.F:
        q = np.c_[m.V[f], m.N[f], m.UV[f]]
        for ax, s, b in ((6, 1, 0.), (6, -1, -1.), (7, 1, 0.), (7, -1, -1.)):
            if not len(q): break
            d = q[:, ax] * s - b; r = []
            for i in range(len(q)):
                a, c, da, dc = q[i - 1], q[i], d[i - 1], d[i]
                if (da >= 0) != (dc >= 0): r.append(a + (c - a) * (da / (da - dc)))
                if dc >= 0: r.append(c)
            q = np.array(r)
        if len(q) > 2: out.append(q)
    c = np.cumsum([0] + [len(q) for q in out]); Q = np.concatenate(out); return Mesh(Q[:, :3], np.array([(o, o + i, o + i + 1) for q, o in zip(out, c) for i in range(1, len(q) - 1)]), Q[:, 3:6], Q[:, 6:])
def _skin_uv(m, kind, paint): return Mesh(m.V, m.F, m.N, np.stack([m.UV[:, 0] + PN.index(paint), (np.clip(m.UV[:, 1] + .003 * m.UV[:, 0], 0, .999) + KIND.index(kind)) / len(KIND)], 1))
def _sec(C, z):
    """Half cross-section at station z: list of (x, y) from the floor centre up to the roof centre."""
    L = C['L'] / 2; W = C['W']; q = abs(z) / (L + .02); w = W * (1 - q ** C.get('nose', 6.5 if z > 0 else 9)) ** (1 / 3.0); pc = lambda k: np.interp(z, *zip(*C[k])); h = _smtop(C)(z); y0 = .20 + .08 * np.clip((q - .82) / .18, 0, 1) ** 2 + (.05 if C['r'] > .36 else 0); b = max(min(_smbelt(C)(z), h - .012), y0 + .2); h = max(h, b + .012)
    ym = y0 + (b - y0) * .52; lo = [(0, y0), (w * .55, y0), (w * .86, y0 + .004), (w * .945, y0 + .03), (w * .968, y0 + .08)]; yy = np.linspace(y0 + .14, b - .035, 12); xx = w * (1 - .030 * np.abs((yy - ym) / (b - ym + 1e-6)) ** 2.2); cr = np.exp(-((yy - (b - .16)) / .05) ** 2) * .010; side = list(zip(xx + cr * w, yy))
    tall = np.clip((h - b) / .40, 0, 1); gw = w * (.968 - .035 * tall); ph = np.linspace(0, np.pi / 2, 22)[0:]; p = C.get('pw', 3.4) - .6 * (1 - tall); tau = np.sin(ph) ** (2 / p); x = gw * np.cos(ph) ** (2 / p) * (1 - C.get('tumble', .20) * tall * tau); return np.array(lo + side + [(w * .972, b - .012)] + list(zip(x, b + (h - b) * tau)))
@functools.lru_cache(None)
def _sm1(key): z, y = np.array(key).T; x = np.linspace(z[0], z[-1], 900); v = np.interp(x, z, y); s = 26; pad = np.r_[2 * v[0] - v[s * 3:0:-1], v, 2 * v[-1] - v[-2:-s * 3 - 2:-1]]; k = np.exp(-.5 * (np.arange(-s * 3, s * 3 + 1) / (s * .62)) ** 2); return x, np.convolve(pad, k / k.sum(), 'same')[s * 3:s * 3 + 900]
def _smtop(C): x, v = _sm1(tuple(C['top'])); return lambda z: float(np.interp(z, x, v))
def _smbelt(C): x, v = _sm1(tuple(C['belt'])); return lambda z: float(np.interp(z, x, v))
def _sheet(R_, sg=1):
    """Open surface through rows of points (m rows x n points), smooth normals facing outwards (+z for sg 1)."""
    P_ = np.stack(R_); m, n = P_.shape[:2]; a = (np.arange(m - 1)[:, None] * n + np.arange(n - 1)).ravel(); F = np.concatenate([np.c_[a, a + n, a + 1], np.c_[a + 1, a + n, a + n + 1]]); q = Mesh(P_.reshape(-1, 3), F); return (q if q.fn()[:, 2].sum() * sg > 0 else Mesh(q.V, F[:, ::-1])).smooth(45)
HEADLAMP = dict(sedan=99, suv=96, hatch=100, pickup=100, van=100, bus=100)        # atlas cell of the head lights
@functools.lru_cache(None)
def car(kind, lod=0):
    """-> body mesh with skin UVs, dict of trim Parts, lights mesh (atlas UV), wheel Parts, wheel positions. lod 0: close-up, 1: traffic from the air, 2: parked."""
    C = CAR[kind]; L = C['L'] / 2; e = np.linspace(0, 1, 15)[1:]; z = np.r_[-L + .0 + .30 * (1 - np.cos(np.linspace(0, np.pi / 2, (15, 8, 4)[lod]))) , np.linspace(-L + .30, L - .32, (76, 36, 16)[lod])[1:-1], L - .32 + .32 * np.sin(np.linspace(0, np.pi / 2, (16, 8, 4)[lod]))]
    z = np.unique(np.clip(z, -L + .004, L - .004)); secs = []
    for q in z: s = _sec(C, q); s = s if lod == 0 else s[np.r_[0, 2, 3, 4, 7, 10, 13, 15, 16, 17, 18, 20, 22, 25, 28, 32, 36, len(s) - 1] if lod == 1 else np.r_[0, 3, 4, 10, 16, 18, 22, 27, 32, len(s) - 1]]; full = np.r_[s, (s * [-1, 1])[-2:0:-1]]; secs.append(np.c_[full, np.full(len(full), q)])
    m = g.loft(secs); body = m; tr = Parts(); wr = C['r'] + .055; wells = []
    if lod == 0: body = g.diff(body, *[g.cyl(wr, .42, 0, 48, 'x').move(sx * (C['W'] - .10), C['r'], wz) for wz in C['wb'] for sx in (-1, 1)])
    body = body.smooth(32); c = body.V[body.F].mean(1); inw = np.zeros(len(c), bool); n = g.norm(body.fn())
    for wz in C['wb']: rad = np.hypot(c[:, 1] - C['r'], c[:, 2] - wz); inw |= (np.abs(rad - wr) < .012) & (np.abs(c[:, 0]) > .5) & (np.abs(n[:, 0]) < .2) | ((rad < wr - .004) & (np.abs(c[:, 0]) < C['W'] - .24) & (np.abs(n[:, 0]) > .95) & (np.abs(c[:, 0]) > .4))
    def sub(f): u, i = np.unique(body.F[f], return_inverse=True); return Mesh(body.V[u], i.reshape(-1, 3), body.N[u])
    if inw.any(): tr.put('dark', sub(inw))
    b = sub(~inw); n = g.norm(b.fn()); an = np.abs(n) * [1.0, .92, 1.0]; cc = b.V[b.F].mean(1); an[:, 2] *= np.where((np.abs(cc[:, 2]) > L - .17) & (np.abs(cc[:, 0]) < .6), 2.2, 1.); tv = b.V[b.F]; lo_, hi_ = tv.min(1), tv.max(1)
    if kind not in ('bus', 'van'):                                             # charts change along section lines in unpainted metal, or lamps, grille and windows would end in a saw-tooth
        (hy, ty), d_ = _lamp_y(kind), np.array(C['dlo'])[::-1]; d_ = d_[np.argsort(d_[:, 0], kind='stable')]; yt = np.interp(cc[:, 2], d_[:, 0], d_[:, 1]); up = n[:, 1] > -.5
        an[(cc[:, 2] > d_[0, 0] - .06) & (cc[:, 2] < d_[-1, 0] + .06) & (hi_[:, 1] > np.interp(cc[:, 2], *zip(*C['belt'])) - .02) & (lo_[:, 1] < yt + .02) & (np.abs(cc[:, 0]) > .5), 0] = 9
        wz0, ww0, wz1, ww1 = C['ws']; k_ = C.get('big', 1.28 if kind == 'suv' else 1.); yf = max(hy + .10, (.735 if k_ == 1 else .80) * k_ + .03); hw = np.interp(cc[:, 2], [wz1, wz0], [ww1, ww0]) + .02; scr = (cc[:, 2] > wz1 - .02) & (cc[:, 2] < wz0 + .12) & (hi_[:, 1] > np.interp(cc[:, 2], *zip(*C['belt'])) - .02); ax_ = np.abs(tv[:, :, 0]).min(1)
        an[scr & (ax_ > hw), 0] = 9; an[scr & (ax_ <= hw), 0] = 0
        an[(lo_[:, 2] > L - .42) & (lo_[:, 1] < yf) & up, 2] = 9; an[(hi_[:, 2] < -L + .19) & (lo_[:, 1] < ty + .12) & up, 2] = 9
    ch = an.argmax(1); ch = np.where(ch == 2, np.where(n[:, 2] > 0, 2, 3), ch); vi = b.F.ravel(); key = vi * 4 + np.repeat(ch, 3); u, i, inv = np.unique(key, return_index=True, return_inverse=True); v = b.V[vi[i]]; a = np.repeat(ch, 3)[i]
    uv = np.select([(a == k)[:, None] for k in range(4)], [*(_uvc(q, v[:, i], v[:, j], C.get('sc', 1.)) for q, i, j in (('side', 2, 1), ('top', 2, 0), ('front', 0, 1), ('rear', 0, 1)))]); skin = Mesh(v, inv.reshape(-1, 3), b.N[vi[i]], uv)
    if lod:
        lights = []; hy, ty = _lamp_y(kind); r = C['r']; X = C['W'] - .03
        for sx in (-1, 1): lights.append(quads(np.array([[[sx * .66 - .22, hy - .08, L - .04], [sx * .66 + .22, hy - .08, L - .04], [sx * .66 + .22, hy + .08, L - .07], [sx * .66 - .22, hy + .08, L - .07]]]), None, auv(np.full((1, 4), HEADLAMP[kind]), np.array([[0, 1, 1, 0]]) if sx > 0 else np.array([[1, 0, 0, 1]]), np.array([[0, 0, 1, 1]])))); lights.append(quads(np.array([[[sx * .66 + .22, ty - .08, -L + .03], [sx * .66 - .22, ty - .08, -L + .03], [sx * .66 - .22, ty + .08, -L + .06], [sx * .66 + .22, ty + .08, -L + .06]]]), None, auv(np.full((1, 4), 97), np.array([[1, 0, 0, 1]]) if sx > 0 else np.array([[0, 1, 1, 0]]), np.array([[0, 0, 1, 1]]))))
        wh = Parts(); wh.put('rubber', g.cyl(r, .16, .02, (18, 10)[lod - 1], 'x', seg=1).smooth(35)); wh.put('dark', g.cyl(r * 1.13, .10, 0, (18, 10)[lod - 1], 'x').smooth(35)); wh.put('alu', g.cyl(r * .66, .17, .02, (14, 8)[lod - 1], 'x', seg=1).smooth(35)); return skin, tr.pack(), join(lights), wh.pack(), [(sx * (X - .06), r, wz, sx) for wz in C['wb'] for sx in (-1, 1)]
    # wheel-arch lips, mirrors, shark fin, wipers
    xs = lambda zz, yy: np.interp(yy, *_sec(C, zz)[4:18, ::-1].T)
    for wz in C['wb']:
        an_ = np.radians(np.linspace(-12, 192, 40)); pth = np.array([[xs(wz + wr * np.cos(q), max(C['r'] + wr * np.sin(q), .3)) - .008, C['r'] + wr * np.sin(q), wz + wr * np.cos(q)] for q in an_]); lip = g.tube(pth, .016 if kind == 'sedan' else .028, 8).smooth(50); tr.put('satin_black' if kind != 'sedan' else 'dark', lip); tr.put('satin_black' if kind != 'sedan' else 'dark', lip.mirror('x').smooth(50))
    mz = C['ws'][0] - .30; by = _smbelt(C)(mz); mir = g.sphere(1, 20, 12).scale(.115, .075, .06).move(C['W'] + .06, by + .105, mz).smooth(60); tr.put('satin_black', mir.sym()); tr.put('satin_black', g.box(.12, .02, .05, .008).move(C['W'] - .03, by + .06, mz).smooth(30).sym()); fz = -1.0 if kind == 'sedan' else -1.6 if kind in ('suv', 'hatch') else -.4; tr.put('satin_black', g.extrude([(-.09, 0), (.09, 0), (-.05, .055), (-.08, .055)], .02, .006).rot('y', -90).move(0, _smtop(C)(fz) - .004, fz).smooth(40))
    if kind != 'bus':
        k = C.get('big', 1.28 if kind == 'suv' else 1.); zz = np.linspace(L - 1.0, L - .006, 60); hz = np.array([_smtop(C)(q) for q in zz]); zf = lambda y: float(zz[np.flatnonzero(hz >= y)[-1]]); lowr = 'satin_black' if k > 1 or kind == 'hatch' else 'dark'
        def arc(y, xm, sg=1, n=11):                                             # plan curve of the nose (sg 1) or tail (-1) at height y between -xm and xm: points and outward normals
            zc = np.linspace(L - .45, L - .006, 60); e_ = zf(y) - (L - .006) if sg > 0 else 0.; hw_ = np.array([xs(sg * q, max(y, .36 if k > 1 else .34)) for q in zc]); xm = min(xm, hw_.max() - .003); x_ = np.linspace(-xm, xm, n); z_ = np.interp(np.abs(x_), hw_[::-1], zc[::-1], left=L - .006) + e_; t_ = np.gradient(np.stack([x_, z_], 1), axis=0); n_ = g.norm(np.stack([-t_[:, 1], t_[:, 0]], 1)); return np.stack([x_, 0 * x_ + y, sg * z_], 1), np.stack([n_[:, 0], 0 * x_, sg * n_[:, 1]], 1)
        def skirt(sg, prof, m_, xm=C['W'] - .03, n=33):                          # bumper relief: profile (out, y) swept round the end of the car
            p_, n_ = arc(.36 * k ** .5, xm, sg, n); f_ = np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / 3., 0, 1)[:, None]; R_ = [p_ * [1, 0, 1] + n_ * (o_ * f_ - .008 * (1 - f_) if o_ > 0 else o_) + [0, y_, 0] for o_, y_ in prof]; tr.put(m_, _sheet(R_, sg))
        skirt(1, [(.002, .47 * k), (.022, .455 * k), (.030, .40 * k), (.022, .33 * k), (.034, .27 * k), (.030, .215 * k), (-.05, .18 * k), (-.60, .17 * k)], lowr); skirt(-1, [(.002, .50 * k), (.020, .48 * k), (.026, .36 * k), (.016, .27 * k), (-.10, .22 * k), (-.55, .20 * k)], lowr)
        for i_, y_ in enumerate(np.linspace(.525 * k, (.735 if k == 1 else .80) * k - .012, 6)): p_, n_ = arc(y_, .41 - .10 * (i_ == 0), 1, 9); tr.put('alu' if i_ in (0, 5) else 'steel_grey', g.tube(p_ + n_ * .012, .010 if i_ in (0, 5) else .006, 6).smooth(60))
        for sx in (-1, 1): a_, b_ = (arc(y_, .41 - d_, 1, 3) for y_, d_ in ((.525 * k, .10), ((.735 if k == 1 else .80) * k - .012, 0.))); e_ = 0 if sx < 0 else -1; tr.put('alu', g.tube([a_[0][e_] + a_[1][e_] * .012, b_[0][e_] + b_[1][e_] * .012], .012, 6).smooth(60))
        z_ = arc(.42 * k, .3, 1, 5)[0][2, 2] + .034; tr.put('dark', cb(.56, .135, .02, .006).move(0, .42 * k, z_)); tr.put('plant_white', cb(.52, .105, .012, .004).move(0, .42 * k, z_ + .010)); ry_ = C['top'][1][1] - .217; tr.put('plant_white', cb(.52, .105, .012, .004).move(0, ry_, -L - .004))
        a_, b_ = C['wb']; y_ = C['r'] * .55; tr.put('dark', B([-.60, -.72, -.50, -.72, -.55, -.10], [.60, .72, .50, .72, .55, .10], [y_ - .02, y_ - .03, y_ + .02, y_ - .03, y_ + .02, y_], [.32 * k, y_ + .07, .30 * k, y_ + .07, .33 * k, .28 * k], [a_ + .42, a_ - .05, a_ - .75, b_ - .05, b_ - .80, b_], [L - .30, a_ + .05, a_ - .35, b_ + .05, b_ - .35, a_ - .4], .012)); tr.put('steel_grey', g.cyl(.10, .62, .02, 16, 'x').move(.15, y_ + .06, b_ - .52).smooth(40)); tr.put('steel', g.cyl(.032, .14, .004, 14, 'z').move(.52, .27 * k, -L + .02).smooth(40))
        tr.put('rubber', B([-C['W'] + .02, C['W'] - .25] * 2, [-C['W'] + .25, C['W'] - .02] * 2, .13, C['r'] + .05, [a_ - wr - .015] * 2 + [b_ - wr - .015] * 2, [a_ - wr] * 2 + [b_ - wr] * 2))
    if kind == 'suv': ry = lambda q: np.interp(-.60, -_sec(C, q)[18:, 0], _sec(C, q)[18:, 1]); tr.put('alu', join([g.tube([(sx * .60, ry(q) + .022, q) for q in np.linspace(-1.75, -.05, 14)], .016, 8).smooth(50) for sx in (-1, 1)]))
    # lamps: patches of the body surface carrying an atlas cell
    (hy, ty), lights = _lamp_y(kind), []
    for sx in (-1, 1):
        for cell, p, nn, w, h in ((HEADLAMP[kind], (sx * .66, hy, L - .16), (sx * .42, .12, 1.), .50, .19), (97, (sx * .66, ty, -L + .12), (sx * .30, .05, -1.), .50, .20)):
            try: dc = _clipuv(g.decal(skin, p, nn, (0, 1, 0), w, h, .004, .3, .15))
            except Exception: continue
            uvv = dc.UV.copy(); flip = (sx < 0) if nn[2] > 0 else (sx > 0); uvv[:, 0] = 1 - uvv[:, 0] if flip else uvv[:, 0]; lights.append(Mesh(dc.V, dc.F, dc.N, auv(np.full(len(uvv), cell), uvv[:, 0], uvv[:, 1])))
    if kind != 'sedan': dc = g.decal(skin, (0, ty + .03, -L + .02), (0, 0, -1), (0, 1, 0), 1.0, .035, .004, .3, .15); lights.append(Mesh(dc.V, dc.F, dc.N, auv(np.full(len(dc.V), 98), dc.UV[:, 0], dc.UV[:, 1])))
    r = C['r']; rr = r * .70; wh = Parts(); hw = .115; prof = [(rr, -hw * .82), (rr + .02, -hw), (r - .035, -hw), (r - .008, -hw * .78), (r, -hw * .5), (r, hw * .5), (r - .008, hw * .78), (r - .035, hw), (rr + .02, hw), (rr, hw * .82)]; wh.put('rubber', g.lathe(prof, 48, 'x', closed=True).smooth(40)); wh.put('alu', g.lathe([(rr - .02, -hw * .8), (rr + .004, -hw * .8), (rr + .004, hw * .86), (rr - .012, hw * .9), (rr - .03, hw * .7), (rr - .03, -hw * .7)], 48, 'x', closed=True).smooth(40)); wh.put('dark', g.cyl(rr - .02, .02, 0, 32, 'x').move(-.03)); wh.put('steel', g.cyl(rr * .72, .02, .003, 32, 'x').move(-.0))
    sp = join([g.extrude([(-.030, 0), (.030, 0), (.020, rr - .02), (-.020, rr - .02)], .028, .008).rot('y', 90).rot('x', o_) for o_ in (-11, 11)]).move(.075); wh.put('alu', g.array_ring(sp, 5, 'x').smooth(35)); wh.put('alu', g.cyl(.055, .05, .012, 24, 'x').move(.075).smooth(35))
    return skin, tr.pack(), join(lights), wh.pack(), [(sx * (C['W'] - .118), r, wz, sx) for wz in C['wb'] for sx in (-1, 1)]
FLEET = [('sedan', 'white'), ('suv', 'white'), ('sedan', 'silver'), ('suv', 'black'), ('hatch', 'white'), ('sedan', 'black'), ('suv', 'pearl'), ('hatch', 'red'), ('sedan', 'champagne'), ('suv', 'grey'), ('hatch', 'blue'),
         ('pickup', 'white'), ('van', 'white'), ('pickup', 'silver'), ('suv', 'champagne'), ('sedan', 'grey'), ('van', 'silver'), ('hatch', 'silver'), ('suv', 'silver'), ('pickup', 'black'), ('bus', 'pearl'),
         ('sedan', 'sand'), ('suv', 'burgundy'), ('hatch', 'orange'), ('sedan', 'blue2'), ('pickup', 'red'), ('suv', 'teal'), ('sedan', 'bronze'), ('pickup', 'sand'), ('hatch', 'blue2'), ('suv', 'olive'), ('van', 'coach'), ('bus', 'coach'), ('bus', 'teal')]      # from index 11 on: extra variety away from the hero spot
@functools.lru_cache(None)
def _traffic0():
    r = rng('traffic'); out = []
    for li, lat in enumerate(LANES_IN + LANES_OUT):
        inn = li < 4; v = (r.uniform(11, 15) if li else 5.) * (1 + .06 * (li % 4)); a = [350., 33., 18., 26., 24., 13., 31., 19.][li]; ss = [a]
        while ss[-1] < 900: ss.append(ss[-1] + (r.uniform(16, 60) if ss[-1] < 380 else r.uniform(45, 120)))
        while ss[0] > -480: ss.insert(0, ss[0] - (r.uniform(26, 70) if ss[0] > -300 else r.uniform(45, 120)))
        out += [[lat + r.normal(0, .12), q, v, -1 if inn else 1, int(r.choice(11, p=np.array([5, 4, 3, 3, 3, 2, 3, 1, 2, 2, 1]) / 29.)), li, 0.] for q in ss[1:-1]]
    q = rng('variety')
    for e in out:                                                              # lanes away from the hero: other bodies, drivers off the lane centre, a few changing lane
        u, a, b, c = q.random(4)
        if e[5] < 2: continue
        if u < .42: e[4] = int(11 + a * 9)
        if e[5] in (6, 7) and u > .955: e[4] = 20
        e[0] += (b - .5) * .85 if e[4] != 20 else 0.
        if c < .09 and e[5] in (2, 5, 6): e[0] += 1.1 * (1 if b > .5 else -1); e[6] = (1 if b > .5 else -1) * 2.6
        if u > .56 and e[4] != 20: e[4] = int(21 + a * 11)
        if e[5] > 3: e[1] += 12. * np.sin(e[1] / 27. + 1.7 * e[5])                 # traffic on the far carriageway runs in bunches
    for li in (6, 7, 5, 2):                                                       # city buses where the lane leaves them room
        l = [e for e in out if e[5] == li]; [e.__setitem__(4, (31, 32, 20)[(i // 5) % 3]) for i, e in enumerate(l) if i % 5 == li % 4 and 0 < i < len(l) - 1 and min(e[1] - l[i - 1][1], l[i + 1][1] - e[1]) > 14 and not (li == 2 and e[1] < 420)]
    return out
def traffic(t):
    """[(fleet index, 4x4 body transform, wheel spin angle deg)] at time t. The hero lane stays empty around the origin."""
    o = []
    for lat, s0, v, fw, k, li, yaw in _traffic0():
        s = s0 + fw * v * t
        if li == 0:
            if s0 < 330: continue
        else: s = (s + 480) % 1400 - 480
        o.append((k, road_tf(lat, s, 0., fw, R('y', -yaw) if yaw else None), np.degrees(v * t / .34) % 360))
    return o

# ------------------------------------------------------------------ the courier seen from the air (the full hero model takes over in the next shot)
@functools.lru_cache(None)
def moto():
    """Delivery motorcycle with rider and box, about 12000 triangles, facing +z, standing on y = 0. -> palette Parts, quads that carry the client's mark (sides, back, lid)."""
    P = Parts(); ball = lambda m, c, r, k=16: P.put(m, g.sphere(1, k, k // 2).scale(*r).move(*c).smooth(60)); rod = lambda m, p, r, n=8: P.put(m, g.tube(g.catmull(np.array(p, float), 10), r, n).smooth(60)); both = lambda f: [f(sx) for sx in (-1, 1)]
    for z in (.70, -.66): P.put('rubber', g.torus(.255, .058, 30, 10, 'x').move(0, .313, z).smooth(60)); P.put('alu', g.cyl(.20, .05, .01, 18, 'x').move(0, .313, z).smooth(35)); P.put('steel', g.cyl(.12, .075, .004, 18, 'x').move(0, .313, z).smooth(35))
    ball('brand_y', (0, .90, .30), (.17, .15, .30)); ball('brand_y', (0, .98, .62), (.21, .24, .20)); ball('brand_y', (0, .60, .74), (.075, .06, .24)); P.put('brand_y', g.box(.24, .10, .50, .04).move(0, .92, -.48).smooth(40)); both(lambda x: ball('brand_y', (x * .17, .70, .36), (.06, .22, .22)))
    ball('satin_black', (0, .86, -.12), (.15, .07, .30)); P.put('dark', g.box(.30, .36, .52, .05).move(0, .52, .06).smooth(40)); P.put('galv', g.cyl(.065, .56, .02, 14, 'z').move(.20, .42, -.52).smooth(40)); ball('glass_dark', (0, 1.17, .56), (.17, .17, .10)); P.put('plant_white', g.sphere(.075, 14, 8).scale(1.3, .8, .5).move(0, .94, .80).smooth(60)); P.put('sign_red', g.box(.16, .05, .04, .01).move(0, .90, -.75).smooth(30))
    both(lambda x: (rod('galv', [(x * .09, .313, -.66), (x * .10, .36, -.35), (x * .12, .44, -.05)], .032), rod('satin_black', [(x * .10, .36, -.62), (x * .11, .62, -.52), (x * .10, .86, -.40)], .022), rod('steel', [(x * .10, .33, .70), (x * .10, .66, .60), (x * .10, 1.0, .50)], .024), rod('satin_black', [(x * .05, 1.05, .46), (x * .22, 1.09, .47), (x * .37, 1.05, .40)], .017), ball('satin_black', (x * .40, 1.24, .50), (.06, .045, .03), 10),
        rod('satin_black', [(x * .11, .93, -.14), (x * .22, .86, .18), (x * .23, .74, .24), (x * .19, .50, .10), (x * .18, .32, -.02)], .078), ball('dark', (x * .18, .27, .04), (.05, .055, .14)), rod('satin_black', [(x * .19, 1.37, .03), (x * .31, 1.17, .16), (x * .33, 1.09, .38)], .056), ball('brand_y', (x * .20, 1.40, .02), (.085, .06, .085))))
    P.put('satin_black', g.loft([np.c_[a * np.cos(u), 0 * u + y, z + b * np.sin(u)] for y, a, b, z in ((.86, .15, .12, -.14), (.98, .165, .12, -.12), (1.18, .20, .125, -.03), (1.34, .215, .115, .03), (1.44, .12, .09, .06), (1.49, .070, .070, .08)) for u in (np.linspace(0, 2 * np.pi, 20, endpoint=False)[::-1],)]).smooth(60)); ball('satin_black', (0, 1.605, .13), (.135, .15, .16)); ball('glass_dark', (0, 1.60, .185), (.115, .075, .118)); P.put('brand_y', g.torus(.137, .016, 28, 8, 'x').scale(1.6, 1.1, 1.17).move(0, 1.605, .13).smooth(60))
    x, y, z, w, h, d = 0., 1.39, -.64, .68, .62, .56; P.put('brand_y', g.box(w, h, d, .035).move(x, y, z).smooth(35)); P.put('satin_black', g.box(w + .012, .022, d + .012, .008).move(x, y + .15, z).smooth(35)); P.put('satin_black', g.box(w + .03, .05, d + .03, .015).move(x, y - h / 2, z).smooth(35)); ball('satin_black', (0, .66, -.72), (.075, .06, .22)); both(lambda q: P.put('satin_black', g.box(.03, h + .01, .03, .010).move(q * w / 2, y, z - d / 2).smooth(35)))
    a, b = .235, .147; Q = lambda c, u, v: [np.array(c) + np.array(u) * e * a + np.array(v) * f * b for e, f in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; o = .004
    L = quads(np.array([Q((w / 2 + o, y - .03, z), (0, 0, -1), (0, 1, 0)), Q((-w / 2 - o, y - .03, z), (0, 0, 1), (0, 1, 0)), Q((0, y - .03, z - d / 2 - o), (-1, 0, 0), (0, 1, 0)), Q((0, y + h / 2 + o, z), (-1, 0, 0), (0, 0, 1))]), None, np.tile([[0, 1], [1, 1], [1, 0], [0, 0.]], (4, 1, 1))); return P.pack(), L
def courier_tf(t, s=197., size=1.2):
    """He rides in the third lane towards the camera at the pace of that lane; s = road position at t = 1. A fifth over life size, or he is lost among the cars."""
    v = next(e[2] for e in _traffic0() if e[5] == 2); return road_tf(LANES_IN[2] - .15 + .25 * np.sin(.9 * t), s - v * (t - 1.), 0., -1, R('z', 1.5 * np.sin(.9 * t + 1.6))) @ S(size)
COURIER = dict(W=.42, L=2.1, top=[(0, 2.1)])
# ------------------------------------------------------------------ vegetation and street furniture
def _blades(b, d, side, L, w, r, fold=.0):
    """Rhombic leaves: base b, direction d, side vector, length L, width w -> 2 triangles each."""
    m = b + d * (L * .45)[:, None]; V = np.stack([b, m + side * (w / 2)[:, None], b + d * L[:, None], m - side * (w / 2)[:, None]], 1); n = g.norm(np.cross(V[:, 1] - V[:, 0], V[:, 3] - V[:, 0])); i = np.arange(len(b))[:, None] * 4
    return Mesh(V.reshape(-1, 3), np.concatenate([i + [0, 1, 2], i + [0, 2, 3]]), np.repeat(n, 4, 0), np.zeros((len(b) * 4, 2)))
BK = (7, 16, .085)                                                             # palm boots: per ring, rings per texture tile, ring pitch (m)
def _boots(th, y):
    """Relief of the cut leaf bases on a date palm trunk: overlapping upward-pointing stubs in a spiral lattice. th in turns, y in metres (periodic after BK[1] rings) -> height 0..1, tone 0..1, position along the stub 0..1."""
    nt, nr, py = BK; q = np.random.default_rng(8).random((nr, nt, 4)); h = np.zeros(np.shape(th)); tone = np.full(h.shape, .5); pos = np.zeros(h.shape); i0 = np.floor(y / py).astype(int)
    for di in range(4):
        i = i0 - di; off = i * 9 / 16.; j = np.round(th * nt - off).astype(int); a, b, c, e = np.moveaxis(q[i % nr, (j + i // nr * 9) % nt], -1, 0); l = py * (2.1 + .9 * a); v = (y - i * py) / l; u = (th * nt - off - j + .10 * (b - .5)) / (.56 - .20 * np.clip(v, 0, 1) + .05 * c)
        t = np.where((v < 1) & (np.abs(u) < 1), (.22 + .78 * np.clip(v, 0, 1) ** .8) * (1 - .55 * np.abs(u) ** 2.6) * (.75 + .5 * c), 0); m = t > h; h = np.where(m, t, h); tone = np.where(m, e, tone); pos = np.where(m, np.clip(v, 0, 1), pos)
    return h, tone, pos
def _bark(n=1024):
    """Colour and fine relief of the same boots: fibrous mat in the gaps, weathered grey cut ends, fine vertical grain."""
    V, U = (np.mgrid[:n, :n] + .5) / n; w = _noise(n, 61, (5, 14, 40)) - .5; h, tone, pos = _boots(U + .012 * w, (V + .010 * np.roll(w, 300, 0)) * BK[1] * BK[2]); r = np.random.default_rng(62); fx, fy = np.fft.fftfreq(n)[None] * n, np.fft.fftfreq(n)[:, None] * n
    nz = lambda a, b: (lambda x: (x / x.std()).astype(np.float32))(np.real(np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n))) * np.exp(-((fx / a) ** 2 + (fy / b) ** 2))))); gr, mat_ = nz(260, 34), nz(150, 110); k = smooth(h, .10, .34)[..., None]; end = smooth(pos, .80, .97)[..., None]
    c = np.array([.185, .125, .078]) * (.50 + .75 * tone + .16 * gr)[..., None] * (.35 + .75 * h)[..., None] * (1 - end) + np.array([.27, .225, .17]) * (.75 + .4 * tone + .10 * gr)[..., None] * end; c = np.array([.070, .046, .029]) * (1 + .35 * mat_)[..., None] * (1 - k) + c * k
    return Mat(color=1.055 * np.clip(c, 1e-3, 1) ** (1 / 2.4) - .055, rough=.9, bump=(.018 * h + .0016 * gr * k[..., 0] + .0022 * mat_ * (1 - k[..., 0])).astype(np.float32), uv=1.0001)
def _teeth(pt, q, n, L, w, r):
    """Pinnate frond as two saw-toothed ribbons along the rib pt (k,3): n leaflets a side, one triangle each, w = share of the rib a leaflet covers. Soft normals, so a crown shades like foliage and not like tinsel."""
    e = np.linspace(.12, 1., n + 1); f = lambda u: np.stack([np.interp(u, q, pt[:, c]) for c in range(3)], 1); a, b = f(e[:-1]), f(e[:-1] + (e[1] - e[0]) * w); u = (e[:-1] + e[1:]) / 2; tn = g.norm(np.gradient(pt, axis=0)); t_ = g.norm(np.stack([np.interp(u, q, tn[:, c]) for c in range(3)], 1)); s_ = g.norm(np.cross(t_, [0, 1., 0]) + 1e-6); up = np.cross(s_, t_); V, N = [], []
    for sg in (-1, 1):
        k = .42 + .5 * u; d = g.norm(s_ * sg * (1 - k * .55)[:, None] + t_ * k[:, None] + up * .30 + r.normal(0, .09, (n, 3)) + [0, -.14, 0]); tip = (a + b) / 2 + d * (L * (.36 + .64 * np.sin(np.pi * np.clip(u * .95 + .06, 0, 1)) ** .7) * r.uniform(.85, 1.12, n))[:, None]; m = np.cross(b - a, tip - a); m = g.norm(m * np.sign((m * up).sum(1, keepdims=True))); V.append(np.stack([a, b, tip], 1)); N.append(np.repeat(g.norm(m + up * .6)[:, None], 3, 1))
    V, N = np.concatenate(V).reshape(-1, 3), np.concatenate(N).reshape(-1, 3); return Mesh(V, np.arange(len(V)).reshape(-1, 3), N, np.zeros((len(V), 2)))
@functools.lru_cache(None)
def palm(k, lod=0, hi=False):
    """Date palm: trunk covered with cut leaf bases, about 55 arching pinnate fronds, dry skirt, date bunches. hi: full bark relief for a trunk near the lens."""
    r = rng(f'palm{k}'); P = Parts(); H = [8.6, 10.2, 7.4, 11.4][k % 4]; bend = r.normal(0, .35, 2); y = np.linspace(0, H, int(H / .016) if hi else (190, 30, 8, 4)[lod]); a = np.linspace(0, 1, 97 if hi else (29, 9, 7, 5)[lod]); A_, Y_ = np.meshgrid(a, y)
    boot = _boots(A_ % 1., Y_)[0] if lod == 0 else 0 * A_ + .4; rad = .185 + .09 * np.exp(-Y_ / .5) + .05 * np.exp((Y_ - H) / .7) + .062 * boot; cx = bend[0] * (y / H) ** 2; cz = bend[1] * (y / H) ** 2; ph = A_ * 2 * np.pi
    V = np.stack([cx[:, None] + rad * np.cos(ph), Y_, cz[:, None] + rad * np.sin(ph)], -1); m = Mesh(V.reshape(-1, 3), g.grid_faces(len(y), len(a))[:, ::-1]); P.put('bark', Mesh(m.V, m.F, None, np.stack([A_, Y_ / (BK[1] * BK[2])], -1).reshape(-1, 2)).smooth(60)); top = np.array([cx[-1], H, cz[-1]])
    for dry in (0, 1):
        nm = 'frond_dry' if dry else 'frond'; n = (54, 44, 30, 18)[lod] if not dry else (14, 9, 6, 3)[lod]; el0 = np.linspace(86, -22, n) + r.normal(0, 5, n) if not dry else r.uniform(-75, -45, n); az = np.arange(n) * 137.5 + r.normal(0, 9, n); bs, ds, sd, Ls, ws = [], [], [], [], []
        for i in range(n):
            L = r.uniform(3.3, 4.1) * (1. if not dry else .7) * (.72 if el0[i] > 72 else 1); q = np.linspace(0, 1, 11); el = np.radians(el0[i] - (66 + 18 * r.random()) * q ** 1.35 * (1 if not dry else .3)); st = np.stack([np.cos(el), np.sin(el)], 1); hv = np.array([np.cos(np.radians(az[i])), 0, np.sin(np.radians(az[i]))]); p = np.cumsum(np.r_[[[0, 0]], st[:-1] * L / 10], 0); pt = top + p[:, :1] * hv + p[:, 1:] * [0, 1, 0] + hv * .12; e_ = [slice(None, None, 2), slice(None, None, 5)][min(lod, 1)]; lod < 2 and P.put(nm, g.tube(pt[e_], (.024 * (1 - .8 * q) + .003)[e_], 5 - 2 * lod, caps=False).smooth(60))
            if lod: P.put(nm, _teeth(pt, q, (22, 11, 6)[lod - 1], .62, (.62, .78, .95)[lod - 1], r)); continue
            m_ = 46; u = np.linspace(.13, .995, m_); tn = g.norm(np.gradient(pt, axis=0)); b = np.stack([np.interp(u, q, pt[:, c]) for c in range(3)], 1); t_ = g.norm(np.stack([np.interp(u, q, tn[:, c]) for c in range(3)], 1)); s_ = np.cross(t_, [0, 1., 0]); s_ = g.norm(s_ + 1e-6); up = np.cross(s_, t_)
            for sg in (-1, 1): f = .42 + .5 * u; d = g.norm(s_ * sg * (1 - f * .55)[:, None] + t_ * f[:, None] + up * .30 + r.normal(0, .07, (m_, 3)) + [0, -.12, 0]); bs.append(b); ds.append(d); sd.append(g.norm(np.cross(d, up))); Ls.append((.20 + .36 * np.sin(np.pi * np.clip(u * .95 + .06, 0, 1)) ** .7) * r.uniform(.85, 1.1, m_)); ws.append(np.full(m_, .036))
        if not lod: P.put(nm, _blades(*(np.concatenate(v) for v in (bs, ds, sd, Ls, ws)), r))
    for i in range(6 if lod == 0 else 0): aa = r.uniform(0, 2 * np.pi); c = top + [np.cos(aa) * .55, -.55, np.sin(aa) * .55]; P.put('dates', join([g.sphere(.055, 6, 4).move(*(c + r.normal(0, 1, 3) * [.09, .22, .09])) for _ in range(26)])); P.put('dates', g.tube([top + [0, .1, 0], top + [np.cos(aa) * .4, .12, np.sin(aa) * .4], c + [0, .15, 0]], .014, 5))
    return P.pack()
@functools.lru_cache(None)
def shrub(kind, k=0, lod=0):
    """'hedge' 2 m clipped unit, 'tree' street tree, 'ball' low planting."""
    r = rng(f'{kind}{k}'); P = Parts()
    if kind == 'hedge': n = (2600, 150, 60, 24)[lod]; p = r.uniform(-.5, .5, (n, 3)) * [2.1, .75, .9]; f = r.integers(0, 3, n); sg = np.sign(p[np.arange(n), f]); p[np.arange(n), f] = sg * np.array([1.05, .375, .45])[f] + r.normal(0, .035, n); p[:, 1] += .42; P.put('hedge', bx([-1.02, .06, -.40], [1.02, .74, .40], .08)); L = r.uniform(.05, .11, n) * (1 + (0, 1.6, 2.9, 4.6)[lod])
    elif kind == 'ball': n = (1500, 120, 50, 20)[lod]; q = g.norm(r.normal(size=(n, 3))); p = q * [.5, .42, .5] * r.uniform(.8, 1.05, (n, 1)); p[:, 1] = np.abs(p[:, 1]) + .05; P.put('hedge', g.sphere(1, 16, 10).scale(.42, .36, .42).move(y=.12).smooth(60)); L = r.uniform(.06, .12, n) * (1 + (0, 1.6, 2.9, 4.6)[lod])
    else:
        H = 3.0; P.put('trunk', g.tube([(0, 0, 0), (.05, 1.2, .03), (.0, 2.4, .0), (.1, 3.4, .1)], [.11, .09, .08, .04], 10).smooth(60)); n = (7500, 800, 420, 160)[lod]; cl = r.normal(size=(26, 3)) * [1.05, .62, 1.05] + [0, 4.3, 0]; c = cl[r.integers(0, 26, n)]; p = c + g.norm(r.normal(size=(n, 3))) * r.uniform(.25, .75, (n, 1)); L = r.uniform(.08, .16, n) * (1 + (0, 1.4, 2.1, 3.9)[lod])
        for q in cl[:9]: P.put('trunk', g.tube([(0, 2.4, 0), (q * [.5, 1, .5] + [0, 2.6, 0]) / 2 * [1, 1, 1], q], [.05, .035, .012], 6).smooth(60))
    d = g.norm(r.normal(size=(len(p), 3)) + [0, .4, 0]); P.put('hedge', _blades(p, d, g.norm(np.cross(d, r.normal(size=(len(p), 3)))), L, L * .5, r)); return P.pack()
@functools.lru_cache(None)
def lamp(lod=0, double=True):
    """12 m tapered column, base plate and bolts, swept arms, slim LED heads (double=False: one arm towards +x)."""
    n = (20, 8)[lod]; P = Parts(); P.put('pole', g.cyl(.125, 11.2, .01, n, r2=.062, seg=1).move(y=5.6)); P.put('pole', cb(.46, .035, .46, .008).move(y=.02)); P.put('pole', g.cyl(.16, .9, .02, 20).move(y=.47)); lod or P.put('steel', join([g.cyl(.016, .07, .004, 6).move(x, .07, z) for x in (-.18, .18) for z in (-.18, .18)])); P.put('dark', cb(.09, .3, .02, .004).move(0, 1.35, .118))
    for sx in ((-1, 1) if double else (1,)):
        q = np.linspace(0, 1, 12); P.put('pole', g.tube(np.c_[sx * 2.5 * q, 10.6 + 1.05 * np.sin(q * np.pi / 2), 0 * q], .045 - .012 * q, (12, 6)[lod]).smooth(60)); P.put('alu_dark', cb(1.0, .085, .30, .035).move(sx * 2.85, 11.66, 0).smooth(35)); lod or P.put('alu_dark', join([cb(.02, .05, .26, .004).move(sx * 2.85 + d, 11.72, 0) for d in np.arange(-.36, .1, .06)]))
    return P.pack()
LAMP_HEADS = [np.array([[sx * 2.85 - .42, 11.612, -.11], [sx * 2.85 + .42, 11.612, -.11], [sx * 2.85 + .42, 11.612, .11], [sx * 2.85 - .42, 11.612, .11]]) for sx in (-1, 1)]
@functools.lru_cache(None)
def furniture():
    """Small pieces: bench, bin, bollard, planter, round sign, blue direction sign (blank), traffic signal pole, electrical cabinet, bus shelter."""
    F = {}; P = F['bench'] = Parts(); P.put('trunk', join([cb(1.9, .035, .09, .008).move(0, .46, z) for z in np.arange(-.2, .21, .1)] + [cb(1.9, .09, .03, .008).move(0, y, -.27) for y in (.62, .75, .88)]).smooth(35)); P.put('alu_dark', join([cb(.06, .46, .46, .01).move(x, .23, 0) for x in (-.75, .75)] + [cb(.05, .5, .04, .01).move(x, .68, -.29) for x in (-.75, .75)]).smooth(35))
    P = F['bin'] = Parts(); P.put('alu_dark', g.cyl(.24, .85, .03, 28).move(y=.46).smooth(35)); P.put('steel', g.cyl(.255, .05, .012, 28).move(y=.9).smooth(35)); P.put('dark', g.cyl(.19, .02, .0, 28).move(y=.93))
    P = F['bollard'] = Parts(); P.put('alu_dark', g.cyl(.07, .95, .03, 20).move(y=.475).smooth(35)); P.put('steel', g.cyl(.073, .06, .006, 20).move(y=.78).smooth(35))
    P = F['planter'] = Parts(); P.put('granite_beige', g.diff(cb(2.6, .6, 1.3, .035), cb(2.3, .6, 1.0).move(y=.2)).move(y=.3).smooth(30)); P.put('soil', B(-1.15, 1.15, .3, .5, -.5, .5))
    P = F['sign'] = Parts(); P.put('pole', g.cyl(.038, 2.9, .004, 14).move(y=1.45)); P.put('sign_red', g.cyl(.32, .012, .003, 40, 'z').move(0, 2.72, .05).smooth(35)); P.put('sign_white', g.cyl(.25, .004, .001, 40, 'z').move(0, 2.72, .058).smooth(35)); P.put('steel_grey', cb(.5, .03, .02, .004).move(0, 2.72, .032))
    P = F['cabinet'] = Parts(); P.put('plant_white', cb(.9, 1.25, .45, .02).move(y=.7).smooth(35)); P.put('concrete', cb(1., .12, .55, .02).move(y=.06).smooth(35)); P.put('dark', B(-.004, .004, .15, 1.28, .222, .228)); P.put('dark', B(.06, .16, .7, .74, .222, .25))
    P = F['shelter'] = Parts(); P.put('alu_dark', join([cb(.09, 2.5, .09, .01).move(x, 1.25, -.75) for x in (-2., 0, 2.)] + [cb(4.6, .10, 1.75, .03).move(0, 2.55, -.1), cb(3.6, .05, .42, .015).move(0, .46, -.5)]).smooth(35)); P.put('glass_dark', B([-1.94, .06], [-.06, 1.94], .25, 2.3, -.765, -.755)); P.put('alu_dark', cb(.14, 2.1, 1.25, .02).move(2.2, 1.15, -.1).smooth(35))
    P = F['gantry'] = Parts(); w = 17.; P.put('pole', join([g.cyl(.19, 7.4, .01, 20, r2=.15).move(x, 3.7, 0) for x in (-w / 2, w / 2)] + [cb(.7, .06, .7, .01).move(x, .03, 0) for x in (-w / 2, w / 2)] + [g.tube([(-w / 2, y, z), (w / 2, y, z)], .06, 10) for y, z in ((6.3, -.35), (7.2, -.35), (6.3, .35), (7.2, .35))]).smooth(40)); xx = np.linspace(-w / 2, w / 2, 19); P.put('pole', beams(np.c_[xx[:-1], np.where(np.arange(18) % 2, 6.3, 7.2), np.full(18, .35)], np.c_[xx[1:], np.where(np.arange(18) % 2, 7.2, 6.3), np.full(18, .35)], .04, .04)); P.put('pole', beams(np.c_[xx, 0 * xx + 7.2, 0 * xx - .35], np.c_[xx, 0 * xx + 7.2, 0 * xx + .35], .04, .04))
    for i, (x0, x1, m) in enumerate(((-8.1, -3.9, 'sign_blue'), (-3.5, .9, 'sign_blue'), (1.3, 7.6, 'sign_green'))):
        P.put(m, bx([x0, 5.55, .42], [x1, 8.35, .47], .01)); q = .10; P.put('sign_white', B([x0 + q, x0 + q, x0 + q, x1 - q - .05], [x1 - q, x1 - q, x0 + q + .05, x1 - q], [5.55 + q, 8.35 - q - .05, 5.55 + q, 5.55 + q], [5.55 + q + .05, 8.35 - q, 8.35 - q, 8.35 - q], .471, .476)); c = (x0 + x1) / 2; P.put('sign_white', g.extrude([(-.09, -.5), (.09, -.5), (.09, .1), (.3, .1), (0, .5), (-.3, .1), (-.09, .1)], .006).move(c - .9, 6.7, .475).flat()); P.put('sign_white', g.extrude(g.rrect(.9, .62, .12), .006).move(c + .6, 7.25, .475).flat()); P.put('sign_white', g.extrude([(-.09, -.5), (.09, -.5), (.09, .1), (.3, .1), (0, .5), (-.3, .1), (-.09, .1)], .006).move(c + .6, 6.45, .475).flat())
    return F

# ------------------------------------------------------------------ road surface
@functools.lru_cache(None)
def road_mask(n=2048):
    """Polish (tyre tracks, oil, repairs) over 37.6 m x 64 m; tileable along the road."""
    r = np.random.default_rng(5); x = (np.arange(n) + .5) / n * 2 * KERB - KERB; y = np.arange(n) / n; a = _noise(1024, 31, (4, 14, 60)); a = cv2.resize(np.tile(a, (1, 1)), (n, n)); st = np.real(np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n))) * np.exp(-((np.fft.fftfreq(n)[None] * 14) ** 2 + (np.fft.fftfreq(n)[:, None] * 420) ** 2)))); st = (st - st.min()) / (st.max() - st.min()); m = np.zeros((n, n), np.float32)
    for c in LANES_IN + LANES_OUT:
        w = .10 * np.sin(2 * np.pi * (y + r.random())) + .05 * np.sin(6 * np.pi * (y + r.random()))
        for sx in (-.78, .78): m += np.exp(-((x[None] - c - sx - w[:, None]) / .27) ** 2)
        m += .35 * np.exp(-((x[None] - c - w[:, None] * .5) / .38) ** 2)
    m = np.clip(cv2.GaussianBlur(m, (0, 0), 7) * (.86 + .18 * st) * (.35 + 1.1 * a) + .8 * np.clip(a - .52, 0, 1), 0, .96); return m.astype(np.float32), (.72 + .5 * a * (.6 + .6 * st)).astype(np.float32)
def _chips(n=2048, cell=11.5):
    """Tileable worn wearing course: flat-topped stone chips (5-8 mm) in dark mastic. -> linear colour, roughness, normal (tile 1.3 m)."""
    r = np.random.default_rng(41); k = int(n / cell); q = n / k; Y, X = np.mgrid[:k, :k]; p = 24; ce = np.stack([(X + r.uniform(.06, .94, (k, k))) * q, (Y + r.uniform(.06, .94, (k, k))) * q], -1).reshape(-1, 2); src = np.full((n + 2 * p, n + 2 * p), 255, np.uint8); idx = {}
    ix = np.zeros((n + 2 * p,) * 2, np.int32); [(src.__setitem__((yy[m], xx[m]), 0), ix.__setitem__((yy[m], xx[m]), np.flatnonzero(m) + 1)) for dx in (-n, 0, n) for dy in (-n, 0, n) for xx, yy in [((ce[:, 0] + dx + p).astype(int), (ce[:, 1] + dy + p).astype(int))] for m in [(xx >= 0) & (yy >= 0) & (xx < n + 2 * p) & (yy < n + 2 * p)] for xx, yy in [(np.clip(xx, 0, n + 2 * p - 1), np.clip(yy, 0, n + 2 * p - 1))]]
    d, lab = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); lut = np.zeros(lab.max() + 1, np.int32); z = src == 0; lut[lab[z]] = ix[z]; own = lut[lab] - 1; w = cv2.GaussianBlur(r.normal(size=(n + 2 * p, n + 2 * p, 2)).astype(np.float32), (0, 0), 2.2) * 9; yy, xx = np.mgrid[:n + 2 * p, :n + 2 * p].astype(np.float32)
    d = cv2.remap(d, xx + w[..., 0], yy + w[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[p:-p, p:-p]; own = own[p:-p, p:-p]; m = k * k; R0 = r.uniform(.24, .66, m) * q; t = np.clip(1.25 - d / R0[own], 0, 1); top = r.uniform(.55, 1., m)[own]; h = np.minimum(t * 2.2, 1) * top; h = cv2.GaussianBlur(h.astype(np.float32), (0, 0), 1.1) + .10 * cv2.GaussianBlur(r.normal(size=(n, n)).astype(np.float32), (0, 0), .8)
    tn = r.lognormal(0, .42, m); hue = r.uniform(-1, 1, m); hue = np.where(r.random(m) < .05, 2.2, hue); c = (.050 * tn * np.where(r.random(m) < .035, 2.4, 1.))[own][..., None] * (np.array([1.02, 1., .97]) + hue[own][..., None] * np.array([.08, .01, -.07])); s_ = np.clip(h * 1.5 - .35, 0, 1)[..., None]; col = np.array([.021, .021, .022]) * (1 - s_) + c * s_
    gx, gy = (np.roll(h, -1, 1) - np.roll(h, 1, 1)), (np.roll(h, -1, 0) - np.roll(h, 1, 0)); tl = r.normal(0, .035, (m, 2)); N = g.norm(np.stack([-gx * .30 + tl[own, 0] * s_[..., 0], -gy * .30 + tl[own, 1] * s_[..., 0], np.ones_like(gx)], -1)); return col.astype(np.float32), (.86 - .26 * s_[..., 0] + r.normal(0, .07, m)[own] * s_[..., 0]).astype(np.float32), N.astype(np.float32)
@functools.lru_cache(None)
def asphalt():
    """Dry aggregate blended with darker, traffic-polished tyre tracks: satin, never wet."""
    sc = mi.ScalarTransform3f; t = sc().scale([1 / 1.3, 1 / 1.3]); big = sc().scale([1 / (2 * KERB), 1 / 64.]).translate([KERB, 0]); msk, tone = road_mask(); c, ro, N = _chips(); gm = lambda a: 1.055 * np.clip(a, 0, 1) ** (1 / 2.4) - .055; nor = tex(N * .5 + .5, t); sm = lambda a: cv2.resize(a, (1024, 1024), interpolation=cv2.INTER_AREA)
    dry = mi.load_dict({'type': 'principled', 'base_color': tex(gm(c * [1.12, 1.08, 1.04]), t, False), 'roughness': tex(ro, t), 'specular': .30}); pol = mi.load_dict({'type': 'principled', 'base_color': tex(gm(sm(c) * .74), t, False), 'roughness': tex(sm(ro) * .74 + .04, t), 'specular': .36})
    return Mat(uv=1., raw={'type': 'twosided', 'b': {'type': 'normalmap', 'normalmap': nor, 'bsdf': {'type': 'blendbsdf', 'weight': tex(msk, big), 'a': dry, 'b': pol}}})
def _cityfar(n=1024):
    """Painted plan of the low-rise fabric for the ground beyond the modelled blocks (tile 444 x 708 m)."""
    r = np.random.default_rng(77); im = np.full((n, n, 3), (.085, .078, .072), np.float32); ux, uz = n / 6., n / 6.
    for i in range(6):
        for j in range(6):
            x, z = i * ux, j * uz; cv2.rectangle(im, (int(x + 14), int(z + 9)), (int(x + ux - 14), int(z + uz - 9)), (.36, .30, .22), -1)
            for a in range(2):
                for b in range(7): u, v = x + 18 + a * (ux - 36) / 2 + r.uniform(0, 4), z + 12 + b * (uz - 24) / 7; c = np.array(TINT[r.integers(0, 6)]) * r.uniform(.8, 1.15); w = (ux - 36) / 2 - r.uniform(6, 14); h = (uz - 24) / 7 - r.uniform(2, 6); cv2.rectangle(im, (int(u - 5), int(v)), (int(u + w), int(v + h + 6)), (.05, .045, .04), -1); cv2.rectangle(im, (int(u), int(v)), (int(u + w), int(v + h)), tuple(float(q) for q in c), -1); cv2.rectangle(im, (int(u + w * .4), int(v + h * .3)), (int(u + w * .6), int(v + h * .7)), tuple(float(q) * 1.2 for q in c), -1)
    return im
def wear(seed=1, lo=.32, hi=.55): a = _noise(512, seed, (6, 30, 110)); return np.clip((a - lo) / (hi - lo), 0, 1).astype(np.float32)
_mk0 = _mk
def _mk(n):
    if n == 'asphalt': return asphalt()
    if n == 'carskin': return car_paint()
    if n == 'bark': return _bark()
    if n == 'asph_lot': return Mat(color=streaks((.060, .057, .054), .6, 34), rough=np.clip(.62 + .4 * (_noise(seed=35) - .5), 0, 1), uv=19.)
    if n == 'patch_roof': return Mat(color=streaks((.20, .18, .155), .7, 52), rough=.8, uv=6.)
    if n == 'lawn': return Mat(color=streaks((.075, .098, .032), .7, 36), rough=.9, bump=_noise(512, 37, (60, 120, 230)) * .05, uv=5.)
    if n == 'cityfar': return Mat(uv=1., raw={'type': 'twosided', 'b': {'type': 'principled', 'base_color': tex(1.055 * np.clip(_cityfar(), 0, 1) ** (1 / 2.4) - .055, mi.ScalarTransform3f().scale([1 / 444., 1 / 708.]), False), 'roughness': .9}})
    if n == 'mark_w': return Mat(color=streaks((.60, .59, .55), .5, 22), rough=.55, alpha=wear(23, .30, .42) * .95, uv=1.3)
    if n == 'mark_y': return Mat(color=streaks((.55, .36, .05), .5, 24), rough=.55, alpha=wear(25, .30, .42) * .95, uv=1.3)
    if n == 'patch': return Mat(color=streaks((.034, .033, .032), .5, 26), rough=np.clip(.80 + .2 * (_noise(seed=27) - .5), 0, 1), bump=_noise(512, 28, (30, 60)) * .0008, uv=1.6)
    if n == 'dust': return Mat(color=streaks((.36, .27, .18), .4, 29), rough=.95, alpha=wear(30, .42, .85) * .8, uv=3.1)
    if n.startswith('plaster'): return Mat(color=streaks([(.50, .40, .28), (.56, .47, .35), (.44, .33, .22), (.62, .56, .46), (.40, .31, .23)][int(n[-1])], .4, 40 + int(n[-1])), rough=.85, uv=9.)
    return _mk0(n)
def strip(l0, l1, s0, s1, y=0., ds=4., nl=1):
    """Horizontal ribbon following the road; UV = (lateral, arc length) in metres."""
    s = np.linspace(s0, s1, max(2, int(abs(s1 - s0) / ds) + 1)); l = np.linspace(l0, l1, nl + 1); S_, L_ = np.meshgrid(s, l, indexing='ij'); p, _ = road(L_, S_); V = np.stack([p[..., 0], np.full(S_.shape, y), p[..., 1]], -1).reshape(-1, 3); F = g.grid_faces(len(s), len(l)); m = Mesh(V, F, np.tile([0, 1., 0], (len(V), 1)), np.stack([L_, S_], -1).reshape(-1, 2))
    return m if m.fn()[:, 1].mean() > 0 else Mesh(m.V, m.F[:, ::-1], m.N, m.UV)
def rboxes(l0, l1, s0, s1, y0, y1, ch=0.):
    """Boxes laid along the road (kerb stones, studs...)."""
    l0, l1, s0, s1 = (np.asarray(v, float).reshape(-1) for v in np.broadcast_arrays(l0, l1, s0, s1)); m = B((l0 - l1) / 2, (l1 - l0) / 2, y0, y1, -(s1 - s0) / 2, (s1 - s0) / 2, ch); k = np.repeat(np.arange(len(l0)), 24); p, h = road((l0 + l1) / 2, (s0 + s1) / 2); r_ = np.stack([-h[:, 1], h[:, 0]], 1)
    f = lambda v: np.stack([v[:, 0] * r_[k, 0] + v[:, 2] * h[k, 0], v[:, 1], v[:, 0] * r_[k, 1] + v[:, 2] * h[k, 1]], 1); o = f(m.V); o[:, 0] += p[k, 0]; o[:, 2] += p[k, 1]; n = f(m.N); m = Mesh(o, m.F, n, m.UV); return m if (m.fn()[:200] * n[m.F[:200, 0]]).sum() > 0 else Mesh(o, m.F[:, ::-1], n, m.UV)
CROSS = (-1130, -860, -610, -380, -150, 111, 330, 560, 800, 1060, 1330)            # side streets (arc length)
S0, S1 = -1500., 2200.
def lamp_spots():
    """Street lamps as (side, s): side -1/1 = kerb, 0 = double lamp on the median. Shared by the geometry and its glare."""
    e = lambda q: min(abs(q - c) for c in CROSS); return [(sg, q) for q in np.arange(-414, 1900, 36.) for sg in (-1, 0, 1) if e(q) > 9 and not (sg < 0 and 10 < q < 30) and not (sg == 0 and 84 < q < 154)]      # gaps: tower silhouette and sun line of the hero view
def street(near=True):
    """Static road, kerbs, planting and furniture (merged: per-instance cost in the LLVM backend is prohibitive)."""
    r = rng('street'); P = Parts(); I = {}; inst = lambda k, m: I.setdefault(k, []).append(m); edge = [S0] + sorted(v for c in CROSS for v in (c - 7, c + 7)) + [S1]; spans = list(zip(edge[::2], edge[1::2]))
    P.put('asphalt', strip(-KERB, KERB, S0, S1, 0., 4., 8))
    for sg in (-1, 1):                                                         # markings
        for l in (3.35, KERB - .55): P.put('mark_y' if l < 5 else 'mark_w', strip(sg * l - .075, sg * l + .075, S0, S1, .004))
        for l in (7.2, 10.8, 14.4):
            a = np.arange(-420, 1000, 12.) + r.uniform(0, 2); P.put('mark_w', join([strip(sg * l - .075, sg * l + .075, q, q + 3.6, .004, 4) for q in a])); q = np.arange(-60, 170, 1.2); q = q[((q - a[0]) % 12) > 4.4]; q = q[(np.abs(sg * l + CX) > 2.6) | (q < -7.5) | (q > 9)]; p, _ = road(np.full(len(q), sg * l), q); d = g.lathe([(0, .015), (.02, .0145), (.036, .010), (.047, .003), (.05, 0)], 14).smooth(80); V = (d.V[None] + np.c_[p[:, 0], 0 * p[:, 0], p[:, 1]][:, None]); P.put('stud', Mesh(V.reshape(-1, 3), (d.F[None] + np.arange(len(q))[:, None, None] * len(d.V)).reshape(-1, 3), np.tile(d.N, (len(q), 1)), np.zeros((V.size // 3, 2))))
    arrow = lambda l, s, sg: P.put('mark_w', _flatpoly(A0, l, s, sg)); A0 = [(-.09, -2.2), (.09, -2.2), (.09, .4), (.42, .4), (0, 2.2), (-.42, .4), (-.09, .4)]
    for l in LANES_OUT: arrow(l, 60, 1); arrow(l, 260, 1)
    for l in LANES_IN: arrow(l, 14.5, -1); arrow(l, 220, -1)
    q = np.arange(-KERB + 1.0, KERB - 1., 1.05); q = q[np.abs(q + .25) > 3.6]; P.put('mark_w', join([strip(l, l + .5, 21., 24.6, .0045, .6) for l in q])); [P.put('mark_w', strip(a, b, u, u + .42, .0045, .4, 8)) for a, b, u in ((-KERB + .7, -3.5, 26.4), (3.5, KERB - .7, 18.8))]      # zebra crossing and stop lines
    for _ in range(46):                                                        # repair patches, tar-sealed cracks, manholes
        l, s = r.uniform(-KERB + 1.5, KERB - 1.5), r.uniform(-120, 260)
        if abs(l) < 4.6: continue
        w, h = r.uniform(.9, 2.6), r.uniform(1.2, 7.); P.put('patch', rboxes(l - w / 2, l + w / 2, s, s + h, -.01, .0035)); P.put('tar', rboxes([l - w / 2 - .03, l + w / 2 - .02], [l - w / 2 + .02, l + w / 2 + .03], s, s + h, -.01, .005)); P.put('tar', rboxes(l - w / 2, l + w / 2, [s - .03, s + h - .03], [s + .03, s + h + .03], -.01, .005))
    for i in range(70):
        l, s = r.uniform(-KERB + 1, KERB - 1), r.uniform(-40, 130)
        if abs(l) < 4.4: continue
        n = int(r.integers(8, 26)); lon = r.random() < .6; dl = np.cumsum(r.normal(0, .035 if lon else .22, n)) + (0 if lon else np.linspace(0, r.uniform(-3, 3), n)); ss = s + (np.arange(n) * r.uniform(.3, .6) if lon else np.cumsum(r.normal(0, .12, n))); ll = np.clip(l + dl, -KERB + .3, KERB - .3); ll = np.where(l < 0, np.minimum(ll, -3.3), np.maximum(ll, 3.3)); p, _ = road(ll, ss); c = np.c_[p[:, 0], np.full(n, .0), p[:, 1]]; P.put('tar', g.tube(g.catmull(c, n * 4), 1., 6, profile=[(x * r.uniform(.012, .022), y_) for x, y_ in ((1, 0), (.7, .003), (-.7, .003), (-1, 0), (0, -.004))], up=(0, 1, 0)).smooth(60))
    for l, s in ((-14.6, 13.), (-10.9, 31.), (10.7, 22.), (-7.3, 58.), (14.5, 71.), (-15.9, -9.)): p, _ = road(l, s); P.put('iron', g.cyl(.36, .012, .003, 36).move(p[0], .002, p[1]).smooth(35)); P.put('tar', g.torus(.40, .035, 40, 6).scale(1, .12, 1).move(p[0], .002, p[1]).smooth(60)); P.put('iron', join([cb(.05, .006, .05).move(p[0] + x, .010, p[1] + z) for x in np.arange(-.24, .25, .12) for z in np.arange(-.24, .25, .12) if x * x + z * z < .08]).smooth(30))
    for sg in (-1, 1): P.put('dust', strip(sg * (KERB - .5), sg * (KERB - .02), -400, 900, .003, 4)); P.put('dust', strip(sg * (MED + .02), sg * (MED + .4), -400, 900, .003, 4))
    med = [(S0, -600.)] + [(-586., 330 - 9.), (330 + 9., S1)]
    def kerb(l, s0, s1, w=.30, h=.16):
        lo, hi = max(s0, -200), min(s1, 420)
        if hi > lo:
            a = np.arange(lo, hi - .5, 1.); c = (np.arange(len(a)) % 2 == 0)
            for m_, q in (('kerb_y', a[c]), ('kerb_k', a[~c])) if abs(l) > 5 else (('kerb', a), ): P.put(m_, rboxes(l - w / 2, l + w / 2, q + .004, q + .996, -.05, h, .022))
        for a, b in ((s0, min(s1, -200)), (max(s0, 420), s1)):
            if b > a + 4: q = np.arange(a, b - 3.9, 4.); P.put('kerb', rboxes(l - w / 2, l + w / 2, q, q + 3.99, -.05, h))
    for a, b in med:                                                           # planted median
        for sg in (-1, 1): kerb(sg * (MED - .15), a, b)
        P.put('soil', strip(-MED + .28, MED - .28, a, b, .12, 6)); s = np.arange(max(a, -420) + 6, min(b, 900) - 5, 2.02)
        for q in s: inst(('hedge', 0), road_tf(0, q, .10, 1, R('y', 90)) @ S(1, r.uniform(.9, 1.08), 1.1)) if (q % 24) > 5 else inst(('ball', int(q) % 2), road_tf(r.uniform(-1, 1), q, .1) @ S(r.uniform(.8, 1.3)))
        for i, q in enumerate(np.arange(a + 10, b - 8, 9.)):
            if 84 < q < 154 or abs((q - 18 + 18) % 36 - 18) < 3: continue                                          # keeps the sun line to the hero spot clear
            inst(('palm', int(r.integers(0, 4))), road_tf(r.normal(0, .25), q, .1, 1, R('y', r.uniform(0, 360))) @ R('x', r.normal(0, 1.5)) @ S(r.uniform(.92, 1.18)))
    for sg in (-1, 1):                                                         # pavements, forecourts
        for a, b in spans:
            kerb(sg * (KERB + .15), a, b); P.put('paving', strip(sg * (KERB + .3), sg * 82, a, b, .15, 4, 6)); 
            for e_ in (a, b): P.put('kerb', rboxes(sg * (KERB + .1) if sg > 0 else -82, 82 if sg > 0 else -(KERB + .1), e_ - .15, e_ + .15, -.05, .16, .02))
        for i, q in enumerate(np.arange(-392, 700, 9.)):
            if any(abs(q - c) < 10 for c in CROSS): continue
            if sg > 0 and 180 < q < 330 and i % 4 == 2 or sg < 0 and abs(q) < 8: continue                           # no trunk beside the hero spot: it stood a metre from the lens of three shots
            if sg < 0 and q > 58 and q < 420 and i % 2: continue
            k = i % 4; l = sg * (KERB + 2.1)
            if k in (0, 2): inst(('tree', i % 3) if k == 2 else ('palm', i // 4 % 4), road_tf(l, q, .15, 1, R('y', r.uniform(0, 360))) @ S(r.uniform(.8, 1.05) if k == 2 else r.uniform(.72, .9))); P.put('iron', rboxes(l - .6, l + .6, q - .6, q + .6, .1, .158))
            elif k == 1: inst(('f', 'bench'), road_tf(sg * (KERB + 2.4), q, .15, 1, R('y', -90 * sg))); inst(('f', 'bin'), road_tf(sg * (KERB + 2.4), q + 1.8, .15))
            else: inst(('f', 'planter'), road_tf(sg * (KERB + 3.2), q, .15, 1, R('y', 90))); inst(('ball', i % 2), road_tf(sg * (KERB + 3.2), q - .6, .62) @ S(.95)); inst(('ball', 1 - i % 2), road_tf(sg * (KERB + 3.2), q + .6, .60) @ S(.85))
        for q in np.arange(-60, 100, 2.2): inst(('f', 'bollard'), road_tf(sg * (KERB + .75), q, .15))
        for q in (-32, 40, 250): inst(('f', 'sign'), road_tf(sg * (KERB + .9), q, .15, -sg))
        inst(('f', 'cabinet'), road_tf(sg * (KERB + 4.6), 48, .15, 1, R('y', -90 * sg))); inst(('f', 'shelter'), road_tf(sg * (KERB + 3.), 78, .15, 1, R('y', -90 * sg)))
    for sg, q in lamp_spots():
        if q < 1000: inst(('lamp', 1), road_tf(0, q, .1)) if sg == 0 else inst(('lamp1', 1), road_tf(sg * (KERB + 1.05), q, .15) @ (R('y', 180) if sg < 0 else np.eye(4)))
    inst(('f', 'gantry'), road_tf((KERB + MED) / 2 + .2, 150, 0., -1)); inst(('f', 'gantry'), road_tf(-(KERB + MED) / 2 - .2, -170, 0., 1))
    forecourts(P, inst, near)
    mk = {'hedge': lambda k, l: shrub('hedge', k, l), 'ball': lambda k, l: shrub('ball', k, l), 'tree': lambda k, l: shrub('tree', k, l), 'palm': palm, 'lamp': lambda k, l: lamp(l), 'lamp1': lambda k, l: lamp(l, False), 'f': lambda k, l: furniture()[k]}
    for (k, v), ms in I.items():
        for m in ms:
            D_ = np.hypot(m[0, 3], m[2, 3]); lod = (int(D_ > 48) if k != 'palm' else int(D_ > 55) + int(D_ > 130)) if near else (1 if D_ < (210 if k == 'palm' else 330) else 2); lod += int(D_ > 430) if k in ('palm', 'hedge', 'ball', 'tree') else 0; lod = min(lod, 1 if k in ('lamp', 'lamp1', 'f') else 3)
            if D_ < 1250 or k not in ('hedge', 'ball', 'f'): P.merge(palm(v, lod, D_ < 26 and near) if k == 'palm' else mk[k](v, lod), m)
    heads = np.concatenate([(np.c_[LAMP_HEADS[j], np.ones(4)] @ m.T)[None, :, :3] for nm in ('lamp', 'lamp1') for m in I[(nm, 1)] for j in ((0, 1) if nm == 'lamp' else (1,))])[:, ::-1]; P.put('emis', quads(heads, None, np.broadcast_to(auv(FLAT(15), .5, .5), (len(heads), 4, 2)))); return P.pack()
@functools.lru_cache(None)
def _tiny():
    """Low-detail parked car (about 100 triangles): lower body, glazed cabin, roof skin."""
    sec = lambda y, a, b, w: np.array([[-w, y, -a], [w, y, -a], [w, y, b], [-w, y, b]]); return g.orient(g.loft([sec(.22, 2.15, 2.2, .82), sec(.55, 2.34, 2.38, .92), sec(.88, 2.26, 2.05, .89), sec(.96, 2.1, 1.7, .82)])).smooth(30), g.orient(g.loft([sec(.93, 1.75, .95, .80), sec(1.38, 1.05, .22, .62)])).smooth(20), bx([-.61, 1.36, -1.02], [.61, 1.43, .2]), B([-.9, -.9], [.9, .9], .02, .5, [-1.72, 1.1], [-1.08, 1.74], cull='+y-y')
def scatter_mesh(m, tfs):
    """Vectorised copies of one mesh at (n,4,4) transforms."""
    t = np.asarray(tfs, float); n = len(t); V = np.einsum('nij,kj->nki', t[:, :3, :3], m.V) + t[:, None, :3, 3]; N = g.norm(np.einsum('nij,kj->nki', t[:, :3, :3], m.N)); return Mesh(V.reshape(-1, 3), (m.F[None] + np.arange(n)[:, None, None] * len(m.V)).reshape(-1, 3), N.reshape(-1, 3), np.zeros((n * len(m.V), 2)) if m.UV is None else np.tile(m.UV, (n, 1)))
def parking(P, inst, r, sg, s0, s1, l0, l1, y=.156, fill=.72, lod=1):
    """Marked car park along the road: bays both sides of an aisle, parked cars, palms on the islands."""
    P.put('asph_lot', strip(sg * l0, sg * l1, s0, s1, y, 4., 3)); n = max(1, int(round((l1 - l0) / 17.))); w = (l1 - l0) / n; T_ = []
    for k in range(n):
        for a, d in ((l0 + k * w + .3, 1), (l0 + (k + 1) * w - .3, -1)):
            q = np.arange(s0 + 2., s1 - 1.8, 2.65); P.put('mark_w', rboxes(np.minimum(sg * a, sg * (a + d * 5)), np.maximum(sg * a, sg * (a + d * 5)), q - .05, q + .05, y - .02, y + .004)); b = q[:-1] + 1.33; b = b[r.random(len(b)) < fill]; h = r.random(len(b)) < .7
            for v, f in zip(b, h): T_.append(road_tf(sg * (a + d * 2.55) + r.normal(0, .08), v + r.normal(0, .06), y, 1, R('y', 90. if f else -90.) @ R('y', r.normal(0, 1.2))))
        for v in np.arange(s0 + 6, s1 - 3, 13.25): inst(('palm', int(r.integers(0, 4))), road_tf(sg * (l0 + k * w), v, y - .05, 1, R('y', r.uniform(0, 360))) @ S(r.uniform(.66, .92))); P.put('soil', rboxes(sg * (l0 + k * w) - .7, sg * (l0 + k * w) + .7, v - .9, v + .9, y - .02, y + .06))
    if not T_: return
    T_ = np.array(T_); d_ = np.hypot(T_[:, 0, 3], T_[:, 2, 3] + (0 if lod == 0 else 130)); full = d_ < (1e9 if lod == 0 else 340); pk = r.choice(17, len(T_), p=np.array([5, 4, 3, 3, 3, 2, 3, 1, 2, 2, 1, 2, 1, 1, 2, 2, 1]) / 38.); v = np.random.default_rng(len(T_)).random((2, len(T_))); pk = np.where(v[0] < .34, 21 + (v[1] * 10).astype(int), pk)
    for k in np.unique(pk[full]):
        kd, p = FLEET[k]; q = T_[full & (pk == k)]; sk, _, _, wh, wp = car(kd, 1 if lod == 0 else 2); P.put('carskin', scatter_mesh(_skin_uv(sk, kd, p), q)); W_ = {n_: join([v[0].move(x, yy, z) for x, yy, z, _ in wp]) for n_, v in wh.items()}; [P.put(n_, scatter_mesh(v, q)) for n_, v in W_.items()]
    if full.all(): return
    T_ = T_[~full]; body, cab, roof_, wh = _tiny(); c = r.choice(6, len(T_), p=[.42, .16, .14, .12, .10, .06]); P.put('glass_dark', scatter_mesh(cab, T_)); P.put('rubber', scatter_mesh(wh, T_))
    for i, nm in enumerate(('car_w', 'car_s', 'dark', 'car_g', 'car_b', 'car_r')):
        if (c == i).any(): P.put(nm, scatter_mesh(body, T_[c == i])); P.put(nm, scatter_mesh(roof_, T_[c == i]))
def forecourts(P, inst, near):
    """Fill the land between and behind the towers: car parks, lawns, service lanes, palm rows."""
    r = rng('fore'); lod = 0 if near else 1
    for s0, s1, l0, l1 in ((119, 150, 27.5, 41.), (154, 190, 27.5, 46.), (204, 246, 27.5, 58.), (306, 322, 27.5, 71.)): parking(P, inst, r, -1, s0, s1, l0, l1, lod=lod)
    for q in np.arange(119, 322, 8.5): inst(('palm', int(r.integers(0, 4))), road_tf(-26.2 + r.normal(0, .2), q, .14, 1, R('y', r.uniform(0, 360))) @ S(r.uniform(.78, .98)))
    for a, b in zip((-1500,) + CROSS, CROSS + (2200,)):
        a, b = a + 9, b - 9
        if near and (a > 620 or b < -420): continue
        for sg in (-1, 1):
            back = max([fr + d for sd, s, fr, w, d, *_ in ROW if sd == sg and a - 20 < s < b + 20] or [28.]) + 2
            if not (sg < 0 and 330 < b < 620) and 81 - back > 7: parking(P, inst, r, sg, a, b, back, 81., fill=.5 if -900 < a < 1100 else .15)
            own = sorted((s - w / 2 - 1.5, s + w / 2 + 1.5) for sd, s, fr, w, d, *_ in ROW if sd == sg and a - 5 < s < b + 5); e = a
            for u, v in own + [(b, b)]:                                        # gaps between buildings: lawn with palms or parking
                if u - e > 9 and not (sg < 0 and 112 < e < 560):
                    if u - e > 22: parking(P, inst, r, sg, e + 1, u - 1, 29., back - 1, fill=.6)
                    else: P.put('lawn', strip(sg * 28.5, sg * (back - 1), e + 1.2, u - 1.2, .17, 4., 3)); [inst(('palm', int(r.integers(0, 4))), road_tf(sg * l, (e + u) / 2 + r.normal(0, 1), .15, 1, R('y', r.uniform(0, 360))) @ S(r.uniform(.7, 1.))) for l in np.arange(32, back - 3, 8.)]
                e = max(e, v)
    P.put('paving', strip(-29., -70., 252, 303, .165, 4., 4)); P.put('white_stone', rboxes([-29.5, -70., -70, -70], [-29., -69.5, -29, -29], [252, 252, 252, 302.6], [303, 303, 252.4, 303], .1, 1.5, .03))
    for l, q in [(l, q) for l in (-32, -67) for q in np.arange(256, 302, 7.5)] + [(l, 255.) for l in (-40, -48, -58)]: inst(('palm', int(r.integers(0, 4))), road_tf(l, q, .16, 1, R('y', r.uniform(0, 360))) @ S(r.uniform(.7, .92)))
    # planted axis to the tower entrance (world coordinates): reflecting pool, lawns, palm rows
    P.put('white_stone', join([B(a, b, .1, .55, c, d, .04) for a, b, c, d in ((-32.6, -31.4, -394., -352.), (-21.6, -20.4, -394., -352.), (-32.6, -20.4, -394., -392.8), (-32.6, -20.4, -353.2, -352.))])); P.put('glass_dark', B(-31.5, -21.5, .1, .38, -393., -353.))
    for x0, x1 in ((-78., -58.), (-55., -39.), (-14., 1.)): P.put('hedge', B(x0, x1, .1, .30, -394., -350.)); P.put('kerb', B(x0 - .4, x1 + .4, .1, .26, -394.4, -349.6))
    for x, z in [(x, z) for x in (-76., -60., -41., -36., -17., -2.) for z in np.arange(-391, -350, 8.)]: inst(('palm', int(r.integers(0, 4))), T(x, .16, z) @ R('y', r.uniform(0, 360)) @ S(r.uniform(.72, .95)))
def _flatpoly(A0, l, s, sg):
    q = np.array(A0) * [1, sg]; F = g.triangulate(q); p, _ = road(l + q[:, 0], s + q[:, 1]); m = Mesh(np.c_[p[:, 0], np.full(len(p), .0045), p[:, 1]], F, np.tile([0, 1., 0], (len(p), 1)), q); return m if m.fn()[0, 1] > 0 else Mesh(m.V, m.F[:, ::-1], m.N, m.UV)

# ------------------------------------------------------------------ mosque, crane, LED screens
@functools.lru_cache(None)
def mosque(k=0):
    """Neighbourhood mosque: prayer hall with arched lit windows, dome on a drum, 37 m minaret with balcony and lantern."""
    P = Parts(); w, d, h = (25., 21., 7.6) if k == 0 else (20., 17., 6.6); st = ('white_stone', 'limestone', 'sandstone')[k % 3]; a = np.linspace(0, np.pi, 9); cr = lambda y, r: join([g.torus(r, r * .16, 20, 6).rot('x', 90).move(0, y + r, 0), g.cyl(.05, r, 0, 6).move(0, y - r * .4, 0)])
    P.put(st, B(-w / 2, w / 2, 0, h, -d / 2, d / 2, .06)); P.put(st, B(-w / 2 - .2, w / 2 + .2, h - .1, h + .25, -d / 2 - .2, d / 2 + .2, .05)); P.put('roofing', B(-w / 2 + .3, w / 2 - .3, h, h + .3, -d / 2 + .3, d / 2 - .3))
    for L, tf in ((w, T(0, 0, d / 2)), (w, R('y', 180) @ T(0, 0, d / 2)), (d, R('y', 90) @ T(0, 0, w / 2)), (d, R('y', -90) @ T(0, 0, w / 2))):
        n = int(L // 3.6); x = (np.arange(n) - (n - 1) / 2) * L / n * .96; P.put(st, B(np.r_[x - 1.15, x + .85], np.r_[x - .85, x + 1.15], .2, 5., 0, .22, .02), tf); q = np.stack([np.r_[.85, .85 * np.cos(a), -.85], np.r_[1.1, 4.2 + .95 * np.sin(a), 1.1]], 1); m = len(q); V = np.concatenate([np.c_[q[:, 0] + c, q[:, 1], np.full(m, .04)] for c in x]); F = np.concatenate([np.array([[0, i, i + 1] for i in range(1, m - 1)]) + j * m for j in range(n)])
        P.put('emis', Mesh(V, F, np.tile([0, 0, 1.], (len(V), 1)), auv(np.repeat(48 + (np.arange(n) * 7 + k) % 32, m), np.tile((q[:, 0] + .85) / 1.7, n), np.tile((q[:, 1] - 1.1) / 4.1, n))), tf); P.put(st, B(x - 1.3, x + 1.3, 5.2, 5.45, 0, .3, .02), tf); c0 = np.arange(-L / 2 + .4, L / 2, 1.1); P.put(st, B(c0 - .3, c0 + .3, h + .2, h + .95, -.25, .1), tf)
    for L, tf in ((w, T(0, 0, d / 2)), (w, R('y', 180) @ T(0, 0, d / 2)), (d, R('y', 90) @ T(0, 0, w / 2)), (d, R('y', -90) @ T(0, 0, w / 2))): x = np.arange(-L / 2 + .8, L / 2 - .5, 1.9); c = np.stack([np.stack([x + a, 0 * x + .12, 0 * x + b], 1) for a, b in ((-.25, .95), (.25, .95), (.25, .65), (-.25, .65))], 1); P.put('emis', quads(c, None, np.broadcast_to(auv(FLAT(15), .5, .5), (len(x), 4, 2))), tf)
    R0 = d * .235; P.put(st, g.lathe([(R0 * 1.06, 0), (R0 * 1.06, 2.1), (R0 * 1.12, 2.2), (R0 * 1.12, 2.5), (0, 2.5)], 40).smooth(30).move(y=h)); pr = np.array([(1., 0), (1.05, .22), (1.03, .46), (.92, .75), (.71, 1.02), (.42, 1.24), (.14, 1.38), (.04, 1.5), (0, 1.52)]) * R0; P.put('dome', g.lathe([tuple(v) for v in g.catmull(pr, 28)], 40).smooth(60).move(y=h + 2.5)); P.put('gold', cr(h + 2.6 + R0 * 1.52, .42)); t = np.arange(16) / 16 * 2 * np.pi
    P.put('emis', _glow(join([cb(.55, 1.1, .1).move(0, h + 1.15, R0 * 1.07).tf(R('y', np.degrees(v))) for v in t]), FLAT(13)))
    X, Z = w / 2 + 2.2, d / 2 - 2.; ly = lambda p, n=28: g.lathe(p, n).smooth(35).move(X, 0, Z); H = 1. if k == 0 else .82
    P.put(st, B(X - 1.8, X + 1.8, 0, 9. * H, Z - 1.8, Z + 1.8, .05)); P.put(st, B(X - 2., X + 2., 9. * H, 9.4 * H, Z - 2., Z + 2., .05)); P.put(st, ly([(1.5, 9.4 * H), (1.35, 22. * H), (1.5, 22.3 * H), (2.25, 23.2 * H), (2.3, 23.5 * H), (0, 23.5 * H)], 8 if k % 2 else 28)); P.put('steel_grey', ly([(2.22, 23.5 * H), (2.22, 24.5 * H), (2.14, 24.5 * H), (2.14, 23.5 * H)]))
    P.put(st, ly([(1.1, 23.5 * H), (1.0, 29. * H), (1.45, 29.5 * H), (1.5, 29.8 * H), (0, 29.8 * H)])); P.put('emis', _glow(g.cyl(.62, 2.3 * H, 0, 16).move(X, 30.9 * H, Z), FLAT(13))); P.put(st, join([g.cyl(.11, 2.4 * H, 0, 8).move(X + 1.1 * np.cos(v), 30.95 * H, Z + 1.1 * np.sin(v)) for v in t[::2]]).smooth(40)); P.put(st, ly([(1.5, 32.1 * H), (1.5, 32.4 * H), (0, 32.4 * H)])); P.put('dome', ly([(1.15 * a_, 32.4 * H + 1.7 * b_) for a_, b_ in pr / R0])); P.put('gold', cr(32.6 * H + 2.7, .34).move(X, 0, Z)); return P.pack()
def crane(h=112., jib=58.):
    """Tower crane: lattice mast, triangular jib, counter-jib with ballast, ties, cab."""
    P = Parts(); a = .85; y = np.arange(0, h, 2.4); c = np.array([[-a, -a], [a, -a], [a, a], [-a, a]]); beam = lambda p, q, w=.13: P.put('crane', beams(p, q, w, w))
    for i in range(4): u, v = c[i], c[(i + 1) % 4]; o = np.ones(len(y)); f = np.where(np.arange(len(y)) % 2, 1., 0.); beam([[u[0], 0, u[1]]], [[u[0], h, u[1]]], .2); beam(np.c_[u[0] * o, y, u[1] * o], np.c_[v[0] * o, y, v[1] * o], .1); A_ = u + (v - u) * f[:, None]; B_ = u + (v - u) * (1 - f)[:, None]; beam(np.c_[A_[:, 0], y, A_[:, 1]], np.c_[B_[:, 0], y + 2.4, B_[:, 1]], .1)
    for x0, x1 in ((0, jib), (0, -15.)):
        x = np.linspace(x0, x1, int(abs(x1 - x0) / 2.2) + 1); o = 0 * x; lo1, lo2, up = np.c_[x, o + h + .6, o - .7], np.c_[x, o + h + .6, o + .7], np.c_[x, o + h + 2.1, o]
        for L in (lo1, lo2, up): beam(L[:1], L[-1:], .16)
        beam(lo1, lo2, .09); beam(lo1[:-1], up[1:], .09); beam(lo2[1:], up[:-1], .09)
    beam([[-.6, h, 0]] * 1, [[0, h + 8.5, 0]], .22); beam([[.6, h, 0]], [[0, h + 8.5, 0]], .22); beam([[0, h + 8.5, 0]] * 3, [[jib * .42, h + 2.1, 0], [jib * .8, h + 2.1, 0], [-14, h + 2.1, 0]], .09); P.put('concrete', B([-14.5, -12.4], [-12.6, -10.5], h - 1.6, h + .7, -.9, .9, .05)); P.put('plant_white', B(.9, 2.5, h - 1.9, h + .3, .9, 2.3, .06)); P.put('dark', beams([[jib * .62, h + .6, 0]], [[jib * .62, h * .55, 0]], .07, .07)); P.put('steel_grey', cb(5., .5, 2.).move(jib * .62, h * .55 - .4, 0)); P.put('emis', _glow(g.sphere(.4, 10, 6), FLAT(2)).move(0, h + 8.9, 0)); return P
def site(w=34., d=26., n=22):
    """Concrete frame under construction with its crane."""
    P = Parts(); fh = 3.7; y = np.arange(n + 1) * fh; r = rng('site'); P.put('concrete', B(-w / 2, w / 2, y - .32, y, -d / 2, d / 2)); X, Z, Y_ = (v.ravel() for v in np.meshgrid(np.linspace(-w / 2 + .5, w / 2 - .5, 6), np.linspace(-d / 2 + .5, d / 2 - .5, 5), y[:-1])); P.put('concrete', B(X - .35, X + .35, Y_, Y_ + fh, Z - .35, Z + .35)); P.put('concrete', B(-5, 5, 0, n * fh + 7, -4, 4)); a = np.linspace(-w / 2, w / 2, 14); P.put('iron', B(a - .05, a + .05, n * fh, n * fh + 1.6 + r.random(14), d / 2 - .6, d / 2 - .5)); P.put('sign_green', B(-w / 2 - .4, w / 2 + .4, 0, 3 * fh, d / 2 + .3, d / 2 + .36))
    q = r.random((9, 3)); V = lambda i: np.array([[(q[i, 0] - .5) * w * .8 + a_, int(q[i, 1] * n) * fh + 3.05, d / 2 - 1.5 + b_] for a_, b_ in ((-.6, 0), (.6, 0), (.6, .5), (-.6, .5))]); P.put('emis', quads(np.stack([V(i)[::-1] for i in range(9)]), None, np.broadcast_to(auv(FLAT(0), .5, .5), (9, 4, 2)))); return P.merge(crane(), T(w / 2 + 4, 0, -2) @ R('y', 28))
def screen(P, tf, w, h, art, legs=0.):
    """LED media wall facing +z, optionally on a braced steel frame of height `legs`."""
    q = np.array([[[-w / 2, 0, 0], [w / 2, 0, 0], [w / 2, h, 0], [-w / 2, h, 0]]]); c = np.full((1, 4), 8 * AC + 4 * art); P.put('emis', quads(q, None, auv(c, np.array([[0, 1, 1, 0]]), np.array([[0, 0, 1, 1]]), 4, 2)), tf); P.put('alu_dark', B(-w / 2 - .3, w / 2 + .3, -.3, h + .3, -.7, -.03, .04), tf); x = np.linspace(-w / 2 + .6, w / 2 - .6, max(3, int(w / 3.5))); P.put('alu_dark', B([-w / 2 - .3, -w / 2 - .3, -w / 2 - .3, w / 2 + .02], [w / 2 + .3, w / 2 + .3, -w / 2 - .02, w / 2 + .3], [-.3, h + .02, -.3, -.3], [-.02, h + .3, h + .3, h + .3], -.1, .12), tf)
    if legs: o = np.ones(len(x)); P.put('steel_grey', beams(np.c_[x, -legs * o, -.4 * o], np.c_[x, 0 * o, -.4 * o], .18, .18), tf); P.put('steel_grey', beams(np.c_[x, -legs * o, -3.6 * o], np.c_[x, h * .7 * o, -.7 * o], .16, .16), tf); P.put('steel_grey', beams(np.c_[x[:-1], -legs * o[1:], -.4 * o[1:]], np.c_[x[1:], 0 * o[1:], -.4 * o[1:]], .08, .08), tf)
def landmarks():
    """Screens on boulevard buildings (none of them in the street hero view) and the mosque in front of the tower."""
    P = Parts(); P.merge(mosque(0), road_tf(-49., 279, .16, -1) @ R('y', 24)); screen(P, road_tf(-46., 67, 49.4, -1), 19., 8.4, 2, 1.4); screen(P, road_tf(-77., 205.4, 40., -1), 26., 13., 0); screen(P, road_tf(-92., 273, 55., -1), 22., 9.5, 3, 1.8); screen(P, road_tf(46., 119.6, 34., -1), 22., 11., 1); return P

# ------------------------------------------------------------------ low-rise city fabric (aerial)
SITES = ((-3, -6), (1, -9))                                                     # blocks with a building under construction
BW, BD = 74., 118.                                                             # block pitch
TINT = [(.50, .40, .28), (.56, .47, .35), (.44, .33, .22), (.62, .56, .46), (.40, .31, .23), (.53, .45, .37)]
@functools.lru_cache(None)
def house_mat(i):
    """Plaster facade tile, 4 bays x 4 floors (one UV unit = one bay, one floor): surrounds, sills, dark glass, AC units, streaks."""
    r = np.random.default_rng(60 + i); n = 1024; c = n // 4; col = streaks(TINT[i], .4, 70 + i, n, True); ro = np.full((n, n), .85, np.float32); me = np.zeros((n, n), np.float32); hg = np.ones((n, n), np.float32); l = float(r.uniform(.72, 1.25)); w, h = r.uniform(.17, .27), r.uniform(.40, .52)
    for a in range(4):
        for b in range(4):
            x, y = int((a + .5) * c), int((b + .50) * c); ww, hh = int(w * c), int(h * c / 2); cv2.rectangle(col, (x - ww - 14, y - hh - 14), (x + ww + 14, y + hh + 16), tuple(float(v) * l for v in TINT[(i + 2) % 6]), -1); cv2.rectangle(hg, (x - ww - 14, y - hh - 14), (x + ww + 14, y + hh + 16), 1.6, -1); cv2.rectangle(col, (x - ww, y - hh), (x + ww, y + hh), tuple(float(v) * r.uniform(.6, 1.6) for v in (.13, .15, .17)), -1)
            for q, v in ((ro, .09), (me, 1.), (hg, 0.)): cv2.rectangle(q, (x - ww, y - hh), (x + ww, y + hh), v, -1)
            cv2.rectangle(col, (x - ww, y - hh), (x + ww, y - hh + 14), (.01, .01, .01), -1); cv2.line(col, (x, y - hh), (x, y + hh), (.30, .29, .27), 5); cv2.rectangle(col, (x - ww - 18, y + hh + 16), (x + ww + 18, y + hh + 30), tuple(float(v) * .55 for v in TINT[i]), -1)
            if r.random() < .35: cv2.rectangle(col, (x + ww + 20, y + 10), (x + ww + 64, y + 50), (.5, .49, .46), -1); cv2.rectangle(col, (x + ww + 26, y + 16), (x + ww + 58, y + 44), (.10, .10, .10), -1); cv2.rectangle(hg, (x + ww + 20, y + 10), (x + ww + 64, y + 50), 2.4, -1)
    sm = lambda a: cv2.resize(a, (512, 512), interpolation=cv2.INTER_AREA); return Mat(color=np.clip(1.055 * np.clip(sm(col), 0, 1) ** (1 / 2.4) - .055, 0, 1), rough=sm(ro), metal=sm(me), uv=1.)
def _houses(x, z, w, d, h, fl, tint, r, P, rich):
    """Vectorised flat-roofed villas and apartment blocks."""
    c = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]]); X = x[:, None] + c[None, :, 0] * w[:, None] / 2; Z = z[:, None] + c[None, :, 1] * d[:, None] / 2; j = np.roll(np.arange(4), -1); L = np.stack([w, d, w, d], 1); nb = np.maximum(1, np.round(L / 3.4)); o = r.integers(0, 4, (len(x), 4, 2)); top = h + (1.1 if rich else .8)
    V = np.stack([np.stack([X, 0 * X + .05, Z], -1), np.stack([X[:, j], 0 * X + .05, Z[:, j]], -1), np.stack([X[:, j], 0 * X + top[:, None], Z[:, j]], -1), np.stack([X, 0 * X + top[:, None], Z], -1)], 2); vt = (fl + 1.1 / 3.4)[:, None]
    UV = np.stack([np.stack([o[..., 0], -o[..., 1] + 0 * nb], -1), np.stack([o[..., 0] + nb, -o[..., 1] + 0 * nb], -1), np.stack([o[..., 0] + nb, -o[..., 1] - vt + 0 * nb], -1), np.stack([o[..., 0] + 0 * nb, -o[..., 1] - vt + 0 * nb], -1)], 2) / 4.
    for t in range(6): k = tint == t; k.any() and P.put(f'house{t}', quads(V[k].reshape(-1, 4, 3), None, UV[k].reshape(-1, 4, 2)))
    kk = np.repeat(np.arange(len(x)), 11 if rich else 6); e_ = r.choice(4, len(kk), p=[.45, .2, .15, .2]); b_ = (r.random(len(kk)) * nb[kk, e_]).astype(int); f_ = (r.random(len(kk)) * fl[kk]).astype(int); ok = r.random(len(kk)) < .75; kk, e_, b_, f_ = kk[ok], e_[ok], b_[ok], f_[ok]     # lit windows, set just in front of the painted ones
    p0, p1 = np.stack([X[kk, e_], Z[kk, e_]], 1), np.stack([X[kk, j[e_]], Z[kk, j[e_]]], 1); u_ = (p1 - p0) / nb[kk, e_][:, None]; ll = np.linalg.norm(u_, axis=1); n_ = np.stack([-u_[:, 1], u_[:, 0]], 1) / ll[:, None]; c_ = p0 + u_ * (b_ + .5)[:, None] + n_ * .05; yc = .05 + (f_ + .5) * (top - .05)[kk] / vt[kk, 0]; hw = u_ * .19; P.put('emis', quads(np.stack([np.stack([c_[:, 0] + a * hw[:, 0], yc + b * .72, c_[:, 1] + a * hw[:, 1]], 1) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], 1), None, np.stack([auv(48 + (kk * 7 + f_ * 3 + b_) % 32, np.full(len(kk), a), np.full(len(kk), b)) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))], 1)))
    y = h; P.put('roofing', quads(np.stack([np.stack([X[:, q], y + .02, Z[:, q]], -1) for q in (0, 1, 2, 3)], 1), None, np.stack([np.stack([X[:, q], Z[:, q]], -1) for q in (0, 1, 2, 3)], 1)))
    if rich:
        t_ = .28; P.put('plaster1', B(np.r_[x - w / 2, x - w / 2, x - w / 2, x + w / 2 - t_], np.r_[x + w / 2, x + w / 2, x - w / 2 + t_, x + w / 2], np.r_[h, h, h, h] + .02, np.r_[top, top, top, top] + .06, np.r_[z - d / 2, z + d / 2 - t_, z - d / 2, z - d / 2] - .02, np.r_[z - d / 2 + t_, z + d / 2, z + d / 2, z + d / 2] + .02))
    sx, sz = x + r.uniform(-.25, .25, len(x)) * w, z + r.uniform(-.25, .25, len(x)) * d; k = np.ones(len(x), bool) if rich else r.random(len(x)) < .5; P.put('plaster1', B(sx[k] - 1.7, sx[k] + 1.7, h[k], h[k] + 2.9, sz[k] - 2.3, sz[k] + 2.3, cull='-y'))
    if not rich: return
    n = 3; q = np.repeat(np.arange(len(x)), n); ax, az = x[q] + r.uniform(-.42, .42, len(q)) * w[q], z[q] + r.uniform(-.42, .42, len(q)) * d[q]; P.put('plant_white', B(ax - .55, ax + .55, h[q] + .1, h[q] + 1.1, az - .4, az + .4, cull='-y'))
    if rich: k = r.random(len(x)) < .7; tx, tz, th = x[k] + r.uniform(-.35, .35, k.sum()) * w[k], z[k] + r.uniform(-.35, .35, k.sum()) * d[k], h[k]; m = g.cyl(.75, 1.6, .1, 10, seg=1).smooth(35); V = m.V[None] + np.stack([tx, th + .85, tz], 1)[:, None]; P.put('plant_white', Mesh(V.reshape(-1, 3), (m.F[None] + np.arange(len(V))[:, None, None] * len(m.V)).reshape(-1, 3), np.tile(m.N, (len(V), 1)), np.zeros((V.size // 3, 2))))
def city():
    """Low-rise beige fabric to the horizon outside the boulevard corridor: raised blocks, villas, flats, mid-rises, parked cars, trees."""
    r = rng('grid'); P = Parts(); zz = np.arange(-4300., 2700., 20.); S_, Q, _ = _road(); xr = np.interp(-zz, -Q[:, 1], Q[:, 0]); rx = lambda z: np.interp(z, zz, xr); H = []; pads = []; mids = []; empt = []
    for i in range(-50, 51):
        for j in range(-31, 24):
            x, z = i * BW + 16 * (i // 3) + 30, j * BD + 18 * (j // 3) - 60; R_ = np.hypot(x, z + 450)
            if R_ > 2750 or any(abs(x - rx(z + q)) < 84 + BW / 2 for q in (-BD / 2, 0, BD / 2)) or (abs(x - TOWER[0]) < 120 and abs(z - TOWER[2]) < 125): continue
            pads.append((x, z, R_)); pw, pd = BW - 13., BD - 13.
            if (i, j) in SITES: P.merge(site(), T(x, .1, z) @ R('y', 90)); continue
            if R_ < 2000 and r.random() < .045: P.merge(mosque(1 + (i + j) % 3), T(x + r.uniform(-8, 8), .1, z + r.uniform(-25, 25)) @ R('y', r.uniform(0, 360))); continue
            if R_ < 1200 and r.random() < .05: mids.append((x, z)); continue
            if r.random() < .04: empt.append((x, z, R_)); continue
            q = -pd / 2 + 2.5
            while q < pd / 2 - 11:
                d = min(r.uniform(12, 21), pd / 2 - 2.5 - q)
                for sx in (-1, 1):
                    if r.random() > .06: w = r.uniform(.74, .93) * (pw / 2 - 4); fl = int(r.choice([2, 2, 2, 3, 3, 4, 5, 6], p=[.2, .2, .2, .14, .1, .08, .05, .03])); H.append((x + sx * (pw / 2 - 3 - w / 2 - r.uniform(0, 2.)), z + q + d / 2, w, d - r.uniform(1.2, 3), fl * 3.4 + .4, fl, r.integers(0, 6), R_))
                q += d
    fill = []                                                                  # leftover wedge between the boulevard lots and the regular grid
    for j in range(-31, 24):
        z = j * BD + 18 * (j // 3) - 60
        for sg in (-1, 1):
            q = [abs(x_ - rx(z)) for x_, z_, _ in pads if z_ == z and sg * (x_ - rx(z)) > 0]
            if not q or (sg < 0 and abs(z - TOWER[2]) < 175): continue
            sk_ = max(abs(rx(z - BD / 2) - rx(z)), abs(rx(z + BD / 2) - rx(z))); a, b = 88 + sk_, min(q) - BW / 2 - 7; w_ = b - a
            if w_ < 16 or w_ > BW * 1.6: continue
            cx_ = rx(z) + sg * (a + b) / 2; R_ = np.hypot(cx_, z + 450); fill.append((cx_, z, w_)); q = -(BD - 13) / 2 + 2
            while q < (BD - 13) / 2 - 11:
                d = min(r.uniform(14, 22), (BD - 13) / 2 - 2 - q); n_ = 1 if w_ < 34 else 2; v = (w_ - 5) / n_
                for u in range(n_): fl = int(r.choice([2, 3, 4, 5, 6, 7])); H.append((cx_ - w_ / 2 + 2.5 + v * (u + .5), z + q + d / 2, v - r.uniform(1.5, 4), d - r.uniform(1.5, 3), fl * 3.4 + .4, fl, r.integers(0, 6), R_))
                q += d
    for sg in (-1, 1): P.put('asph_far', strip(sg * 19.5, sg * 235, -2300, 2200, -.2, 20., 2))
    a = np.array(fill); P.put('kerb', B(a[:, 0] - a[:, 2] / 2, a[:, 0] + a[:, 2] / 2, -.1, .10, a[:, 1] - (BD - 13) / 2, a[:, 1] + (BD - 13) / 2, cull='-y')); P.put('paving_far', B(a[:, 0] - a[:, 2] / 2 + 1.6, a[:, 0] + a[:, 2] / 2 - 1.6, -.1, .115, a[:, 1] - (BD - 13) / 2 + 1.6, a[:, 1] + (BD - 13) / 2 - 1.6))
    H = np.array(H); k = H[:, 7] < 850
    for q, rich in ((k, True), (~k, False)): h = H[q]; _houses(*h[:, :6].T, h[:, 6].astype(int), r, P, rich)
    D = np.array(pads); x, z, R_ = D.T; pw, pd = BW - 13., BD - 13.; P.put('asph_far', B(x - BW / 2 - 9, x + BW / 2 + 9, -.3, -.012, z - BD / 2 - 10, z + BD / 2 + 10)); P.put('kerb', B(x - pw / 2, x + pw / 2, -.1, .10, z - pd / 2, z + pd / 2, cull='-y')); c = r.random(len(x)) < .5
    for m, q in (('sand', c), ('paving_far', ~c)): P.put(m, B(x[q] - pw / 2 + 1.6, x[q] + pw / 2 - 1.6, -.1, .115, z[q] - pd / 2 + 1.6, z[q] + pd / 2 - 1.6))
    for i, (a, b) in enumerate(mids):
        for sz in (-1, 1): st, pl = [('grid', 'rect'), ('ribbon', 'rect'), ('resi', 'rect'), ('ribbon', 'round')][r.integers(0, 4)]; o = [dict(stone='white_stone', glass='glass_dark'), dict(stone='precast', glass='glass_bronze'), dict(stone='sandstone', glass='glass_blue')][r.integers(0, 3)]; P.merge(building(f'm{i}{sz}', r.uniform(26, 38), r.uniform(26, 36), r.uniform(22, 52), st, dict(o, bay=4.6, lit=.1, fh=4.2), pl, podium=6.), T(a + r.uniform(-8, 8), .1, b + sz * pd * .25) @ R('y', 90 * int(r.integers(0, 4))))
    q = np.flatnonzero(R_ < 760); n = 20; i = np.repeat(q, n); sx = r.choice([-1, 1], len(i)); cx = x[i] + sx * (pw / 2 + 1.2); cz = z[i] - pd / 2 + 5 + (np.tile(np.arange(n), len(q)) + r.uniform(-.1, .1, len(i))) * (pd - 10) / n; keep = r.random(len(i)) < .7; cx, cz = cx[keep], cz[keep]; m = r.choice(5, len(cx), p=[.42, .2, .16, .12, .1])   # parked cars
    for a, nm in enumerate(('plant_white', 'alu', 'dark', 'granite_dark', 'sandstone')): e = m == a; P.put(nm, B(cx[e] - .9, cx[e] + .9, .25, .92, cz[e] - 2.3, cz[e] + 2.3, .16 * 0, '-y')); P.put(nm, B(cx[e] - .66, cx[e] + .66, 1.36, 1.44, cz[e] - 1.1, cz[e] + .55, 0, '-y'))
    P.put('glass_dark', B(cx - .74, cx + .74, .9, 1.38, cz - 1.55, cz + .95, .22))
    q = np.flatnonzero(R_ < 1250); n = 10; i = np.repeat(q, n); tx, tz = x[i] + r.choice([-1, 1], len(i)) * (pw / 2 - .9), z[i] + r.uniform(-.5, .5, len(i)) * pd
    for a, b, e_ in empt:                                                      # open blocks: neighbourhood parks and sports courts
        if e_ > 1700: continue
        park = r.random() < .6; P.put('lawn', B(a - pw / 2 + 3, a + pw / 2 - 3, .05, .15, b - pd / 2 + 3, b + pd / 2 - 3)) if park else None
        if park: P.put('paving_far', B([a - 1.5, a - pw / 2 + 3], [a + 1.5, a + pw / 2 - 3], .1, .17, [b - pd / 2 + 3, b - 1.5], [b + pd / 2 - 3, b + 1.5])); P.put('paving_far', g.cyl(8, .08, 0, 28).move(a, .14, b)); n_ = 46; tx, tz = np.r_[tx, a + r.uniform(-.44, .44, n_) * pw], np.r_[tz, b + r.uniform(-.45, .45, n_) * pd]
        else:
            nz = max(1, int((pd - 8) // 34))
            for v in range(nz):
                cz_ = b - pd / 2 + 4 + (v + .5) * (pd - 8) / nz; w_, h_ = min(pw - 10, 30.), 15.; col = ('court', 'clay')[int(r.integers(0, 2))]; P.put(col, B(a - w_ / 2, a + w_ / 2, .05, .16, cz_ - h_, cz_ + h_)); li = lambda x0, x1, z0, z1: P.put('plant_white', B(x0, x1, .1, .175, z0, z1))
                li(a - w_ / 2 + 1, a + w_ / 2 - 1, np.array([cz_ - h_ + 1, cz_ - .06, cz_ + h_ - 1.12]), np.array([cz_ - h_ + 1.12, cz_ + .06, cz_ + h_ - 1])); li(np.array([a - w_ / 2 + 1, a + w_ / 2 - 1.12]), np.array([a - w_ / 2 + 1.12, a + w_ / 2 - 1]), cz_ - h_ + 1, cz_ + h_ - 1)
            t_ = np.linspace(-.48, .48, 12); tx, tz = np.r_[tx, a + t_ * pw], np.r_[tz, np.full(12, b - pd / 2 + 1.6)]
    gx = np.array([(3 * v) * BW + 16 * v + 30 - BW / 2 - 8 for v in range(-6, 7)]); gz = np.arange(-1500, 620, 12.); X_, Z_ = np.meshgrid(gx, gz); m = (np.abs(X_ - rx(Z_)) > 92) & (np.hypot(X_ - TOWER[0], Z_ - TOWER[2]) > 175); P.put('plant_white', B(X_[m] - .09, X_[m] + .09, -.02, .004, Z_[m], Z_[m] + 4.5, cull='-y'))
    gz = np.array([(3 * v) * BD + 18 * v - 60 - BD / 2 - 9 for v in range(-5, 3)]); gx = np.arange(-1200, 1200, 12.); X_, Z_ = np.meshgrid(gx, gz); m = (np.abs(X_ - rx(Z_)) > 92) & (np.hypot(X_ - TOWER[0], Z_ - TOWER[2]) > 175); P.put('plant_white', B(X_[m], X_[m] + 4.5, -.02, .004, Z_[m] - .09, Z_[m] + .09, cull='-y'))
    k = 16; c = np.stack([np.repeat(tx, k), np.full(len(tx) * k, 2.9), np.repeat(tz, k)], 1); u = g.norm(r.normal(size=c.shape)); e = g.norm(r.normal(size=c.shape)); P.put('hedge', _blades(c + u * [1.3, 1.1, 1.3] * r.uniform(.5, 1.1, (len(c), 1)), e, g.norm(np.cross(e, u)), np.full(len(c), 1.6), np.full(len(c), 1.1), r)); P.put('trunk', B(tx - .07, tx + .07, 0, 2.3, tz - .07, tz + .07)); return P

# ------------------------------------------------------------------ boulevard buildings: side, s, front offset, w, d, h, style, options
G = lambda gl, fr='alu', st='limestone', **k: dict(glass=gl, frame=fr, stone=st, **k)
ROW = [  # left side (kerb side of the hero lane): steps back towards the tower so the landmark stays open
    (-1, 33, 28.0, 44, 30, 33, 'grid', G('glass_blue', 'alu_bronze', 'white_stone', bay=3.6, pier=.42, sp=.95, deep=.42, lit=.42, near=True, kind='home'), 'rect'), (-1, 82, 31.5, 38, 32, 47, 'screen', G('glass_blue', 'alu', 'white_stone', bay=3., lit=.3, near=True, lattice='grc'), 'rect'), (-1, 132, 43., 30, 34, 58, 'grid', G('glass_dark', 'alu_dark', 'sandstone', bay=3.4, lit=.34, acs=.10), 'rect'), (-1, 172, 48., 32, 34, 41, 'ribbon', G('glass_blue', 'alu', 'white_stone', lit=.2), 'round'),
    (-1, 226, 60., 40, 34, 66, 'resi', G('glass_blue', 'alu_white', 'precast', bay=4.4, fh=3.4, lit=.2), 'rect'), (-1, 290, 73., 44, 36, 52, 'fins', G('glass_silver', 'alu', 'limestone', bay=3., lit=.15), 'rect'),
    (-1, -24, 28., 46, 32, 58, 'grid', G('glass_blue', 'alu', 'white_stone', bay=3.3, lit=.18, near=True), 'rect'), (-1, -78, 29., 42, 34, 96, 'curtain', G('glass_blue', 'alu', 'granite_dark', mech=(10, 11), fins=4, lit=.16), 'chamfer'), (-1, -122, 28., 34, 32, 44, 'ribbon', G('glass_bronze', 'alu_bronze', 'limestone', lit=.2), 'rect'), (-1, -190, 28., 40, 40, 132, 'curtain', G('glass_silver', 'alu', 'concrete', mech=(8, 20), sills=1, lit=.12), 'circle'), (-1, -250, 30., 48, 34, 62, 'resi', G('glass_dark', 'alu_white', 'sandstone', bay=4.2, fh=3.4), 'rect'), (-1, -320, 28., 44, 36, 88, 'fins', G('glass_blue', 'alu', 'white_stone', bay=2.6), 'rect'), (-1, -430, 30., 46, 40, 150, 'curtain', G('glass_green', 'alu', 'concrete', mech=(14, 15, 28), fins=3), 'round'), (-1, -510, 28., 50, 34, 54, 'grid', G('glass_dark', 'alu_dark', 'precast', bay=3.8), 'rect'), (-1, -660, 30., 44, 40, 110, 'curtain', G('glass_dark', 'alu_dark', 'granite_dark', mech=(12,)), 'rect'),
    (-1, 700, 30., 46, 34, 34, 'grid', G('glass_dark', 'alu_dark', 'sandstone', bay=3.6), 'rect'), (-1, 770, 30., 48, 34, 28, 'ribbon', G('glass_blue', 'alu', 'white_stone'), 'rect'), (-1, 900, 32., 44, 38, 40, 'fins', G('glass_silver', 'alu', 'limestone', bay=3.), 'rect'), (-1, 990, 30., 44, 38, 64, 'curtain', G('glass_blue', 'alu', 'concrete'), 'chamfer'),
    # right side
    (1, 28, 29., 48, 34, 74, 'grid', G('glass_blue', 'alu', 'white_stone', bay=3.6, deep=.6, lit=.24, near=True), 'rect'), (1, 84, 29., 40, 40, 138, 'curtain', G('glass_silver', 'alu', 'granite_dark', mech=(9, 22), fins=3, lit=.16), 'chamfer'), (1, 134, 29., 28, 34, 52, 'screen', G('glass_bronze', 'alu_bronze', 'sandstone', bay=3., lit=.25), 'rect'), (1, 178, 29., 40, 38, 176, 'curtain', G('glass_dark', 'alu', 'granite_dark', mech=(10, 25, 26), sills=1, lit=.14), 'round'), (1, 232, 29., 42, 36, 84, 'resi', G('glass_blue', 'alu_white', 'precast', bay=4.2, fh=3.4, lit=.22), 'rect'), (1, 292, 29.5, 44, 40, 118, 'fins', G('glass_blue', 'alu', 'limestone', bay=2.2, lit=.14), 'rect'),
    (1, 362, 34., 36, 38, 60, 'ribbon', G('glass_bronze', 'alu_bronze', 'white_stone'), 'round'), (1, 420, 36., 42, 40, 206, 'curtain', G('glass_green', 'alu', 'concrete', mech=(12, 30, 44), fins=4, lit=.1, mast=22), 'chamfer'), (1, 485, 34., 44, 36, 72, 'grid', G('glass_dark', 'alu_dark', 'limestone', bay=3.4), 'rect'), (1, 590, 32., 42, 42, 142, 'curtain', G('glass_blue', 'alu', 'concrete', mech=(16, 17), sills=1), 'circle'), (1, 660, 32., 46, 36, 64, 'resi', G('glass_dark', 'alu_white', 'sandstone', bay=4.4, fh=3.4), 'rect'), (1, 740, 32., 44, 38, 98, 'fins', G('glass_silver', 'alu', 'white_stone', bay=2.8), 'rect'), (1, 860, 34., 44, 40, 124, 'curtain', G('glass_dark', 'alu_dark', 'granite_dark'), 'rect'), (1, 960, 32., 50, 38, 48, 'grid', G('glass_blue', 'alu', 'precast', bay=3.8), 'rect'),
    (1, -30, 29., 44, 34, 92, 'ribbon', G('glass_blue', 'alu', 'white_stone', lit=.18), 'rect'), (1, -86, 29., 42, 36, 60, 'fins', G('glass_bronze', 'alu_bronze', 'sandstone', bay=2.6), 'rect'), (1, -128, 30., 30, 34, 118, 'curtain', G('glass_blue', 'alu', 'concrete', mech=(13,), fins=2, bay=1.8), 'rect'), (1, -200, 29., 48, 38, 46, 'screen', G('glass_dark', 'alu_dark', 'limestone', bay=3.), 'rect'), (1, -262, 30., 40, 40, 158, 'grid', G('alu_dark', 'alu_dark', 'precast', bay=3.2), 'rect'), (1, -330, 29., 46, 36, 70, 'grid', G('glass_blue', 'alu', 'sandstone', bay=3.5), 'rect'), (1, -440, 30., 46, 36, 84, 'resi', G('glass_blue', 'alu_white', 'white_stone', bay=4.4, fh=3.4), 'rect'), (1, -540, 30., 42, 40, 130, 'curtain', G('glass_dark', 'alu', 'concrete', mech=(18,)), 'chamfer'), (1, -680, 30., 48, 36, 56, 'fins', G('glass_silver', 'alu', 'limestone', bay=3.), 'rect')]
def row_tf(side, s, front, d):
    p, h = road(side * (front + d / 2), s); n = -side * np.array([-h[1], h[0]]); m = np.eye(4); m[:3, 0] = [n[1], 0, -n[0]]; m[:3, 2] = [n[0], 0, n[1]]; m[:3, 3] = [p[0], .13, p[1]]; return m
TOWER_TF = T(*TOWER) @ R('y', 5.)
def towers():
    P = Parts(); P.merge(kingdom(), TOWER_TF)
    for i, (sd, s, fr, w, d, h, st, o, pl) in enumerate(ROW): P.merge(building(i, w, d, h, st, o, pl, podium=6.6 if h < 50 else 8.5), row_tf(sd, s, fr, d))
    r = rng('kafd'); c = []                                                    # distant northern cluster, haze silhouettes
    for i in range(16): c.append((r.uniform(-900, 900), -2900 + r.uniform(-260, 260), r.uniform(30, 48), r.uniform(120, 300)))
    c[3] = (-560., -2850., 54., 385.); c[7] = (430., -2960., 46., 330.)
    for i, (x, z, w, h) in enumerate(c):                                       # tapered, faceted and raked tops
        b = Parts(); tp = r.uniform(.45, 1.); q = rect(w, w * r.uniform(.6, 1.), w * r.uniform(.05, .3), int(r.integers(1, 4))); n = len(q); rk = r.uniform(0, .16) * h; f = np.linspace(0, 1, 15); L = np.stack([np.c_[q[:, 0] * (1 - (1 - tp) * v ** 1.6), v * h - v ** 8 * rk * (q[:, 0] / w + .5), q[:, 1] * (1 - (1 - tp) * v ** 1.6)] for v in f]); m = g.orient(g.loft(L)).smooth(20); b.put(('glass_blue', 'glass_silver', 'glass_dark')[i % 3], m)
        for v in L[1:-1]: b.put('dark', beams(v, np.roll(v, -1, 0), 1.2, 1.6))
        P.merge(b, T(x, 0, z) @ R('y', r.uniform(0, 90)))
    P.merge(landmarks())
    P.put('cityfar', Mesh([[-40000, -.32, -40000], [-40000, -.32, 40000], [40000, -.32, 40000], [40000, -.32, -40000]], [[0, 1, 2], [0, 2, 3]], np.tile([0, 1., 0], (4, 1)), np.array([[0, 0], [0, 80000], [80000, 80000], [80000, 0.]]))); return P
_mk1 = _mk
def _mk(n): return house_mat(int(n[-1])) if n.startswith('house') else Mat(color=streaks((.30, .27, .23), .5, 51), rough=.9, uv=17.) if n == 'paving_far' else _mk1(n)

# ---- end of cached geometry
# ------------------------------------------------------------------ static cache and assembly
_ST = {}
def _trim(): import ctypes, gc, drjit as dr; gc.collect(); dr.flush_malloc_cache(); ctypes.CDLL('libc.so.6').malloc_trim(0)
def _cached(tag, f, only=None):
    """{material: (V, F, N|None, UV)}; cached in shared memory, keyed by the source of this module. Flat-shaded boxes are welded and stored without normals."""
    k = hashlib.md5((tag + _SRC + repr(list(PAL))).encode()).hexdigest()[:12]; p = f'{CACHE}/riyadh_{tag}_{k}.npz'
    if not os.path.exists(p):
        P = f(); os.makedirs(CACHE, exist_ok=True); o = {}; G_ = {}
        for n in list(P):
            for m in P.pop(n):
                U = _paluv(n, len(m.V)) if n in PAL else m.UV; b = _bucket(n); fn = g.norm(m.fn()); fl = np.full(len(m.F), n not in ('emis', 'kglass'))
                for c in range(3): fl &= np.einsum('ij,ij->i', fn, m.N[m.F[:, c]]) > .99999
                for flat in (True, False):
                    q = fl == flat
                    if q.any(): u, F = np.unique(m.F[q], return_inverse=True); G_.setdefault((b, flat), []).append((m.V[u].astype(np.float32), F.reshape(-1, 3).astype(np.uint32), None if flat else m.N[u].astype(np.float16), U[u].astype(np.float32)))
        for (n, flat), a in G_.items():
            c = np.cumsum([0] + [len(q[0]) for q in a]); V, F, U = np.concatenate([q[0] for q in a]), np.concatenate([q[1] + np.uint32(w) for q, w in zip(a, c)]), np.concatenate([q[3] for q in a]); N = None if flat else np.concatenate([q[2] for q in a])
            if flat: key = np.concatenate([np.round(V * 1000).astype(np.int32), np.round(U * 512).astype(np.int32)], 1); key = np.ascontiguousarray(key).view(np.dtype((np.void, 20))).ravel(); _, ix, inv = np.unique(key, return_index=True, return_inverse=True); V, U, F = V[ix], U[ix], inv.reshape(-1)[F].astype(np.uint32)
            t = n + ('~' if flat else ''); o[f'{t}|V'], o[f'{t}|F'], o[f'{t}|U'] = V, F, U
            if not flat: o[f'{t}|N'] = N
        _drop(f'riyadh_{tag}_'); q = f'{p}.{os.getpid()}.npz'; np.savez(q, **o); os.replace(q, p)
    z = np.load(p); return {n: tuple(z[f'{n}|{a}'] if f'{n}|{a}' in z.files else None for a in 'VFNU') for n in sorted({q.split('|')[0] for q in z.files}) if only in (None, n)}
def _mi_mesh(name, a, mt=None, props=None, shear=False):
    V, F, N, U = a; p = props
    if p is None: p = mi.Properties(); p['mesh_bsdf'] = mt.bsdf(); U = U / np.float32(mt.uv or 1.)
    if props is None and mt.uv != 1. or shear: U = np.stack([U[:, 0], U[:, 1] + .004 * U[:, 0]], 1)     # Mitsuba bump/normal maps return NaN when dp_du is parallel to world Z; a tiny shear avoids it
    x = mi.Mesh(name, len(V), len(F), has_vertex_normals=N is not None, has_vertex_texcoords=True, props=p); q = mi.traverse(x); q['vertex_positions'] = mi.Float(np.asarray(V, np.float32).ravel()); q['faces'] = mi.UInt32(np.asarray(F, np.uint32).ravel()); q['vertex_texcoords'] = mi.Float(np.asarray(U, np.float32).ravel())
    if N is not None: q['vertex_normals'] = mi.Float(np.asarray(N, np.float32).ravel())
    q.update(); return x
def _arr(ms): m = join(ms); return m.V, m.F, m.N, m.UV
def static(far=True, near=True):
    """Mitsuba objects of everything that does not move (built once per process). near=False uses light planting (aerials)."""
    key = (far, near)
    if key not in _ST:
        D = {}; emi = []
        for tag, f in (('towers', towers), ('street', street) if near else ('street_lo', lambda: street(False))) + ((('city', city),) if far else ()):
            if (tag, 0) not in _ST: a = _cached(tag, f); _ST[tag, 0] = a.pop('emis', None), {f'ry_{tag}_{k}': _mi_mesh(f'ry_{tag}_{k}', v, mat(k.rstrip('~'))) for k, v in a.items()}
            e, m = _ST[tag, 0]; D.update(m); emi += [e] if e else []
        c = np.cumsum([0] + [len(a[0]) for a in emi]); D['ry_emis'] = _mi_mesh('ry_emis', (np.concatenate([a[0] for a in emi]), np.concatenate([a[1] + int(q) for a, q in zip(emi, c)]), np.concatenate([a[2] for a in emi]), np.concatenate([a[3] for a in emi])), props=_emi_props(.10)); _ST[key] = D; _trim()
    return _ST[key]
@functools.lru_cache(None)
def _kg():
    V, F, N, U = _cached('towers', towers, 'kglass')['kglass']; return V, F, g.norm(N.astype(np.float32)), U
def _seen(p, r):
    """Radiance the tower sees from points p (n,3) along r (n,3): the real sky, and the sunlit low-rise city fading into the haze below the horizon."""
    th, ring = _ring(); a = np.degrees(np.arccos(np.clip(r @ SUN, -1, 1))); hz = np.stack([np.interp(a, th, ring[:, c]) for c in range(3)], -1); up = r * np.where(r[:, 1:2] < .004, [1, 0, 1], 1.) + [0, .004, 0]; sky = sky_rgb(g.norm(up)[None], .12, 0., .45)[0]
    y = np.maximum(-r[:, 1], 1e-4); L = np.maximum(p[:, 1] - 9., 1.) / y; q = p + r * L[:, None]; im = _cityfar(); n = im.shape[0]; alb = _look(np.pad(im, ((0, 1), (0, 1), (0, 0)), mode='wrap'), ((q[:, 0] / 444.) % 1 * n)[None], ((q[:, 2] / 708.) % 1 * n)[None])[0]; alb = alb * .2 + np.array([.26, .215, .165]) * .8
    lit = np.clip(-r @ SUN, 0, 1)[:, None] * .105; city = alb * (np.array([.44, .43, .54]) + SUN_E * lit); tr = np.exp(-L * 6.5e-4)[:, None]; k = smooth(r[:, 1], -.035, .025)[:, None]; return (city * tr + hz * (1 - tr)) * (1 - k) + sky * k
KG_KIND = np.array([(1., .35, .62, 1.10), (.88, .35, .62, 1.10), (1.26, .46, .70, 1.10), (.95, .35, .62, 1.10), (.42, .40, .60, .95), (.60, .42, .62, .95)]) * [.35, 1, 1, 1]      # vision glass, spandrel, floor line, vertical joint, plant floor, lit room: reflectance and coating tint
def _kglass(eye):
    """Curtain wall of Kingdom Centre for a camera at `eye`. The traced reflection of the few towers behind the lens read as stains, so only a faint rest of it is kept (KG_RES) and the panes
    emit the mirror image of the sky and the low city instead: silver-blue coating, neutral and bright at grazing angles, warming towards the side of the sun, with the sun itself flashing in a few panes low on that flank."""
    V, F, N, U = _kg(); eye = np.asarray(eye, float); X = np.zeros((len(V), 3)); d = V - eye; i = np.flatnonzero((d * N).sum(1) < .06 * np.linalg.norm(d, axis=1)); V_, N_, U_ = V[i].astype(float), N[i], U[i]      # the far side stays black: no camera sees it
    v = g.norm(d[i]); c = np.clip(-(v * N_).sum(1, keepdims=True), 0, 1); r = g.norm(v + 2 * c * N_); f5 = (1 - c) ** 5; k = U_[:, 0].astype(int); q = KG_KIND[k]; lo = 1 - smooth(eye[1], 10., 80.); tint = q[:, 1:] * (1 - lo * np.array([.22, -.05, -.10])); tint = tint + (np.array([.62, .64, .74]) - tint) * .65 * smooth(-r[:, 1:2], -.02, .09); x = _seen(V_, r) * (q[:, :1] * tint * (1 - f5) + f5 * .8)      # lo: from the street the glow of the dusty air lies over the glass, so the coating answers cooler
    x = x * (.985 + .03 * U_[:, 1:]) * (1 - .13 * lo)
    M_ = np.linalg.inv(TOWER_TF); q = V_ @ M_[:3, :3].T + M_[:3, 3]; w = kW(np.clip(V_[:, 1], 0, KH)); to = TOWER - eye; rt = g.norm(np.array([-to[2], 0., to[0]])); az = lambda p: np.degrees(np.arctan2(p[..., 0], -p[..., 2])); da = (SUN_AZ - az(to) + 180) % 360 - 180; sd = np.sign((TOWER_TF[:3, 0] @ rt) * da)      # da: sun to the right (+) or left (-) of the tower, sd: the lens tip on that side
    x = x * (1.20 - .48 * smooth(np.degrees(np.arcsin(np.clip(r[:, 1:2], -1, 1))), 2., 34.))                                # polarised sky: deeper blue the higher the pane looks
    h = sd * q[:, 0] / w; e = (1 - h) * w; near = np.exp(-max(abs(da) - 12, 0) / 20.) * float(smooth(abs(da), .5, 4.)); x = x * (1 + near * (smooth(h, -.9, .9)[:, None] * np.array([.85, .28, -.16]) + smooth(-h, -.3, 1.)[:, None] * np.array([-.34, -.20, -.04])))
    x = x + near * ((.62 * np.exp(-e / 2.6) + .33 * np.exp(-e / 17.))[:, None] * np.array([1.9, .82, .20]) * (.55 + .45 * (k[:, None] != 4)))                       # low sun wrapping round the flank
    el = np.degrees(np.arcsin(np.clip(r[:, 1], -1, 1))); fl = np.exp(-((el - SUN_EL) / .85) ** 2) * np.exp(-(np.maximum(e - .8, 0) / 1.8) ** 2) * (.25 + 1.5 * U_[:, 1] ** 2); x = x + near * fl[:, None] * np.array([46., 27., 11.])                                          # mirror flash of the sun
    on = k == 5; x[on] += ((.11 + .22 * U_[on, 1] ** 2)[:, None] * np.array([1., .52, .17])); X[i] = x
    p = mi.Properties(); p['mesh_bsdf'] = mat('kglass').bsdf(); p['mesh_emitter'] = mi.load_dict({'type': 'area', 'radiance': {'type': 'mesh_attribute', 'name': 'vertex_glow'}, 'sampling_weight': .01}); m = _mi_mesh('ry_towers_kglass', (V, F, N, U), props=p); m.add_attribute('vertex_glow', 3, X.astype(np.float32).ravel()); return m
def _pal(P): return join([Mesh(m.V, m.F, m.N, _paluv(k, len(m.V))) for k, ms in P.items() for m in ms])
@functools.lru_cache(None)
def _logo_mat():
    from ..core import brandlogo as BL; q = BL.raster('badge', 256, bg=BL.rgb(BL.COL['yellow']))[..., :3] if BL.available() else np.zeros((128, 200, 3), np.float32) + BL.rgb(BL.COL['yellow']); return Mat(color=q.astype(np.float32), rough=.35)
def courier(scene, t):
    """Adds the delivery rider to the aerial; pass courier=t to finish_fog() and motion_blur() for his lights and blur."""
    P, L = moto(); m = courier_tf(t); scene.extra['ry_courier'] = _mi_mesh('ry_courier', _arr([_pal(P).tf(m)]), mat('palette')); scene.extra['ry_courier_logo'] = _mi_mesh('ry_courier_logo', _arr([L.tf(m)]), _logo_mat()); return scene
def build(scene, t=0., far=True, cars=True, sky=True, sun=1., eye=(0, 0, 0), near=None):
    """Adds the city, traffic at time t, sky and sun to `scene`. far=False drops the low-rise fabric (tight street shots); eye = camera position, selects car and planting detail (near=True/False overrides)."""
    _trim(); near = eye[1] < 45 if near is None else near; scene.extra.update(static(far, near));      # frees the last frame first: object ids, and with them the compiled kernel, stay the same
    scene.extra['ry_towers_kglass'] = _kglass(eye)
    if cars:
        em = []; skins = []; trim = []; e = np.asarray(eye, float)
        for k, m, spin in traffic(t):
            kind, paint = FLEET[k]; d_ = np.linalg.norm(m[:3, 3] - e); lod = int(d_ > 90) + int(d_ > 420); sk, tr, li, wh, wp = car(kind, lod); skins.append(_skin_uv(sk, kind, paint).tf(m)); em.append(li.tf(m)); trim += [_pal(tr).tf(m)] if tr else []; W_ = _pal(wh)
            trim += [W_.tf(m @ T(x, y, z) @ (np.eye(4) if s > 0 else R('y', 180)) @ R('x', spin * s)) for x, y, z, s in wp]
        scene.extra['ry_car_skin'] = _mi_mesh('ry_car_skin', _arr(skins), car_paint()); scene.extra['ry_car_trim'] = _mi_mesh('ry_car_trim', _arr(trim), mat('palette'))
        scene.extra['ry_carl'] = _mi_mesh('ry_carl', _arr(em), props=_emi_props(.08))
    if sky: sky_env(scene, sun=sun)
    _trim(); return scene

# ------------------------------------------------------------------ sky: analytic dusty sunset plus two filtered cloud shells
_EL = np.array([0., 3, 7, 12, 18, 26, 38, 56, 90])                             # elevation keys (deg) of the three gradients: under the sun, 90 deg away, opposite
_SKY = np.array([[(1.92, .58, .115), (1.80, .60, .150), (1.36, .505, .20), (.97, .405, .255), (.68, .35, .30), (.42, .305, .345), (.205, .235, .375), (.105, .165, .33), (.06, .105, .24)],
                 [(1.10, .405, .185), (1.05, .41, .225), (.88, .395, .30), (.68, .365, .355), (.48, .33, .405), (.31, .30, .43), (.17, .235, .41), (.095, .16, .33), (.06, .105, .24)],
                 [(.44, .41, .52), (.60, .51, .60), (.78, .61, .66), (.72, .59, .67), (.54, .52, .66), (.39, .44, .62), (.25, .325, .51), (.14, .20, .35), (.06, .105, .24)]])
SKY_GAIN = 1.25
@functools.lru_cache(None)
def _skylut():
    from scipy.interpolate import PchipInterpolator as Pc; x = np.linspace(1, 91 ** .5, 512); return np.exp(np.stack([Pc((_EL + 1) ** .5, np.log(t))(x) for t in _SKY])).astype(np.float32)
@functools.lru_cache(None)
def _cirrus(n=2048):
    """Tileable cloud density mip chain: anisotropic power-law noise, streaked along u, curled by a low-frequency warp."""
    r = np.random.default_rng(12); fx, fy = np.fft.fftfreq(n)[None] * n, np.fft.fftfreq(n)[:, None] * n; Y, X = np.mgrid[:n, :n].astype(np.float32)
    def nz(ax, ay, k0, b): a = np.real(np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n))) * ((fx * ax) ** 2 + (fy * ay) ** 2 + k0 ** 2) ** (-b / 2))); return ((a - a.mean()) / a.std()).astype(np.float32)
    a, b, c, wx, wy, f = nz(1., .20, 2.2, 1.85), nz(1., .45, 7., 1.6), nz(1., 1., 2., 3.2), nz(1, 1, 2., 3.4), nz(1, 1, 2., 3.4), nz(1., .28, 24., 1.7); w = lambda q, k: cv2.remap(q, X + k * wx, Y + k * .8 * wy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    m = [(np.clip((w(a, 90) * .66 + w(b, 60) * .36 + w(f, 100) * .20 + c * .95 - .52) / 3.2, 0, 1) ** 1.9).astype(np.float32)]
    while m[-1].shape[0] > 32: m.append(cv2.resize(m[-1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
    return m
def _look(m, u, v, mode=cv2.BORDER_REPLICATE):
    """Bilinear lookup at any number of points (cv2.remap limits one side to 32767)."""
    n = u.size; w = 4096; k = -n % w; f = lambda a: np.pad(np.asarray(a, np.float32).ravel(), (0, k)).reshape(-1, w); o = cv2.remap(m, f(u), f(v), cv2.INTER_LINEAR, borderMode=mode); return o.reshape((-1,) + m.shape[2:])[:n].reshape(u.shape + m.shape[2:])
def _clouds(d, h, tile, rot, off, pix):
    """Density of a cloud shell h km up along unit directions d, filtered for a pixel of `pix` rad."""
    s = np.maximum(d[..., 1], .004); t = np.sqrt((6371. * s) ** 2 + 12742. * h + h * h) - 6371. * s; x, z = d[..., 0] * t, d[..., 2] * t; c, q = np.cos(np.radians(rot)), np.sin(np.radians(rot)); u, v = (c * x + q * z) / tile + off[0], (c * z - q * x) / tile + off[1]; M_ = _cirrus()
    lod = np.clip(np.log2(np.maximum(pix * t / np.maximum(s, .02) ** .75 / tile * 2048, 1.)) + 2.8 * (1 - smooth(s, .12, .36)), 0, len(M_) - 1.001); o = np.zeros(u.shape, np.float32)      # haze softens the low clouds
    for k in range(int(lod.min()), int(lod.max()) + 2): m = M_[k]; n = m.shape[0]; o += np.clip(1 - np.abs(lod - k), 0, 1).astype(np.float32) * _look(np.pad(m, 1, mode='wrap'), (u % 1) * n + .5, (v % 1) * n + .5)
    return o
def sky_rgb(d, pix=.003, disc=0., cloud=1.):
    """Sky radiance (H,W,3) for unit directions (H,W,3): golden to rose to blue gradient, aureole, thin lit cirrus. pix = angular pixel size (rad), disc = radiance of the visible sun disc, cloud scales the cirrus."""
    d = np.asarray(d, np.float32); e = np.degrees(np.arcsin(np.clip(d[..., 1], -1, 1))); th = np.degrees(np.arccos(np.clip(d @ SUN.astype(np.float32), -1, 1))); da = np.abs((np.degrees(np.arctan2(d[..., 0], -d[..., 2])) - SUN_AZ + 180) % 360 - 180)
    w1, w2 = smooth(da, 8., 80.)[..., None], smooth(da, 70., 165.)[..., None]; L = _skylut(); k = (np.sqrt(np.clip(e, 0, 90) + 1) - 1) / (91 ** .5 - 1) * 511; i = np.minimum(k.astype(int), 510); f = (k - i)[..., None]; a, b, c = (q[i] * (1 - f) + q[i + 1] * f for q in L); x = (a * (1 - w1) + b * w1) * (1 - w2) + c * w2
    E = lambda q, c: np.array(c) * q[..., None]; x = x + E(1.5 * np.exp(-th / 11.), (1., .47, .13)) + E(3.4 * np.exp(-th / 3.), (1., .60, .22)) + E(9. * np.exp(-(th / 1.1) ** .9), (1., .74, .40))
    col = np.array([.55, .30, .34]) + E(np.exp(-th / 55.), (1.55, .52, .24)) + E(np.exp(-th / 20.), (4.6, 2.1, .62))
    for h, tile, rot, off, k, lo, body in ((9.5, 46., 17., (.13, .42), 1.9, 3., .16), (4.2, 30., 6., (.61, .17), 2.2, 1.6, .10)):
        tau = (cloud * k * _clouds(d, h, tile, rot, off, pix) * smooth(e, lo, lo + 5.) * (1 if h > 6 else 1 - smooth(e, 13., 30.)))[..., None]; al = 1 - np.exp(-tau); x = x * (1 - al * .92) + col * (np.exp(-1.5 * tau) * .9 + body) * al
    if disc: x = x + E(disc * (1 - smooth(th, .36, .56)), (1., .80, .46))
    x = np.where(e[..., None] < 0, x * np.array([.42, .36, .33]) * np.clip(1 + e[..., None] / 40, .35, 1), x); return (x * SKY_GAIN).astype(np.float32)
SKW = 2048
FILL = (.115, .135, .20)
@functools.lru_cache(None)
def sky_map():
    """2048x1024 equirect sky without the sun disc (what lights the scene and shows in reflections); FILL adds blue skylight overhead for the shadows."""
    H = SKW // 2; e, a = np.meshgrid(np.radians(90 - 180 * (np.arange(H) + .5) / H).astype(np.float32), ((np.arange(SKW) + .5) / SKW * 2 * np.pi).astype(np.float32), indexing='ij'); return sky_rgb(np.stack([np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)], -1), 2 * np.pi / SKW) + np.float32(FILL) * smooth(np.degrees(e), 28., 62.)[..., None].astype(np.float32)
def _sky_at(d):
    x = sky_map(); H, W = x.shape[:2]; u = (np.degrees(np.arctan2(d[..., 0], -d[..., 2])) % 360) / 360 * W - .5; v = (90 - np.degrees(np.arcsin(np.clip(d[..., 1], -1, 1)))) / 180 * H - .5; return _look(x, u, v, cv2.BORDER_WRAP)
def sky_env(scene, sun=1., radius=.42):
    """Environment light = sky + soft sun disc of irradiance SUN_E."""
    x = sky_map().copy(); H, W = x.shape[:2]; r0, r1 = int((90 - SUN_EL - 1) / 180 * H), int((90 - SUN_EL + 1) / 180 * H) + 1; e = np.radians(90 - 180 * (np.arange(r0, r1) + .5) / H)[:, None]; a = ((np.arange(W) + .5) / W * 2 * np.pi)[None]; c = np.sin(a) * np.cos(e) * SUN[0] + np.sin(e) * SUN[1] - np.cos(a) * np.cos(e) * SUN[2]
    m = c > np.cos(np.radians(radius)); sa = (np.broadcast_to(np.cos(e), m.shape)[m] * (np.pi / H) * (2 * np.pi / W)).sum(); x[r0:r1][m] += (SUN_E * sun / sa).astype(np.float32); return scene.env_array(x)

# ------------------------------------------------------------------ atmosphere
BETA, HSC = 3.0e-4, 260.                                                       # dust extinction at ground (1/m), scale height
BETA2, HSC2 = 4.6e-4, 42.                                                      # shallow evening haze lying between the blocks
@functools.lru_cache(None)
def _ring():
    """Horizon colour of the sky as a function of the angle to the sun (what infinitely distant haze must look like)."""
    x = sky_map(); H, W = x.shape[:2]; i = [int((90 - e) / 180 * H) for e in (3.2, 1.6)]; b = x[i[0]:i[1]].mean(0); az = (np.arange(W) + .5) / W * 360; da = np.abs((az - SUN_AZ + 180) % 360 - 180); th = np.linspace(0, 180, 181); return th, np.stack([[np.median(b[np.abs(da - q) < 1.5, c]) for q in th] for c in range(3)], 1)
@functools.lru_cache(None)
def _proxy():
    """Coarse occluder scene for the light shafts."""
    ms = []
    for sd, s, fr, w, d, h, *_ in ROW: ms.append(B(-w / 2, w / 2, 0, h, -d / 2, d / 2).tf(row_tf(sd, s, fr, d)))
    y = np.r_[np.linspace(0, KY0, 8), np.linspace(KY0, KH, 14)[1:]]
    for a, b in zip(y[:-1], y[1:]):
        m = (a + b) / 2; w, d, o = float(kW(m)), float(kD(m)) * .75, float(kO(m)) if KY0 < m < KYB else 0.
        ms += [B(o, w, a, b, -d, d).tf(TOWER_TF), B(-w, -o, a, b, -d, d).tf(TOWER_TF)]
    ms.append(B(-60, 60, 0, 17, -38, 38).tf(TOWER_TF)); return mi.load_dict({'type': 'scene', 'm': _mi_mesh('proxy', _arr(ms), M.get('satin_black'))})
def _vis(o, d, dist, W, H, n=20):
    """Fraction of sunlight reaching the haze along each view ray (H,W), jittered march with real shadow rays."""
    sc = _proxy(); r = np.random.default_rng(3); u = (np.arange(n)[None, None] + r.random((H, W, 1))) / n; L = np.minimum(dist, 2600.)[..., None]; q = L * u ** 1.6; w = 1.6 * u ** .6 * L; p = o + d[:, :, None] * q[..., None]; f = lambda a: mi.Float(np.ascontiguousarray(a, np.float32).ravel()); k = q.size
    occ = np.array(sc.ray_test(mi.Ray3f(mi.Point3f(f(p[..., 0]), f(p[..., 1]), f(p[..., 2])), mi.Vector3f(*[mi.Float(float(v)) + mi.Float(np.zeros(k, np.float32)) for v in SUN]))), bool).reshape(H, W, n); tw = w * np.exp(-BETA * q) * np.exp(-np.maximum(p[..., 1], 0) / HSC); return ((~occ) * tw).sum(-1) / tw.sum(-1)
def finish_fog(out, cam, density=None, shafts=.85, rgb=None, nd=0., t=None, glow=1., disc=38., courier=None):
    """Warm aerial perspective for a render() result (H,W,3 scene-linear). Height-dependent dust haze whose in-scatter colour matches the sky at the
    horizon and brightens towards the sun; sun visibility is marched against building proxies, giving real light shafts and shadow volumes.
    density: None = automatic (1 at street level, .7 above 80 m so aerials keep contrast).
    nd = strength of a soft graduated filter on the visible sky (photographic sky control; does not affect lighting or reflections).
    The visible sky is evaluated at full resolution here (the render only holds the 2048 px environment). t (seconds) adds the glare of traffic lamps,
    street lights and beacons at that time, tested against the depth buffer; glow scales it. courier = shot time of the delivery rider added by courier()."""
    x = np.asarray(out['rgb'] if rgb is None else rgb, np.float32); dep = np.asarray(out['depth'], np.float32); dep = dep[..., 0] if dep.ndim == 3 else dep; H, W = dep.shape; d = cam.rays(W, H); o = np.asarray(cam.pos, float); density = 1 - .3 * float(smooth(o[1], 10., 80.)) if density is None else density
    cov = np.clip(np.linalg.norm(np.asarray(out['nrm'], np.float32), axis=-1), 0, 1); cov = np.where(dep <= 0, 0, np.where(cv2.erode((dep > 0).astype(np.uint8), np.ones((3, 3))) > 0, 1, np.maximum(cov, .05))); lone = cv2.erode(dep, np.ones((3, 3))); edge = (cv2.dilate(dep, np.ones((3, 3))) > 3 * np.maximum(lone, 1)); D = np.where(cov > 0, dep / np.maximum(cov, .05), 0); D = np.where(edge & (cov < 1), np.minimum(D, cv2.dilate(dep, np.ones((5, 5)))), D)
    dy = np.where(np.abs(d[..., 1]) < 1e-5, 1e-5, d[..., 1]); od = lambda L: density * sum(b * np.exp(-max(o[1], 0) / h) * np.clip((1 - np.exp(-np.clip(L * dy / h, -30, 30))) / dy * h, 0, None) for b, h in ((BETA, HSC), (BETA2, HSC2))); tr = np.exp(-od(D))[..., None]
    th, ring = _ring(); a = np.degrees(np.arccos(np.clip(d @ SUN, -1, 1))); J = np.stack([np.interp(a, th, ring[:, c]) for c in range(3)], -1); amb = ring[100:].mean(0) * np.array([.58, .74, 1.12])                # air in shadow only scatters the blue dome
    if shafts > 0:
        w, h = max(48, W // 5), max(48, H // 5); dl = cv2.resize(np.where(D > 0, D, 2600.).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA); v = _vis(o, cam.rays(w, h), dl, w, h).astype(np.float32); v = cv2.resize(cv2.GaussianBlur(v, (0, 0), .9), (W, H), interpolation=cv2.INTER_CUBIC); v = np.clip(1 - shafts + shafts * v, 0, 1)[..., None]
        J = np.minimum(J, amb) + np.maximum(J - amb, 0) * v * .7
    pix = 36. / cam.focal / max(H, W); q = cov < 1; q[0, 0] = True; dd = d[q][None]; hi = sky_rgb(dd, pix, disc); x = x.copy(); x[q] = np.where(cov[q][:, None] <= 0, hi[0], np.maximum(np.minimum(x[q], 6.) + (1 - cov[q])[:, None] * np.minimum(hi - _sky_at(dd), 4.)[0], 0))
    lo = 1 - smooth(np.degrees(np.arcsin(np.clip(d[..., 1], -1, 1))), .1, 2.2)[..., None]; hz = np.stack([np.interp(a, th, ring[:, c]) for c in range(3)], -1); x = np.where((cov <= 0)[..., None], x * (1 - lo) + hz * lo, x)      # nothing below the horizon but haze
    el = np.degrees(np.arcsin(np.clip(d[..., 1], -1, 1))); x = x * (1 - (1 - cov) * nd * smooth(el, 3., 34.))[..., None] ** np.array([1.12, 1., .86], np.float32)
    f = x * tr + J * (1 - tr); f = f + (hz - f) * smooth(D, 3500., 15000.)[..., None]; k = (cv2.dilate(D.astype(np.float32), np.ones((3, 3))) > 12000) & ((D <= 0) | (D > 3500)); f[k] = hz[k]; x[k] = hz[k]; c = cov[..., None]; f = (f * c + x * (1 - c)).astype(np.float32)
    return f if t is None else f + glow * _glare(cam, t, np.where(cov > 0, D, 1e9), density, np.asarray(out['alb'], np.float32), f, courier)
def _side_traffic(t):
    """Lamps of cars on the avenues of the low-rise grid (too far away to need bodies): positions, facing, is-tail."""
    r = rng('avenue'); P, F, K = [], [], []
    for v in range(-6, 7):
        gx = 3 * v * BW + 16 * v + 30 - BW / 2 - 8
        for sg in (-1, 1): n = 26; z = -1700 + (r.uniform(0, 2300, n) + sg * r.uniform(9, 15, n) * t) % 2300; x = np.full(n, gx + sg * 3.2); P += [np.stack([x + o, 0 * z + .75, z], 1) for o in (-.65, .65)] * 2; F += [np.tile([0, 0, float(sg)], (n, 1))] * 2 + [np.tile([0, 0, -float(sg)], (n, 1))] * 2; K += [np.zeros(n)] * 2 + [np.ones(n)] * 2
    P, F, K = np.concatenate(P), np.concatenate(F), np.concatenate(K); ok = np.abs(P[:, 0] - np.interp(P[:, 2], _road()[1][::-1, 1], _road()[1][::-1, 0])) > 86; return P[ok], F[ok], K[ok]
@functools.lru_cache(None)
def _lamps():
    """Static light points: street lamps along the boulevard, lamps of the avenues, red beacons."""
    A_ = [road_tf(l, q, 11.6)[:3, 3] for sg, q in lamp_spots() for l in ((sg * (KERB - 1.8), ) if sg else (2.85, -2.85))]
    gx = np.array([3 * v * BW + 16 * v + 30 - BW / 2 - 8 for v in range(-9, 10)]); X, Z = np.meshgrid(gx, np.arange(-2700, 500, 44.)); m = np.abs(X - np.interp(Z, _road()[1][::-1, 1], _road()[1][::-1, 0])) > 92; B_ = np.stack([X[m] + 7., 0 * X[m] + 9., Z[m]], 1); q = np.array([3 * v * BD + 18 * v - 60 - BD / 2 - 9 for v in range(-8, 3)]); X, Z = np.meshgrid(np.arange(-2400, 2400, 44.), q); m = np.abs(X - np.interp(Z, _road()[1][::-1, 1], _road()[1][::-1, 0])) > 92; B_ = np.r_[B_, np.stack([X[m], 0 * X[m] + 9., Z[m] + 7.], 1)]
    B_ = B_[np.hypot(B_[:, 0] - TOWER[0], B_[:, 2] - TOWER[2]) > 190]; C_ = [(TOWER_TF @ [x, KH + 1.6, 0, 1])[:3] for x in (-29.6, 29.6)]; return np.array(A_), B_, np.array(C_)
def _glare(cam, t, D, density, alb, img, courier=None):
    """Light points as film sees them: small cores of physically scaled energy (intensity / distance^2) with the size and direction of the real lamp, hidden by nearer geometry, plus the light they throw on the road."""
    H, W = D.shape; P, F, I, A_, Z = [], [], [], [], []; f_ = max(H, W) * cam.focal / 36.; wh, rd, so = np.array([1., .90, .74]), np.array([1., .055, .02]), np.array([1., .52, .17]); px = H / 1920
    def add(p, f, c, ax=(0., 0, 0), sz=.10): p = np.atleast_2d(p); [q.append(np.broadcast_to(v, p.shape)) for q, v in ((P, p), (F, f), (I, c), (A_, ax), (Z, sz))]      # position, facing (0: all round), intensity, long axis of the lamp x half length, half height
    cars = traffic(t); hr = np.random.default_rng(17).random((len(cars), 2)); hb = lambda i, kd, m: (np.array([.86, .95, 1.10]) if kd == 'sedan' else np.array([1.06, .80, .50]) if kd in ('hatch', 'pickup', 'van', 'bus') else wh) * (.45 + .85 * hr[i, 0]) * (.30 + .70 * float(smooth(np.linalg.norm(m[:3, 3] - cam.pos), 32., 105.)))      # no two lamps alike; close to the lens the modelled lamp does the work
    for i, (k, m, _) in enumerate(cars):
        kd = FLEET[k][0]; C = CAR[kd]; L = C['L'] / 2; hy, ty = _lamp_y(kd); x = C['W'] - .24
        for z, y, f, c, a in ((L - .05, hy, m[:3, 2], hb(i, kd, m) * .95, .15), (-L + .05, ty, -m[:3, 2], rd * (.45 + .7 * hr[i, 1]), .20)): add((np.array([[-x, y, z, 1], [x, y, z, 1]]) @ m.T)[:, :3], f, c, m[:3, 0] * a, .055)
    if courier is not None: m = courier_tf(courier); add((m @ [0, .94, .86, 1])[:3], m[:3, 2] / np.linalg.norm(m[:3, 2]), np.array([1., .96, .88]) * .75, m[:3, 0] * .1, .04); add((m @ [0, .9, -.8, 1])[:3], -m[:3, 2] / np.linalg.norm(m[:3, 2]), rd * 1.2, m[:3, 0] * .08, .03)
    p, f, tail = _side_traffic(t); add(p, f, np.where(tail[:, None] > 0, rd * 1.3, wh * 1.6)); a, b, c = _lamps(); add(a, 0., so * 1.15); add(b, 0., so * 2.4); add(c, 0., rd * 9.); P, F, I, A_, Z = (np.concatenate(v) for v in (P, F, I, A_, Z)); Z = Z[:, 0]
    pr = lambda q: (lambda v, z: (v @ cam.r / np.maximum(z, 1e-3) * f_ + W / 2 - .5, -(v @ cam.u) / np.maximum(z, 1e-3) * f_ + H / 2 - .5, z))(q - cam.pos, (q - cam.pos) @ cam.f); v = P - cam.pos; L = np.linalg.norm(v, axis=1); u, w, z = pr(P); u1, w1, _ = pr(P + A_); ok = (z > 4) & (L < 3200) & (u > -6) & (u < W + 5) & (w > -6) & (w < H + 5)
    cs = -(F * v).sum(1) / L; lobe = np.where(np.abs(F).sum(1) > 0, np.clip(cs * 2.5 + .1, 0, 1) * (.35 + .65 * np.clip(cs, 0, 1) ** 12), 1.); ix, iy = np.clip(np.round(u).astype(int), 1, W - 2), np.clip(np.round(w).astype(int), 1, H - 2); vis = np.mean([D[iy + b, ix + a] > L - 1.2 - .004 * L for a in (-1, 0, 1) for b in (-1, 0, 1)], 0); ok &= (vis > 0) & (lobe > 0)
    s0 = .50 + .28 * px; sv = np.hypot(s0, np.minimum(Z * f_ / L, 6 * px)); du, dw = np.clip(u1 - u, -9, 9), np.clip(w1 - w, -9, 9); h0 = max(cam.pos[1], 1.); od = density * L * (BETA * np.exp(-h0 / 2 / HSC) + BETA2 * HSC2 / h0 * (1 - np.exp(-h0 / HSC2))); al = np.hypot(du, dw); sl = np.hypot(sv, al * .6); E_ = I * (lobe * vis * np.exp(-od) * (f_ / np.maximum(L, 25.)) ** 2 * (np.maximum(L, 25.) / 160.) ** .35 / (2 * np.pi))[:, None]; o = np.zeros((H, W, 3)); sh = 1.6 + 2.6 * px      # sh: soft halo of the lens
    for i in np.flatnonzero(ok):
        n = int(np.ceil(max(3.2 * sl[i], 3 * sh))); x0, y0 = int(np.round(u[i])), int(np.round(w[i])); xa, xb, ya, yb = max(x0 - n, 0), min(x0 + n + 1, W), max(y0 - n, 0), min(y0 + n + 1, H)
        if xa >= xb or ya >= yb: continue
        X, Y = np.arange(xa, xb)[None] - u[i], np.arange(ya, yb)[:, None] - w[i]; ex, ey = (du[i] / al[i], dw[i] / al[i]) if al[i] > .05 else (1., 0.); p, q = X * ex + Y * ey, Y * ex - X * ey; o[ya:yb, xa:xb] += (np.exp(-.5 * (p / sl[i]) ** 2 - .5 * (q / sv[i]) ** 2) / (sl[i] * sv[i]) + .05 / sh ** 2 * np.exp(-np.hypot(X, Y) / sh))[..., None] * E_[i]
    # light thrown on the road: two dipped beams that widen ahead of the car, a short red glow behind it; multiplied by the surface colour
    b = np.array([2.2, 3.4, 4.8, 6.5, 8.6, 11., 14., 18., 23.]); a, b = np.meshgrid([-.62, .62], b); hd = np.clip((b - .8) / 3., 0, 1) * np.exp(-b / 10.) * 1.5; a2, b2 = np.meshgrid([-.6, 0, .6], [.7, 1.7, 3.]); rr = np.exp(-b2 / 2.); Q, J_, S_ = [], [], []
    for k, m, _ in cars:
        L = CAR[FLEET[k][0]]['L'] / 2; l = np.concatenate([np.stack([(a * (1 + b * .035)).ravel(), 0 * a.ravel() + .02, L + b.ravel()], 1), np.stack([a2.ravel(), 0 * a2.ravel() + .02, -L - b2.ravel()], 1)]); Q.append((np.c_[l, np.ones(len(l))] @ m.T)[:, :3]); J_.append(np.concatenate([hd.ravel()[:, None] * np.array([1., .80, .52]) * 5.4, rr.ravel()[:, None] * rd * 1.9])); S_.append(np.r_[.50 + .075 * b.ravel(), np.full(a2.size, .62)])
    if courier is not None:                                                    # his beam, and the glow of the yellow light strips on the asphalt around him
        m = courier_tf(courier); z = np.r_[2.2, 3.4, 5., 7., 9.5, 13., 0., -1., 1.]; l = np.stack([0 * z, 0 * z + .02, z, 0 * z + 1], 1); Q.append((l @ m.T)[:, :3]); J_.append(np.concatenate([np.outer(np.exp(-z[:6] / 9.) * np.clip((z[:6] - .8) / 3., 0, 1), [1., .84, .56]) * 13., np.outer([8., 6.5, 6.5], [1., .68, .06])])); S_.append(np.r_[.5 + .09 * z[:6], .8, .8, .7])
    Q, J_, S_ = np.concatenate(Q), np.concatenate(J_), np.concatenate(S_); L = np.linalg.norm(Q - cam.pos, axis=1); u, w, z = pr(Q); ok = (z > 6) & (L < 900) & (u > -20) & (u < W + 20) & (w > -20) & (w < H + 20); ix, iy = np.clip(np.round(u).astype(int), 0, W - 1), np.clip(np.round(w).astype(int), 0, H - 1); ok &= D[iy, ix] > L - 1.5 - .006 * L; e = np.zeros((H, W, 3)); fall = np.exp(-density * L * 4e-4) * (1 - .6 * smooth(L, 260., 700.)) * (.22 + .78 * float(smooth(cam.pos[1], 3., 25.)))
    for i in np.flatnonzero(ok):                                               # footprint: foreshortened along the view direction
        sx = max(S_[i] * f_ / L[i], .5); sy = max(sx * np.clip(cam.pos[1] / L[i] * 2.2, .12, 1.2), .5); nx, ny = int(2.6 * sx) + 1, int(2.6 * sy) + 1; x0, y0 = int(u[i]), int(w[i]); xa, xb, ya, yb = max(x0 - nx, 0), min(x0 + nx + 1, W), max(y0 - ny, 0), min(y0 + ny + 1, H)
        if xa < xb and ya < yb: e[ya:yb, xa:xb] += (np.exp(-((np.arange(ya, yb) - w[i]) / sy) ** 2 / 2)[:, None] * np.exp(-((np.arange(xa, xb) - u[i]) / sx) ** 2 / 2)[None])[..., None] * J_[i] * fall[i]
    e *= (.12 + .88 * np.exp(-img.max(-1, keepdims=True) / .11)); return (o + e * cv2.GaussianBlur(cv2.medianBlur(np.clip(alb, 0, .12), 5), (0, 0), .8 * px + .3)).astype(np.float32)
def motion_blur(img, out, cam_at, t, clock=None, cam_shutter=1 / 200., car_shutter=1 / 45., n=9, courier=None):
    """Streaks an HDR frame along the true screen motion of every pixel: the camera path cam_at(t) for the static world, plus the drive of each car (traffic clock `clock`, default t), found by testing the
    pixel's world position against the boxes of the cars. A 60 fps shutter leaves distant cars frozen, so theirs may stay open longer than the camera's."""
    d = np.asarray(out['depth'], np.float32); H, W = d.shape; c = cam_at(t); a, b = cam_at(t - cam_shutter / 2), cam_at(t + cam_shutter / 2); R_ = c.rays(W, H); far = np.where(d <= 0, 1e5, d); P = np.asarray(c.pos, np.float32) + R_.astype(np.float32) * far[..., None]; f = lambda m: max(H, W) * m.focal / 36.
    def pr(m, p): q = p - m.pos; z = np.maximum(q @ m.f, 1e-2); return np.stack([q @ m.r / z * f(m), -(q @ m.u) / z * f(m)], -1)
    v = (pr(b, P) - pr(a, P)).astype(np.float32); w = np.zeros((H, W, 2), np.float32)
    rows = [(CAR[FLEET[k][0]], m, m0, m1) for (k, m, _), (_, m0, _), (_, m1, _) in zip(*(traffic((t if clock is None else clock) + s) for s in (0., -car_shutter / 2, car_shutter / 2)))]; rows += [] if courier is None else [(COURIER, *(courier_tf(courier + s) for s in (0., -car_shutter / 2, car_shutter / 2)))]
    for C, m, m0, m1 in rows:
        h = np.array([C['W'] + .15, 0, C['L'] / 2 + .25]); top = max(y for _, y in C['top']) + .1; q = np.array([[sx * h[0], y, sz * h[2], 1] for sx in (-1, 1) for y in (0, top) for sz in (-1, 1)]) @ m.T; r = q[:, :3] - c.pos; z = r @ c.f
        if z.min() < 3 or z.min() > 900 or np.abs(m1[:3, 3] - m0[:3, 3]).max() > 5: continue
        s = pr(c, q[:, :3]) + [W / 2 - .5, H / 2 - .5]; x0, y0 = np.floor(s.min(0)).astype(int) - 1; x1, y1 = np.ceil(s.max(0)).astype(int) + 2; x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if x0 >= x1 or y0 >= y1: continue
        l = (P[y0:y1, x0:x1] - m[:3, 3]) @ m[:3, :3]; k_ = (np.abs(l[..., 0]) < h[0]) & (np.abs(l[..., 2]) < h[2]) & (l[..., 1] > .08) & (l[..., 1] < top + .1); g_ = (pr(c, m1[:3, 3][None] + [0, .7, 0]) - pr(c, m0[:3, 3][None] + [0, .7, 0]))[0]; w[y0:y1, x0:x1][k_] = g_
    k = cv2.dilate((np.abs(w).sum(-1) > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; w = np.where(k[..., None], cv2.dilate(np.maximum(w, 0), np.ones((3, 3))) - cv2.dilate(np.maximum(-w, 0), np.ones((3, 3))), 0); v = v + w      # one pixel beyond the outline, so the edge smears too
    Y_, X_ = np.mgrid[:H, :W].astype(np.float32); acc = np.zeros_like(img); L = np.asarray(img, np.float32)
    for u in (np.arange(n) + .5) / n - .5: acc += cv2.remap(L, X_ + v[..., 0] * np.float32(u), Y_ + v[..., 1] * np.float32(u), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return acc / n

# ------------------------------------------------------------------ low-memory rendering
class _Strip(Camera):
    """Horizontal strip of a frame as its own small film: only the principal point differs, so every strip reuses one compiled kernel."""
    def __init__(s, cam, i, n): s.__dict__.update(cam.__dict__); s.i, s.n = i, n
    def dict(s, W, H): d = Camera.dict(s, W, H); h = H // s.n; d['film']['height'] = h; d.update(fov=float(2 * np.degrees(np.arctan(18. / s.focal * W / max(W, H)))), fov_axis='x', principal_point_offset_y=float(((s.i + .5) * h - H / 2) / h)); return d
def shoot(scene, cam, W, H, spp, depth=6, seed=0, volpath=False, clamp=40., batch=2.1e6, free=False):
    """render() with a small wavefront: strips of the frame, a few samples per pass. Same result dict, 0.5-1 GB less peak memory. scene: Scene or built mi scene.
    free=True also releases the BVH before denoising (a Scene passed in is emptied and cannot be reused). Falls back to full-frame passes with depth of field."""
    from ..rendering import render as Rr; from ..rendering.oidn import denoise; import time; t0 = time.time(); ms = scene.build() if isinstance(scene, Rr.Scene) else scene
    if free and isinstance(scene, Rr.Scene): scene.extra.clear(); scene.items.clear()
    n = 1 if cam.fstop else next(k for k in range(max(1, int(np.ceil(W * H / batch))), H + 1) if H % k == 0); c = min(max(1, int(batch * n // (W * H))), spp); p = int(np.ceil(spp / c)); o = [None] * n; _trim()
    for k in range(p):
        for i in range(n):
            q = Rr.render(ms, cam if n == 1 else _Strip(cam, i, n), W, H, c, depth, volpath, seed * 97 + k * 31 + i, False, clamp, k + i == 0); q = {a: q[a] / p for a in ('raw', 'alb', 'nrm', 'depth')}; o[i] = q if o[i] is None else {a: o[i][a] + q[a] for a in q}
        if k % 8 == 0: _trim()
    o = {a: np.concatenate([q[a] for q in o]) for a in ('raw', 'alb', 'nrm', 'depth')}
    if free: del ms, scene; _trim()
    o['rgb'] = denoise(o['raw'], o['alb'], o['nrm']); print(f'shoot {W}x{H} {c * p}spp, {n} strips x {p} passes {time.time() - t0:.1f}s', flush=True); return o

# ------------------------------------------------------------------ cameras
def hero_cam(fstop=None, focal=25., pos=(1.6, .7, 4.5), look=(-.25, 2.35, -12.)): return Camera(pos, look, focal, fstop=fstop, focus=(0, .7, 0))
def aerial_cam(k=0): return Camera(*[((34, 168, 215), (-2, 112, -452), 27), ((-300, 390, 330), (40, 60, -380), 24), ((14, 84, 60), (2, 120, -452), 25)][k])
