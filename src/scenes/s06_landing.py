"""Scene 6 (28-33 s): the ship lands on the hexagonal pad in front of the colony.  t = 0 descent, TD touch-down, then the legs settle and the dust thins out.
plate() = path-traced solids in the shared Mars dusk (mars.LOOK_DUSK ...), fx() = plumes, simulated dust, grit and sparks over it, landing() = both plus the film grade."""
import functools, os, numpy as np
from ..core import geo as g
from ..core.timeline import smooth, smoother, lerp, rng
A = np.array
# ================================================================== motion
TD = 1.75                                                                         # s, rear legs touch the slabs
VIEW = 20.5; YAW = VIEW + 232.; HANG = -.060                                      # view azimuth of the camera, heading of the ship; legs hang extended in flight (strut < 0)
def height(t):
    """Hull height above its standing pose (m): braking descent, then the suspension takes the load."""
    u = max(TD - t, 0.); return .44 * u + .60 * u * u if t < TD else 0.
def strut(t):
    """Leg compression (m): extended in the air, squeezed at touch-down, one damped rebound."""
    a = max(t - TD, 0.); return HANG * np.exp(-a * 4.) + .125 * np.exp(-a * 2.9) * np.sin(min(a * 5.4, 40)) * (a > 0) + .018 * smooth(a, 0, .5)
def throttle(t): return .84 + .10 * smooth(t, .6, TD) - .94 * smooth(t, TD + .05, TD + .55)
def craft(t):
    """World matrix of the ship (rest frame, before hero.lift)."""
    u = max(TD - t, 0.); a = max(t - TD, 0.); pitch = 2.2 + 4. * smooth(u, 0, 1.5) if t < TD else 2.2 * np.exp(-a * 7.) * np.cos(a * 9.); roll = 1.6 * np.sin(1.3 * t + .4) * smooth(u, 0, .8)
    y = height(t) - strut(t) + .33 * np.sin(np.radians(pitch)); drift = A([.10, 0, .22]) * u ** 1.5      # rear legs reach the ground first
    return g.T(*drift) @ g.T(0, y, 0) @ g.R('y', YAW) @ g.R('x', -pitch) @ g.R('z', roll)
AHEAD = A([np.sin(np.radians(VIEW)), 0, np.cos(np.radians(VIEW))]); RIGHT = A([-AHEAD[2], 0, AHEAD[0]])         # ground axes of the view
def cam(t):
    from ..rendering.render import Camera
    k = smooth(t, -.5, 3.); q = 1 - smoother(t, -.6, 2.3); e = smoother(t, 1., 2.8); return Camera(-AHEAD * (7.22 - .15 * k + .22 * e) + RIGHT * -.14 + [0, .47 + .02 * k, 0], RIGHT * (-.225 + .04 * e) + A([0, 1.00 + .42 * q, 0]), 39., fstop=11., focus=6.4)          # the lens follows the descent, but slower than the ship, and gives way a little (e) while the legs take the weight, so the nose keeps its air at the right edge
# ================================================================== landing pad seen from 0.4 m: chipped slabs, anchors, sand, painted ring
RING, FLUSH = 4.45, 3.62                                                          # radius of the yellow ring (as painted in mars.py) and of the flush lights
PV = 'v8'                                                                         # version of the cached pad pieces
def _baked(name, fn):
    from ..environments import mars
    p = f'{mars.CACHE}/landing_{name}_{PV}.npz'; os.makedirs(mars.CACHE, exist_ok=True)
    if not os.path.exists(p): q = f'{p[:-4]}.{os.getpid()}.tmp.npz'; np.savez(q, **fn()); os.replace(q, p)
    z = np.load(p); return {k: z[k] for k in z.files}
def _aggregate(n=2048, s=300):
    """Tileable exposed-aggregate concrete: patches from the insides of scanned paving blocks, laid over each other with narrow ragged seams. n px = 1.25 m. -> luminance, normal xy (uint8)"""
    import cv2; from ..environments.mars import A as DIR
    f = lambda k: cv2.imread(f'{DIR}/textures/concrete_pavement/concrete_pavement_{k}_2k.jpg').astype(np.float32)[..., ::-1] / 255; c = f('diff') ** 2.2 @ np.float32([.3, .5, .2]); src = np.dstack([c / cv2.GaussianBlur(c, (0, 0), 90), f('nor_gl')[..., :2]]); r = rng('aggregate'); o = np.zeros((n, n, 3), np.float32); o[:] = [1, .5, .5]; y, x = np.mgrid[:s, :s] / (s - 1) * 2 - 1; m = 13; c = [(i * n / m, j * n / m) for i in range(m) for j in range(m)] * 2; r.shuffle(c)
    for i, j in c:
        row = r.integers(6); x0 = int(2048 / 3 * r.integers(2) + (341 if row % 2 == 0 else 0) + r.integers(18, 2048 // 3 - s - 18)); y0 = int(341.3 * row + r.integers(16, 341 - s - 14)); a = np.clip((1 - np.hypot(x, y) + .22 * g.fbm(np.c_[x.ravel() * 3, y.ravel() * 3 + 50 * r.random(), 0 * x.ravel()], 1., 4, seed=5).reshape(s, s)) / .07, 0, 1)[..., None]; Y = (np.arange(s) + int(i + r.integers(-40, 40))) % n; X = (np.arange(s) + int(j + r.integers(-40, 40))) % n; q = np.ix_(Y, X); o[q] = o[q] * (1 - a) + src[y0:y0 + s, x0:x0 + s] * a
    return dict(a=np.clip(o * [110, 255, 255], 0, 255).astype(np.uint8))
@functools.lru_cache(None)
def _maps():
    from ..environments import mars; from ..rendering.materials import srgb
    import cv2; a = _baked('aggregate', _aggregate)['a'].astype(np.float32) / [110, 255, 255]; L = lambda n, s: (lambda q: q / q.mean())(srgb(mars._img(n, 'diff', s)) @ np.array([.3, .5, .2])); w = L('concrete_floor_painted', 1024); w = np.argsort(np.argsort(cv2.GaussianBlur(w.astype(np.float32), (0, 0), .7).ravel())).reshape(w.shape) / w.size
    return dict(mars._tx(), agg=mars._t2(a[..., 0]), aggn=mars._t2(a[..., 1:]), brush=mars._t2(L('brushed_concrete', 1024)), wear=mars._t2(w), grime=mars._t2(_baked('grime', _grime)['a'].astype(np.float32) / 255), sc=mars._t2(L('red_sand', 2048)), sn=mars._t2(mars._img('red_sand', 'nor_gl', 2048)[..., :2]), gn=mars._t2(mars._img('sandy_gravel', 'nor_gl', 2048)[..., :2]))
def _slab(p):
    """Slab under a hit: distance to the joint, random 0..1, centre x z."""
    from ..environments.mars import HEX as a; from drjit import floor, round, abs, maximum, select, sin
    b, best = float(a * np.sqrt(3) / 2), None
    for o in (0., 1.):
        j = floor(p.z / b) + o; sh = .5 * abs(j - 2 * floor(j / 2)); cx = a * (round(p.x / a - sh) + sh); cz = j * b; dx, dz = abs(p.x - cx), abs(p.z - cz); q = (maximum(dx, .5 * dx + .8660254 * dz), cx, cz)
        best = q if best is None else tuple(select(q[0] < best[0], u, v) for u, v in zip(q, best))
    d, cx, cz = best; h = sin(cx * 12.9898 + cz * 78.233) * 43758.5453; return a / 2 - d, h - floor(h), cx, cz
def _sand():
    """bsdf dict of fine wind-blown sand, world mapped."""
    from ..environments import mars; import mitsuba as mi, drjit as dr
    _maps(); C = [float(v) for v in mars.DUST * .86]
    def col(si, ac=True): T = _maps(); p = si.p; s = T['sc'].eval(mars._rot(p, .3, .93), ac)[0]; n = T['noise'].eval(mars._rot(p, 1.2, .41), ac)[0]; m = T['noise'].eval(mars._rot(p, .4, 2.6), ac)[0]; return mi.Color3f(*C) * mi.Color3f(1., .955, .91) * dr.clip(dr.power(dr.maximum(s, .05), 1.25) * (1 + .06 * n + .09 * m), .35, 1.7)
    def nor(si, ac=True): T = _maps(); p = si.p; a = T['sn'].eval(mi.Point2f(p.x, p.z) / .93, ac); b = T['gn'].eval(mi.Point2f(p.x, p.z) / .62, ac); o = [.5 + (a[i] - .5) * .42 + (b[i] - .5) * .75 for i in (0, 1)]; return mi.Color3f(o[0], o[1], 1.)
    return {'type': 'twosided', 'bsdf': {'type': 'normalmap', 'normalmap': mars._fn('ls_n', nor), 'bsdf': {'type': 'principled', 'base_color': mars._fn('ls_c', col), 'roughness': .95, 'specular': .2}}}
@functools.lru_cache(None)
def _padmat():
    """Dark sintered aggregate, soot and blast streaks from the engines, chipped markings, dust that lies in the pores and along the joints."""
    from ..environments import mars; from ..rendering.materials import Mat, srgb; import mitsuba as mi, drjit as dr
    _maps(); ex = lambda x: mi.Color3f(*[float(v) for v in x]); S = mars._smr; BASE, WHITE, YELLOW = srgb('#634B3C'), (.56, .535, .48), (.55, .300, .018); P = lambda p, s: mi.Point2f(p.x, p.z) / s; dirt = lambda p, ac: _maps()['grime'].eval(mi.Point2f((p.z - float(LENS[2])) / 17.6 + .5, (p.x - float(LENS[0])) / 17.6 + .5), ac)[0] * dr.select(dr.maximum(dr.abs(p.x - float(LENS[0])), dr.abs(p.z - float(LENS[2]))) < 8.7, 1., 0.)
    def loc(p): e, h, cx, cz = _slab(p); a = dr.floor(h * 6) * 1.0471976 + .35; c, s = dr.cos(a), dr.sin(a); x, z = p.x - cx, p.z - cz; return e, h, mi.Point2f(x * c + z * s, z * c - x * s), c, s
    def rays(p, T, ac): th = dr.atan2(p.x, p.z); r = dr.sqrt(p.x * p.x + p.z * p.z); return r, T['noise'].eval(mi.Point2f(th * 1.27324, r * .030 + .2), ac)[0], T['noise'].eval(mi.Point2f(th * 3.81972 + .3, r * .055), ac)[0]          # thin streaks away from the touch-down point (whole turns fit the tile)
    def col(si, ac=True):
        T = _maps(); p = si.p; e, h, q, _, _ = loc(p); g_ = T['agg'].eval(q / 1.25 + h * 7.3, ac)[0]; b = T['brush'].eval(q / 2.3 + h * 3.1, ac)[0]; n, n2, n4 = (T['noise'].eval(P(p, s), ac)[0] for s in (3.7, .61, .083)); w = T['wear'].eval(mars._rot(p, .7, 1.45), ac)[0]; r, s1, s2 = rays(p, T, ac)
        c = ex(BASE * 1.5) * dr.power(dr.maximum(g_, .05), 1.7) * dr.power(dr.maximum(b, .1), .75) * (.72 + .46 * h) * dr.clip(1 + .05 * n4 + .07 * n2, .7, 1.3); k = T['crack'].eval(mars._rot(p, 1.9, 1.35), ac)[0]; c *= 1 - .62 * S(.72, .45, k) * S(-.1, .9, n + .5 * n2) - .40 * S(.75, 1.7, n2 + .35 * n4) * (.6 + .4 * h); band = lambda x, w: S(w + .007, w - .007, dr.abs(x)); lane = band(p.x, .10) * dr.select((r > 9.1) & (p.z > 0) & (p.z - 1.6 * dr.floor(p.z / 1.6) < .95), 1., 0.)
        a8 = dr.atan2(p.x, p.z) * 4 / np.pi; a8 = (a8 - .5 - dr.round(a8 - .5)) * np.pi / 4 * r; keep = S(.25, .36, w + .07 * n2 + .05 * n + .05 * n4) * S(.012, .030, e + .006 * n4); rel = dr.clip(.45 + .55 * g_, .5, 1.25); film = lambda c, k, x: c + (ex(x) * rel - c) * k * keep * (.80 + .20 * S(.3, .8, g_))
        c = film(c, dr.maximum(dr.maximum(band(r - 8.55, .27), lane), band(a8, .11) * band(r - 7.35, .55)), WHITE); c = film(c, band(r - RING, .24), YELLOW); s = .84 * dr.exp(-r * r / (6.5 + 2.4 * n + n2)) + .50 * S(.1, 1.7, s1 + .5 * s2) * dr.exp(-r * r / 40.) + .70 * dirt(p, ac); return c + (ex((.036, .029, .024)) - c) * dr.clip(s, 0, .88)
    def nor(si, ac=True): T = _maps(); e, h, q, c, s = loc(si.p); a = T['aggn'].eval(q / 1.25 + h * 7.3, ac); x, y = (a[0] - .5) * .85, (a[1] - .5) * .85; return mi.Color3f(.5 + x * c + y * s, .5 - x * s + y * c, 1.)
    def dust(si, ac=True):
        T = _maps(); p = si.p; e, h, q, _, _ = loc(p); g_ = T['agg'].eval(q / 1.25 + h * 7.3, ac)[0]; n, n2, n3 = (T['noise'].eval(P(p, s), ac)[0] for s in (7.3, 1.3, .23)); r, s1, s2 = rays(p, T, ac); q = .20 + .15 * n + .11 * n2 + .07 * n3 + .05 * T['noise'].eval(P(p, .083), ac)[0] + .50 * dr.exp(-dr.maximum(e, 0) / .040) + .20 * dr.exp(-dr.maximum(e, 0) / .17) + .30 * S(8.8, 11.1, r) - .30 * dr.exp(-r * r / 14.) - .18 * s2 * S(1., 3., r) + .55 * (1 - g_) + .12 * (h - .5); d = dirt(p, ac); q += 1.5 * d * (1 - d); return dr.clip(.10 * q + .92 * S(.12, .62, q), .02, .97) * (1 - .55 * S(.55, .95, d))          # sand caught round the anchors, bare greasy steel and soot right at them
    rough = lambda si, ac=True: dr.clip(.84 + .08 * _maps()['noise'].eval(P(si.p, 1.9), ac)[0], .5, .97)
    return Mat(raw={'type': 'blendbsdf', 'weight': mars._fn('lp_d', dust), 'bsdf_0': {'type': 'twosided', 'bsdf': {'type': 'normalmap', 'normalmap': mars._fn('lp_n', nor), 'bsdf': {'type': 'principled', 'base_color': mars._fn('lp_c', col), 'roughness': mars._fn('lp_r', rough), 'specular': .16}}}, 'bsdf_1': _sand()})
def _wuv(V): return V[:, [0, 2]] + .013 * V[:, 1:2] + V[:, 1:2] * [.7, .7]           # world mapping with a shear, so that slab sides keep a tangent
def _slabs(near=8.5):
    """All slabs of mars._hexes(); those near the lens get a dense outline whose arris is chipped."""
    from ..environments import mars
    c = -AHEAD * 5.2; o = []; R0 = mars.HEX / np.sqrt(3) - .011; hexo = lambda R: R * A([[np.cos(a), np.sin(a)] for a in np.radians(np.arange(6) * 60 + 30)]); far = g.extrude(hexo(R0), .14, .010, 2).rot('x', 90).move(y=-.07)
    k = 96; H = hexo(R0); P = np.concatenate([H[i] + (H[(i + 1) % 6] - H[i]) * (np.arange(k) / k)[:, None] for i in range(6)]); ca = np.linalg.norm(P, axis=1); P = P * np.minimum(1, (R0 - .006) / ca)[:, None]; nrm = g.norm(P); prof = [(0, -.14), (0, -.020), (.0012, -.009), (.004, -.0034), (.0085, -.0008), (.014, 0.)]
    for x, z, y, tx, tz in mars._hexes():
        if np.hypot(x - c[0], z - c[2]) > near: V = far.V; F = far.F
        else:
            W = P + [x, z]; q = g.fbm(np.c_[W, 0 * W[:, :1]] * 9., 1., 3, seed=71) + .55 * g.fbm(np.c_[W, 0 * W[:, :1]] * 38., 1., 3, seed=72); chip = np.clip((q - .20) * .075, 0, .024)[:, None]; rings = [np.c_[P - nrm * (i + chip * f), np.full(len(P), d) - chip[:, 0] * h] for (i, d), f, h in zip(prof, (0, 0, .25, .6, .9, 1.), (0, 1.2, 1.0, .55, .2, 0.))] + [np.c_[(P - nrm * (.014 + chip)) * f, np.zeros(len(P))] for f in (.9, .5, 1e-4)]
            m = g.loft(np.stack(rings)[:, :, [0, 2, 1]], caps=False); V, F = m.V, m.F
        V = V.copy(); V[:, 1] += V[:, 0] * tx + V[:, 2] * tz + y; V += [x, 0, z]; o.append(g.orient(g.Mesh(V, F)).smooth(40))
    m = g.join(o); up = np.sign((m.N[:, 1] * (m.V[:, 1] > -.004)).sum()); return dict(V=m.V.astype(np.float32), F=(m.F if up > 0 else m.F[:, ::-1]).astype(np.int32), N=(m.N * up).astype(np.float32))
def _top(x, z):
    """Height of the slab under (x, z) without the joints, and the distance to the joint."""
    from ..environments import mars; from scipy.spatial import cKDTree
    H = mars._hexes(); q = np.c_[x.ravel(), z.ravel()]; i = cKDTree(H[:, :2]).query(q)[1]; v = q - H[i, :2]; e = mars.HEX / 2 - np.maximum(np.abs(v[:, 0]), np.abs(v[:, 0]) * .5 + np.abs(v[:, 1]) * .8660254); return (H[i, 2] + v[:, 0] * H[i, 3] + v[:, 1] * H[i, 4]).reshape(x.shape), e.reshape(x.shape)
def _drift(x, z):
    """World y of the loose sand: it fills the joints and trails away from the touch-down point in thin tongues. Below the slab surface where there is none."""
    top, e = _top(x, z); r = np.hypot(x, z) + 1e-6; th = np.arctan2(x, z); f = lambda P, o, s: g.fbm(np.stack(P, -1).reshape(-1, 3), 1., o, seed=s).reshape(x.shape); t = f((np.sin(th) * 9, np.cos(th) * 9, r * .55), 5, 81); b = f((x * 1.1, z * 1.1, 0 * x), 4, 82); d = 1.05 * t + .75 * b + .42 * np.exp(-np.maximum(e, 0) / .055) - .44; d = d + .16 * f((x * 34, z * 34, 0 * x), 3, 85) * smooth(d, -.25, -.02) * smooth(d, .45, .1); h = .0115 * smooth(d, 0., .85) + .0014 * np.sin((r + .05 * b) * 2 * np.pi / .052 + 5 * t) * smooth(d, .12, .5) + .0009 * f((x * 24, z * 24, 0 * x), 3, 83) * smooth(d, -.05, .2)
    j = smooth(e, .024, .004); return top + np.where(d > 0, h, d * .010) - .0008 - j * (.0085 + .0065 * f((x * 2.3, z * 2.3, 0 * x), 3, 84) - .5 * h)
LENS = -AHEAD * 7.15                                                              # the sand mesh and the grit are laid out once for the whole shot
def _drifts(nt=600, nr=760):
    az = np.radians(VIEW) + np.linspace(-1, 1, nt) * np.radians(21.5); r = np.geomspace(.80, 6.2, nr); T, R = np.meshgrid(az, r, indexing='ij'); X, Z = LENS[0] + np.sin(T) * R, LENS[2] + np.cos(T) * R; Y = _drift(X, Z); P = np.stack([X, Y, Z], -1); N = g.norm(np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))); N *= np.sign(N[..., 1:2]); i, j = np.meshgrid(np.arange(nt - 1), np.arange(nr - 1), indexing='ij'); a = (i * nr + j).ravel(); F = np.r_[np.c_[a, a + 1, a + nr + 1], np.c_[a, a + nr + 1, a + nr]]; low = (Y - _top(X, Z)[0]).ravel() < -.0045; e = _top(X, Z)[1].ravel(); k = ~(low & (e > .03))[F].all(1); F = F[k]          # cells buried in the slab are dropped
    c = np.cross(P.reshape(-1, 3)[F[:1, 1]] - P.reshape(-1, 3)[F[:1, 0]], P.reshape(-1, 3)[F[:1, 2]] - P.reshape(-1, 3)[F[:1, 0]])[0, 1]; return dict(V=P.reshape(-1, 3).astype(np.float32), F=(F if c > 0 else F[:, ::-1]).astype(np.int32), N=N.reshape(-1, 3).astype(np.float32))
def _grit(n=5200):
    """Broken rock and slab crumbs, 3 to 26 mm, caught by the drifts and the joints near the lens."""
    from ..environments import mars
    r = rng('landing_grit'); a = np.radians(VIEW) + r.uniform(-1, 1, n * 3) * np.radians(21); q = .95 * (6.6 / .95) ** r.uniform(size=n * 3); x, z = LENS[0] + np.sin(a) * q, LENS[2] + np.cos(a) * q; y = _drift(x, z); top, e = _top(x, z); d = (y - top) / .010 + .9 * np.exp(-np.maximum(e, 0) / .04) + .8 * g.fbm(np.c_[x, z] * 1.7, 1., 3, seed=91); k = np.flatnonzero(r.uniform(size=n * 3) < .06 + .8 * smooth(d, .1, 1.3))[:n]; x, z, y, q = x[k], z[k], np.maximum(y, top)[k], q[k]; n = len(k); s = .0028 * (1 - r.uniform(size=n) * (1 - (2.8 / 26.) ** 1.9)) ** (-1 / 1.9); o = {}
    for i in (0, 2, 4):
        ms = []
        for j in np.flatnonzero(np.arange(n) % 3 == i // 2):
            m = mars._rocklib()[i][3 if s[j] / q[j] < .006 else 2]; M_ = g.T(x[j], y[j] - .22 * s[j], z[j]) @ g.R('y', r.uniform(0, 360)) @ g.R('x', r.normal(0, 22)) @ g.R('z', r.normal(0, 22)) @ g.S(s[j]) @ np.diag([1, r.uniform(.7, 1.1), r.uniform(.7, 1.3), 1.]); ms.append(m.tf(M_))
        m = g.join(ms); o.update({f'V{i}': m.V.astype(np.float32), f'F{i}': m.F.astype(np.int32), f'N{i}': m.N.astype(np.float32), f'U{i}': m.UV.astype(np.float32)})
    return o
def _anchors(near=8.5):
    """Three countersunk hold-down bolts per slab: [4x4]."""
    from ..environments import mars
    o = []
    for x, z, y, tx, tz in mars._hexes():
        if np.hypot(*(A([x, z]) - LENS[[0, 2]])) < near:
            k = int(abs(np.sin(x * 12.99 + z * 78.2) * 9e3)) % 2
            for i in range(3): a = np.radians(60 * (2 * i + k) + 30); u, v = .452 * mars.HEX * np.cos(a), .452 * mars.HEX * np.sin(a); o.append(g.T(x + u, y + u * tx + v * tz, z + v) @ g.R('y', 37. * i + 360 * x))
    return o
@functools.lru_cache(None)
def flush():
    """Centres of the fifteen flush lights inside the ring, nudged off the joints."""
    o = []
    for i in range(15):
        a = np.radians(VIEW + 24 * i); p = FLUSH * A([np.sin(a), 0, np.cos(a)])
        for _ in range(60):
            e0 = _top(p[:1], p[2:])[1][0]
            if e0 > .16: break
            G_ = A([_top(p[:1] + h, p[2:] + k)[1][0] - e0 for h, k in ((.01, 0), (0, .01))]); G_ /= np.linalg.norm(G_) + 1e-9; p = p + .01 * A([G_[0], 0, G_[1]])
        o.append(p + [0, _top(p[:1], p[2:])[0][0], 0])
    return o
def _grime(n=1536, L=8.8):
    """Raster (row = x, column = z, centre = LENS) of soot, rust and dirt round every anchor."""
    from scipy.spatial import cKDTree
    q = np.linspace(-L, L, n); X, Z = np.meshgrid(q, q, indexing='ij'); P = A([M[[0, 2], 3] for M in _anchors()]) - LENS[[0, 2]]; d, i = cKDTree(P).query(np.c_[X.ravel(), Z.ravel()], distance_upper_bound=.30); n0 = g.fbm(np.c_[X.ravel(), Z.ravel()], 14., 3, seed=95); m = smooth(d * (1 + 1.1 * n0), .115, .026) + .45 * smooth(d * (1 + 1.6 * n0), .26, .05); return dict(a=np.clip(np.nan_to_num(m) * 200, 0, 255).reshape(n, n).astype(np.uint8))
AMBER = A([1., .46, .09])
def blink(t): return [.45 + .55 * np.exp(-((t * .9 - i / 15) % 1) * 5) for i in range(15)]
@functools.lru_cache(1)
def _pad_mi():
    """The parts of the pad that never change, ready for Mitsuba (kept between the frames of a sequence)."""
    from ..environments import mars; from ..rendering.materials import Mat; from ..rendering.render import to_mi
    M32 = lambda d, i='': mars._m32(d['V' + i], d['F' + i], d['N' + i], d['U' + i] if i else _wuv(d['V'])); d = _baked('grit', _grit); X = [g.T(*p) for p in flush()]; steel = mars.dusted(Mat(color=(.17, .115, .080), metal=.55, rough=.62, uv=.3), top=.50, low=.0, base=.14, scale=.12, sharp=1.1)
    bolts = g.scatter(g.join([g.lathe([(.0245, -.004), (.036, -.004), (.038, .0010), (.036, .0026), (.030, .0030), (.0245, .0012)], 28, closed=True), g.lathe([(0, .0085), (.0130, .0085), (.0150, .0070), (.0152, -.003), (0, -.003)], 6)]).smooth(35), [M @ g.S(.80) for M in _anchors()])
    rims = g.scatter(g.join([g.lathe([(.078, .004), (.084, .0125), (.100, .0135), (.128, .0045), (.131, -.004), (.078, -.004)], 72, closed=True), g.scatter(g.bolt(.0062, .0045), [g.R('y', 60 * k) @ g.T(.112, .0090, 0) for k in range(6)])]).smooth(35), X); hw = g.join([bolts, rims])
    return dict(pad_slabs=to_mi(M32(_baked('slabs', _slabs)), _padmat(), 'pad_slabs'), pad_sand=to_mi(M32(_baked('drifts', _drifts)), Mat(raw=_sand()), 'pad_sand'), pad_steel=to_mi(hw.boxuv(steel.uv) if steel.uv and hw.UV is None else hw, steel, 'pad_steel'), **{f'pad_grit{i}': to_mi(M32(d, str(i)), mars._rockmat(i), f'pad_grit{i}') for i in (0, 2, 4)})
def close_pad(S, t):
    """Landing pad for the low camera: replaces mars.pad()."""
    from ..environments import mars
    S.extra.update(_pad_mi()); m, k = mars.glows([(g.lathe([(.0775, .002), (.070, .009), (.045, .0125), (0, .0135)], 48).smooth(60).move(*p), AMBER * 2.2 * b) for p, b in zip(flush(), blink(t))]); S.add(m, k.copy(color=(.10, .045, .012), rough=.8, spec=.12))
def flush_lamps(t): return [(p + [0, .10, 0], None, 0., 0., AMBER * .55 * b, 1.5) for p, b in zip(flush(), blink(t))]          # their pools on the slabs, for mars.relight
# ================================================================== the shared Martian dusk; the sun stands a little nearer and higher than in the colony shot, so that this lens holds all of it, left of the ship
SUNPOS = (30.6, 13.4)                                                             # azimuth, elevation
def look():
    from ..environments import mars
    mars.set_look(**{**mars.LOOK_DUSK, 'az': SUNPOS[0], 'el': SUNPOS[1], 'cloud': .18}); return mars
HAZE = dict(density=.30, air=.72)
KEY, RIM = (5.9, 5.8, 5.7), (8.5, 7.6, 6.6)                                    # radiance of the soft fill beside the lens and of the soft edge light behind the ship (extends the glow round the sun)
CABIN = (1.25, 1.15, 1.02)
GRADE = dict(exposure=.30)                                                        # changes to mars.GRADE_DUSK
# ================================================================== plate
def jets(t):
    """Belly jets in the world, straight out of the nozzles: [(exit centre, flow direction, radius, throttle)]."""
    from ..vehicles import hero
    M = craft(t) @ g.T(0, hero.lift(1.), 0); return [((M @ [*p, 1])[:3], M[:3, :3] @ d, r, throttle(t)) for p, d, r in hero.down_nozzles(1.)]
FLAME = dict(length=1.4, brightness=.72)                                           # of particles/jets.py: the same for the flames, the light in the dust and the lamps of the path tracer
IGN = -1.60                                                                       # s, the lift jets first reach the ground
def hull(t):
    """Capsule of the hull for the air flow: (tail, nose, radius)."""
    M = craft(t); return (M @ [0, .92, -1.1, 1])[:3], (M @ [0, .88, 1.15, 1])[:3], .52
def air():
    """Cached flow simulation of the whole landing (first call about a minute)."""
    from ..particles import flow
    return flow.blow('landing', jets, hull, IGN, 3.1, wind=(-.5, 0, 1.5), speed=15., reach=3.4, loft=14.)
TABLES = [(1, 4., 5600, 965, 1540, 93.), (2, 31.3, 5200, 440, 830, 60.)]          # shape seed, azimuth, distance, radius, height, bed thickness (m) of the table mountains that stand behind the ship
@functools.lru_cache(1)
def _tables_mi():
    """The mesas of the colony shot as this low, long view needs them: big enough to rise over the buildings. Far sides are dropped."""
    from ..environments import mars; from ..rendering.render import to_mi
    def mk():
        o = []
        for q in TABLES: m = g.orient(mars._mesa(*q)); f = m.fn(); o.append(g.Mesh(m.V, m.F[(f * (LENS - m.V[m.F[:, 0]])).sum(1) > 0], None, m.UV).smooth(50))
        m = g.join(o); return dict(V=m.V.astype(np.float32), F=m.F.astype(np.int32), N=m.N.astype(np.float32), UV=m.UV.astype(np.float32))
    import hashlib; d = _baked('tables_' + hashlib.md5(repr(TABLES).encode()).hexdigest()[:6], mk); return to_mi(mars._m32(d['V'], d['F'], d['N'], d['UV']), mars._mesa_mat(.9), 'tables')
INSIDE = ('wheel_f', 'wheel_r', 'engine', 'exhaust', 'chain', 'swing', 'radiator')          # stowed inside the closed hull: left out to save RAM
def ground(S, t):
    """mars.build() without what this camera cannot see, with the close-up pad. Coarser terrain and the light version of the buildings, 22 m and more behind the dust. One view for the whole shot (the lens moves by three degrees, the cut set is much wider): nothing is rebuilt between frames."""
    from ..environments import mars
    c = cam(1.); mars.light(S); [S.extra.__setitem__(f'mars_t{i}', x) for i, x in enumerate(mars._terrain(None, mars._qkey(c), .55))]; close_pad(S, t); mars.mesas(S, c); S.extra['tables'] = _tables_mi(); mars.rocks(S, c, .6); mars.colony(S, t, 0., 1); mars.outpost(S); mars.rover(S, far=True); mars._trim()
@functools.lru_cache(None)
def canopy():
    """Neutral thin glass with half the mirror of hero's, so that the rider reads through it."""
    from ..rendering.materials import Mat
    return Mat(raw={'type': 'thindielectric', 'int_ior': 1.42, 'specular_reflectance': {'type': 'rgb', 'value': [.50, .50, .50]}, 'specular_transmittance': {'type': 'rgb', 'value': [.965, .965, .960]}})
def steady(parts):
    """Emission levels go through one-texel textures: numbers would be compiled into the kernel, and a throttle that changes would cost half a minute in every frame."""
    import mitsuba as mi; o = {}
    for m, k in parts:
        if not isinstance(k, str) and isinstance(k.emit, tuple) and id(k) not in o: o[id(k)] = k.copy(emit={'type': 'bitmap', 'bitmap': mi.Bitmap(np.float32(k.emit).reshape(1, 1, 3)), 'raw': True, 'filter_type': 'nearest', 'wrap_mode': 'clamp'}, uv=k.uv or 1.)
    return [(m, k if isinstance(k, str) else o.get(id(k), k)) for m, k in parts]
def ship(t):
    from ..environments import mars; from ..vehicles import hero; from ..characters import rider; from ..rendering import materials as M
    X = craft(t); th = throttle(t); cg = M.get('canopy_glass'); a = steady([(m, canopy() if k is cg else k) for m, k in hero.parts(1., throttle=.25 * th, jets=th * 1.5, strut=strut(t), skip=INSIDE)]); kw = dict(hero.rider_kw(1., root=X), head_yaw=-36., head_pitch=14.)          # he looks down at the pad, towards the lens
    b = [(mars._lod(m, 330) if len(m.F) > 1e5 and m.UV is not None else m, k) for m, k in rider.parts(pose='ride', t=t, **kw)]; return a, b, X @ g.T(0, hero.lift(1.), 0)
def scene(t):
    mars = look(); from ..rendering.render import Scene
    from ..particles import jets as J
    mars._trim(); S = Scene(); ground(S, t); a, b, X = ship(t); S.add_parts(a, X); trim(); S.add_parts(b); trim(); S.extra['env']['sampling_weight'] = 14.; Y = A([0, 1, 0])
    S.softbox(-AHEAD * 10.5 - RIGHT * 3. + Y * 5.0, (0, 1.6, 0), 7., 4.5, KEY, 'key'); S.softbox(AHEAD * 4.4 - RIGHT * 5.4 + Y * 6.2, (0, 1.6, 0), 2.4, 2.4, RIM, 'rim')
    pt = lambda n, q, I, w: S.light(n, {'type': 'point', 'position': [float(v) for v in q[:3]], 'intensity': {'type': 'rgb', 'value': [max(float(v), 1e-5) for v in I]}, 'sampling_weight': w}); pt('cabin0', X @ [-.20, 1.40, .30, 1], A(CABIN), .8); pt('cabin1', X @ [.10, 1.18, .42, 1], A(CABIN) * [.5, .42, .30], .5)          # instrument light on helmet and chest
    J.lamps(S, jets(t), t, 'hover', 0., power=4.3, **FLAME)
    return S
def trim():
    """Drop every Python-side geometry cache (they reload from disk): the box is shared and jobs get killed near 14 GB."""
    import sys; from ..environments import mars
    for n, m in list(sys.modules.items()):
        if n.startswith(('src.characters', 'src.vehicles')): [f.cache_clear() for f in vars(m).values() if hasattr(f, 'cache_clear')]
    mars._env.cache_clear(); mars._trim()          # the Mars materials stay: Mitsuba numbers its live objects and writes offsets that depend on their count into the kernel, so half rebuilt caches cost a compilation (half a minute) per frame
PATCH = A([.64, .76, .84])                                                         # depth of the contact patch; warm, because the flames fill it
def body_shadow(o, c, ms):
    """Per pixel of the pad: 0..1 soft shadow of the ship against the bright quarter of the sky round the sun (the hard one of the low sun falls behind the lens), and 0..1 contact patch: the sky dome hidden by the hull right above."""
    from ..environments import mars; from scipy.ndimage import gaussian_filter, map_coordinates
    n, s = 104, .15; u = (np.arange(n) - n / 2 + .5) * s; X, Z = np.meshgrid(u, u, indexing='ij'); P = np.stack([X, 0 * X + .17, Z], -1).reshape(-1, 3); a, e = np.radians(SUNPOS[0]), np.radians(47); D = [A([np.sin(a + q * np.cos(f) * 1.3) * np.cos(e + q * np.sin(f)), np.sin(e + q * np.sin(f)), np.cos(a + q * np.cos(f) * 1.3) * np.cos(e + q * np.sin(f))]) for k in range(20) for q, f in [(.40 * np.sqrt((k + .5) / 20), 2.39996 * k)]]
    U = [A([np.sin(f) * q, np.sqrt(1 - q * q), np.cos(f) * q]) for k in range(22) for q, f in [(.88 * np.sqrt((k + .5) / 22), 2.39996 * k)]]; G = [gaussian_filter(np.mean([1 - mars._occ(ms, P, d, 6.) for d in E], 0).reshape(n, n), .9) for E in (D, U)]; H, W = o['depth'].shape; Q = c.pos + c.rays(W, H) * o['depth'][..., None]; m = (o['depth'] > 0) & (Q[..., 1] < .13) & (np.abs(Q[..., 0]) < 7.6) & (np.abs(Q[..., 2]) < 7.6); r = np.zeros((H, W, 2), np.float32); r[m] = np.stack([map_coordinates(q, [Q[m][:, 0] / s + n / 2 - .5, Q[m][:, 2] / s + n / 2 - .5], order=1, mode='nearest') for q in G], -1); return r
def rim_sky(o, c, x):
    """The path tracer sees the (brighter) fill sky through half covered pixels: put the visible sky there, so that no light fringe runs round the silhouettes."""
    from ..environments import mars; from ..particles import volumes as V
    H, W = o['depth'].shape; R = c.rays(W, H); P = V._prep(np.ascontiguousarray(np.nan_to_num(o['depth']), np.float32)); a = np.where(o['depth'] <= 0, 1., np.where(P[..., 1] > .5 * V.INF, 1 - P[..., 2], 0.)); m = a > .004; q = R[m]; s = mars.sky(q, disc=False); x = x.copy(); x[m] = np.maximum(x[m] + a[m][:, None] * s * (HAZE['air'] - mars.LOOK['fill'] * A(mars.LOOK['tint'])), 0); return x.astype(np.float32)
def saved(name, fn):
    """fn() -> dict of arrays. With HS_CKPT=<folder> the result is kept on disk, so a long frame that gets killed resumes where it was (use a new folder after changing the shot)."""
    f = os.environ.get('HS_CKPT')
    if not f: return fn()
    p = f'{f}/{name}.npz'; os.makedirs(f, exist_ok=True)
    if not os.path.exists(p): np.savez(p + '.tmp.npz', **fn()); os.replace(p + '.tmp.npz', p)
    z = np.load(p); return {k: z[k] for k in z.files}
def shoot(ms, c, W, H, spp, depth=6, chunk=16, tag=''):
    """Path trace a compiled scene in resumable chunks of samples. -> render dict without denoising"""
    from ..rendering.render import render; from ..environments import mars
    acc, n = None, 0
    for i in range(int(np.ceil(spp / chunk))):
        k = min(chunk, spp - n); o = saved(f'{tag}{W}x{H}_{spp}_{i}', lambda: {m: v for m, v in render(ms, c, W, H, k, depth, volpath=True, seed=i, dn=False).items() if m != 'rgb'}); acc = {m: v * k + (0 if acc is None else acc[m]) for m, v in o.items()}; n += k; mars._trim()
    return {m: (v / n).astype(np.float32) for m, v in acc.items()}
def plate(t, W, H, spp, aa=None):
    """Everything solid: path trace + practical lamps + aerial haze. -> render dict; rgb = finished background, vis = ship shadow on the dust light grid."""
    from ..particles import flow; from ..rendering.render import denoise; from . import s01_hungry as s1
    def go():
        c = cam(t); S = scene(t); mars = look(); ms = S.build(); S.items.clear(); S.extra.clear(); trim(); o = shoot(ms, c, W, H, spp, tag=f't{t:.3f}_'); x = mars.relight(o['raw'], o, c, ms, mars.lamps(t) + flush_lamps(t), t, gain=mars.LAMP_DUSK, aa=aa or int(np.clip(spp // 3, 2, 8))); x = s1.colony_denoise(denoise, dict(o, raw=rim_sky(o, c, x))); sh = body_shadow(o, c, ms); x = x * ((1 - A([.50, .52, .56]) * sh[..., :1]) * (1 - PATCH * smooth(sh[..., 1:], .06, .55))).astype(np.float32); l = x @ np.float32([.21, .72, .07]); x = x * np.where((o['depth'] > 18) & (l > 1.), (1 + .12 * (l - 1)) / np.maximum(l, 1), 1.)[..., None].astype(np.float32)          # the low sun mirrored in the glass roofs far behind must not outshine the ship
        x = mars.shafts(mars.finish_fog(o, c, t, rgb=x, **HAZE), o, c, ms, t, sigma=1 / 1100.); return dict(rgb=x, alb=o['alb'], nrm=o['nrm'], depth=o['depth'], sh=sh, vis=mars._occ(ms, flow.grid(), mars.SUN, 9.) > .5)
    return saved(f'plate_t{t:.3f}_{W}x{H}_{spp}', go)
# ================================================================== effects
DUST = dict(layer=.085, patch=1.4, turb=(.16, .30), cutoff=2.2, mixing=.12, fall=2.7, settle=.06, sectors=((22, 30, 0.), (-25, 22, .45), (245, 45, .22), (200, 30, .40)), lid=(.68, .28), albedo=(.66, .53, .42), ms=.90, local=.06, clean=(.9, .60), open_=(3.8, 6.8), res=340, slices=112)
def lift(t): return 6.0 - 2.7 * smooth(t, .95, 2.1)                               # dust lifted per second of blast; it thins out once the motors throttle back
SUNLIT, SHADE = A([.32, .26, .21]), A([1.75, 1.50, 1.38])                             # on the sun and the sky light of the dust: it stands against the low sun, so it glows gold and its cores stay a soft brown
def calmed(o, k):
    """Sky with its cloud streaks held back by k (0..1), so that they do not compete with the ship."""
    import cv2; m = (o['depth'] <= 0).astype(np.float32)[..., None]; q = 4; f = lambda a: cv2.GaussianBlur(cv2.resize(a, None, fx=1 / q, fy=1 / q, interpolation=cv2.INTER_AREA), (0, 0), len(m) * .035 / q); H, W = m.shape[:2]; b = f(o['rgb'] * m) / np.maximum(f(m[..., 0]), 1e-3)[..., None]; return (o['rgb'] + m * k * (cv2.resize(b, (W, H), interpolation=cv2.INTER_CUBIC) - o['rgb'])).astype(np.float32)
def streamers(o, c, t, rgb, gain=1.):
    """Thin veils of sand racing outward over the slabs (in front of the volume, too thin for it). Lit exactly like the ground they cover: radiance / albedo of the plate."""
    H, W = o['depth'].shape; P = c.pos + np.asarray(c.rays(W, H)).reshape(H, W, 3) * o['depth'][..., None]; m = (o['depth'] > 0) & (P[..., 1] < .10) & (o['nrm'][..., 1] > .5) & (np.abs(P[..., 0]) + np.abs(P[..., 2]) < 16); q = P[m] - (craft(t) @ [0, 0, 0, 1])[:3] * [1, 0, 1]; r = np.hypot(q[:, 0], q[:, 2]) + 1e-6; u = q / r[:, None]; w = g.fbm(q * .55 + [0, t * .7, 0], 1., 3, seed=61)
    n = lambda f, l, v, s: g.fbm(np.c_[u[:, 0] * f + w * .9, (r - v * t) * l, u[:, 2] * f], 1., 4, seed=s); a = smooth(n(7., .42, 6.5, 62), -.08, .42) * .7 + smooth(n(19., .8, 8., 63), .02, .45) * .6; on = throttle(max(t - .25, IGN)) / .94 * smooth(r, .8, 2.4) * (1 - smooth(r, 6., 10.)); gz = np.abs((P[m] - c.pos)[:, 1]) / np.maximum(o['depth'][m], .1)
    a = 1 - np.exp(-gain * on * a * .030 / np.maximum(gz, .03)); E = rgb[m] / np.maximum(o['alb'][m], .05); x = rgb.copy(); x[m] = x[m] * (1 - a[:, None]) + E * A([.50, .36, .25]) * 1.15 * a[:, None]; return x.astype(np.float32)
def halos(o, c, t, e, gain=.45):
    """Lamps of the colony seen through the dust: small hot point plus the wide glow of light scattered forward by the grains in front of it."""
    from ..environments import mars; from ..particles import volumes as V
    q = [(p, I) for p, ax, ci, co, I, r in mars.lamps(t) if 8 < p[2] < 60 and (ax is None or ax @ (c.pos - p) > -2.)]; P = A([p for p, _ in q]); I = A([i for _, i in q]); D = P - c.pos; z = np.linalg.norm(D, axis=1); d = o['depth']; H, W = d.shape; xy, *_ = V.project(c, P, W, H); k = ((xy >= 0) & (xy < [W, H])).all(1) & (D @ c.f > 0); P, I, z, D = (a[k] for a in (P, I, z, D))
    from scipy.ndimage import maximum_filter; ix = xy[k].astype(int); near = maximum_filter(np.where(d > 0, d, 1e6), max(3, H // 240)); k = near[ix[:, 1], ix[:, 0]] > z - 1.2; P, I, z = P[k], I[k], z[k]; T = e.trans(P); B = np.sqrt(I / 60.) * A([1., .82, .56]); R = 0.; far = dict(o, depth=np.zeros_like(d))
    for w, b in ((.05, 26.), (.22, 1.7), (.75, .34)): R = R + V.lines(far, c, P, P + [0, 1e-3, 0], w * z / 30, gain * b * B * (T ** (1. if w < .1 else .55))[:, None])
    return R
@functools.lru_cache(None)
def track():
    """(t, i) -> where jet i meets the pad (4 = the point below the ship), tabulated (the emitters ask for it once per spark)."""
    T = np.linspace(IGN - .1, TD + .4, 140); X = A([[p + d * (p[1] / -d[1]) for p, d, *_ in jets(s)] + [(craft(s) @ [0, 0, 0, 1])[:3] * [1, 0, 1]] for s in T]); return lambda s, i: np.stack([np.interp(s, T, X[:, i, k]) for k in range(3)], -1)
def glare(x, o, c, e):
    """The low sun through dusty air and a real lens: hot core, tight bloom and a wide warm veil that spills a little over whatever stands in front of it."""
    from ..environments import mars
    d = o['depth']; H, W = d.shape; a = np.degrees(np.arccos(np.clip(np.asarray(c.rays(W, H)).reshape(H, W, 3) @ mars.SUN, -1, 1))).astype(np.float32); m = a < .8; far = d <= 0; T = float(e.trans((c.pos + mars.SUN * 90)[None])[0]) * (far[m].mean() if m.any() else 1.); k = np.where(far, 1., np.where(d > 60, .8, .38))
    return (x + (T * k)[..., None] * (np.exp(-(a / .62) ** 1.7)[..., None] * A([9., 8.2, 7.]) + np.exp(-a / 1.25)[..., None] * A([1.9, 1.45, .98]) + np.exp(-a / 5.5)[..., None] * A([.34, .235, .135]))).astype(np.float32)
def fx(o, t, plight=2., shadow=.3, veil=.6, calm=.4, **kw):
    """Plumes, dust, grit and sparks over a plate -> linear rgb."""
    from ..environments import mars; from ..particles import flow, jets as J, volumes as V, sparks as K
    look(); c = cam(t); H, W = o['depth'].shape; nz = jets(t); q = np.radians([0, 90, 180, 270]); o = V.put(o, calmed(o, calm)); sky = mars.sky(np.c_[np.sin(q) * .8, 0 * q + .6, np.cos(q) * .8], disc=False).mean(0)
    L = J.lights(nz, t, 'hover', 0., power=plight, **FLAME); E = mars.SUN_E * SUNLIT; sky = sky * SHADE; e = flow.Flow(air(), c, t, W, H, mars.SUN, E, sky, lights=L, sunvis=o.get('vis'), avoid=(*hull(t)[:2], 1.0, 3.7), **{'lift': lift(t), **DUST, **kw}); x = V.put(o, streamers(o, c, t, o['rgb'], veil)); x = V.put(x, V.heat_haze(x['rgb'], c, o, J.haze(nz), t, strength=.40, blur=0.))
    x = V.put(x, V.dust(x, c, [], 0., mars.SUN, E, sky, t, engine=e, inside=[J.fx(x, c, nz, t, 'hover', 0., splash=1.15, **FLAME)], shadow=shadow, half=False))
    at = track(); G = K.join(*[K.emit(lambda s: at(s, 4), (0, 1, 0), n, IGN, TD + .2 - IGN, sp, el, radius=ra, life=li, size=sz, gravity=3.71, drag=.25, ground_y=.004, ring=True, fork=0., bounce=.34, seed=sd) for n, sp, el, ra, li, sz, sd in ((9000, (3., 13.), 26, 1.3, (.25, 1.1), (.0007, .0030), 3), (4200, (3., 9.5), 34, 1.2, (.6, 2.2), (.003, .010), 4), (620, (3., 8.), 42, 1.2, (.8, 2.4), (.008, .020), 7))])
    x = V.put(x, K.grains(x, c, G, t, mars.SUN, mars.SUN_E, sky, lights=L, trans=e.trans, shutter=1 / 160., near=3.2))
    x = V.put(x, glare(x['rgb'] + halos(x, c, t, e), o, c, e))
    S = K.join(*[K.emit(lambda s, i=i: at(s, i), (0, 1, 0), 110, IGN, TD + .1 - IGN, (2., 7.), 30, radius=.10, life=(.12, .75), size=(.0005, .0014), gravity=3.71, drag=1.3, ground_y=.004, ring=True, fork=.08, heat=.85, seed=20 + i) for i in range(4)]); return K.composite(x, c, S, t, shutter=1 / 60., brightness=1., trans=e.trans)
def landing(t, W, H, spp):
    from ..postprocessing import post
    mars = look(); x = fx(plate(t, W, H, spp), t); im = post.finish(mars.open_shadows(x, **mars.SHADOW_DUSK), seed=int(t * 60), **{**mars.GRADE_DUSK, **GRADE}); mars.set_look(); return im
SHOTS = {'landing': landing}
