"""Scene 4 (16-20 s) 'Escape': the finished spacecraft leaves Riyadh. SHOTS[name](t, W, H, spp) -> display-referred image, t = seconds inside the shot.
liftoff: 2 s tracking shot. The ship climbs from 2 to 12 m above the boulevard on its four belly jets, turns into its heading and folds its legs away."""
import functools, numpy as np, cv2, mitsuba as mi
from scipy.interpolate import CubicSpline
from ..core import geo as g
from ..core.timeline import smooth, smoother

# ================================================================== shot 'liftoff'
LIFTOFF_T0 = 14.6                                                                 # film time of the shot, drives the traffic
LIFTOFF_GRADE = dict(exposure=.02, contrast=1.30, sat=1.02, split=((.74, 1., 1.36), (1.02, 1., .97)), bloom_s=.11, bloom_t=1.1, vignette=.26, ca=.0005, grain=.008)
_ALT = CubicSpline([-2.4, -1.9, -1.0, 0., 1., 2.], [0., .05, .70, 2.1, 4.7, 12.], bc_type=((1, 0.), 'not-a-knot'))      # hull height above its parked height: slow to break loose, then a steady pull
def liftoff_alt(t): return float(_ALT(t)) if t > -2.4 else 0.
def liftoff_ship(t):
    """World matrix of the craft (rotations about the belly jets' centre of thrust) and its controls at time t (t < 0: before the cut)."""
    k = smooth(t, -2., 0.); w = lambda f, p: np.sin(2 * np.pi * f * t + p)                                       # small slow corrections of a heavy hovering machine
    yaw = LIFT['yaw'] - 9. * (1 - smoother(t, -1.6, 2.4)) + .5 * w(.45, .3); pitch = -(LIFT['pitch'] * smooth(t, -1.6, .9) + 1.2 * smooth(t, .9, 2.2) + .35 * w(.8, 1.) * k); roll = LIFT['roll'] * smoother(t, -1.4, 1.2) + .5 * w(.6, 2.) * k
    c = np.array([0, .75, 0]); X = g.T(.10 * k * w(.35, .8), liftoff_alt(t), .08 * k * w(.3, 2.)) @ g.T(*c) @ g.R('y', yaw) @ g.R('x', pitch) @ g.R('z', roll) @ g.T(*-c)
    return X, dict(trim=[q + .05 * w(f, i) + .03 * w(2.7 * f, 2. * i) for i, (q, f) in enumerate(((.98, 3.1), (.80, 2.6), (.92, 3.7), (.74, 2.9)))], gear=float(smoother(t, .15, 1.75)), throttle=float(.42 + .25 * smooth(t, .2, 2.)), jets=float(1. - .12 * smooth(t, 1., 2.)), flap=(5. + 1.5 * w(1.1, 0.), 7. + 1.5 * w(1.3, 1.)))
LIFT = dict(yaw=-47., pitch=5., roll=-12., dist=7.7, az=-1.5, dy=.3, focal=40., off_az=2.3, off_el=9.3)
def liftoff_cam(t):
    """Camera drone level with the hull: it tracks the craft a touch late while sliding round it, so the ship sits still in frame and the city sweeps past. Rotor vibration on top."""
    from ..rendering.render import Camera
    L = LIFT; a = np.radians(L['az'] - 4. * (t - 1.)); d = L['dist'] * (1 - .035 * (t - 1.)); h = liftoff_alt(t - .05) + .85 - L['dy'] - .1 * (t - 1.); p = np.array([np.sin(a) * d, h, np.cos(a) * d]); q = np.array([0, liftoff_alt(t - .03) + .85, 0]) - p
    v = lambda f, k: .035 * np.sin(2 * np.pi * f * t + k); u = np.arctan2(q[0], -q[2]) + np.radians(L['off_az'] + .3 * (t - 1.) + v(7.3, 0.) + v(11.9, 1.)); e = np.arctan2(q[1], np.hypot(q[0], q[2])) + np.radians(L['off_el'] - .6 * (t - 1.) + v(8.7, 2.) + v(12.7, .5))
    return Camera(p, p + 100 * np.array([np.sin(u) * np.cos(e), np.sin(e), -np.cos(u) * np.cos(e)]), L['focal'], roll=.35 * np.sin(1.7 * t))
def _ramp_tex(rgb, soft=(.35, .30)):
    """Radiance picture of a light panel whose edges fall off, so its reflection ends in a gradient instead of a hard cut. rgb: colour or picture."""
    x = np.asarray(rgb, float); x = np.broadcast_to(x, (64, 64, 3)) if x.ndim == 1 else x; e = lambda s, n: smooth(1 - np.abs(np.linspace(-1, 1, n)), 0, s) if s else np.ones(n); return (np.outer(e(soft[1], x.shape[0]), e(soft[0], x.shape[1]))[..., None] * x).astype(np.float32)
@functools.lru_cache(None)
def _city_card(h=144, w=320, seed=11):
    """What the near flank mirrors: the evening street to the right of the craft as a camera would defocus it. Glowing road, shop fronts, lamps, dark blocks with lit rooms, dusk between them. Row 0 = bottom."""
    r = np.random.default_rng(seed); y = np.linspace(0, 1, h)[:, None, None]; hz = .34; x = np.where(y < hz, np.array([2.8, 1.17, .35]) * (.2 + .8 * smooth(y, 0., hz) ** 2), np.array([.62, .43, .44]) * (1.25 - .75 * y)) * np.ones((1, w, 1)); a = 0
    while a < w:
        b = a + int(r.uniform(22, 54)); top = int(h * r.uniform(.56, .98)); g0 = int(h * hz); x[g0:top, a:b] = np.array([.060, .044, .040]) * r.uniform(.7, 1.6); n, m = (top - g0) // 6, (b - a) // 5; on = r.random((max(n, 1), max(m, 1))) < r.uniform(.10, .38)
        for i, j in zip(*np.nonzero(on)): x[g0 + 6 * i + 2:g0 + 6 * i + 5, a + 5 * j + 1:a + 5 * j + 4] = np.array([1., .68, .34]) * r.uniform(1.5, 6.)
        a = b + int(r.uniform(2, 14))
    for i in range(0, w, 16): x[int(h * hz):int(h * (hz + .055)), i:i + int(r.uniform(5, 15))] = np.array([1., .60, .26]) * r.uniform(1.5, 7.)
    yy, xx = np.mgrid[:h, :w]
    for i in range(26): k = i % 3; c = (np.array([[1., .62, .26], [1., .90, .72], [1., .10, .04]]) * [[60.], [52.], [18.]])[k]; q = (h * (r.uniform(.52, .62) if k == 0 else hz - r.uniform(.0, .06)), r.uniform(0, w)); x += np.clip(2.6 - np.hypot(yy - q[0], xx - q[1]), 0, 1)[..., None] * c * r.uniform(.4, 1.)
    return cv2.GaussianBlur(x.astype(np.float32), (0, 0), .9)
def liftoff_panel(sc, name, c, look, along, size, rgb, soft=(.35, .6)):
    """Light panel at c facing `look`; size = (length along `along`, width)."""
    from ..rendering.render import ST
    c, look, along = (np.asarray(q, float) for q in (c, look, along)); n = g.norm(look - c); u = g.norm(along - n * (along @ n)); v = np.cross(n, u); m = np.eye(4); m[:3, 0] = u * size[0] / 2; m[:3, 1] = v * size[1] / 2; m[:3, 2] = n; m[:3, 3] = c
    return sc.light(name, {'type': 'rectangle', 'to_world': ST(m), 'emitter': {'type': 'area', 'radiance': {'type': 'bitmap', 'bitmap': mi.Bitmap(_ramp_tex(rgb, soft)), 'raw': True}}, 'bsdf': {'type': 'null'}})
def liftoff_rig(sc, X, cam):
    """The surroundings of the craft as light, laid out in (right, up, towards camera) metres around the hull centre: the low sun from behind right, a dim dusk sky behind the camera, the glowing road under it and the
    street that its near flank mirrors. Panels stay outside the frame (the feature buffers would see them)."""
    o = (X @ [0, .85, 0, 1.])[:3]; r, b = g.norm(cam.r * [1, 0, 1]), g.norm((cam.pos - o) * [1, 0, 1]); D = lambda q: X[:3, 2] if q == 'hull' else r * q[0] + b * q[2] + [0, q[1], 0]
    for n, c, look, along, size, rgb, k, soft in LIFT_RIG: liftoff_panel(sc, n, o + D(c), o + D(look), D(along), size, (_city_card() if rgb == 'city' else np.asarray(rgb)) * k, soft)
    for n, p, I in LIFT_COCKPIT: sc.light(n, {'type': 'point', 'position': (X @ [*p, 1.])[:3].tolist(), 'intensity': {'type': 'rgb', 'value': [float(v) for v in I]}})
LIFT_RIG = [  # name, centre, aim, long axis, (length, width), colour, radiance, edge softness (length, width)
    ('key', (-2.2, 4.4, 4.0), (0, .1, 0), 'hull', (6.0, 2.2), (.80, .90, 1.), 3.6, (.4, .8)),                                                            # dusk sky behind the camera: the fill
    ('city', (6.2, 1.5, 2.2), (0, .2, 0), (-.28, 0, .96), (13., 6.5), 'city', 1.3, (.12, .12)), ('road', (3.2, -3.5, 1.0), (.2, 0, 0), (-.2, 0, 1.), (7., 3.0), (1., .52, .20), 6.5, (.4, .7)),
    ('sun', (7.0, 3.2, -3.9), (0, .4, 0), (0, 1, 0), (2.4, .9), (1., .69, .36), 290., (.3, .4)), ('rim', (3.4, 10.6, -4.2), (0, .5, 0), (1, 0, .3), (5., 1.8), (1., .70, .40), 600., (.4, .5)),      # the low sun, behind right: hot edges on canopy, box, wing and hull
    ('sky', (-.6, 8.2, 1.2), (0, .5, 0), 'hull', (6.5, 2.6), (.78, .84, 1.), 13., (.35, .8))]                                                              # light evening sky in the canopy
LIFT_COCKPIT = [('dash0', (.14, 1.21, .66), (.67, .83, .99)), ('dash1', (-.16, 1.21, .66), (.67, .83, .99)), ('head', (.34, 1.62, .50), (2.7, 2.8, 2.9)), ('sill0', (.40, 1.40, .42), (.64, .62, .59)), ('back0', (.20, 1.30, -.38), (.70, .50, .29)), ('back1', (-.20, 1.30, -.38), (.70, .50, .29))]  # cabin light on the rider and the seat behind him (hull frame, unlifted)
@functools.lru_cache(None)
def _seat():
    """Pilot seat in front of the bulkhead (hull frame): quilted shell with side bolsters, head rest, yellow piping. -> [(mesh, material)]"""
    from ..rendering import materials as M
    leather = M.Mat(color=(.082, .074, .066), rough=.50, spec=.5, bump=M.micro('grip') * .0006, uv=.10); pipe = M.Mat(color=(.80, .543, .012), rough=.45)
    def shell(y0, y1, w0, w1, th, n, ribs, bol):
        a = np.linspace(0, 2 * np.pi, 180, endpoint=False); s = np.linspace(0, 1, n); S = []
        for t in s:
            e = min(1., np.sqrt(max(1 - max(abs(2 * t - 1) - .86, 0) ** 2 / .14 ** 2, 0)) + .02); w = (w0 + (w1 - w0) * t) * (.55 + .45 * e) / 2; ca, sa = np.cos(a), np.sin(a); u = np.sign(ca) * np.abs(ca) ** .45; v = np.sign(sa) * np.abs(sa) ** .8; f = np.maximum(v, 0)
            z = v * th / 2 * e + f * (bol * smooth(np.abs(u), .58, .86) - .006 * (np.abs(np.sin(np.pi * ribs * t)) < .16) * (np.abs(u) < .66)); y = y0 + (y1 - y0) * t; S.append(np.c_[u * w, np.full(180, y) - .10 * z, -.495 - .075 * (y - .90) / .45 + z])
        return g.loft(np.array(S)).smooth(50), np.array(S)
    b, B_ = shell(.90, 1.235, .40, .36, .070, 90, 6, .040); h, H_ = shell(1.225, 1.365, .25, .20, .062, 50, 2, .018); i = 26; tubes = [g.tube(g.catmull(K[3:-3:4, j], 60), .0042, 10).smooth() for K in (B_, H_) for j in (i, 90 - i)]; post = [g.cyl(.008, .07, .001, 20, 'y').move(x, 1.23, -.548).smooth() for x in (-.06, .06)]
    return [(g.join([b, h]), leather), (g.join(tubes), pipe), (g.join(post), M.get('steel'))]
@functools.lru_cache(None)
def _nozzles():
    from ..vehicles import hero
    f = lambda L: [(np.r_[a + [0, hero.lift(1.), 0], 1.], np.asarray(d, float), r) for a, d, r in L]; return f(hero.down_nozzles(1.)), f(hero.nozzles(1.))
def liftoff_jets(X, c):
    """World-space belly jets and main nozzles [(pos, dir, radius, throttle)]."""
    f = lambda L, h: [((X @ a)[:3], X[:3, :3] @ d, r, q) for (a, d, r), q in zip(L, h)]; dn, mn = _nozzles(); return f(dn, [c['jets'] * q for q in c['trim']]), f(mn, [c['throttle']] * 2)
LIFT_GLASS = []                                                                   # scene ids of the canopy panes
HIDDEN = ('wheel_f', 'wheel_r', 'engine', 'exhaust', 'chain', 'swing', 'shock', 'fork_lo')      # motorcycle parts sealed inside the closed hull
def liftoff_craft(sc, X, c, t):
    """Ship and rider as finished Mitsuba meshes. Materials and rest geometry stay cached between frames."""
    from ..characters import rider; from ..environments import riyadh as Y; from ..rendering import materials as M; from ..rendering.render import Scene, to_mi; from ..vehicles import hero
    side = lambda m: g.Mesh(m.V, m.F[np.abs(g.norm(m.fn())[:, 0]) < .5], m.N, m.UV)      # the marks on the box sides are cut to two letters by the tail fins at every angle of this shot: leave them out, the one on the flank is whole
    q = Scene(); q.add_parts([(side(m) if a is M.get('logo') else m, a) for m, a in hero.parts(1., throttle=c['throttle'], jets=c['jets'], gear=c['gear'], flap=c['flap'], skip=HIDDEN)], X @ g.T(0, hero.lift(1.), 0)); q.add_parts(_seat(), X @ g.T(0, hero.lift(1.), 0)); q.add_parts(rider.parts(pose='ride', t=t, **hero.rider_kw(1., root=X)))
    st = [id(M.get('stencil_' + k)) for k in 'wky']; glass = id(M.get('canopy_glass')); LIFT_GLASS.clear()      # markings sit .6 mm above the plates: metres up in the air the ray offset is larger and the tiles turn black, so lift them clear of it
    for k, (mat, ms) in enumerate(q.items.values()):
        m = g.join(ms)
        if id(mat) in st: m = g.Mesh(m.V + m.N * 1.8e-4 * (1 + np.abs(m.V).max()), m.F, m.N, m.UV)
        if id(mat) == glass: LIFT_GLASS.append(f'craft{k}')
        sc.extra[f'craft{k}'] = to_mi(m, mat, k)
    M.micro.cache_clear(); hero.hull_tex.cache_clear(); q.items.clear(); Y._trim()
def liftoff_city():
    """City meshes this shot can use, built once per process: everything inside the widened view cones of the whole shot or within 50 m of the craft, plus the towers just behind the lens for the reflections."""
    from ..environments import riyadh as Y
    if (False, True) in Y._ST: return
    D = {}; emi = []; cams = [liftoff_cam(t) for t in (0., 1., 2.)]; cs = np.cos(np.radians(24.))
    for tag, fn in (('towers', Y.towers), ('street', lambda: Y.street(True))):
        for k, (V, F, N, U) in Y._cached(tag, fn).items():
            C = V[F].mean(1); keep = np.ptp(V[F], axis=1).max(1) > 9.                                                   # big ground and wall quads: their centre says little
            for cam in cams:
                f = cam.f * [1, 0, 1] / np.linalg.norm(cam.f * [1, 0, 1]); q = C - cam.pos; r = np.hypot(q[:, 0], q[:, 2]); z = q[:, 0] * f[0] + q[:, 2] * f[2]; on = (z > cs * r) | (r < 50) | ((tag == 'towers') & (q[:, 2] < 170) & (r < 330))
                keep |= on & ((r > 26) | (V[F, 1].min(1) < 1.6) | (z < 0)) if tag == 'street' else on                       # no twigs or lamp arms brushing past the lens
            if not keep.any(): continue
            u, F = np.unique(F[keep], return_inverse=True); a = V[u], F.reshape(-1, 3).astype(np.uint32), None if N is None else N[u], U[u]
            if k == 'emis': emi.append(a)
            else: D[f'ry_{tag}_{k}'] = Y._mi_mesh(f'ry_{tag}_{k}', a, Y.mat(k.rstrip('~')))
    c = np.cumsum([0] + [len(a[0]) for a in emi]); D['ry_emis'] = Y._mi_mesh('ry_emis', (np.concatenate([a[0] for a in emi]), np.concatenate([a[1] + int(q) for a, q in zip(emi, c)]), np.concatenate([a[2] for a in emi]), np.concatenate([a[3] for a in emi])), props=Y._emi_props(.10)); Y._ST[False, True] = D
    for m in Y.MATS.values():                                                    # the BSDFs own their textures by now: drop the numpy originals
        if m._b is not None: m.__dict__.update({k: 0. for k, v in m.__dict__.items() if isinstance(v, np.ndarray)})
    Y._trim()
def liftoff_scene(t):
    from ..environments import riyadh as Y; from ..particles import jets as J; from ..rendering.render import Scene
    X, c = liftoff_ship(t); cam = liftoff_cam(t); sc = Scene(); liftoff_craft(sc, X, c, t); liftoff_city(); Y.build(sc, LIFTOFF_T0 + t, far=False, eye=cam.pos, near=True); liftoff_rig(sc, X, cam)
    J.lamps(sc, liftoff_jets(X, c)[0], t, 'hover', 0., power=LIFT_JET['lamps'], brightness=LIFT_JET['gain']); return sc, cam, X, c
class _Window(object):
    """Part (x0, y0, x1, y1, in pixels of a W x H frame) of a camera's picture as its own film with k x k pixels per frame pixel. Works wherever a Camera is expected for rays() and by the volume marchers."""
    def __init__(s, cam, W, H, box=None, k=1): s.__dict__.update(cam.__dict__); box = box or (0, 0, W, H); s.cam, s.W, s.H, s.box, s.k = cam, W, H, box, k; s.focal = cam.focal * max(W, H) / max(box[2] - box[0], box[3] - box[1])
    size = property(lambda s: ((s.box[2] - s.box[0]) * s.k, (s.box[3] - s.box[1]) * s.k))
    def dirs(s, x, y):
        """Unit directions through film positions x, y (in pixels of this window)."""
        q = 36. / s.cam.focal / max(s.W, s.H); X = np.float32((x / s.k + s.box[0] - s.W / 2) * q); Y = np.float32((s.H / 2 - y / s.k - s.box[1]) * q); return g.norm(s.f.astype(np.float32) + X[..., None] * s.r.astype(np.float32) + Y[..., None] * s.u.astype(np.float32))
    def rays(s, w, h, dx=.5, dy=.5): W, H = s.size; return s.dirs(*np.meshgrid((np.arange(w) + dx) / w * W, (np.arange(h) + dy) / h * H))
def liftoff_window(cam, X, W, H, k=2):
    """The part of the frame that holds the ship, supersampled k x k: a box of constant size that follows the hull."""
    from ..particles.volumes import project
    w, h = (int(round(v * n / 8)) * 8 for v, n in zip(LIFT_BOX[2:], (W, H))); x, y = project(cam, (X @ [0, .85, 0, 1.])[None, :3], W, H)[0][0]; f = lambda a, o, n, N: int(np.clip(round((a + o * N) / 4) * 4, 0, N - n)); x, y = f(x, LIFT_BOX[0], w, W), f(y, LIFT_BOX[1], h, H); return _Window(cam, W, H, (x, y, x + w, y + h), k)
def _ray(win, x, y):
    from ..rendering.render import _al
    d = win.dirs(x, y); return mi.RayDifferential3f(mi.Point3f(*[mi.Float(_al([v], np.float32)) for v in win.pos]), mi.Vector3f(*[mi.Float(_al(d[..., k], np.float32)) for k in range(3)]))
def liftoff_hits(ms, win, n=2, far=1e7):
    """Share of the n x n samples of every pixel that meets something closer than `far` (exact coverage)."""
    import drjit as dr
    w, h = win.size; x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)); acc = np.zeros(h * w, np.float32)
    for q in range(n * n): r = _ray(win, x + (q % n + .5) / n, y + (q // n + .5) / n); r.maxt = mi.Float(far); acc += np.array(dr.select(ms.ray_test(r), mi.Float(1.), mi.Float(0.)))
    return (acc / n ** 2).reshape(h, w)
def liftoff_trace(ms, win, mask, spp, seed, glass=(), depth=8, clamp=40.):
    """Path traces only the pixels in `mask` (the rest stays 0) -> dict(raw, alb, nrm, depth, behind). Guides of the denoiser are taken behind the panes named in `glass`, so the cockpit stays sharp;
    'behind' = distance of the first thing behind the glass (0: sky, or no glass in front). The array sizes are not part of the kernel, so nothing recompiles when the mask changes."""
    import drjit as dr; from ..rendering import render as R
    w, h = win.size; ix = np.flatnonzero(mask.ravel()); o = np.zeros((h * w, 11), np.float32); lock = R.slot(); I = R._INT.get(k := ('lift', depth)) or R._INT.setdefault(k, mi.load_dict({'type': 'volpath', 'max_depth': depth, 'rr_depth': 4})); num = lambda p: dr.reinterpret_array(mi.UInt32, p); panes = [dr.opaque(mi.UInt32, int(num(mi.ShapePtr(s))[0])) for s in ms.shapes() if s.id() in glass]      # as variables: their numbers may differ from frame to frame
    for j, i in enumerate(np.array_split(ix, max(1, int(np.ceil(len(ix) * spp / 6e5))))):
        n = len(i); u = (np.random.default_rng([seed, j]).random((n, 1, 2), np.float32) + np.arange(spp)[None, :, None] * np.float32([.7548777, .5698403])) % 1; r = _ray(win, ((i % w)[:, None] + u[..., 0]).ravel(), ((i // w)[:, None] + u[..., 1]).ravel()); s = mi.load_dict({'type': 'independent'}); s.seed(dr.opaque(mi.UInt32, (seed * 31 + j) % 4294967291), n * spp)
        L = I.sample(ms, s, mi.RayDifferential3f(r))[0]; dr.eval(L); del s; L = np.nan_to_num(np.stack([np.array(v) for v in L], -1), posinf=0, neginf=0); L *= np.minimum(1, clamp / np.maximum(L.max(-1, keepdims=True), 1e-6)); far = mi.Float(0.); first = mi.Float(0.); go = mi.Bool(True)
        for q in range(6 if panes else 0):                                       # step through the panes
            p = ms.ray_intersect_preliminary(r, coherent=True); is_ = mi.Bool(False)
            for v in panes: is_ |= num(p.shape) == v
            is_ &= p.is_valid() & go; far = dr.select(is_, far + p.t + 2e-3, far); first = dr.select(is_ & (first == 0), p.t, first); go &= is_; r.o = dr.select(is_, r(p.t + 2e-3), r.o); dr.eval(far, first, go, r)
        q = ms.ray_intersect(r); v = [dr.select(q.is_valid(), x, 0.) for x in (*q.bsdf(r).eval_diffuse_reflectance(q), *q.sh_frame.n, q.t + far)]; dr.eval(v); v = np.nan_to_num(np.stack([np.array(x) for x in v], -1)); p = np.array(first); v = np.c_[L, v[:, :6], np.where(p > 0, p, v[:, 6]), np.where(p > 0, v[:, 6], 0)]; o[i] = v.reshape(n, spp, 11).mean(1)
    lock.close(); o = o.reshape(h, w, 11); return dict(raw=o[..., :3].copy(), alb=o[..., 3:6].copy(), nrm=o[..., 6:9].copy(), depth=o[..., 9].copy(), behind=o[..., 10].copy())
def liftoff_lights(ms, pick, **power):
    """Sets how often each light is sampled (pick: name prefix -> weight, 0 when missing), so that few samples are enough, and scales the power of lights by name prefix."""
    import drjit as dr; P = mi.traverse(ms); f = lambda d, n: next((float(v) for k, v in d.items() if n.startswith(k)), None)
    for n in P.keys():
        if n.endswith('.sampling_weight'): P[n] = f(pick, n) or 0.
        elif n.endswith(('radiance.data', 'intensity.value')) and f(power, n) is not None: v = P[n] * f(power, n); dr.make_opaque(v); P[n] = v
    P.update()
def liftoff_plates(t, W, H, spp):
    """Everything path traced: 'ship' the window round the craft with four pixels per frame pixel, 'far' the city. Pixels that show only sky, or city behind the ship, are not traced: the sky is computed in liftoff_far()."""
    from ..environments import riyadh as Y
    sc, cam, X, c = liftoff_scene(t); ms = sc.build(); sc.extra.clear(); sc.items.clear(); s = int(round(t * 60)); win = liftoff_window(cam, X, W, H); full = _Window(cam, W, H); n = lambda k: max(1, round(spp * k)); a = liftoff_hits(ms, win, 3, 22.); liftoff_lights(ms, LIFT_PICK[0])
    ship = {**liftoff_trace(ms, win, a > 0, n(LIFT_SPP[0]), s + 7, LIFT_GLASS), 'cover': a}; Y._trim(); q = np.zeros((H, W), np.uint8); x0, y0, x1, y1 = win.box; q[y0:y1, x0:x1] = cv2.resize(a, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA) > 0; k = np.ones((3, 3), np.uint8)
    liftoff_lights(ms, LIFT_PICK[1], **dict.fromkeys([v[0] for v in LIFT_RIG] + [v[0] for v in LIFT_COCKPIT], 0.), jet=LIFT_JET['road']); far = liftoff_trace(ms, full, (cv2.dilate((liftoff_hits(ms, full) > 0).astype(np.uint8), k) > 0) & (cv2.dilate(q, k) == 0), n(LIFT_SPP[1]), s, depth=6); del ms, sc; Y._trim(); return dict(far=far, ship=ship)
def _nearest(q):
    """(distance, row, column) of the nearest true pixel of mask q."""
    D, L = cv2.distanceTransformWithLabels(1 - q.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); i = np.argwhere(q)[np.maximum(L - 1, 0)]; return D, i[..., 0], i[..., 1]
def _matte(x, bg, a):
    """Ship plate x over background plate bg with coverage a. Mixed pixels take the nearest pure ship colour (their own is polluted by the sharp background) and are blended with
    tone-mapped weights: a dark hull against a jet or the sun would alias in linear light."""
    D, i, j = _nearest(a >= 1); k = a[..., None]; s = np.where(((D > 0) & (D < 3))[..., None], x[i, j], x); p = k / (1 + 1.5 * s.max(-1, keepdims=True)); q = (1 - k) / (1 + 1.5 * bg.max(-1, keepdims=True)); return (s * p + bg * q) / (p + q)
def _shrink(x, k):
    """k x k box average in tone-mapped space: small highlights and hard contrasts keep smooth edges."""
    h, w = x.shape[:2]; q = 1 / (1 + 1.5 * x.max(-1, keepdims=True)); f = lambda v: v.reshape(h // k, k, w // k, k, -1).mean((1, 3)); return f(x * q) / f(q)
def liftoff_far(o, a, cam, t):
    """Finished background: haze and lamp glare, the hole behind the ship filled from its rim, motion streaks of camera and cars, dust, a touch of lens softness. -> dict(rgb, depth, ...)"""
    from ..environments import riyadh as Y; from ..rendering.oidn import denoise
    H, W = a.shape; o = {**o, 'rgb': denoise(o['raw'], o['alb'], o['nrm'], False)}; f = Y.finish_fog(o, cam, t=LIFTOFF_T0 + t); _, i, j = _nearest(cv2.dilate((a > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0); o = {k: (f if k == 'rgb' else o[k])[i, j] for k in ('rgb', 'alb', 'nrm', 'depth')}
    o['rgb'] = Y.motion_blur(o['rgb'], o, liftoff_cam, t, clock=LIFTOFF_T0 + t, cam_shutter=LIFT_LENS['cam'], car_shutter=LIFT_LENS['car']).astype(np.float32); return o
def _soft(x, r):
    """Disc blur of radius r px."""
    R = int(np.ceil(r + 1)); y, z = np.mgrid[-R:R + 1, -R:R + 1]; q = np.clip(r + .5 - np.hypot(z, y), 0, 1).astype(np.float32); return cv2.filter2D(x, -1, q / q.sum(), borderType=cv2.BORDER_REPLICATE) if r > .05 else x
def liftoff_dust(o, cam, X, c, t):
    """Dust blown out of the lane since ignition: a ring of billows plus thin streamers that race over the asphalt away from the point below the ship, lit by the jets from within."""
    from ..environments import riyadh as Y; from ..particles import jets as J, volumes as V
    q = LIFT_DUST; dn, _ = liftoff_jets(X, c); at = lambda i, k: (lambda s: liftoff_jets(*liftoff_ship(s))[0][i][k]); P = lambda *v: (X @ [*v, 1.])[:3]; o = V.put(o, liftoff_sheet(o, cam, X, t)); foot = P(0, 0, 0) * [1, 0, 1]
    L = np.concatenate([J.lights(dn, t, 'hover', 0., power=1.65, brightness=LIFT_JET['gain']), np.float32([[*(foot + [0, y, z]), 2.5, *(np.array([1., .60, .26]) * k * q['glow'])] for y, z, k in ((1.2, -3., 1.), (1.6, -11., .8))])])
    em = [dict(pos=at(i, 0), dir=at(i, 1), radius=.20, throttle=1., t0=-2.2 + .05 * i, reach=60.) for i in range(4)]
    pf = V.dust_puffs(em, 0., t, **q['kw']); v = pf[:, :3] - cam.pos; side = np.abs(v @ cam.r) / np.maximum(v @ cam.f, .5) * cam.focal / 36. * 2 * max(o['depth'].shape) / min(o['depth'].shape); pf[:, 12] *= 1 - q['clear'] * smooth(side, .30, .95)      # the picture opens up towards its sides
    return V.put(o, V.dust(o, cam, em, 0., Y.SUN, Y.SUN_E * q['sun'], np.array(q['sky']), t, albedo=q['albedo'], lights=L, occluders=[(P(0, .7, -1.3), P(0, .7, 1.4), .5)], half=True, puffs=pf))
def liftoff_sheet(o, cam, X, t):
    """What the craft does to the road: a soft shadow from the bright sky behind the lens, the pool of warm light of its jets, and thin dust that the downwash drives outwards in broken rings, drawn in polar
    coordinates round the point below the ship."""
    q = LIFT_SHEET; H, W = o['depth'].shape; P = cam.pos + cam.rays(W, H) * o['depth'][..., None]; on = smooth(o['nrm'][..., 1], .35, .85) * (1 - smooth(P[..., 1], .22, .45)); m = (o['depth'] > 0) & (on > .01) & (np.hypot(P[..., 0], P[..., 2]) < 70); on = on[m][:, None]; p = P[m]; v_ = p - cam.pos
    foot = X[:3, 3] * [1, 0, 1]; alt = max(X[1, 3], 0.); p = p - foot; p[:, 1] = 0; r = np.hypot(p[:, 0], p[:, 2]) + 1e-6; u = p / r[:, None]; w = g.fbm((p + foot) * .30 + [0, t * .6, 0], 1., 3, seed=61); side = np.abs(v_ @ cam.r) / np.maximum(v_ @ cam.f, .5) * cam.focal / 36. * 2 * max(H, W) / min(H, W)
    n = lambda f, l, v, s: g.fbm(np.c_[u[:, 0] * f + w * .3, (r - v * t) * l, u[:, 2] * f], 1., 4, seed=s); a = smooth(n(15., .07, 13., 62), -.04, .36) * .8 + smooth(n(26., .10, 15., 63), .0, .38) * .8; e = r + 1.1 * n(3.2, .10, 6., 64); ph = (e - q['speed'] * t) / q['pitch']; f = ph - np.floor(ph)      # e: ring radius, dented by large eddies
    ring = np.exp(-((f - .62) / np.where(f < .62, .30, .10)) ** 2) * (.35 + .9 * smooth(n(9., .05, 9., 65), -.25, .30)); a = (.3 * a + q['ring'] * ring) * smooth(r, 3., 7.) * np.exp(-r / q['reach']) * (1 - .8 * smooth(side, .55, 1.1)); a = 1 - np.exp(-q['gain'] * a)[:, None]      # sharp front, long tail: a rolling dust front
    z = g.norm((X[:3, 3] - cam.pos) * [1, 0, 1]); h = g.norm(X[:3, 2] * [1, 0, 1]); c = p - z * q['slant'] * alt; s = .7 + .30 * alt; sh = q['shadow'] * np.exp(-.5 * ((c @ h) ** 2 / (1.3 ** 2 + s * s) + (c @ [h[2], 0, -h[0]]) ** 2 / (.8 ** 2 + s * s)))[:, None]
    lit = np.array([1., .52, .19]) / (1 + (r / 7.) ** 2)[:, None]; x = o['rgb'].copy(); b = x[m] * (1 - on * sh) + on * lit * q['pool'] * (.35 + np.minimum(o['alb'][m], .3) * 3); x[m] = b * (1 - .75 * a * on) + (np.array(q['rgb']) + lit * q['glow']) * a * on * (1 - .5 * sh) * np.clip(b.max(-1, keepdims=True) / .5, .3, 1); return x.astype(np.float32)
def liftoff_fire(o, cam, dn, mn, t, half=None):
    """(radiance, transmittance) of the four belly jets and the two main engines, seen by any camera or window."""
    from ..particles import jets as J
    return J.layer(o, cam, [J.fx(o, cam, dn, t, 'hover', 0., brightness=LIFT_JET['gain']), J.fx(o, cam, mn, t, 'cruise', brightness=.5)], t, half)
def liftoff_comp(p, cam, X, c, t, **grade):
    """Background plate, dust, jets, ship and film finish. p: liftoff_plates()."""
    from ..environments import riyadh as Y; from ..particles import jets as J, volumes as V; from ..postprocessing import post; from ..rendering.oidn import denoise
    H, W = p['far']['depth'].shape; h = p['ship']; win = liftoff_window(cam, X, W, H); x0, y0, x1, y1 = win.box; K = win.k = h['depth'].shape[1] // (x1 - x0); at = np.s_[y0:y1, x0:x1]; dn, mn = liftoff_jets(X, c); a = np.zeros((H, W), np.float32); a[at] = cv2.resize(h['cover'], (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    o = liftoff_dust(liftoff_far(p['far'], a, cam, t), cam, X, c, t); o['rgb'] = _soft(np.ascontiguousarray(o['rgb'], np.float32), LIFT_LENS['coc'] * H / 1920); free = {**o, 'depth': np.where(o['depth'] > 0, o['depth'], 1e5)}
    o = V.put(o, V.heat_haze(o['rgb'], cam, free, J.haze(dn) + J.haze(mn, 'cruise'), t, strength=.22)); S, T = liftoff_fire(o, cam, dn, mn, t); out = o['rgb'] * T + S
    # the window round the craft, at K x K pixels per pixel
    x = denoise(h['raw'], h['alb'], h['nrm'], False); x = x + LIFT_LENS['toe'] * np.exp(-x.max(-1, keepdims=True) / .04)      # a trace of air light in the deepest blacks of the hull
    far = h['behind'] > 22; i, j, m, n = (int(round(v * q)) for v, q in zip(LIFT_PANE, (x1 - x0, y1 - y0) * 2)); c = np.s_[j * K:n * K, i * K:m * K]; x[c] = np.where(far[c][..., None], Y.finish_fog(dict(rgb=x[c], alb=h['alb'][c], nrm=h['nrm'][c], depth=np.where(far, h['behind'], 0)[c]), _Window(cam, W, H, (x0 + i, y0 + j, x0 + m, y0 + n), K)), x[c])      # air in front of the city behind the canopy
    bg = cv2.resize(np.ascontiguousarray(o['rgb'][at], np.float32), win.size, interpolation=cv2.INTER_LINEAR); z = np.where(h['cover'] >= 1, h['depth'], np.where(h['cover'] > 0, cv2.erode(np.where(h['cover'] >= 1, h['depth'], 99.).astype(np.float32), np.ones((3, 3))), 0)); z = np.where(z > 50, 0, z).astype(np.float32); S, T = liftoff_fire(dict(h, depth=z), win, dn, mn, t, True)
    y = _shrink(_matte(x, bg, h['cover']) * T + S, K); k = a[at][..., None]; y += LIFT_LENS['wrap'] * k * cv2.GaussianBlur(np.minimum(o['rgb'][at], 6.) * (1 - k), (0, 0), 5. * H / 1920)      # the bright sky wraps round the silhouette
    e = lambda n: smooth(np.minimum(np.arange(n), np.arange(n)[::-1]), 0, 8); w = (e(y1 - y0)[:, None] * e(x1 - x0)[None])[..., None]; w = np.maximum(w, (a[at] > 0)[..., None]); out[at] = out[at] * (1 - w) + y * w
    return post.finish(out, seed=int(round(t * 60)), **{**LIFTOFF_GRADE, **grade})
def liftoff(t, W, H, spp): return liftoff_comp(liftoff_plates(t, W, H, spp), liftoff_cam(t), *liftoff_ship(t), t)
LIFT_BOX = (-.415, -.138, .935, .292)                                             # ship window: offset of its corner from the hull centre and its size, in frame widths and heights (valid for t = 0..2)
LIFT_PANE = (.14, 0., .62, .38)                                                    # part of that window in which the city shows through the canopy
LIFT_SPP = (.375, .375)                                                             # samples of one window pixel (four per frame pixel) and of a background pixel, per nominal sample
LIFT_LENS = dict(coc=.8, wrap=.14, toe=.024, cam=1 / 80., car=1 / 50.)
LIFT_DUST = dict(sun=.10, sky=(.17, .16, .19), albedo=(.17, .15, .13), glow=110., clear=.95, kw=dict(size=.75, height=1.1, speed=22., reach=7.5, sigma=1., rate=560))
LIFT_SHEET = dict(gain=1.6, reach=18., rgb=(.42, .26, .14), glow=1., pool=.2, shadow=.6, slant=1.75, ring=2.4, pitch=4.2, speed=11.)
LIFT_JET = dict(gain=.7, lamps=12., road=1.)                                        # belly jets: brightness of the flame, power of its light on solids, factor on that for the city
LIFT_PICK = (dict(env=5., key=1.5, city=2., road=1.5, sun=1.5, rim=1.5, sky=1., dash=.3, head=.5, sill=.3, back=.3, jet=.12, craft=.05, ry_=.3), dict(env=8., jet=.2, craft=.01, ry_=.6))      # share of the light samples: ship plate, city plate
SHOTS = dict(liftoff=liftoff)
