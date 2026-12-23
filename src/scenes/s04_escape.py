"""Scene 4 (16-20 s) 'Escape': the finished spacecraft leaves Riyadh. SHOTS[name](t, W, H, spp) -> display-referred image, t = seconds inside the shot.
liftoff: 2 s tracking shot. The ship climbs from 5 to 20 m above the boulevard on its four belly jets, turns into its heading and folds its legs away."""
import functools, numpy as np, cv2, numba as nb, mitsuba as mi
from scipy.interpolate import CubicSpline
from ..core import geo as g
from ..core.timeline import smooth, smoother
from ..particles.volumes import _ss, _tri

# ================================================================== shot 'liftoff'
LIFTOFF_T0 = 14.6                                                                 # film time of the shot, drives the traffic
LIFTOFF_GRADE = dict(exposure=.02, contrast=1.30, sat=1.02, split=((.74, 1., 1.36), (1.02, 1., .97)), bloom_s=.11, bloom_t=1.1, vignette=.26, ca=.0005, grain=.008)
_ALT = CubicSpline([-2.4, -1.9, -1.0, 0., 1., 2.], [0., .05, .85, 2.7, 5.9, 13.2], bc_type=((1, 0.), 'not-a-knot'))      # hull height above its parked height: slow to break loose, then a steady pull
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
def _ramp_tex(rgb, soft=(.35, .30), n=64):
    """Radiance picture of a softbox whose edges fall off, so its reflection ends in a gradient instead of a hard cut."""
    e = lambda s: smooth(1 - np.abs(np.linspace(-1, 1, n)), 0, s) if s else np.ones(n); return (np.outer(e(soft[1]), e(soft[0]))[..., None] * np.asarray(rgb)).astype(np.float32)
def liftoff_panel(sc, name, c, look, along, size, rgb, soft=(.35, .6)):
    """Gradient light panel at c facing `look`; size = (length along `along`, width)."""
    from ..rendering.render import ST
    c, look, along = (np.asarray(q, float) for q in (c, look, along)); n = g.norm(look - c); u = g.norm(along - n * (along @ n)); v = np.cross(n, u); m = np.eye(4); m[:3, 0] = u * size[0] / 2; m[:3, 1] = v * size[1] / 2; m[:3, 2] = n; m[:3, 3] = c
    return sc.light(name, {'type': 'rectangle', 'to_world': ST(m), 'emitter': {'type': 'area', 'radiance': {'type': 'bitmap', 'bitmap': mi.Bitmap(_ramp_tex(rgb, soft)), 'raw': True}}, 'bsdf': {'type': 'null'}})
def liftoff_rig(sc, X, cam):
    """Beauty light that flies with the craft, laid out in (right, up, towards camera) metres around the hull centre. The flank mirrors what stands to the right of the ship, so a long
    strip there draws the horizon line along the body. Panels stay outside the frame (the feature buffers would see them)."""
    o = (X @ [0, .85, 0, 1.])[:3]; r, b = g.norm(cam.r * [1, 0, 1]), g.norm((cam.pos - o) * [1, 0, 1]); D = lambda q: X[:3, 2] if q == 'hull' else r * q[0] + b * q[2] + [0, q[1], 0]
    for n, c, look, along, size, rgb, k, soft in LIFT_RIG: liftoff_panel(sc, n, o + D(c), o + D(look), D(along), size, np.asarray(rgb) * k, soft)
    for n, p, I in LIFT_COCKPIT: sc.light(n, {'type': 'point', 'position': (X @ [*p, 1.])[:3].tolist(), 'intensity': {'type': 'rgb', 'value': [float(v) for v in I]}})
LIFT_RIG = [  # name, centre, aim, long axis, (length, width), colour, radiance, edge softness (length, width)
    ('key', (-2.2, 4.4, 4.0), (0, .1, 0), 'hull', (6.0, 2.2), (.89, 1., .95), 8.4, (.4, .8)),                                                            # dusk sky behind the camera: the fill, a stop under round 1
    ('line', (5.2, -1.2, 3.0), (0, 0, 0), (-.55, 0, .83), (9., 2.4), (1., .82, .64), 2.6, (.3, 1.)), ('low', (1.2, -2.9, 3.6), (.2, 0, 0), (1, 0, 0), (6.5, 2.2), (1., .74, .48), 1.5, (.4, .8)),
    ('sun', (7.0, 3.2, -3.9), (0, .4, 0), (0, 1, 0), (2.4, .9), (1., .69, .36), 165., (.3, .4)), ('rim', (3.4, 10.6, -4.2), (0, .5, 0), (1, 0, .3), (5., 1.8), (1., .70, .40), 62., (.4, .5)),
    ('road', (3.6, -3.4, 1.9), (.2, 0, 0), (1, 0, -.9), (6., 2.0), (1., .74, .48), 1.3, (.4, .8))]     # the low sun, behind right: hot edges on canopy, box, wing and hull
LIFT_COCKPIT = [('dash0', (.14, 1.21, .66), (.42, .52, .62)), ('dash1', (-.16, 1.21, .66), (.42, .52, .62)), ('head', (.34, 1.62, .50), (1.7, 1.75, 1.8)), ('sill0', (.40, 1.40, .42), (.40, .39, .37)), ('sill1', (.34, 1.10, .40), (.22, .21, .20))]  # cabin light on the rider (hull frame, unlifted)
LIFT_GLOW = dict(at=(.10, .42, 1.0), I=(.34, .26, .42), rgb=(1., .56, .22))        # light of each belly jet: distances below the nozzle (m), intensities, colour
@functools.lru_cache(None)
def _nozzles():
    from ..vehicles import hero
    f = lambda L: [(np.r_[a + [0, hero.lift(1.), 0], 1.], np.asarray(d, float), r) for a, d, r in L]; return f(hero.down_nozzles(1.)), f(hero.nozzles(1.))
def liftoff_jets(X, c):
    """World-space belly jets and main nozzles [(pos, dir, radius, throttle)]."""
    f = lambda L, h: [((X @ a)[:3], X[:3, :3] @ d, r, q) for (a, d, r), q in zip(L, h)]; dn, mn = _nozzles(); return f(dn, [c['jets'] * q for q in c['trim']]), f(mn, [c['throttle']] * 2)
LIFT_GLASS = []; LIFT_POLA = .55                                                 # scene ids of the canopy panes; polarising filter: the share of their reflections that reaches the film
HIDDEN = ('wheel_f', 'wheel_r', 'engine', 'exhaust', 'chain', 'swing', 'shock', 'fork_lo')      # motorcycle parts sealed inside the closed hull
def liftoff_craft(sc, X, c, t):
    """Ship and rider as finished Mitsuba meshes; every numpy copy and texture cache is dropped again (saves about 1 GB, the box is shared)."""
    from ..characters import rider, human; from ..environments import riyadh as Y; from ..rendering import materials as M; from ..rendering.render import Scene, to_mi; from ..vehicles import hero, hero_ship
    q = Scene(); q.add_parts(hero.parts(1., throttle=c['throttle'], jets=c['jets'], gear=c['gear'], flap=c['flap'], skip=HIDDEN), X @ g.T(0, hero.lift(1.), 0)); q.add_parts(rider.parts(pose='ride', t=t, **hero.rider_kw(1., root=X)))
    [q.items.pop(id(M.get('stencil_' + k)), None) for k in 'ky']; st = id(M.get('stencil_w'))      # markings sit .6 mm above the plates: metres up in the air the ray offset is larger and the tiles turn black, so lift them clear of it
    glass = id(M.get('canopy_glass')); LIFT_GLASS.clear(); clear = M.Mat(raw={'type': 'thindielectric', 'int_ior': 1.42, 'specular_transmittance': {'type': 'rgb', 'value': [.95] * 3}, 'specular_reflectance': {'type': 'rgb', 'value': [LIFT_POLA] * 3}})
    for k, (mat, ms) in enumerate(q.items.values()):
        m = g.join(ms)
        if id(mat) == st: m = g.Mesh(m.V + m.N * 1.8e-4 * (1 + np.abs(m.V).max()), m.F, m.N, m.UV)
        if id(mat) == glass: mat = clear; LIFT_GLASS.append(f'craft{k}')
        sc.extra[f'craft{k}'] = to_mi(m, mat, k)
    del q, mat, ms, m; hero._dyn.clear(); [f.cache_clear() for m in (M, hero, hero_ship, rider, human) for f in [*vars(m).values(), *M.REG.values()] if hasattr(f, 'cache_clear')]; Y._trim()
def _slim():
    """The BSDFs own their textures by now: drop the numpy originals and helper caches of the city module."""
    from ..environments import riyadh as Y
    for m in Y.MATS.values():
        if m._b is not None: m.__dict__.update({k: 0. for k, v in m.__dict__.items() if isinstance(v, np.ndarray)})
    [f.cache_clear() for f in vars(Y).values() if hasattr(f, 'cache_clear')]; Y._trim()
def liftoff_city(cam):
    """City meshes this camera can use: everything in a widened view cone or within 50 m of the craft, plus the towers just behind the lens for the reflections. Halves the memory of the full set."""
    from ..environments import riyadh as Y
    D = {}; emi = []; f = cam.f * [1, 0, 1] / np.linalg.norm(cam.f * [1, 0, 1]); cs = np.cos(np.radians(24.))
    for tag, fn in (('towers', Y.towers), ('street', lambda: Y.street(True))):
        for k, (V, F, N, U) in Y._cached(tag, fn).items():
            q = V[F].mean(1) - cam.pos; r = np.hypot(q[:, 0], q[:, 2]); keep = ((q[:, 0] * f[0] + q[:, 2] * f[2]) > cs * r) | (r < 50) | ((tag == 'towers') & (q[:, 2] < 170) & (r < 330))
            if tag == 'street': keep &= (r > 26) | (V[F, 1].min(1) < 1.6) | (q[:, 0] * f[0] + q[:, 2] * f[2] < 0)                       # no twigs or lamp arms brushing past the lens
            keep |= np.ptp(V[F], axis=1).max(1) > 9.                                                   # big ground and wall quads: their centre says little
            if not keep.any(): continue
            u, F = np.unique(F[keep], return_inverse=True); a = V[u], F.reshape(-1, 3).astype(np.uint32), None if N is None else N[u], U[u]
            if k == 'emis': emi.append(a)
            else: D[f'ry_{tag}_{k}'] = Y._mi_mesh(f'ry_{tag}_{k}', a, Y.mat(k.rstrip('~')))
    c = np.cumsum([0] + [len(a[0]) for a in emi]); D['ry_emis'] = Y._mi_mesh('ry_emis', (np.concatenate([a[0] for a in emi]), np.concatenate([a[1] + int(q) for a, q in zip(emi, c)]), np.concatenate([a[2] for a in emi]), np.concatenate([a[3] for a in emi])), props=Y._emi_props(.10)); return D
def liftoff_scene(t):
    from ..environments import riyadh as Y; from ..rendering.render import Scene
    X, c = liftoff_ship(t); cam = liftoff_cam(t); sc = Scene(); liftoff_craft(sc, X, c, t); Y._ST[False, True] = liftoff_city(cam); Y.build(sc, LIFTOFF_T0 + t, far=False, eye=cam.pos, near=True); Y._ST.clear(); _slim(); liftoff_rig(sc, X, cam); dn, mn = liftoff_jets(X, c)
    for i, (p, d, r, h) in enumerate(dn):
        for j, (a, k) in enumerate(zip(LIFT_GLOW['at'], LIFT_GLOW['I'])): sc.light(f'jet{i}{j}', {'type': 'point', 'position': [float(v) for v in p + d * a], 'intensity': {'type': 'rgb', 'value': [float(v) * k * h for v in LIFT_GLOW['rgb']]}})
    return sc, cam, X, c
class _Window(object):
    """Part (x0, y0, x1, y1, in pixels of a W x H frame) of a camera's picture as its own small film with k x k pixels per frame pixel. Only the principal point differs from a full frame, so nothing recompiles while the
    box keeps its size. Works wherever a Camera is expected for rays(), dict() and the volume marchers."""
    def __init__(s, cam, W, H, box, k): s.__dict__.update(cam.__dict__); s.cam, s.W, s.H, s.box, s.k = cam, W, H, box, k; s.focal = cam.focal * max(W, H) / max(box[2] - box[0], box[3] - box[1])
    size = property(lambda s: ((s.box[2] - s.box[0]) * s.k, (s.box[3] - s.box[1]) * s.k))
    def rays(s, w, h, dx=.5, dy=.5):
        q = 36. / s.cam.focal / max(s.W, s.H); x0, y0, x1, y1 = s.box; X, Y = np.meshgrid(((np.arange(w) + dx) / w * (x1 - x0) + x0 - s.W / 2) * q, -((np.arange(h) + dy) / h * (y1 - y0) + y0 - s.H / 2) * q); return g.norm(s.f + X[..., None] * s.r + Y[..., None] * s.u)
    def dict(s, w, h):
        x0, y0, x1, y1 = s.box; d = s.cam.dict(w, h); d.update(fov=float(2 * np.degrees(np.arctan(18. / s.cam.focal * (x1 - x0) / max(s.W, s.H)))), fov_axis='x', principal_point_offset_x=float(((x0 + x1) / 2 - s.W / 2) / (x1 - x0)), principal_point_offset_y=float(((y0 + y1) / 2 - s.H / 2) / (y1 - y0))); return d
def liftoff_window(cam, W, H, k=2):
    """The part of the frame that holds the tracked ship during the whole shot, supersampled k x k."""
    a = LIFT_BOX; q = lambda v, n: int(round(v * n / 4)) * 4; return _Window(cam, W, H, (q(a[0], W), q(a[1], H), q(a[2], W), q(a[3], H)), k)
def liftoff_shoot(ms, cam, w, h, spp, seed):
    """Path trace a compiled scene without denoising."""
    from ..environments import riyadh as Y; from ..rendering.render import render
    Y._trim(); o = render(ms, cam, w, h, spp, 8, True, seed, False); o.pop('rgb'); return o
def liftoff_see(ms, win, near=22., n=3):
    """Geometry seen by the window: 'cover' = exact pixel coverage (n x n samples) of everything closer than `near`, i.e. of the tracked ship; 'behind' = distance of the first thing behind the canopy glass (0: sky or no glass)."""
    import drjit as dr
    w, h = win.size; acc = np.zeros(h * w, np.float32); o = mi.Point3f(*[float(v) for v in win.pos]); C = lambda v: mi.Float(np.ascontiguousarray(v, np.float32).ravel()); ray = lambda d: mi.Ray3f(o, mi.Vector3f(C(d[..., 0]), C(d[..., 1]), C(d[..., 2])))
    for q in range(n * n): r = ray(win.rays(w, h, (q % n + .5) / n, (q // n + .5) / n)); r.maxt = mi.Float(near); acc += np.array(dr.select(ms.ray_test(r), mi.Float(1.), mi.Float(0.)))
    r = ray(win.rays(w, h)); glass = [mi.ShapePtr(s) for s in ms.shapes() if s.id() in LIFT_GLASS]; far = mi.Float(0.); hit = mi.Bool(False); go = mi.Bool(True)
    for _ in range(6):
        q = ms.ray_intersect_preliminary(r, coherent=True); is_ = mi.Bool(False)
        for s in glass: is_ |= q.shape == s
        is_ &= q.is_valid() & go; far = dr.select(go & ~is_ & hit, dr.select(q.is_valid(), far + q.t, 0.), dr.select(is_, far + q.t + 2e-3, far)); hit |= is_; go &= is_; r.o = dr.select(is_, r(q.t + 2e-3), r.o); dr.eval(far, hit, go, r)
    return dict(cover=(acc / n ** 2).reshape(h, w), behind=np.where(np.array(hit), np.array(far), 0).reshape(h, w).astype(np.float32))
def liftoff_plates(t, W, H, spp):
    """Everything path traced: 'far' the whole frame at half the samples (it ends up behind a lens blur), 'ship' the window round the craft with four pixels per frame pixel."""
    from ..environments import riyadh as Y
    sc, cam, X, c = liftoff_scene(t); ms = sc.build(); sc.extra.clear(); sc.items.clear(); s = int(round(t * 60)); win = liftoff_window(cam, W, H); see = liftoff_see(ms, win)
    ship = {**liftoff_shoot(ms, win, *win.size, max(1, round(spp / 2)), s + 7), **see}; far = liftoff_shoot(ms, cam, W, H, max(2, round(spp / 2)), s); del ms, sc; Y._trim(); return dict(far=far, ship=ship)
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
def liftoff_marks(out, paint=(.62, .62, .60)):
    """The stencil tiles report their paint as guide albedo over the whole tile, so the denoiser smears lettering into a grey card: denoise with the albedo of the plate around them."""
    from ..rendering.oidn import denoise
    m = (np.abs(out['alb'] - np.float32(paint)).max(-1) < .02) & (out['cover'] >= 1); alb, nrm = out['alb'], out['nrm']
    if m.any(): m = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; _, i, j = _nearest(~m); alb = np.where(m[..., None], alb[i, j], alb)
    return denoise(out['raw'], np.ascontiguousarray(alb), nrm)
def liftoff_far(o, a, cam, t):
    """Finished background: haze and lamp glare, the hole behind the ship filled from its rim, motion streaks of camera and cars, dust, a touch of lens softness. -> dict(rgb, depth, ...)"""
    from ..environments import riyadh as Y; from ..rendering.oidn import denoise
    H, W = a.shape; o = {**o, 'rgb': denoise(o['raw'], o['alb'], o['nrm'])}; f = Y.finish_fog(o, cam, t=LIFTOFF_T0 + t); _, i, j = _nearest(cv2.dilate((a > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0); o = {k: (f if k == 'rgb' else o[k])[i, j] for k in ('rgb', 'alb', 'nrm', 'depth')}
    o['rgb'] = Y.motion_blur(o['rgb'], o, liftoff_cam, t, clock=LIFTOFF_T0 + t, cam_shutter=LIFT_LENS['cam'], car_shutter=LIFT_LENS['car']).astype(np.float32); return o
def _soft(x, r):
    """Disc blur of radius r px."""
    R = int(np.ceil(r + 1)); y, z = np.mgrid[-R:R + 1, -R:R + 1]; q = np.clip(r + .5 - np.hypot(z, y), 0, 1).astype(np.float32); return cv2.filter2D(x, -1, q / q.sum(), borderType=cv2.BORDER_REPLICATE) if r > .05 else x
def liftoff_dust(o, cam, X, c, t):
    """Dust blown out of the lane since ignition: a ring of billows plus thin streamers that race over the asphalt away from the point below the ship, lit by the jets from within."""
    from ..environments import riyadh as Y; from ..particles import volumes as V
    q = LIFT_DUST; dn, _ = liftoff_jets(X, c); at = lambda i, k: (lambda s: liftoff_jets(*liftoff_ship(s))[0][i][k]); P = lambda *v: (X @ [*v, 1.])[:3]; o = V.put(o, liftoff_sheet(o, cam, t)); foot = P(0, 0, 0) * [1, 0, 1]
    L = np.concatenate([V.plume_lights(dn, 1., 'gold'), np.float32([[*(foot + [0, y, z]), 2.5, *(np.array([1., .60, .26]) * k * q['glow'])] for y, z, k in ((1.2, -3., 1.), (1.6, -11., .8))])])
    em = [dict(pos=at(i, 0), dir=at(i, 1), radius=.20, throttle=1., t0=-2.2 + .05 * i, reach=60.) for i in range(4)]
    pf = V.dust_puffs(em, 0., t, **q['kw']); v = pf[:, :3] - cam.pos; side = np.abs(v @ cam.r) / np.maximum(v @ cam.f, .5) * cam.focal / 36. * 2 * max(o['depth'].shape) / min(o['depth'].shape); pf[:, 12] *= 1 - q['clear'] * smooth(side, .30, .95)      # the picture opens up towards its sides
    return V.put(o, V.dust(o, cam, em, 0., Y.SUN, Y.SUN_E * q['sun'], np.array(q['sky']), t, albedo=q['albedo'], lights=L, occluders=[(P(0, .7, -1.3), P(0, .7, 1.4), .5)], half=True, puffs=pf))
def liftoff_sheet(o, cam, t):
    """Thin veils of dust on the road, drawn in polar coordinates round the point below the ship, and the warm light of the jets on it."""
    q = LIFT_SHEET; H, W = o['depth'].shape; P = cam.pos + cam.rays(W, H) * o['depth'][..., None]; m = (o['depth'] > 0) & (P[..., 1] < .30) & (o['nrm'][..., 1] > .5) & (np.hypot(P[..., 0], P[..., 2]) < 70); p = P[m]; r = np.hypot(p[:, 0], p[:, 2]) + 1e-6; u = p / r[:, None]; w = g.fbm(p * .30 + [0, t * .6, 0], 1., 3, seed=61)
    n = lambda f, l, v, s: g.fbm(np.c_[u[:, 0] * f + w * .3, (r - v * t) * l, u[:, 2] * f], 1., 4, seed=s); a = smooth(n(15., .07, 13., 62), -.04, .36) * .8 + smooth(n(44., .12, 17., 63), .0, .38) * .8; v_ = p - cam.pos; side = np.abs(v_ @ cam.r) / np.maximum(v_ @ cam.f, .5) * cam.focal / 36. * 2 * max(H, W) / min(H, W); a = 1 - np.exp(-q['gain'] * a * smooth(r, 3., 9.) * np.exp(-r / q['reach']) * (1 - .9 * smooth(side, .40, 1.)))
    glow = np.array([1., .62, .28]) * q['glow'] / (1 + (r / 11.) ** 2)[:, None]; x = o['rgb'].copy(); x[m] = x[m] * (1 - .8 * a[:, None]) + (np.array(q['rgb']) + glow) * a[:, None]; return x.astype(np.float32)
@nb.njit(parallel=True, cache=True, fastmath=True)
def _jet(O, D, Z, J, Q, T, t):
    """Supersonic lift jets. Q rows: 0-2 exit | 3-5 axis | 6-8 u | 9-11 v | 12 radius R | 13 throttle | 14 seed | 15 length in R. Everything in units of R: a blue-white core that tapers to a needle, a train of shock
    diamonds that shrinks and fades downstream, a thin blue sheath at the lip and a torn tail that burns warm where it mixes with the air. -> (n, 2, 4) like the layers of particles.volumes"""
    n = len(D); V = np.zeros((n, 2, 4), np.float32); V[..., 3] = 1.
    for r in nb.prange(n):
        for q in range(len(Q)):
            R = Q[q, 12]; h = Q[q, 13]; sd = Q[q, 14]; L = Q[q, 15]; ox = (O[0] - Q[q, 0]) / R; oy = (O[1] - Q[q, 1]) / R; oz = (O[2] - Q[q, 2]) / R
            a0 = ox * Q[q, 3] + oy * Q[q, 4] + oz * Q[q, 5]; b0 = ox * Q[q, 6] + oy * Q[q, 7] + oz * Q[q, 8]; c0 = ox * Q[q, 9] + oy * Q[q, 10] + oz * Q[q, 11]; a1 = D[r, 0] * Q[q, 3] + D[r, 1] * Q[q, 4] + D[r, 2] * Q[q, 5]; b1 = D[r, 0] * Q[q, 6] + D[r, 1] * Q[q, 7] + D[r, 2] * Q[q, 8]; c1 = D[r, 0] * Q[q, 9] + D[r, 1] * Q[q, 10] + D[r, 2] * Q[q, 11]
            A = b1 * b1 + c1 * c1 + 1e-9; B = b0 * b1 + c0 * c1; disc = B * B - A * (b0 * b0 + c0 * c0 - 2.7 ** 2)
            if disc <= 0: continue
            disc = np.sqrt(disc); s0 = (-B - disc) / A; s1 = min((-B + disc) / A, Z[r, 1] / R); zn = Z[r, 0] / R; m = max(8, int((s1 - s0) / .13)); ds = (s1 - s0) / m
            if s0 >= s1 or a0 + a1 * s0 < -1. or a0 + a1 * s0 > L * 1.05: continue
            for i in range(m):
                s = s0 + (i + J[r]) * ds; x = a0 + a1 * s; y = b0 + b1 * s; z = c0 + c1 * s
                if x < 0 or x > L: continue
                tl = x / L; w = min(tl / .5, 1.); ro = (1. + .55 * (1 - np.exp(-x / 1.6))) * (1 - .30 * tl); U = x * .030 - t * 3.3 + sd; k = .75 * w * w; y += k * (_tri(T, U * .55, sd, .31, 0) - .5) * 2; z += k * (_tri(T, U * .55, .67, sd, 0) - .5) * 2; rho = np.sqrt(y * y + z * z)
                if rho > ro * 1.7: continue
                n0 = _tri(T, U, y * .16 + sd, z * .16, 0) - .5; n1 = _tri(T, U * 2.4, y * .42, z * .42 + sd, 3) - .5; rn = rho * (1 - w * (1.0 * n0 + .35 * n1)); g_ = rn / ro; lim = 1 - _ss(.72 - .40 * tl, 1.05, g_)
                ph = x / (4.2 * (1 - .35 * tl)); f = ph - np.floor(ph); d = abs(f - .55) * 2; am = np.exp(-ph * .36) * _ss(0., .4, ph) * (1 - _ss(.50, .80, tl)); rc = .52 * (1 - .72 * min(tl / .8, 1.)) * (1. + .30 * am * (d - .5)); core = np.exp(-(rn / rc) ** 2) * (.30 + 1.3 * np.exp(-tl / .16)) * (1 - _ss(.45, .85, tl)) * (1. - .55 * am * d)       # the core pinches and dims between the shock discs
                dia = am * max(0., 1 - d * 1.05 - rn * 1.25) ** 1.4; obl = am * np.exp(-((rn - .80 * min(d, 1.)) / .10) ** 2) * (1 - _ss(.6, .9, rn))
                sheath = np.exp(-((g_ - .74) / .20) ** 2) * np.exp(-tl / .40) * max(0., .6 + .9 * n1 + 1.1 * n0); tail = np.exp(-(g_ / .62) ** 2) * _ss(.12, .55, tl) * (1 - _ss(.45, .95, tl * (1 - 1.1 * n0 - .4 * n1))) * (1 - _ss(.70, 1., tl)) * max(0., .55 + 2.0 * n0 + .3 * n1); c = _ss(.38, .85, tl + .25 * n0)
                e = h * ds * lim * (1. if s < zn else 0.); e1 = h * ds * lim
                for a, b in ((0, e), (1, e1)): V[r, a, 0] += b * (1.15 * core + 12. * dia + .16 * obl + .05 * sheath + tail * (.20 + .70 * c)); V[r, a, 1] += b * (1.75 * core + 12. * dia + .36 * obl + .20 * sheath + tail * (.24 + .06 * c)); V[r, a, 2] += b * (2.8 * core + 12.6 * dia + .85 * obl + .70 * sheath + tail * (.42 - .36 * c))
    return V
def liftoff_fire(o, cam, dn, mn, t, half=None):
    """(radiance, transmittance) of the four belly jets and the two main engines, seen by any camera or window."""
    from ..particles import volumes as V
    f32 = lambda a: np.ascontiguousarray(a, np.float32); T_ = V._tex(); Q = []
    for i, (p, d, r, h) in enumerate(dn): F = g.frame(g.norm(d)); Q.append([*p, *g.norm(d), *F[:3, 0], *F[:3, 1], r * LIFT_JET['radius'], h * LIFT_JET['gain'], .13 + .37 * i, LIFT_JET['length'] * (.35 + .65 * h)])
    Q = f32(Q); O = f32(cam.pos); S, T = V.solve(o, cam, lambda D, Z, J: _jet(O, D, Z, J, Q, T_, float(t)), t, half); m = V.plume_fx(o, cam, [(p, d, r * .8, h) for p, d, r, h in mn], t, 'gold', length=.45, brightness=.35); s, x = V.solve(o, cam, lambda D, Z, J: m(D, Z, J)[0], t, half); return S * x + s, T * x
def liftoff_comp(p, cam, X, c, t, **grade):
    """Background plate, dust, jets, ship and film finish. p: liftoff_plates()."""
    from ..environments import riyadh as Y; from ..particles import volumes as V; from ..postprocessing import post
    H, W = p['far']['depth'].shape; h = p['ship']; win = liftoff_window(cam, W, H); x0, y0, x1, y1 = win.box; K = win.k; at = np.s_[y0:y1, x0:x1]; dn, mn = liftoff_jets(X, c); a = np.zeros((H, W), np.float32); a[at] = cv2.resize(h['cover'], (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    o = liftoff_dust(liftoff_far(p['far'], a, cam, t), cam, X, c, t); o['rgb'] = _soft(np.ascontiguousarray(o['rgb'], np.float32), LIFT_LENS['coc'] * H / 1920); free = {**o, 'depth': np.where(o['depth'] > 0, o['depth'], 1e5)}
    o = V.put(o, V.heat_haze(o['rgb'], cam, free, [(q, d, r * 1.9, 2.8, 1.3) for q, d, r, k in dn] + [(q, d, r, 2.6) for q, d, r, k in mn], t, strength=.22)); S, T = liftoff_fire(o, cam, dn, mn, t); out = o['rgb'] * T + S
    # the window round the craft, at K x K pixels per pixel
    x = liftoff_marks(h); x = x + LIFT_LENS['toe'] * np.exp(-x.max(-1, keepdims=True) / .04)      # a trace of air light in the deepest blacks of the hull
    far = h['behind'] > 22; air = Y.finish_fog({**h, 'rgb': x, 'depth': np.where(far, h['behind'], 0), 'nrm': h['nrm']}, win) if far.any() else x; x = np.where(far[..., None], air, x)
    bg = cv2.resize(np.ascontiguousarray(o['rgb'][at], np.float32), win.size, interpolation=cv2.INTER_LINEAR); z = np.where(h['cover'] >= 1, h['depth'], np.where(h['cover'] > 0, cv2.erode(np.where(h['cover'] >= 1, h['depth'], 99.).astype(np.float32), np.ones((3, 3))), 0)); z = np.where(z > 50, 0, z).astype(np.float32); S, T = liftoff_fire(dict(h, depth=z), win, dn, mn, t, True)
    y = _shrink(_matte(x, bg, h['cover']) * T + S, K); k = a[at][..., None]; y += LIFT_LENS['wrap'] * k * cv2.GaussianBlur(np.minimum(o['rgb'][at], 6.) * (1 - k), (0, 0), 5. * H / 1920)      # the bright sky wraps round the silhouette
    e = lambda n: smooth(np.minimum(np.arange(n), np.arange(n)[::-1]), 0, 8); w = (e(y1 - y0)[:, None] * e(x1 - x0)[None])[..., None]; w = np.maximum(w, (a[at] > 0)[..., None]); out[at] = out[at] * (1 - w) + y * w
    return post.finish(out, seed=int(round(t * 60)), **{**LIFTOFF_GRADE, **grade})
def liftoff(t, W, H, spp): return liftoff_comp(liftoff_plates(t, W, H, spp), liftoff_cam(t), *liftoff_ship(t), t)
LIFT_BOX = (.01, .485, .965, .84)                                                 # frame fractions, valid for t = 0..2
LIFT_LENS = dict(coc=.8, wrap=.14, toe=.024, cam=1 / 80., car=1 / 50.)
LIFT_DUST = dict(sun=.10, sky=(.17, .16, .19), albedo=(.46, .42, .37), glow=110., clear=.95, kw=dict(size=.75, height=1.1, speed=22., reach=7.5, sigma=1., rate=560))
LIFT_SHEET = dict(gain=2.2, reach=22., rgb=(.50, .32, .17), glow=1.1)
LIFT_JET = dict(radius=1.12, length=27., gain=1.)                                    # belly jets: exit radius (of the nozzle), length in radii at full throttle, brightness
SHOTS = dict(liftoff=liftoff)
