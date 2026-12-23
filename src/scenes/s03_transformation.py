"""Scene 3 (10-16 s) 'Transformation': the parked motorcycle unfolds into the spacecraft on the boulevard at sunset.
SHOTS['main'](t, W, H, spp), t = 0..6 s inside the scene; poster frame t = 2.55 (p .373). The first half of the file is the street stage it shares with s02 'rider':
film() renders temporal sub-frames one after the other (real motion blur, one BVH in memory at a time), seat_rider() poses the rider, silk() is a soft-edged light."""
import functools, cv2, numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from ..characters import rider as RD
from ..core import geo as g
from ..core.timeline import clamp, lerp, rng, smooth, smoother
from ..environments import riyadh as Y
from ..particles import jets as J, sparks as K, volumes as V
from ..postprocessing import post
from ..rendering.oidn import denoise
from ..rendering.render import Camera, Scene, mi, render, ST
from ..vehicles import hero

# ================================================================== street stage
T0 = 26.2                                      # traffic clock at the start of the shot: an open sun line, two cars coming up in the next lane
PARK = dict(pos=(0., 0., 0.), yaw=-38.)        # pulled in towards the kerb
A = lambda *v: np.array(v, float)
LEAN, STEER = 13., .20                         # parked bike: lean on the rider's leg (deg), bars turned (rad)
SOLE = .004                                    # height of the boot sole above the road in the parked pose
def parked(lean=0., y=0., yaw=None):
    """World matrix of the vehicle at the kerb; lean > 0 tips it to its left about the tyre line."""
    return g.T(*PARK['pos']) @ g.R('y', PARK['yaw'] if yaw is None else yaw) @ g.R('z', -lean) @ g.T(0, y, 0)
@functools.lru_cache(None)
def _treads(): return {n: g.join([m for m, k in hero.build()[0][n] if k == 'rubber_road']).V[::3] for n in ('wheel_f', 'wheel_r')}
def settle(X, sink=.009, **k):
    """X lowered and pitched by the fraction of a degree that puts both tyres `sink` metres into the road plane (rest() then flattens them). k: transform arguments of hero.parts."""
    Q = hero.transforms(0., **k)
    for _ in range(2): (yf, zf), (yr, zr) = ((lambda V: (V[:, 1].min(), (np.linalg.inv(X) @ [*V[V[:, 1].argmin()], 1])[2]))(_treads()[n] @ (X @ Q[n])[:3, :3].T + (X @ Q[n])[:3, 3]) for n in ('wheel_f', 'wheel_r')); a = (yf - yr) / (zf - zr); X = g.T(0, -(yr - a * zr) - sink, 0) @ X @ g.R('x', np.degrees(a))
    return X
def rest(parts, X):
    """Vehicle parts in world space, tyres flattened against the road (y = 0): rubber below the plane is pressed onto it and bulges sideways a little."""
    from ..rendering import materials as M
    tyre, o = M.get('rubber_road'), []
    for m, k in parts:
        m = m.tf(X)
        if k is tyre and m.V[:, 1].min() < .02:
            V = m.V.copy(); c = V[V[:, 1] < .004]
            if len(c): c = c.mean(0); d = np.linalg.norm((V - c) * [1, 1, 1], axis=1); q = np.exp(-(d / .055) ** 2) * (V[:, 1] > .002); h = (V - c) * [1, 0, 1]; ax = g.norm((X @ [1, 0, 0, 0])[:3] * [1, 0, 1]); V += ax * ((h @ ax) * .10 * q)[:, None]; V[:, 1] = np.maximum(V[:, 1], .0006); m = g.Mesh(V, m.F, m.N, m.UV)
        o.append((m, k))
    return o
@functools.lru_cache(4)
def _dusk(gain, az, el, width):
    class Cap: env_array = staticmethod(lambda x: x)
    x = Y.sky_env(Cap()); H, W = x.shape[:2]; e, a = np.radians(90 - 180 * (np.arange(H) + .5) / H)[:, None], ((np.arange(W) + .5) / W * 2 * np.pi)[None]; c, s = np.radians(el), np.radians(az)
    th = np.degrees(np.arccos(np.clip(np.cos(e) * np.cos(c) * np.cos(a - s) + np.sin(e) * np.sin(c), -1, 1))); f = np.exp(-(th / width) ** 2) * smooth(np.degrees(e), 0., 7.) * smooth(-np.cos(a) * np.cos(e), -.68, .05); return (x * (1 + 1.4 * gain * f[..., None]) + np.float32([.57, .555, .60]) * (gain * f)[..., None]).astype(np.float32)
def dusk(sc, gain=1., az=195., el=46., width=74.):
    """The fill of the shot is the evening sky itself: the dome behind the camera (az from -Z towards +X, el, degrees) is lifted by a wide smooth lobe, so glass, visor and paint mirror sky and clouds instead of a lamp. The part of the sky that the camera sees is left alone: it has to match the sky that finish_fog() puts behind the city."""
    sc.env_array(_dusk(gain, az, el, width)); sc.extra['env']['sampling_weight'] = 8.; return sc
def silk(sc, pos, look, w, h, rgb, edge=.32, name=None):
    """Large diffused light: a rectangle whose brightness falls off towards its borders, so its reflection in paint has no hard outline."""
    n = 48; u = np.abs((np.arange(n) + .5) / n * 2 - 1); f = 1 - smooth(u, 1 - 2 * edge, 1.); im = (f[None] * f[:, None])[..., None] * np.asarray(rgb, float); sc.n += 1
    return sc.light(name or f'silk{sc.n}', {'type': 'rectangle', 'to_world': ST().look_at(list(map(float, pos)), list(map(float, look)), [.013, 1, .017]).scale([w / 2, h / 2, 1]), 'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': 0}}, 'emitter': {'type': 'area', 'radiance': {'type': 'bitmap', 'bitmap': mi.Bitmap(im.astype(np.float32)), 'raw': True}}})
def horizon(sc, x, y, z0, z1, band, line, glow, h=1.6):
    """Painted light beside the vehicle (plane x, facing -x, lower edge at height y): a long thin band (`band` metres tall, crisp below, softer above) under a faint glow, like the last light over a dark road.
    The varnish mirrors it as one clean line along the shoulder of the flank. The band is thin on purpose: a tall light would fill the pigment more than it shows in the varnish, which looks like clay."""
    n = 160; v = (np.arange(n) + .5) / n; w = v * h; u = np.abs((np.arange(n) + .5) / n * 2 - 1); im = (np.asarray(line, float) * (smooth(w, 0, .02) * (1 - smooth(w, .7 * band, 1.5 * band)))[:, None] + np.asarray(glow, float) * (smooth(w, .02, .10) * (1 - smooth(v, .3, 1.)))[:, None])[:, None] * (1 - smooth(u, .7, 1.))[None, :, None]; zc = (z0 + z1) / 2; sc.n += 1
    sc.light(f'silk{sc.n}', {'type': 'rectangle', 'to_world': ST().look_at([x, y + h / 2, zc], [x - 1, y + h / 2, zc], [.0, 1, .0]).scale([(z1 - z0) / 2, h / 2, 1]), 'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': 0}}, 'emitter': {'type': 'area', 'radiance': {'type': 'bitmap', 'bitmap': mi.Bitmap(im.astype(np.float32)), 'raw': True}}})
def tube(sc, x, y, z0, z1, h, rgb, board=.55):
    """Long low strip light beside the vehicle (plane x, facing -x) for the dark metal and the boots, with a black board under its lower edge that keeps it off the road."""
    from ..rendering import materials as M
    silk(sc, (x, y, (z0 + z1) / 2), (x - 1, y, (z0 + z1) / 2), z1 - z0, h, rgb, .38); sc.add(g.box(board, .012, z1 - z0 + .3, .002).move(x - board / 2, y - h / 2 - .015, (z0 + z1) / 2), M.get('satin_black'))
def seat_rider(X, p=0., t=0., down=0., steer=0., yaw=0., pitch=0., foot=(.47, .07), heel=26., lean_in=9., twist=6., slide=(.085, -.055, .06), knee=(1.1, .7, .7)):
    """Rider on the vehicle X at progress p (the 'ride' pose of rider.rig plus a stop at the kerb). down 0..1: he shifts to the left edge of the saddle and puts the ball of the left boot
    from the peg on the asphalt at foot = (x, z) of the vehicle frame, knee bent and turned out, trunk leaning in over the tank. yaw > 0 / pitch < 0 turn the head left / up."""
    kw = hero.rider_kw(p, root=X); root = kw['root']; B = np.linalg.inv(root)[:3, :3]; Q = hero.SH.about(hero.STEER, g.R(hero.UF, np.degrees(steer))); gr = [(Q @ [*q, 1])[:3] for q in kw['grips']]; tuck = kw['tuck']; e = float(smoother(down)); br = np.sin(t * 2 * np.pi / 3.6); lean = np.degrees(np.arcsin(clamp(B[0, 1], -1, 1)))
    r = RD.H.Rig(root); r.root_to(A(*kw['seat']) + [0, .150, .005] + A(*slide) * e, pitch=kw['hip_pitch'], roll=-3 * e); r.spine(lean=kw['lean'] + lean_in * e + .5 * br, side=(lean + 3) * e * .8, twist=twist * e)
    for q, i, sg in (('L', 0, 1), ('R', 1, -1)):
        P = A(*kw['pegs'][i]); a = P + [-sg * .012, .112, -.052]; f0, u0, pole, toe = A(sg * .10, -.10, 1), A(0, 1, 0), P + [sg * .20, .55, .75], 0.
        if i == 0 and down > 0:
            up = B @ A(0, 1, 0); f = g.norm(B @ (root[:3, :3] @ A(.34, 0, 1) * [1, 0, 1])); w = (root @ [foot[0], 0, foot[1], 1])[:3]; w[1] = SOLE; G = (np.linalg.inv(root) @ [*w, 1])[:3]; R_ = g.R(np.cross(up, f), heel)[:3, :3]; b = G + f * .13 + R_ @ (up * .102 - f * .13)
            a = lerp(a, b, e) + A(.10, .02, 0) * np.sin(np.pi * e); f0, u0, toe = g.norm(lerp(f0, R_ @ f, e)), g.norm(lerp(u0, R_ @ up, e)), heel * e; pole = lerp(pole, b + A(*knee), e)
        r.leg(q, a, pole); r.foot(q, f0, u0, toe=toe); r.grip(q, gr[i], Q[:3, 0], .0175, d=(0, -.45, 1), pole=gr[i] + [sg * (.42 - .52 * tuck), -.10 - .55 * tuck, -.50 + .1 * tuck], clav=(2 + .4 * br, 8 + 2 * tuck))
    r.head(yaw=yaw, pitch=kw['head_pitch'] + pitch + 2, roll=lean * e * .45); return RD.suit_parts(r, None, kw['suit_morph']) + [(RD.neck_skin().pose(r), RD.helmet_mats()['lining'])] + RD.helmet_parts(r)
def film(build, cam, t, W, H, spp, subs=1, shutter=1 / 96., depth=7, volpath=True, seed=0, cap=2.1e6):
    """build(scene, tk) fills a Scene, cam(tk) -> Camera, for each of `subs` instants in the shutter. -> render() dict (denoised), averaged over the shutter."""
    acc, n = None, max(1, round(spp / subs))
    for k in range(subs): q = _exposure(build, cam, t + shutter * ((k + .5) / subs - .5), W, H, n, depth, volpath, (seed * 97 + k) % 4093, cap); acc = q if acc is None else {a: acc[a] + q[a] for a in q}
    o = {a: (v / subs).astype(np.float32) for a, v in acc.items()}; o['rgb'] = denoise(o['raw'], o['alb'], o['nrm']); return o
class _Band(Camera):
    """Horizontal band i of n of a frame (film crop, works with the thin lens): keeps the wavefront small."""
    def __init__(s, cam, i, n): s.__dict__.update(cam.__dict__); s.i, s.n = i, n
    def dict(s, W, H): d = Camera.dict(s, W, H); h = H // s.n; d['film'].update(crop_width=W, crop_height=h, crop_offset_x=0, crop_offset_y=s.i * h); return d
def _exposure(build, cam, tk, W, H, n, depth, volpath, seed, cap):
    sc = Scene(); build(sc, tk); c = cam(tk); ms = sc.build(); sc.extra.clear(); sc.items.clear(); Y._trim(); b = next(k for k in range(max(1, int(np.ceil(W * H / cap))), H + 1) if H % k == 0); m = min(n, max(1, int(cap * b // (W * H)))); p = int(np.ceil(n / m)); O = []
    for i in range(b):
        o = None
        for k in range(p): q = render(ms, _Band(c, i, b), W, H, m, depth, volpath, seed * 31 + k * 7 + i, False, verbose=not k); i or k or Y._trim(); o = {a: q[a] / p for a in ('raw', 'alb', 'nrm', 'depth')} if o is None else {a: o[a] + q[a] / p for a in o}
        O.append(o)
    del ms; Y._trim(); return {a: np.concatenate([o[a] for o in O]) for a in O[0]}

# ================================================================== timing
DUR = 6.; CLOCK = 33.                          # length of the shot; traffic clock at its start: the next lane stays free beside the craft for all 6 s
_P = PchipInterpolator([0., .18, .95, 1.22, 2.05, 2.24, 3.12, 3.34, 4.42, 4.60, 5.30, 5.75, DUR], [0., 0., .098, .118, .300, .318, .490, .515, .700, .718, .860, .985, 1.])
def prog(t): """Transformation progress: four mechanical beats (legs, wheels, wings + engines, canopy + hull) with a short settle after each lock."""; return float(_P(clamp(t, 0., DUR)))
_TT = np.linspace(0, DUR, 1201); _PP = np.array([prog(x) for x in _TT])
def when(p): return float(_TT[np.searchsorted(_PP, p)])
LAND, WHEEL, SPAN1, SPAN2, TIP, NOSE, CANOPY, HULL = LOCKS = tuple(when(p) for p in (.095, .312, .430, .497, .570, .680, .712, .770))      # moments at which a group of parts locks (s)
def ring(t, t0, a, f, d): return 0. if t < t0 else a * np.exp(-d * (t - t0)) * np.sin(2 * np.pi * f * (t - t0))
def squat(t):
    """Metres the hull sinks on its legs: hard landing on the pads, small kicks when the big parts lock, unloading as the engines spool up."""
    return sum(ring(t, a, b, f, d) for a, b, f, d in ((LAND, .030, 2.1, 4.2), (WHEEL, .016, 3.1, 6.), (SPAN2, .012, 2.8, 5.), (NOSE, .010, 3., 6.), (HULL, .012, 2.6, 5.))) - .020 * float(smoother(t, 5.2, DUR))
def dive(t): return .030 * float(smooth(t, .05, .30) - smooth(t, .42, .80)) + ring(t, .8, .010, 3., 5.)      # fork: the rider drops back on the saddle
def spool(t): return .18 * float(smooth(t, when(.44), when(.56))) + .20 * float(smooth(t, 4.6, 5.3)) + .37 * float(smooth(t, 5.3, DUR)) + .02 * np.sin(t * 41.) * float(smooth(t, when(.44), when(.5)))
PULSE = ((when(.455), when(.56)), (when(.60), when(.66)), (5.0, 9.))      # from p .455 on the nozzles point at the road
def puff(t):
    """Test pulses of the four belly jets."""
    return max(.55 * float(smooth(t, a, a + .07) - smooth(t, b - .16, b)) for a, b in PULSE)
def trim(t): k = float(smooth(t, SPAN2, SPAN2 + .3) * (1 - smooth(t, 4.5, 4.9))); return tuple(k * 16. * np.sin(2 * np.pi * 1.15 * (t - SPAN2) + a) for a in (0., .9))      # control check of the elevons, degrees
def craft(t):
    """(world matrix before lift, p): upright on its legs from p .11 on."""
    p = prog(t); X = parked(LEAN * (1 - float(smoother(p, .012, .085)))) @ g.T(0, -squat(t) * float(smooth(p, .08, .10)), 0); k = 1 - float(smoother(p, .05, .09))
    return (X + (settle(X, steer=_steer(p), susp=dive(t)) - X) * k if k > 0 else X), p
def _steer(p): return STEER * (1 - float(smoother(p, 0., .06)))
def hull(t): X, p = craft(t); return X @ g.T(0, hero.lift(p), 0), p
@functools.lru_cache(None)
def core_mat():
    """Radiator core for the open nose: flat aluminium tubes with folded fins between them, dusty (replaces the bumped 'radiator' material, which renders black in close-ups)."""
    from ..rendering import materials as M
    n = 1024; y, x = np.mgrid[:n, :n]; q = (y % 64) / 64.; tube = np.exp(-((q - .5) / .13) ** 4); z = np.abs(((x + 10 * np.sin(q * np.pi)) % 16) / 8. - 1); d = M.micro('smudge', seed=9); c = (tube * .46 + (1 - tube) * (.05 + .20 * z)) * (.72 + .5 * d); return M.Mat(color=np.repeat(np.sqrt(np.clip(c, 0, 1))[..., None], 3, 2).astype(np.float32) * np.float32([1., .985, .95]), metal=.85, rough=.42 + .25 * d, uv=.12)
def show(parts):
    from ..rendering import materials as M
    old = M.get('radiator'); return [(m, core_mat() if k is old else k) for m, k in parts]
def main_parts(t):
    X, p = craft(t); st = float(smooth(p, .08, .10)); s = _steer(p); down = 1 - float(smoother(t, .10, .78)); up = float(smooth(t, 3.0, 5.2))
    return rest(show(hero.parts(p, throttle=spool(t), jets=puff(t), steer=s, susp=dive(t), strut=squat(t) * st, flap=trim(t))), X @ g.T(0, hero.lift(p), 0)), seat_rider(X, p, t, down=down, steer=s, yaw=20 * (1 - float(smooth(t, .2, 1.4))) + 6 * up, pitch=-16 + 14 * float(smooth(t, .2, 1.2)) - 8 * up)
# ------------------------------------------------------------------ camera: one low move around the nose, from the front wheel to the finished ship
_KEYS = np.array([(0., .55, .32, 2.95, -.02, .76, .20, 26.5), (1.0, .64, .30, 3.02, .01, 1.00, .10, 26.), (2.0, .73, .29, 3.12, .06, 1.25, .0, 24.8), (2.6, .79, .30, 3.36, .12, 1.41, .0, 24.3), (3.1, .88, .32, 3.98, .265, 1.64, .0, 24.), (3.7, 1.0, .34, 4.54, .18, 1.90, .0, 24.), (4.4, 1.07, .34, 4.92, .14, 2.06, .0, 24.), (6., 1.05, .32, 5.12, .16, 2.16, .0, 25.)])
_PATH = CubicSpline(_KEYS[:, 0], _KEYS[:, 1:], bc_type='natural')
def main_cam(t):
    q = _PATH(clamp(t, 0., DUR)); hit = sum(ring(t, a, 1., 9., 9.) for a in LOCKS); w = A(.010 * np.sin(2.3 * t + .5), .007 * np.sin(3.1 * t), 0) + hit * A(.002, .006, 0); return Camera(q[:3] + w, q[3:6] - hit * A(.004, .012, 0), float(q[6]), fstop=3.5, focus=(.12, .85, .55), roll=float(-5.5 * smooth(t, .4, 2.6) * (1 - smooth(t, 3.6, 5.6)) + .8 * np.sin(.9 * t) + .25 * hit))
# ------------------------------------------------------------------ light and effects
GRADE = dict(exposure=.37, contrast=1.12, sat=1.08, split=((.84, 1., 1.22), (1.03, 1., .95)), bloom_s=.15, vignette=.26, ca=.0008, grain=.010)
GLOW = ((.30, .74, -.42, .43, .95), (.17, .62, .42, .16, .74), (.20, .47, -.10, .10, .77), (.26, .80, -.78, .30, .62))      # work lights inside the open bays: x, y, z, p on, p shut
def stage_lights(sc, t):
    """The low sun behind right is the key: a hot narrow strip outside the frame carries it round machine and rider. The dusk sky fills the near side about a stop lower, the painted horizon runs along the flank (it climbs with the
    camera so that the line stays on the paint), a cool low light from the pavement side models wheel, rams and legs, a warm edge from behind left closes the outline."""
    k = float(smooth(t, 2.6, 4.2)); dusk(sc, .65); silk(sc, (1.6, .5, 5.8), (0, .5, 0), 6.0, 1.0, (1.5, 1.35, 1.2), .5); horizon(sc, 2.95, 1.35 + 2.35 * float(smooth(t, .2, 1.3)), -1.2, 4.8, .15, (120., 94., 60.), (.7, .56, .42)); tube(sc, 2.95, .78, -2.4, 3.0, .42, (24., 20., 14.4), .6)
    silk(sc, (3.1 + .9 * k, 2.3, -4.2), (0, 1., -.2), .40, 4.2, (400., 188., 64.)); silk(sc, (-3.9, 1.9, -.9), (0, .8, 0), 1.0, 2.6, (12., 8.4, 5.6)); silk(sc, (-2.7, .55, 2.5), (0, .55, .3), 1.5, .8, (15., 16.5, 20.))
def lamp(sc, name, pos, r, rgb, k):
    """Small bulb at strength k 0..1. It never leaves the scene (constant structure = no new kernel); when it is off it is not sampled."""
    return sc.light(name, {'type': 'sphere', 'center': [float(x) for x in pos], 'radius': r, 'emitter': {'type': 'area', 'sampling_weight': 1. if k > .02 else .002, 'radiance': {'type': 'rgb', 'value': [float(x) * max(k, 1e-5) for x in rgb]}}})
def bay_lights(sc, t):
    M, p = hull(t); f = lambda i: .8 + .2 * np.sin(t * 53. + 1.7 * i) * np.sin(t * 31. + i)
    for i, (x, y, z, a, b) in enumerate(GLOW):
        for s in (1, -1): lamp(sc, f'bay{i}{s}', (M @ [s * x, y, z, 1])[:3], .007, (1500., 640., 130.), float(smooth(p, a - .03, a + .03) * (1 - smooth(p, b - .06, b))) * f(i))
    for i, (n, q, t0, t1, *_) in enumerate(RUB): lamp(sc, f'rub{i}', on(n, q)(t) + M[:3, :3] @ A(.05, -.02, .04), .010, (3800., 1500., 300.), grind(t, i))      # the glow where metal grinds on metal
def main_build(sc, t):
    Y.build(sc, CLOCK + t, far=False, eye=main_cam(t).pos, near=True); v, r = main_parts(t); sc.add_parts(v); sc.add_parts(r); stage_lights(sc, t); bay_lights(sc, t)
@functools.lru_cache(4096)
def _rig(k): M, p = hull(k / 60.); return M, hero.transforms(p), p, hero.down_nozzles(p)
def ride(f):
    """f(world matrix, part transforms, p, belly nozzles) -> point, as a callable of time: evaluated 60 times a second and interpolated (a transform set costs 90 ms)."""
    def at_(t): k = int(np.floor(t * 60 + 1e-6)); u = t * 60 - k; a = np.asarray(f(*_rig(k))); return a if u < 1e-4 else a * (1 - u) + np.asarray(f(*_rig(k + 1))) * u
    return at_
def at(q, sg=1): """Hull-frame point carried by the moving craft -> callable(time)."""; return ride(lambda M, *_: (M @ [sg * q[0], q[1], q[2], 1])[:3])
def pad(n): return ride(lambda M, X, *_: (M @ X[n] @ [0, 0, 0, 1])[:3] * [1, 0, 1] + [0, .01, 0])
def on(n, q): return at(q) if n is None else ride(lambda M, X, *_: (M @ X[n] @ [*q, 1])[:3])      # point q fixed to part n
RUB = (('fork_up', (.165, .640, .556), when(.300), when(.445), (.30, -.92, .30), 420, 1.), ('wing0L', (.700, .545, -.60), when(.335), SPAN1 + .05, (.30, -.55, .75), 170, .40), ('wing1L', (1.090, .556, -.86), when(.415), SPAN2 + .05, (.35, -.70, .55), 160, .35))      # grinding contacts: part, point, start, stop, direction of the sparks (hull frame), number, brightness of the core: hinge of the folding fork, span 1 leaving span 0, span 2 leaving span 1
def jet(i, what): return ride(lambda M, X, p, N: (M @ [*N[i][0], 1])[:3] if what == 'p' else M[:3, :3] @ N[i][1])
@functools.lru_cache(None)
def fire():
    """Every spark of the shot (closed form in time): pads biting the asphalt, spans hitting their stops, cowls grinding round the engines, nose, canopy and hull locks."""
    o = [K.emit(pad(f'pad{n}'), n=90, t0=LAND + .01 * i, duration=.05, speed=(1.5, 5.5), spread=24., ring=True, life=(.2, .7), size=(.0006, .0016), ground_y=0., seed=10 + i) for i, n in enumerate(('FL', 'FR', 'BL', 'BR'))]; dn = parked()[:3, :3]
    B = [((.42, .56, -.45), WHEEL, .10, 110, (.6, .1, .7)), ((.16, .74, 1.05), NOSE, .10, 110, (.7, .6, .1)), ((.34, 1.02, .02), CANOPY, .12, 170, (.8, .5, .2)), ((.41, .56, .30), HULL, .12, 220, (1., .2, .3))]; kw = dict(speed=(.5, 6.5), life=(.22, 1.2), size=(.0004, .0018), drag=.50, bounce=.36, ground_y=0.)
    for i, (q, t0, du, n, d) in enumerate(B):
        for j, sg in enumerate((1, -1)): o.append(K.emit(at(q, sg), dn @ A(sg * d[0], d[1], d[2]), n=n, t0=t0 + .012 * j, duration=du, spread=40., seed=40 + 2 * i + j, **kw))
    for i, (n, q, t0, t1, d, k, _) in enumerate(RUB):
        o.append(K.emit(on(n, q), dn @ A(*d), n=k, t0=t0, duration=t1 - t0, spread=30., radius=.006, seed=70 + i, **{**kw, 'speed': (.6, 8.), 'life': (.12, 1.3)}))
        o.append(K.emit(on(n, q), dn @ A(*d), n=3 * k, t0=t0, duration=t1 - t0, spread=48., radius=.012, life=(.02, .15), speed=(1., 9.), size=(.0003, .0011), drag=.8, fork=0., ground_y=0., seed=90 + i))      # the dense fan right at the contact
    return K.join(*o)
@functools.lru_cache(None)
def embers():
    """Glowing dust that hangs in the air after the grinding: light, slow, carried off by the wind."""
    return K.join(*[K.emit(on(n, q), parked()[:3, :3] @ A(*d), n=k // 2, t0=t0, duration=t1 - t0, spread=75., radius=.02, speed=(.5, 4.5), life=(.5, 2.4), size=(.0002, .0007), gravity=1.1, drag=2.4, wind=(-.35, .10, .35), heat=.80, fork=0., seed=110 + i) for i, (n, q, t0, t1, d, k, _) in enumerate(RUB)])
@functools.lru_cache(None)
def _traits(n, tag): z = rng('traits' + tag).normal(size=(3, n)); return np.clip(np.exp(z[0] * .85), .18, 5.), np.clip(np.exp(z[1] * .60 - .15), .3, 3.6), np.clip(np.exp(z[2] * 1.0 - .3), .05, 6.)
def streaks(o, cam, S, t, shutter=1 / 40., k=9, gain=1., tag='s'):
    """Sparks as film sees them, additive (H,W,3): every particle has its own persistence, thickness and brightness; the streak is its true curved path, a thin red tail and a white-hot head. No streak is longer than 45 cm or thicker than 3 mm, and it never runs across a bounce (that looks like a tick mark)."""
    sh, th, br = _traits(len(S.birth), tag); end = np.minimum(t, S.birth + S.life); v = np.linalg.norm(S.at(end)[1], axis=1); sh = np.minimum(sh * shutter, .45 / np.maximum(v, .5)); b = np.clip((S.T <= end[:, None]).sum(1) - 1, 0, None); t0 = np.maximum(t - sh, S.T[np.arange(len(sh)), b]); i = np.flatnonzero((t > S.birth) & (t0 < end))
    if not len(i): return np.zeros((*o['depth'].shape, 3), np.float32)
    ts = [t0 + (end - t0) * j / k for j in range(k + 1)]; P = [S.at(x)[0][i] for x in ts]; v = v[i]; T = [K.temperature(S, x, 2900., 1150.)[i] for x in ts]; g_ = gain * br[i] * np.clip(5. / np.maximum(v, .5), .5, 2.4) * (1 - .55 * np.minimum(b[i], 1))
    C = [K.blackbody(q) * (46. * g_ * (q / 2700.) ** 5 * (.06 + .94 * (j / k) ** 1.5))[:, None] for j, q in enumerate(T)]; th = th[i] * np.clip(np.linalg.norm(P[-1] - P[0], axis=1) / .09, .12, 1.) ** .5; w = [np.minimum(S.size[i] * th, .0030) * (.25 + .95 * ((j + .5) / k) ** .8) * (1 if j < k - 1 else .7) for j in range(k)]
    return V.lines(o, cam, np.concatenate(P[:-1]), np.concatenate(P[1:]), np.concatenate(w), np.concatenate(C[:-1]), np.concatenate(C[1:]))
def grind(t, i):
    """Strength 0..1 of grinding contact i, flickering."""
    t0, t1 = RUB[i][2:4]; return RUB[i][6] * float(smooth(t, t0, t0 + .06) * (1 - smooth(t, t1 - .05, t1 + .03))) * (.75 + .25 * np.sin(t * 97. + 2.1 * i) * np.sin(t * 61. + i))
def hot(o, cam, t):
    """White-hot core at every contact with a tight orange glow around it."""
    A_, B_, W_, C = [], [], [], []
    for i, (n, q, *_) in enumerate(RUB):
        p = on(n, q)(t); p = p + g.norm(cam.pos - p) * .05; z = grind(t, i)
        for w, c in ((.007, (70., 52., 30.)), (.022, (10., 4.6, 1.2)), (.075, (.80, .27, .05))): A_.append(p - cam.r * w); B_.append(p + cam.r * w); W_.append(w); C.append(np.array(c) * max(z, 1e-4))
    return V.lines(o, cam, np.array(A_), np.array(B_), np.array(W_), np.array(C))
def vent(i, n):
    """Outward direction of the gas vent of leg n: along the ground, away from the craft."""
    f = pad(n); return lambda t: (lambda q: A(q[0], 0, q[2]) / np.hypot(q[0], q[2]) * .75 + [0, -1, 0])(f(t))
def air(t):
    """Emitters of the ground dust: four pads slamming down, then the belly-jet pulses."""
    e = [dict(pos=lambda x, f=pad(f'pad{n}'): f(x) + [0, .10, 0], dir=(0, -1, 0), radius=.05, throttle=.7, t0=LAND, t1=LAND + .10) for n in ('FL', 'FR', 'BL', 'BR')]
    e += [dict(pos=lambda x, f=pad(n): f(x) + [0, .12, 0], dir=vent(i, n), radius=.050, throttle=lambda x: .7 * float(smooth(x, WHEEL, WHEEL + .05) * (1 - smooth(x, WHEEL + .40, WHEEL + .64))), t0=WHEEL, t1=WHEEL + .64) for i, n in enumerate(('padFL', 'padFR', 'padBL', 'padBR'))]      # the legs take the weight: each blows its dust outwards
    for a, b in PULSE: e += [dict(pos=jet(i, 'p'), dir=jet(i, 'd'), radius=.040, throttle=puff, t0=a, t1=b) for i in range(4)]
    return [q for q in e if q['t0'] <= t + .1 and q['t1'] > t - 2.6]
DUST = dict(rate=900, life=2.1, speed=6.5, reach=2.0, size=.40, sigma=.26, height=.15, burst=40, wind=(-.25, 0, .30))
def tame(im, o, cam, stops=1.15, near=.15, r=(.40, .24)):
    """Holds back the glow of the low sun around its place in the frame; the machine in front (closer than 12 m) keeps most of its light."""
    D = np.asarray(o['depth'], np.float32); H, W = D.shape; R = cam.rays(W, H); a = R @ np.cross(Y.SUN, [0, 1, 0]).astype(np.float32); e = R[..., 1] - Y.SUN[1]; k = np.exp(-(a / r[0]) ** 2 - (e / r[1]) ** 2) * (R @ Y.SUN > 0); n = cv2.GaussianBlur(((D > 0) & (D < 12)).astype(np.float32), (0, 0), .7 * H / 1920 + .3); return (im * (2. ** (-stops * k * (1 - (1 - near) * n)))[..., None]).astype(np.float32)
def window(im, x, y, rx, ry, stops, soft=1.):
    """Colourist's power window: an ellipse (centre and radii in fractions of the frame) taken down by `stops`, feathered from its centre outwards."""
    H, W = im.shape[:2]; v, u = np.mgrid[:H, :W].astype(np.float32); d = np.hypot(((u + .5) / W - x) / rx, ((v + .5) / H - y) / ry); return im * (2. ** (-stops * (1 - smooth(d, 1 - soft, 1.))))[..., None].astype(np.float32)
AIR = .7                                       # street haze of the two hero shots: thinner than Riyadh's default, the tower keeps its contrast
BACK = g.norm(A(.80, .22, -.56))              # where the strip that carries the sun stands, seen from the rider
def varnish(o, cam, body=.70, gloss=(.55, 3.0), sheen=4.2, fall=.8, fill=0., hue=(1., .99, 1.)):
    """Secondary grade of paint and visor, on the render itself. The pigment reflects no blue, so the blue channel is the pure varnish reflection: the pigment goes down half a stop with a shoulder, weak
    or even veiling reflections go down and clear lines up, which gives the depth of polished lacquer. The mirror visor shows evening() instead of the chopped-up facades and lamps around the set.
    hue: balance of the pigment (the blue sky of the wide shot pulls the yellow towards lemon). fill: stops by which everything near that is no highlight goes down. fall: stops by which the pigment darkens towards the road, the gradient of a side that is lit by the sky only. sheen: the fibres of dark cloth and rubber catch the light from behind right at grazing angles, which the plain suit material does not do."""
    x = np.asarray(o['rgb'], np.float32); a = np.asarray(o['alb'], np.float32); D = np.asarray(o['depth'], np.float32); near = ((D > 0) & (D < 12))[..., None] * smooth(np.linalg.norm(o['nrm'], axis=-1), .30, .60)[..., None]; H, W = D.shape; q = np.maximum(a[..., 0], 1e-3)
    m = near * (smooth(a[..., 0], .25, .5) * (1 - smooth(a[..., 2] / q, .06, .22)) * smooth(a[..., 1] / q, .40, .52))[..., None]; c = np.minimum(x[..., 2:] * np.float32([1.12, 1.03, 1.]), x); d = (x - c) * body * 2. ** (-fall * (1 - smooth(cam.pos[1] + cam.rays(W, H)[..., 1:2] * D[..., None], .50, 1.10))) * np.float32(hue); d = d / np.sqrt(1 + (d[..., :1] / .80) ** 2)
    v = near * (1 - smooth(np.abs(a - np.float32([.36, .315, .27])).max(-1), .02, .06))[..., None]; R = cam.rays(W, H); v = v * smooth(cam.pos[1] + R[..., 1:2] * D[..., None], 1.0, 1.08); n = np.asarray(o['nrm'], np.float32); n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-3); r = R - 2 * (R * n).sum(-1, keepdims=True) * n
    b = lambda y: cv2.GaussianBlur(y, (0, 0), W / 24.); w = m[..., 0]; w = w[..., None] / np.maximum(b(w * x[..., 2]) / np.maximum(b(w), 1e-3), .02)[..., None] * x[..., 2:]      # reflection against its surroundings: 1 on an evenly lit panel, more on a line
    x = x + (d + c * (gloss[0] + (gloss[1] - gloss[0]) * smooth(x[..., 2:], .10, .60) * smooth(w, 1.05, 1.7)) - x) * m; f = .75 + 1.6 * (1 - np.clip(-(R * n).sum(-1, keepdims=True), 0, 1)) ** 3; y = a * evening(r) * f + .06 * np.minimum(x, 1.); x = x + (y - x) * v; x = x * 2. ** (-fill * near * (1 - v) * (1 - .7 * m) * (1 - smooth(x.max(-1, keepdims=True), .30, 1.1)))
    z = near * (1 - .75 * smooth(a.max(-1), .05, .12))[..., None] * smooth(cam.pos[1] + R[..., 1:2] * D[..., None], .55, .85) * smooth((n @ BACK.astype(np.float32))[..., None], .15, .80) * smooth(q := -(R * n).sum(-1, keepdims=True), .0, .10) * (1 - np.clip(q, 0, 1)) ** 3; return (x + z * sheen * np.float32([1., .50, .17])).astype(np.float32)
def evening(r):
    """The view that the visor mirrors, along unit directions r: dark road, one clean soft horizon, dusk sky, warm towards the sun."""
    e = np.degrees(np.arcsin(np.clip(r[..., 1:2], -1, 1))); w = np.clip(.5 + .5 * (r @ (np.asarray(Y.SUN) * [1, 0, 1]).astype(np.float32))[..., None], 0, 1); h = np.float32([.95, .60, .50]) * (1 - w ** 3) + np.float32([2.1, 1.1, .50]) * w ** 3
    q = smooth(e, -2., 40.) ** .62; sky = h * (1 - q) + np.float32([.045, .070, .150]) * q; road = np.float32([.030, .026, .026]) + h * .26 * np.exp(np.minimum(e, 0) / 14.); k = smooth(e, -11., 5.); return road * (1 - k) + sky * k
def contact(im, o, cam, parts, k=.62, r=.022, res=.004, ext=2.4):
    """Tight dark line where rubber, soles and pads press on the road: the footprint of everything lower than 25 mm is drawn on the ground plane and the road next to it is occluded. The low studio lights
    beside the vehicle would otherwise shine into that gap."""
    n = int(2 * ext / res); q = np.zeros((n, n), np.uint8)
    for m, _ in parts:
        T = np.asarray(m.V)[np.asarray(m.F)]; T = T[(T[..., 1] < .025).all(1) & (np.abs(T[..., [0, 2]]) < ext).all((1, 2))]
        for z in ((T[..., [0, 2]] + ext) / res).astype(np.int32): cv2.fillConvexPoly(q, z, 1)
    D = np.asarray(o['depth'], np.float32); H, W = D.shape; P = np.asarray(cam.pos) + cam.rays(W, H) * D[..., None]; d = cv2.distanceTransform(1 - q, cv2.DIST_L2, 5) * res; u, v = (((P[..., i] + ext) / res).astype(np.float32) for i in (0, 2)); d = cv2.remap(d.astype(np.float32), u, v, cv2.INTER_LINEAR, borderValue=9.)
    on_road = (D > 0) * (1 - smooth(np.abs(P[..., 1]), .008, .020)); return (im * (1 - on_road * (k * np.exp(-(d / r) ** 1.3) + .22 * np.exp(-d / .11)))[..., None]).astype(np.float32)
def cast(im, o, cam, parts, k=.62, res=(.008, .05), ext=(4.5, 8.)):
    """Deepens the long shadow of machine and rider on the road: their vertices are thrown along the sun onto the ground plane, closed to a silhouette, softened by the size of the sun (a low sun smears it lengthwise),
    and the studio light that fell into it is taken away. The traced shadow has the same place; this only restores its depth."""
    nx, nz = int(2 * ext[0] / res[0]), int(ext[1] / res[1]); q = np.zeros((nz, nx), np.uint8); S = np.asarray(Y.SUN)
    for m, _ in parts: V = np.asarray(m.V, np.float32); i = ((V[:, 0] - V[:, 1] * (S[0] / S[1]) + ext[0]) / res[0]).astype(int); j = ((V[:, 2] - V[:, 1] * (S[2] / S[1]) + 2.) / res[1]).astype(int); ok = (i >= 0) & (i < nx) & (j >= 0) & (j < nz); q[j[ok], i[ok]] = 1
    q = cv2.morphologyEx(q, cv2.MORPH_CLOSE, np.ones((9, 13), np.uint8)).astype(np.float32); q = cv2.GaussianBlur(q, (0, 0), 2.2, sigmaY=2.6)
    D = np.asarray(o['depth'], np.float32); H, W = D.shape; P = np.asarray(cam.pos) + cam.rays(W, H) * D[..., None]; s = cv2.remap(q, ((P[..., 0] + ext[0]) / res[0]).astype(np.float32), ((P[..., 2] + 2.) / res[1]).astype(np.float32), cv2.INTER_LINEAR, borderValue=0.)
    return (im * (1 - (D > 0) * (1 - smooth(np.abs(P[..., 1]), .008, .020)) * k * s)[..., None]).astype(np.float32)
def plate(o, cam, t, stops=.5, tint=(.97, .99, 1.05), flare=.007, disc=38., **look):
    """Fogged plate of the two hero shots, with a depth key: the tower (0.2 to 1.5 km) goes a little darker and cooler than the glowing sky behind it, measured by coverage so that its blurred outline stays
    clean; plus the faint warm veil of a lens that looks into the sun, which keeps the blacks open."""
    im = Y.finish_fog({**o, 'rgb': varnish(o, cam, **look)}, cam, AIR, t=t, disc=disc); D = np.asarray(o['depth'], np.float32); D = D[..., 0] if D.ndim == 3 else D; e = im.shape[1] / 1080.; r = max(2, round(11 * e)); sky = (D <= 0).astype(np.float32); b = lambda x: cv2.GaussianBlur(x, (0, 0), 9 * e)
    full = cv2.dilate(D, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)); n = np.linalg.norm(o['nrm'], axis=-1); c = np.where(D > 0, np.clip(np.maximum(D / np.maximum(full, 1), n), 0, 1), 0); d = np.where(b(sky) > .002, D / np.maximum(c, .05), D); k = (smooth(d, 150., 330.) * (1 - smooth(d, 1300., 2200.)))[..., None]
    S = b(im * sky[..., None]) / np.maximum(b(sky), 1e-3)[..., None] * (1 - c[..., None]) * (b(sky) > .002)[..., None]; S = np.minimum(S, im); return (S + (im - S) * (1 + k * (2. ** -stops * np.float32(tint) - 1)) + flare * np.float32([1.15, .97, .85])).astype(np.float32)
def main_fx(rgb, o, cam, t):
    """Engine glow on the ground, heat haze, jet dust and sparks over the fogged plate."""
    M, p = hull(t); o = V.put(o, rgb); f, h = spool(t), puff(t); S = fire(); R = M[:3, :3]; back = [((M @ [*q, 1])[:3], R @ d, r) for q, d, r in hero.nozzles(p)]; belly = [((M @ [*q, 1])[:3], R @ d, r) for q, d, r in hero.down_nozzles(p)]
    jets = [(q, d, r, .8 * h) for q, d, r in belly if h > .02] if p > .40 else []; main_ = [(q, d, r, .5 * f * float(smooth(p, .60, .72))) for q, d, r in back] if p > .60 else []; L = np.concatenate([J.lights(jets, t, 'hover', 0., power=1.2)] * bool(jets) + [K.lights(S, t, groups=5, power=1.4)])
    if len(L): o = V.put(o, V.relight(o, cam, L))
    hz = [(q, d, r, 1.7 * min(1., 2.2 * f), 1.2) for q, d, r in back if f > .02] + [(q, d, r * 1.6, .5, .8) for q, d, r in belly if jets]
    if hz: o = V.put(o, V.heat_haze(o['rgb'], cam, o, hz, t, strength=1.4))
    if main_: o = V.put(o, J.over(o, cam, [J.fx(o, cam, main_, t, 'cruise', brightness=.5)], t))
    e = air(t)
    if e: o = V.put(o, V.dust(o, cam, e, 0., Y.SUN, .62 * np.asarray(Y.SUN_E), (.52, .47, .54), t, albedo=(.62, .50, .38), lights=L, occluders=[((M @ [0, .72, -1.1, 1])[:3], (M @ [0, .72, .9, 1])[:3], .30)], inside=[J.fx(o, cam, jets, t, 'hover', 0., brightness=.8)] if jets else [], half=min(o['depth'].shape) >= 540, shadow=.6, **{**DUST, 'sigma': DUST['sigma'] * (1 - .62 * float(smooth(t, 2.95, 3.7)))}))
    return (np.asarray(o['rgb'], np.float32) + streaks(o, cam, S, t) + streaks(o, cam, embers(), t, 1 / 90., 3, .8, 'e') + hot(o, cam, t)).astype(np.float32)
def main(t, W, H, spp):
    sub = 1 if W < 600 else 3 if spp < 24 else 4; s = int(round(t * 60)); cam = main_cam(t); o = film(main_build, main_cam, t, W, H, spp, subs=sub, shutter=1 / 90., seed=s); v, r = main_parts(t); im = Y.motion_blur(contact(cast(tame(plate(o, cam, CLOCK + t, disc=12., flare=.005, fill=.12, hue=(1.05, .975, 1.)), o, cam), o, cam, v + r, .84), o, cam, v + r), o, lambda _: cam, t, clock=CLOCK + t, car_shutter=1 / 30.); return post.finish(window(main_fx(im, o, cam, t), 1.05, .86, .84, .36, 1.8), seed=s, **GRADE)
SHOTS = dict(main=main)
