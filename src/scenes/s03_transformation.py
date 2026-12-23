"""Scene 3 (10-16 s) 'Transformation': the parked motorcycle unfolds into the spacecraft on the boulevard at sunset.
SHOTS['main'](t, W, H, spp), t = 0..6 s inside the scene; poster frame t = 2.62 (p .39). The first half of the file is the street stage it shares with s02 'rider':
film() renders temporal sub-frames one after the other (real motion blur, one BVH in memory at a time), seat_rider() poses the rider, silk() is a soft-edged light."""
import functools, cv2, numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from ..characters import rider as RD
from ..core import geo as g
from ..core.timeline import clamp, lerp, rng, smooth, smoother
from ..environments import riyadh as Y
from ..particles import sparks as K, volumes as V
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
_KEYS = np.array([(0., .55, .32, 2.80, -.12, .74, .20, 28.), (1.0, .72, .34, 3.20, .02, .82, .10, 26.), (2.0, .90, .50, 3.68, .15, 1.02, .0, 24.5), (2.7, .99, .66, 3.98, .21, 1.12, .0, 24.), (3.5, 1.08, .58, 4.55, .24, 1.26, .0, 24.), (4.3, 1.14, .44, 4.90, .22, 1.40, .0, 24.), (6., 1.05, .32, 5.20, .16, 1.62, .0, 25.)])
_PATH = CubicSpline(_KEYS[:, 0], _KEYS[:, 1:], bc_type='natural')
def main_cam(t):
    q = _PATH(clamp(t, 0., DUR)); hit = sum(ring(t, a, 1., 9., 9.) for a in LOCKS); w = A(.010 * np.sin(2.3 * t + .5), .007 * np.sin(3.1 * t), 0) + hit * A(.002, .006, 0); return Camera(q[:3] + w, q[3:6] - hit * A(.004, .012, 0), float(q[6]), fstop=3.5, focus=(.12, .85, .55), roll=float(-7. * smooth(t, .4, 2.6) * (1 - smooth(t, 3.6, 5.6)) + .8 * np.sin(.9 * t) + .25 * hit))
# ------------------------------------------------------------------ light and effects
GRADE = dict(exposure=.37, contrast=1.12, sat=1.08, split=((.84, 1., 1.22), (1.03, 1., .95)), bloom_s=.15, vignette=.26, ca=.0008, grain=.010)
GLOW = ((.30, .74, -.42, .43, .95), (.17, .62, .42, .16, .74), (.20, .47, -.10, .10, .77), (.26, .80, -.78, .30, .62))      # work lights inside the open bays: x, y, z, p on, p shut
def stage_lights(sc, t):
    """The dusk sky as fill, and silks outside the frame: a low front bounce for the undercarriage, the painted horizon that the flank mirrors (it climbs with the camera so that the line stays on the paint), warm edges on both sides."""
    dusk(sc, 1.35); silk(sc, (1.6, .5, 5.8), (0, .5, 0), 6.0, 1.2, (2.0, 1.75, 1.5), .5); horizon(sc, 2.95, 1.35 + 2.35 * float(smooth(t, .2, 1.3)), -1.8, 4.6, .19, (66., 54., 37.), (.7, .6, .45)); tube(sc, 2.95, .78, -2.4, 3.0, .42, (24., 20., 14.4), .6)
    silk(sc, (4.1, 2.0, -2.6), (0, .9, 0), 1.2, 3.0, (30., 17.5, 7.8)); silk(sc, (-3.9, 1.9, -.9), (0, .8, 0), 1.0, 2.6, (12., 8.4, 5.6))
def lamp(sc, name, pos, r, rgb, k):
    """Small bulb at strength k 0..1. It never leaves the scene (constant structure = no new kernel); when it is off it is not sampled."""
    return sc.light(name, {'type': 'sphere', 'center': [float(x) for x in pos], 'radius': r, 'emitter': {'type': 'area', 'sampling_weight': 1. if k > .02 else .002, 'radiance': {'type': 'rgb', 'value': [float(x) * max(k, 1e-5) for x in rgb]}}})
def bay_lights(sc, t):
    M, p = hull(t); f = lambda i: .8 + .2 * np.sin(t * 53. + 1.7 * i) * np.sin(t * 31. + i)
    for i, (x, y, z, a, b) in enumerate(GLOW):
        for s in (1, -1): lamp(sc, f'bay{i}{s}', (M @ [s * x, y, z, 1])[:3], .007, (1500., 640., 130.), float(smooth(p, a - .03, a + .03) * (1 - smooth(p, b - .06, b))) * f(i))
    for i, (n, q, t0, t1, *_) in enumerate(RUB): lamp(sc, f'rub{i}', on(n, q)(t) + M[:3, :3] @ A(.02, .02, .02), .008, (1500., 680., 170.), float(smooth(t, t0, t0 + .06) * (1 - smooth(t, t1 - .05, t1 + .03))) * (.7 + .3 * np.sin(t * 97. + 2.1 * i) * np.sin(t * 61. + i)))      # the glow where metal grinds on metal
def main_build(sc, t):
    Y.build(sc, CLOCK + t, far=False, eye=main_cam(t).pos, near=True); v, r = main_parts(t); sc.add_parts(v); sc.add_parts(r); stage_lights(sc, t); bay_lights(sc, t)
@functools.lru_cache(4096)
def _rig(k): M, p = hull(k / 480.); return M, hero.transforms(p), p, hero.down_nozzles(p)
def at(q, sg=1): """Hull-frame point carried by the moving craft -> callable(time)."""; return lambda t: (_rig(int(round(t * 480)))[0] @ [sg * q[0], q[1], q[2], 1])[:3]
def pad(n): return lambda t: (lambda M, X, *_: (M @ X[n] @ [0, 0, 0, 1])[:3])(*_rig(int(round(t * 480)))) * [1, 0, 1] + [0, .01, 0]
def on(n, q): return at(q) if n is None else lambda t: (lambda M, X, *_: (M @ X[n] @ [*q, 1])[:3])(*_rig(int(round(t * 480))))      # point q fixed to part n
RUB = (('wing0L', (.782, .548, -.62), when(.335), SPAN1 + .05, (.55, .45, .80), 300), (None, (.300, .700, .820), when(.345), when(.430), (.55, .05, .80), 170), ('wing1L', (1.090, .556, -.86), when(.365), SPAN2 + .05, (.75, .35, .55), 110))      # sliding contacts: part, point, start, stop, direction of the sparks (hull frame), number: span 1 leaving span 0, the nose tray closing under the lamp pod, span 2 leaving span 1
def jet(i, what): return lambda t: (lambda M, q: (M @ [*q[0], 1])[:3] if what == 'p' else M[:3, :3] @ q[1])(_rig(int(round(t * 480)))[0], _rig(int(round(t * 480)))[3][i])
@functools.lru_cache(None)
def fire():
    """Every spark of the shot (closed form in time): pads biting the asphalt, spans hitting their stops, cowls grinding round the engines, nose, canopy and hull locks."""
    o = [K.emit(pad(f'pad{n}'), n=90, t0=LAND + .01 * i, duration=.05, speed=(1.5, 5.5), spread=24., ring=True, life=(.2, .7), size=(.0006, .0016), ground_y=0., seed=10 + i) for i, n in enumerate(('FL', 'FR', 'BL', 'BR'))]; dn = parked()[:3, :3]
    J = [((.42, .56, -.45), WHEEL, .10, 110, (.6, .1, .7)), ((.16, .74, 1.05), NOSE, .10, 110, (.7, .6, .1)), ((.34, 1.02, .02), CANOPY, .12, 170, (.8, .5, .2)), ((.41, .56, .30), HULL, .12, 220, (1., .2, .3))]; kw = dict(speed=(.5, 6.5), life=(.22, 1.2), size=(.0004, .0018), drag=.50, bounce=.36, ground_y=0.)
    for i, (q, t0, du, n, d) in enumerate(J):
        for j, sg in enumerate((1, -1)): o.append(K.emit(at(q, sg), dn @ A(sg * d[0], d[1], d[2]), n=n, t0=t0 + .012 * j, duration=du, spread=40., seed=40 + 2 * i + j, **kw))
    for i, (n, q, t0, t1, d, k) in enumerate(RUB): o.append(K.emit(on(n, q), dn @ A(*d), n=k, t0=t0, duration=t1 - t0, spread=26., radius=.006, seed=70 + i, **kw))
    return K.join(*o)
def vent(i, n):
    """Outward direction of the gas vent of leg n: along the ground, away from the craft."""
    f = pad(n); return lambda t: (lambda q: A(q[0], 0, q[2]) / np.hypot(q[0], q[2]) * .75 + [0, -1, 0])(f(t))
def air(t):
    """Emitters of the ground dust: four pads slamming down, then the belly-jet pulses."""
    e = [dict(pos=lambda x, f=pad(f'pad{n}'): f(x) + [0, .10, 0], dir=(0, -1, 0), radius=.05, throttle=.7, t0=LAND, t1=LAND + .10) for n in ('FL', 'FR', 'BL', 'BR')]
    e += [dict(pos=lambda x, f=pad(n): f(x) + [0, .12, 0], dir=vent(i, n), radius=.050, throttle=lambda x: .7 * float(smooth(x, WHEEL, WHEEL + .05) * (1 - smooth(x, WHEEL + .40, WHEEL + .64))), t0=WHEEL, t1=WHEEL + .64) for i, n in enumerate(('padFL', 'padFR', 'padBL', 'padBR'))]      # the legs take the weight: each blows its dust outwards
    for a, b in PULSE: e += [dict(pos=jet(i, 'p'), dir=jet(i, 'd'), radius=.040, throttle=puff, t0=a, t1=b) for i in range(4)]
    return [q for q in e if q['t0'] <= t + .1 and q['t1'] > t - 2.6]
DUST = dict(rate=900, life=2.1, speed=6.5, reach=2.0, size=.40, sigma=.42, height=.15, burst=40, wind=(-.25, 0, .30))
def window(im, x, y, rx, ry, stops, soft=1.):
    """Colourist's power window: an ellipse (centre and radii in fractions of the frame) taken down by `stops`, feathered from its centre outwards."""
    H, W = im.shape[:2]; v, u = np.mgrid[:H, :W].astype(np.float32); d = np.hypot(((u + .5) / W - x) / rx, ((v + .5) / H - y) / ry); return im * (2. ** (-stops * (1 - smooth(d, 1 - soft, 1.))))[..., None].astype(np.float32)
AIR = .7                                       # street haze of the two hero shots: thinner than Riyadh's default, the tower keeps its contrast
def varnish(o, cam, body=.84, gloss=(.55, 2.1)):
    """Secondary grade of paint and visor, on the render itself. The pigment reflects no blue, so the blue channel is the pure varnish reflection: the pigment goes down half a stop with a shoulder, weak
    veiling reflections go down and clear ones up, which gives the depth of polished lacquer. In the mirror visor the studio lights beside the vehicle (reflected direction towards +x) are painted out."""
    x = np.asarray(o['rgb'], np.float32); a = np.asarray(o['alb'], np.float32); D = np.asarray(o['depth'], np.float32); near = ((D > 0) & (D < 12))[..., None]; H, W = D.shape; q = np.maximum(a[..., 0], 1e-3)
    m = near * (smooth(a[..., 0], .25, .5) * (1 - smooth(a[..., 2] / q, .06, .22)) * smooth(a[..., 1] / q, .40, .52))[..., None]; c = np.minimum(x[..., 2:] * np.float32([1.12, 1.03, 1.]), x); d = (x - c) * body * np.float32([1., 1.04, 1.]); d = d / np.sqrt(1 + (d[..., :1] / .80) ** 2)
    v = near * (1 - smooth(np.abs(a - np.float32([.36, .32, .27])).max(-1), .03, .08))[..., None]; R = cam.rays(W, H); v = v * smooth(cam.pos[1] + R[..., 1:2] * D[..., None], 1.12, 1.22); n = np.asarray(o['nrm'], np.float32); n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-3); r = R - 2 * (R * n).sum(-1, keepdims=True) * n
    x = x + (d + c * (gloss[0] + (gloss[1] - gloss[0]) * smooth(x[..., 2:], .10, .60)) - x) * m; l = smooth(r[..., :1], .10, .45) * smooth(x.mean(-1, keepdims=True), .06, .30); y = .6 * (1 - np.exp(-x / .6)); y = y * (1 - l) + l * np.minimum(y, .07 + .06 * y); return (x + (y - x) * v).astype(np.float32)
def contact(im, o, cam, parts, k=.62, r=.022, res=.004, ext=2.4):
    """Tight dark line where rubber, soles and pads press on the road: the footprint of everything lower than 25 mm is drawn on the ground plane and the road next to it is occluded. The low studio lights
    beside the vehicle would otherwise shine into that gap."""
    n = int(2 * ext / res); q = np.zeros((n, n), np.uint8)
    for m, _ in parts:
        T = np.asarray(m.V)[np.asarray(m.F)]; T = T[(T[..., 1] < .025).all(1) & (np.abs(T[..., [0, 2]]) < ext).all((1, 2))]
        for z in ((T[..., [0, 2]] + ext) / res).astype(np.int32): cv2.fillConvexPoly(q, z, 1)
    D = np.asarray(o['depth'], np.float32); H, W = D.shape; P = np.asarray(cam.pos) + cam.rays(W, H) * D[..., None]; d = cv2.distanceTransform(1 - q, cv2.DIST_L2, 5) * res; u, v = (((P[..., i] + ext) / res).astype(np.float32) for i in (0, 2)); d = cv2.remap(d.astype(np.float32), u, v, cv2.INTER_LINEAR, borderValue=9.)
    on_road = (D > 0) * (1 - smooth(np.abs(P[..., 1]), .008, .020)); return (im * (1 - on_road * (k * np.exp(-(d / r) ** 1.3) + .22 * np.exp(-d / .11)))[..., None]).astype(np.float32)
def plate(o, cam, t, stops=.5, tint=(.97, .99, 1.05), flare=.007):
    """Fogged plate of the two hero shots, with a depth key: the tower (0.2 to 1.5 km) goes a little darker and cooler than the glowing sky behind it, measured by coverage so that its blurred outline stays
    clean; plus the faint warm veil of a lens that looks into the sun, which keeps the blacks open."""
    im = Y.finish_fog({**o, 'rgb': varnish(o, cam)}, cam, AIR, t=t); D = np.asarray(o['depth'], np.float32); D = D[..., 0] if D.ndim == 3 else D; e = im.shape[1] / 1080.; r = max(2, round(11 * e)); sky = (D <= 0).astype(np.float32); b = lambda x: cv2.GaussianBlur(x, (0, 0), 9 * e)
    full = cv2.dilate(D, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)); n = np.linalg.norm(o['nrm'], axis=-1); c = np.where(D > 0, np.clip(np.maximum(D / np.maximum(full, 1), n), 0, 1), 0); d = np.where(b(sky) > .002, D / np.maximum(c, .05), D); k = (smooth(d, 150., 330.) * (1 - smooth(d, 1300., 2200.)))[..., None]
    S = b(im * sky[..., None]) / np.maximum(b(sky), 1e-3)[..., None] * (1 - c[..., None]) * (b(sky) > .002)[..., None]; S = np.minimum(S, im); return (S + (im - S) * (1 + k * (2. ** -stops * np.float32(tint) - 1)) + flare * np.float32([1.15, .97, .85])).astype(np.float32)
def main_fx(rgb, o, cam, t):
    """Engine glow on the ground, heat haze, jet dust and sparks over the fogged plate."""
    M, p = hull(t); o = V.put(o, rgb); f, h = spool(t), puff(t); S = fire(); R = M[:3, :3]; back = [((M @ [*q, 1])[:3], R @ d, r) for q, d, r in hero.nozzles(p)]; belly = [((M @ [*q, 1])[:3], R @ d, r) for q, d, r in hero.down_nozzles(p)]
    jets = [(q, d, r, .8 * h) for q, d, r in belly if h > .02] if p > .40 else []; main_ = [(q, d, r * .8, .5 * f) for q, d, r in back if p > .60]; L = [V.plume_lights(jets, .6, 'gold', ground_y=0.)] * bool(jets) + [K.lights(S, t, groups=5, power=1.4)]; L = np.concatenate(L)
    if len(L): o = V.put(o, V.relight(o, cam, L))
    hz = [(q, d, r, 1.7 * min(1., 2.2 * f), 1.2) for q, d, r in back if f > .02] + [(q, d, r * 1.6, .5, .8) for q, d, r in belly if jets]
    if hz: o = V.put(o, V.heat_haze(o['rgb'], cam, o, hz, t, strength=1.4))
    if main_: o = V.put(o, V.plume(o, cam, main_, t, 'gold', length=.7, half=None))
    e = air(t)
    if e: o = V.put(o, V.dust(o, cam, e, 0., Y.SUN, .62 * np.asarray(Y.SUN_E), (.52, .47, .54), t, albedo=(.62, .50, .38), lights=L, occluders=[((M @ [0, .72, -1.1, 1])[:3], (M @ [0, .72, .9, 1])[:3], .30)], inside=[V.plume_fx(o, cam, jets, t, 'gold', length=.45, brightness=.5, ground_y=0.)] if jets else [], half=min(o['depth'].shape) >= 540, shadow=.6, **{**DUST, 'sigma': DUST['sigma'] * (1 - .62 * float(smooth(t, 2.95, 3.7)))}))
    return K.composite(o, cam, S, t, shutter=1 / 32., brightness=1.15)
def main(t, W, H, spp):
    sub = 1 if W < 600 else 3 if spp < 24 else 4; s = int(round(t * 60)); cam = main_cam(t); o = film(main_build, main_cam, t, W, H, spp, subs=sub, shutter=1 / 90., seed=s); v, r = main_parts(t); im = Y.motion_blur(contact(plate(o, cam, CLOCK + t), o, cam, v + r), o, lambda _: cam, t, clock=CLOCK + t, car_shutter=1 / 30.); return post.finish(window(main_fx(im, o, cam, t), 1.05, .84, .80, .36, 1.45), seed=s, **GRADE)
SHOTS = dict(main=main)
