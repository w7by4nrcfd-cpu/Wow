"""Scene 5 (20-28 s): the space race.  Our ship overtakes the silver rival through the asteroid belt, Mars ahead.  t = 0..3 s, neck and neck at TP.
FRAME  The origin rides with our ship: flight direction +Z, up +Y; the belt streams towards -Z at SPEED.  Camera and ships are fixed during the shutter, only the rocks move (one built scene, two instanced groups shifted per sub-frame).
LAYERS  path-traced ships and rocks (trace) + clean backdrop: Mars, air, stars, dust (backdrop, haze_rgb) + additive energy and glinting dust (energy, motes), depth tested (comp)."""
import functools, os, time, cv2, numba as nb, numpy as np, mitsuba as mi
from scipy.interpolate import CubicSpline
from ..core import geo as g
from ..core.timeline import smooth, smoother, lerp, rng
from ..rendering import render as R
from ..environments import space as S
from ..particles import volumes as V_
A = np.array; TP = 1.5; F = 28.; SPEED = 56.; SHUTTER = 1 / 180; TRAIL_V = 9.                    # poster time | lens mm | m/s | s | m/s the trail drifts back
GOLD = ((.74, .87, 1.), (1., .54, .13), (1., .21, .03), (.22, .36, 1.)); ICE = ((.88, .94, 1.), (.34, .56, 1.), (.10, .20, .95), (.24, .40, 1.)); HONEY = ((1., .70, .28), (1., .45, .085), (1., .20, .02)); WARM = A([1., .60, .22]); BLUE = A([.45, .66, 1.])

# ================================================================== motion (all of it closed form or splines of t)
def _key(T, V): return CubicSpline(A(T, float), A(V, float), bc_type='natural')
ROLL = _key((-1.5, 0, .55, 1.05, 1.60, 2.15, 2.7, 3.3, 4.5), (0, -9, 12, 40, 35, 8, -14, -8, 0))       # bank, + = towards the camera: rolls in first, the path follows
@functools.lru_cache(None)
def _path():
    """A banked turn: sideways acceleration = lift of the bank angle, integrated twice; the nose follows the velocity with a lag."""
    t = np.linspace(-1.5, 4.5, 1201); dt = t[1] - t[0]; a = 7.5 * np.tan(np.radians(ROLL(t))); v = np.cumsum(a) * dt; v -= np.interp(TP, t, v) - 3.2; x = np.cumsum(v) * dt; x -= np.interp(TP, t, x); return t, x, v
def hero_pos(t): T, x, _ = _path(); return A([np.interp(t, T, x), .22 * np.sin(1.7 * t + .5) - .22 * np.sin(1.7 * TP + .5), 0.])
def buffet(t, a=1.): return a * (np.sin(41 * t) + .6 * np.sin(67 * t + 1.3) + .4 * np.sin(97 * t + 2.1)) / 2
def hero_tf(t):
    """World matrix of our ship (rest frame, before hero.lift); it turns about its own centre of mass (0, .75, 0)."""
    T, _, v = _path(); r = float(ROLL(t)); yaw = np.degrees(np.arctan2(np.interp(t - .10, T, v), 26.)) + .13 * float(ROLL(t + .06)); pitch = 2.5 + .085 * abs(r) + buffet(t, .22)
    return g.T(*hero_pos(t)) @ g.R('y', yaw) @ g.R('x', -pitch) @ g.R('z', -(r + buffet(t + .3, .35))) @ g.T(0, -.75, 0)
def gap(t): return -4.8 * (smoother(t, -.6, 3.6) - .5)                                          # drift of the rival along the flight, 0 at TP
def rival_tf(t):
    p = _lane() + A([.35 * np.sin(1.1 * (t - TP)), .22 * np.sin(1.6 * (t - TP)), gap(t) - gap(TP)]); r = 14 - 14 * smooth(t, 1.3, 2.4) + 5 * np.sin(1.9 * t); return g.T(*p) @ g.R('y', -3 + 2. * np.sin(1.3 * t)) @ g.R('x', -1.5 + buffet(t + 5, .15)) @ g.R('z', -r + buffet(t + 9, .25))
# camera: composed in the frame. TH = angle between view axis and flight axis, PH = direction of flight in the picture, EL = how much we look down on a level ship, D = distance, HX/HY = place of our ship on the film (mm, 20.25 x 36)
_K = (-.5, .5, 1.5, 2.5, 3.5); TH = _key(_K, (55, 60, 67, 76, 82)); PH = _key(_K, (116, 115, 114, 114, 113)); EL = _key(_K, (17, 17, 15, 14, 15)); D = _key(_K, (6.3, 5.85, 5.6, 5.7, 6.1)); HX = _key(_K, (-1.9, -3.05, -3.55, -4.7, -4.9)); HY = _key(_K, (-7.0, -2.8, .2, 2.0, 3.2))
def basis(t):
    """Camera axes in world space (rows: right, up, forward)."""
    th, ph, e = np.radians([TH(t), PH(t), EL(t)]); d = A([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]); n = A([np.sin(ph), -np.cos(ph), 0]); b = g.norm(d[2] * d - A([0, 0, 1.])); y = np.cos(e) * n + np.sin(e) * b; return np.stack([-np.cross(y, d), y, d], 1)
def ray(B, x, y): return g.norm(A([x, y, F])) @ B
def camera(t):
    B = basis(t); c = (hero_tf(t) @ [0, .80, -.05, 1])[:3] - ray(B, HX(t) + buffet(t, .03), HY(t) + buffet(t + 2, .03)) * D(t); return R.Camera(c, c + B[2], F, up=B[1])
RV = (5.45, 1.3, 13.)                                                                                # rival at TP: film x, y (mm), distance
@functools.lru_cache(None)
def _lane(): return camera(TP).pos + ray(basis(TP), *RV[:2]) * RV[2]
@functools.lru_cache(None)
def heaven():
    """Mars and the sun, fixed directions chosen for the poster frame. -> centre, radius, to_sun"""
    B = basis(TP); r = 1e6; return ray(B, -.8, 12.6) * r / np.sin(np.radians(15.5)), r, g.norm(A([.84, .50, -.14]) @ B)

# ================================================================== light
E = S.SUN * .68; EM = S.SUN * 1.75                                                              # sun on the ships and rocks | sun on the planet (its own exposure)
@functools.lru_cache(None)
def key(): return g.norm(A([.90, .43, .06]) @ basis(TP))                                            # the sun as the ships see it: 14 deg further round to the side than the light on Mars, so that no flat panel mirrors it into the lens
def ambient(d):
    """Radiance of everything that is not the sun: the glow of Mars (planet bounce, exaggerated), a soft neutral fill from behind the camera, a cool shadow side, a narrow band that draws highlights along the hulls."""
    c, _, _ = heaven(); B = basis(TP); m = g.norm(c); x = d @ m; s = d @ key(); o = .020 * A([.94, .98, 1.08]) + np.zeros(d.shape); l = lambda q, w: np.exp((q - 1) / w)[..., None]
    o = o + A([1.30, .66, .32]) * l(x, .13) * 1.05 + A([1., .62, .38]) * l(x, .6) * .10 + A([1., .90, .78]) * l(s, .22) * .30; k = d @ g.norm(-B[0] * .85 - B[1] * .40 + B[2] * .25); o = o + A([.58, .77, 1.]) * l(k, .20) * .55; k = d @ g.norm(-B[0] * .30 + B[1] * .75 - B[2] * .60); o = o + A([.80, .90, 1.]) * l(k, .16) * SKY; k = d @ g.norm(-B[2] * .70 - B[0] * .62 + B[1] * .35); o = o + A([1., .93, .84]) * l(k, .30) * FILL
    u = d @ g.norm(B[1] * .82 + B[0] * .57); v = d @ B[2]; return o + A([1., .95, .88]) * (np.exp(-((u - .80) / .055) ** 2) * (.5 + .5 * np.tanh((v + .25) / -.2)) * .55)[..., None]
FILL, SKY = 1.05, .80
def env(cam):
    """Light map for camera cam: ambient() everywhere, but inside the picture the true backdrop (Mars, haze), so that the view through the canopy glass continues the background."""
    k = 1.32; w = R.Camera(cam.pos, cam.pos + cam.f, F / k, up=cam.u); h = 1024; q = backdrop(w, h * 9 // 16, h); _trim()
    def sky(d):
        o = ambient(d); z = d @ cam.f; x, y = (np.where(z > .2, F * (d @ a) / np.maximum(z, .2), 99.) for a in (cam.r, cam.u)); e = np.maximum(abs(x) / 10.125, abs(y) / 18.); m = (z > .2) * (1 - smooth(e, 1.03, k - .03)); s = h / 36. / k; b = cv2.remap(q, (x * s + q.shape[1] / 2 - .5).astype(np.float32), (h / 2 - y * s - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); return o * (1 - m[..., None]) + b * m[..., None]
    return R.envmap(3072, sky, [(key(), .55, E)])
def point(sc, name, p, I, w=1.): sc.light(name, {'type': 'point', 'position': [float(v) for v in p], 'intensity': {'type': 'rgb', 'value': [float(v) for v in I]}, 'sampling_weight': w})

# ================================================================== rocks that pass close to the lens
SC = ('namaqualand_boulder_04', 'namaqualand_boulder_06', 'rock_07', 'moon_rock_05')
HAND = [(1.50, -9.7, -3.6, 34., 1.5, 3, 7)]      # time it crosses, film x, y (mm), distance, radius, scan, seed
@functools.lru_cache(None)
def flybys():
    """[(centre in the ship frame at t = 0, radius, scan, rotation, spin axis, deg/s)]: hand placed at the poster frame, random elsewhere, none within reach of the ships."""
    o = []
    def add(tk, x, y, dist, rad, k, seed):
        r = rng(f'fly{seed}'); c = camera(tk); p = c.pos + ray(basis(tk), x, y) * dist + [0, 0, SPEED * tk]
        for t in np.linspace(-.2, 3.2, 69):                                                          # clearance to camera and both ships over the whole shot
            q = p - [0, 0, SPEED * t]; d = min(np.linalg.norm(q - camera(t).pos) - .35, np.linalg.norm(q - hero_pos(t)) - 2.0, np.linalg.norm(q - rival_tf(t)[:3, 3]) - 2.8)
            if d < rad * 1.05 or _planet(q, rad, camera(t)) < 0: return False
        if _busy(dict(pos=p, vel=np.zeros(3), radius=rad), 9.): return False
        o.append((p, rad, k, g.R(g.norm(r.normal(size=3)), r.uniform(0, 360)), g.norm(r.normal(size=3)), r.uniform(-50, 50))); return True
    for h in HAND: add(*h)
    r = rng('flybys')
    for i in range(260):
        u = r.random(6); tk = -.1 + 3.5 * u[0]; a = u[1] * 6.283; q = 1.02 + .7 * u[2]; x, y = 10.1 * q * np.cos(a), 18 * q * np.sin(a); dist = 2.6 + 26 * u[3] ** 1.6; rad = min(.16 * (1 - .93 * u[4]) ** (-1 / 1.5), .09 * dist + .5)
        if abs(tk - TP) > .10: add(tk, x, y, dist, rad, int(u[5] * 4) if rad > .11 * dist else 2 + int(u[5] * 2), 100 + i)
    return o
def _planet(p, r, cam):
    """Angle (deg) between the edge of a rock and the edge of the disc of Mars, negative in front of it."""
    v = np.asarray(p) - cam.pos; d = np.linalg.norm(v, axis=-1); return np.where(v @ cam.f > 0, np.degrees(np.arccos(np.clip(v @ g.norm(heaven()[0]) / d, -1, 1)) - np.arcsin(np.clip(np.asarray(r) / d, 0, 1))) - 15.5, 9.)
def _shy(cam): return lambda P, r: smooth(_planet(P, r, cam), .1, 1.8)                             # rocks shrink away before they reach the planet: they would be black pebbles on its bright face
def anchor(t): return camera(TP).pos + ray(basis(TP), -8.6, -16.4) * 58. + [0, 0, SPEED * (TP - t)]      # one big cratered body, 60 m off, radius 8.2 m: the lower left corner of the poster frame
def drift(t, cam, n=420):
    """The middle distance (32-420 m): sharp sunlit rocks in loose swarms that give the field its depth. -> {shape: [(4x4, level of detail)]}, in view at time t only"""
    r = rng('drift'); G = {}
    for i in range(n):
        u = r.random(6); tk = -.8 + 4.6 * u[0]; c = camera(tk); dist = 32 * 13 ** u[1]; rf = .11 * (1 - .97 * u[2]) ** (-1 / 1.75); x, y = 13 * (2 * u[3] - 1), 21 * (2 * u[4] - 1); p = c.pos + ray(basis(tk), x, y) * dist + [0, 0, SPEED * tk]; rad = rf * dist / F; R0 = g.R(g.norm(r.normal(size=3)), r.uniform(0, 360)) @ g.R(g.norm(r.normal(size=3)), r.uniform(-25, 25) * t); q = p - [0, 0, SPEED * t] - cam.pos; z = q @ cam.f; e = rad * F / max(z, 1.) * 1.2
        if z < 25 or g.fbm(p[None] / 60., 1., 3, .5, seed=8)[0] < .04 or abs(q @ cam.r) / z * F > 10.3 + e or abs(q @ cam.u) / z * F > 18.2 + e or (rf > .1 and _busy(dict(pos=p, vel=np.zeros(3), radius=rad), .3)): continue
        k = float(_shy(cam)(q + cam.pos, rad))
        if k > .03: G.setdefault(int(u[5] * 14), []).append((g.T(*(q + cam.pos)) @ R0 @ g.S(rad * k), 5 if rf > .45 else 4 if rf > .2 else 3))
    q = anchor(t) - cam.pos; z = q @ cam.f
    if z > 20 and abs(q @ cam.r) / z * F < 15 and abs(q @ cam.u) / z * F < 23: G.setdefault(10, []).append((g.T(*(q + cam.pos)) @ g.R([.543, .470, .696], 118 - 3.8 * (t - TP)) @ g.S(8.2), 6))
    return G
def _scan(k):
    """Full-resolution photogrammetry rock, radius 1, darkened to asteroid albedo. -> (Mesh, Mat)"""
    import glob; from ..core import gltf; from ..rendering.materials import Mat
    m, mt = max(gltf.load(glob.glob(f'{S.A}/models/{SC[k]}/*.gltf')[0]).parts(), key=lambda p: len(p[0].F)); lo, hi = m.bounds(); m = m.tf(g.S(1 / np.linalg.norm(m.V - (lo + hi) / 2, axis=1).max()) @ g.T(*-(lo + hi) / 2)); tone = 1.6 * A(((.060, .048, .039), (.033, .028, .026), (.080, .049, .033), (.060, .056, .053))[k])
    h = lambda a: cv2.resize(a[..., :3].astype(np.float32), (1024, 1024), interpolation=cv2.INTER_AREA); c = h(mt.color); m0 = S._grey(c); c = np.concatenate([np.clip(tone * S._photo(x, m0), .008, .55).astype(np.float32) for x in np.array_split(c, 16)]); c = np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055).astype(np.float32); n = h(mt.normal); n[..., :2] = np.clip((n[..., :2] - .5) * 1.5 + .5, 0, 1); q = cv2.resize(mt.rough.astype(np.float32), (512, 512), interpolation=cv2.INTER_AREA) if isinstance(mt.rough, np.ndarray) else np.full((4, 4), .85, np.float32)
    return m, Mat(color=c, rough=np.clip(q, .55, 1.), normal=n, spec=.35)
def add_flybys(sc, t, cam):
    """Into two movable groups: front_g (nearer than our ship, they cover the trail) and mv_g (shared with the belt)."""
    G = {}
    for p, rad, k, R0, ax, w in flybys():
        q = p - [0, 0, SPEED * t]; v = q - cam.pos; z = v @ cam.f; n = np.linalg.norm(v)
        if z < -1. or n > 120 or np.degrees(np.arccos(np.clip(z / n, -1, 1))) - np.degrees(np.arcsin(min(rad * 1.6 / n, 1))) > 48: continue
        G.setdefault(k, {}).setdefault('front' if n < D(t) - .4 else 'mv', []).append(g.T(*q) @ g.R(ax, w * t) @ R0 @ g.S(rad))
    sand = [g.T(*(cam.pos - 30 * cam.f)) @ g.S(1e-3)]
    for k in range(len(SC)):
        X = {tag: G.get(k, {}).get(tag) or sand for tag in ('front', 'mv')}; m, mt = _scan(k); m2 = g.Mesh(m.V, m.F, m.N, m.UV + [512., 0])                               # whole texture tiles: marks the front rocks in the uv output
        for tag, L in X.items(): sc.extra.setdefault(f'{tag}_g', {'type': 'shapegroup'})[f'{tag}s{k}'] = _half(lambda: R.to_mi(g.join([(m2 if tag == 'front' else m).tf(x) for x in L]), mt, f'{tag}{k}')); sc.light(f'{tag}_i', {'type': 'instance', 'shapegroup': {'type': 'ref', 'id': f'{tag}_g'}})
    return sc

# ================================================================== the plate
def thrust(t): return .86 + .14 * smooth(t, .5, 1.3) + .02 * np.sin(31 * t)
def nozzles(t):
    from ..vehicles import hero, rival
    X = hero_tf(t) @ g.T(0, hero.lift(1.), 0); Y = rival_tf(t); f = lambda M, L: [((M @ [*p, 1])[:3], M[:3, :3] @ A(d, float), r) for p, d, r in L]; return f(X, hero.nozzles(1.)), f(Y, rival.NOZZLES)
def _seen(a, t, cam):
    """Inside the frame (with a margin for shadows and reflections)?"""
    q = a['pos'] + a['vel'] * t - [0, 0, SPEED * t] - cam.pos; z = q @ cam.f; r = a['radius']; m = r * 1.3 + 2.; return z > -r and abs(q @ cam.r) < max(z, 0) * .375 + m and abs(q @ cam.u) < max(z, 0) * .655 + m and r / max(z, 1) > .0011 and not _busy(a)
@functools.lru_cache(None)
def _cams(): return [(t, camera(t)) for t in (TP, 3.)]
def _busy(a, lim=.7):
    """Big belt rocks that would sit right behind our canopy or the rival's nose in the poster and the last frame (they eat both silhouettes)."""
    for t, c in _cams():
        q = a['pos'] + a['vel'] * t - [0, 0, SPEED * t] - c.pos; z = q @ c.f; x, y, r = q @ c.r / max(z, .1) * F, q @ c.u / max(z, .1) * F, a['radius'] / max(z, .1) * F
        if z > 0 and (r > lim and -7.5 - r < x < 10.4 + r and -5 - r < y < 9 + r + 2 * (t > TP) or r > .5 and x < -1.5 + r and y < -7.5 + r): return True
        if t == TP and z > 0 and r > .10 and (abs(x + 1 - 3.9 * np.clip((-7 - y) / 10.3, 0, 1)) < 2.4 + r and -18.5 < y < -6 or 1.4 - r < x < 5.4 + r and -5 - r < y < 6 + r): return True       # nothing behind the exhaust and in the gap between the two ships
    return False
HIDDEN = ('wheel_f', 'wheel_r', 'engine', 'exhaust', 'chain', 'swing', 'shock', 'fork_lo', 'radiator', 'fender_f')          # motorcycle parts sealed inside the closed hull
@functools.lru_cache(None)
def dash():
    """Instrument of the cockpit: a round scanner (sweep, range rings, rocks, the rival), the course to the planet and a thrust bar. Line work only, no text."""
    from ..rendering.materials import Mat
    W, H, Q = 744, 416, 16; Y, C, R_ = A([1., .62, .06]), A([.40, .74, 1.]), A([1., .28, .08]); c = lambda x, y: (int(x * Q), int(y * Q)); kw = dict(lineType=cv2.LINE_AA, shift=4); k = lambda v, f=1.: tuple(float(x) * f for x in v); cx, cy, R0 = 236, 208, 172
    y, x = np.mgrid[:H, :W].astype(np.float32); d = np.hypot(x - cx, y - cy); a = (np.degrees(np.arctan2(y - cy, x - cx)) + 62) % 360; im = (C * .05 + (C * .035 + C * .42 * np.exp(-((360 - a) % 360) / 46)[..., None]) * (smooth(d, R0, R0 - 3) * (.45 + .55 * d / R0))[..., None]).astype(np.float32)
    [cv2.circle(im, c(cx, cy), int(r * Q), k(C, f), w, **kw) for r, f, w in ((R0, .9, 4), (R0 * .66, .30, 2), (R0 * .33, .30, 2))]; [cv2.circle(im, c(cx + u, cy + v), int(r * Q), k(q), -1, **kw) for u, v, r, q in ((78, -58, 15, R_), (-64, 30, 6, C), (22, 84, 8, C), (-96, -52, 5, C), (104, 40, 6, C), (0, 0, 11, Y))]
    X = np.linspace(0, 1, 40); P = np.stack([450 + 200 * X, 330 - 230 * X ** .55], 1); cv2.polylines(im, [np.round(P * Q).astype(np.int32)], False, k(Y, .8), 5, **kw); cv2.circle(im, c(*P[14]), 9 * Q, (1., .95, .8), -1, **kw); cv2.circle(im, c(664, 92), 38 * Q, k(R_), -1, **kw); cv2.circle(im, c(664, 92), 50 * Q, k(R_, .5), 3, **kw)
    for i in range(12): cv2.rectangle(im, c(470 + 20 * i, 380 - 6 - 3 * i), c(482 + 20 * i, 390), k(Y if i < 7 else R_, .95 if i < 9 else .16), -1, **kw)
    im = im + .3 * cv2.GaussianBlur(im, (0, 0), 9); return Mat(color=(.01, .01, .012), rough=.12, coat=1., emit={'type': 'bitmap', 'bitmap': mi.Bitmap(np.ascontiguousarray(im[::-1] * 1.5, np.float32)), 'raw': True, 'filter_type': 'bilinear', 'wrap_mode': 'clamp'})
def cargo():
    """Straps of the delivery box for the flight, in the frame of the box centre: two webbing belts over the lid with cam buckles, a pressed panel edge on the lid."""
    from ..vehicles import hero
    a = np.linspace(0, np.pi / 2, 9); hz, hy, r = .1965, .2150, .034; L = np.r_[[[-hz, -.150], [-hz, -.02], [-hz, .10]], np.c_[-hz + r - r * np.cos(a), hy - r + r * np.sin(a)], np.c_[np.linspace(-.10, .10, 9), np.full(9, hy)], np.c_[hz - r + r * np.sin(a), hy - r + r * np.cos(a)], [[hz, .10], [hz, -.150]]]
    d = np.gradient(L, axis=0); n = np.c_[-d[:, 1], d[:, 0]]; n /= np.linalg.norm(n, axis=1)[:, None]; n = n * np.sign((n * (L - [0, .05])).sum(1))[:, None]; belt = lambda w, h, o=0.: [np.c_[[-w, w, w, -w], *(np.stack([p + q * o, p + q * o, p + q * (o + h), p + q * (o + h)]).T[::-1])] for p, q in zip(L, n)]
    strap = lambda x: [(g.loft(belt(.0170, .0032)).move(x).smooth(40), 'rubber'), (g.join([g.loft(belt(.0011, .0008, .0030)).move(x + e) for e in (-.0128, .0128)]).smooth(40), 'steel'), (g.join([g.box(.050, .010, .034, .003).move(x, hy + .006, -.112), g.box(.040, .008, .010, .002).move(x, hy + .0135, -.124)]).smooth(), 'steel'), (g.box(.034, .011, .020, .003).move(x, hy + .010, -.101).smooth(), 'plastic_black')]
    q = g.rrect(.196, .286, .016, 8); return [(m, hero.M.get(k)) for x in (-.142, .142) for m, k in strap(x)] + [(g.tube(np.c_[q[:, 0], np.full(len(q), hy - .0002), q[:, 1]], .0017, 10, closed=True).smooth(), hero.M.get('satin_black')), (g.join([g.box(.034, .010, .030, .004).move(s * .060, hy + .003, 0) for s in (-1, 1)]).smooth(), hero.M.get('plastic_black'))]
def build(t, cam, H, ships=True, faces=9e5):
    """-> compiled scene. Everything that streams past during the shutter sits in two instanced groups."""
    sc = R.Scene(); sc.env_array(env(cam)); sc.sun(heaven()[0], A([1.30, .60, .25]) * .75, 'bounce'); sh = np.array([0, 0, -SPEED * t]); S.asteroid_field(sc, t, cam, H, clear=9., density=11., seed='race', keep=lambda a: _seen(a, t, cam), max_faces=faces, name='belt', shift=sh, split=260., size=_shy(cam), extra=drift(t, cam), fixed=True); add_flybys(sc, t, cam); sc.extra['env']['sampling_weight'] = 10.
    if ships:
        from ..vehicles import hero, rival; from ..characters import rider
        X = hero_tf(t); q = R.Scene(); T, _, v = _path(); r1 = float(ROLL(t + .05)); fl = 9 * np.clip((float(ROLL(t + .1)) - float(ROLL(t - .1))) / 25, -1, 1)
        kw = dict(throttle=.55 * thrust(t), jets=0., gear=1., petal=3., flap=(-fl, fl), dash=dash()); M = hero.M.get; N = set(hero.build()[0]); W = {n for n in N if n.startswith(('wing', 'flap', 'tip'))}
        matt = {id(M('box_shell')): hero.paint(A(hero.YL) * .86, .28, 1.42), id(M('hero_yellow')): hero.paint(hero.YL, .20), id(M('wing_yellow')): hero.paint(hero.YL, .24), id(M('wing_skin')): M('wing_skin').copy(rough=.52, coat=.5, coat_gloss=.5)}      # satin finish on the box and the wings: large flat panels that would mirror the sun and burn out while the ship rolls
        q.add_parts([(m, matt.get(id(k), k)) for m, k in hero.parts(1., skip=N - W - {'box'}, **kw)] + hero.parts(1., skip=W | {'box', *HIDDEN}, **kw), X @ g.T(0, hero.lift(1.), 0)); q.add_parts(cargo(), X @ g.T(0, hero.lift(1.), 0) @ hero.transforms(1.)['box'] @ g.T(0, 1.192, -.84)); fine = set(q.items); q.add_parts(rider.parts(pose='ride', t=t, **hero.rider_kw(1., root=X))); mid = set(q.items); q.add_parts(rival.parts(t, .9, strobe=0., lod=1), rival_tf(t))
        for i, k in enumerate(list(q.items)):                                                       # one material at a time, so the numpy copies never pile up
            mat, ms = q.items.pop(k); m = g.join(ms); m = m if k in fine else _thin(m, .003 if k in mid else .005); x = _half(lambda: R.to_mi(m, mat, 1000 + i)); del ms, m
            sc.light(f'ship{i}', x)
        a, b = nozzles(t); h = thrust(t); P = trail_path(t); B = basis(t); c = rival_tf(t)[:3, 3]
        sc.softbox(cam.pos + ray(B, 18.5, 5.) * 15., c, 4.4, 4.4, A([.72, .87, 1.]) * 7., 'coolR');      # cool card beside the picture: draws the edges of the rival against black space
        for i, (s, I) in enumerate(((.6, 3.), (1.2, 10.), (2.0, 16.), (2.9, 14.), (4.0, 8.))): point(sc, f'trl{i}', _along(P, s), WARM * I * h)
        for i, (s, I) in enumerate(((.8, 10.), (2.0, 18.))): p = _along(P, s); point(sc, f'gold{i}', p + g.norm(c - p) * 1.5, WARM * I * h)       # the glow of the exhaust that reaches the rival
        p = anchor(t); sc.light('rocksun', {'type': 'spot', 'to_world': mi.ScalarTransform4f().look_at([float(v) for v in p + g.norm(A([.80, .34, .50]) @ basis(TP)) * 40], [float(v) for v in p], [0, 1, 0]), 'intensity': {'type': 'rgb', 'value': [float(v) for v in E * [.95, 1., 1.02] * 1.25 * 1600]}, 'cutoff_angle': 16., 'beam_width': 13., 'sampling_weight': .5})      # stronger, more grazing sun on the big rock only
        for i, (p, d, r) in enumerate(b[:2]):
            for j, (s, I) in enumerate(((.55, .8), (1.7, 3.))): point(sc, f'ex{i}{j}', p + d * s, BLUE * I, .6)
    _trim(); ms = sc.build(); sc.extra.clear(); del sc; _trim(); return ms
def _trim(keep=('s05_race', 'timeline', 'oidn')):
    """Drop every cached source mesh and texture of the project (they reload from /dev/shm in seconds): the machine is small and shared, the compiled scene is all we need."""
    import gc, ctypes, sys
    for n, m in list(sys.modules.items()):
        if n.startswith('src.') and n.split('.')[-1] not in keep: [f.cache_clear() for f in list(vars(m).values()) if callable(getattr(f, 'cache_clear', None))]
    gc.collect(); ctypes.CDLL('libc.so.6').malloc_trim(0)
def _release():
    """Hand freed kernel and wavefront memory back to the system."""
    import ctypes, drjit as dr; dr.flush_malloc_cache(); ctypes.CDLL('libc.so.6').malloc_trim(0)
def _half(f):
    """Textures in half floats while f() converts materials (half the memory, no visible change)."""
    from ..rendering.materials import Mat
    t = Mat._t
    def h(s, x, raw): d = t(s, x, raw); return {**d, 'format': 'fp16'} if isinstance(d, dict) and d.get('type') == 'bitmap' else d
    Mat._t = h
    try: return f()
    finally: Mat._t = t
def _thin(m, h):
    """Weld vertices inside cells of h metres (same facing, same patch of the texture): below one pixel, saves memory."""
    if m.N is None or m.UV is None: return m
    k = np.floor(m.V / h + .5).astype(np.int64); k -= k.min(0); n = np.round(m.N * 1.4).astype(np.int64) + 2; u = np.floor(m.UV * 8).astype(np.int64) % 64; q = (((k[:, 0] * 4099 + k[:, 1]) * 4099 + k[:, 2]) * 125 + n[:, 0] * 25 + n[:, 1] * 5 + n[:, 2]) * 4096 + u[:, 0] * 64 + u[:, 1]
    _, i, j = np.unique(q, return_index=True, return_inverse=True); f = j.reshape(-1)[m.F]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]; return g.Mesh(m.V[i], f, m.N[i], m.UV[i]) if len(f) else m
def _along(P, s): d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; return A([np.interp(s, d, P[:, k]) for k in range(3)])
def trail_path(t, n=60, length=17., side=0):
    """Where the exhaust released at earlier times is now (metres behind the ship grow with TRAIL_V). side 0 = between the nozzles, +-1 = one of them. P[0] = nozzle"""
    a = np.linspace(0, length / TRAIL_V, n); o = []
    for q in a: L, _ = nozzles(t - q * smooth(q * TRAIL_V, .5, 9.)); p = (L[0][0] + L[1][0]) / 2 if side == 0 else L[0 if side > 0 else 1][0]; d = L[0][1]; o.append(p + d * TRAIL_V * q * np.exp(-q * 3) + A([0, 0, -1.]) * TRAIL_V * q * (1 - np.exp(-q * 3)))
    return A(o)
def trace(ms, cam, W, H, spp, subs, depth=7, seed=0, ckpt=None):
    """Path trace with the rocks streaming past during the shutter; always 1 sample per launch, so coverage comes from the very same samples as the colour and silhouettes composite without fringes.
    -> dict raw (noisy, sky removed), alb, nrm, cov (coverage), z (mean hit distance), front (coverage of the rocks nearer than our ship), still (depth and normals of the frozen frame without those rocks).
    ckpt = file that stores the running sums, so a killed process can go on where it stopped."""
    lock = R.slot(); P = mi.traverse(ms); mv = [k for k in P.keys() if k in ('mv_i.to_world', 'front_i.to_world')]; subs = min(subs, spp); per = max(1, spp // subs); nb = max(1, int(np.ceil(W * H / 2.1e6))); e = np.linspace(0, H, nb + 1).astype(int); sens = []; tt = time.time()
    for a, b in zip(e[:-1], e[1:]): q = cam.dict(W, H); q['film'].update(crop_offset_x=0, crop_offset_y=int(a), crop_width=W, crop_height=int(b - a)); sens.append(mi.load_dict(q))
    I = lambda s, n, sd: R.sample(ms, s, n, sd, depth, True, 'al:albedo,nn:sh_normal,dd:depth,uv:uv'); A_ = mi.load_dict({'type': 'aov', 'aovs': 'dd:depth,nn:sh_normal'}); Z = lambda s, n, sd: np.array(mi.render(ms, sensor=s, integrator=A_, spp=n, seed=sd), np.float32)[..., -4:]
    shot = lambda I, n, sd: np.concatenate([np.nan_to_num(I(s, n, sd * 97 + j), posinf=0, neginf=0) for j, s in enumerate(sens)])
    def place(u, only=None):
        for k in mv: P[k] = mi.AffineTransform4f(g.T(0, 0, -SPEED * u if only is None or k in only else -1e7).astype(np.float32))
        P.update()
    i0 = 0; S_ = dict(acc=np.zeros((H, W, 9), np.float32), cov=np.zeros((H, W), np.float32), zz=np.zeros((H, W), np.float32), ft=np.zeros((H, W), np.float32))
    if ckpt and os.path.exists(ckpt):
        with np.load(ckpt) as q: i0 = int(q['i']); S_ = {k: q[k] for k in S_}
    for i in range(i0, subs):
        place(SHUTTER * ((i + .5) / subs - .5))
        for j in range(per):
            _release(); q = shot(I, 1, (seed * 4099 + i) * 16 + j); c = q[..., :3]; q[..., :3] = c * np.minimum(1, 24 / np.maximum(c.max(-1, keepdims=True), 1e-6)); d = q[..., 9]; q[..., :3] *= d[..., None] > 0; S_['acc'] += q[..., :9]; S_['cov'] += d > 0; S_['zz'] += d; S_['ft'] += (d > 0) & (q[..., 10] > 400)
        if os.environ.get('RACE_DEBUG'): print(f'race: launch {i + 1}/{subs}  {time.time() - tt:.0f} s', flush=True)
        if ckpt and i % 2 == 1: np.savez(ckpt + '.tmp.npz', i=i + 1, **S_); os.replace(ckpt + '.tmp.npz', ckpt)
    place(0., []); ship = np.mean([shot(Z, 1, 900 + j)[..., 0] > 0 for j in range(2)], 0, np.float32); place(0., [k for k in mv if not k.startswith('front')]); Q = [shot(Z, 1, 3 + 100 * j) for j in range(5)]; lock.close(); dq = np.median([np.where(q[..., 0] > 0, q[..., 0], 1e9) for q in Q], 0); dq = np.where(dq < 1e8, dq, 0).astype(np.float32); nq = np.mean([q[..., 1:4] for q in Q], 0); n = subs * per; im = S_['acc'] / n; cov = (S_['cov'] / n)[..., None]
    return dict(raw=im[..., :3], alb=im[..., 3:6], nrm=im[..., 6:9], cov=cov, z=S_['zz'] / np.maximum(S_['cov'], 1), front=(S_['ft'] / n)[..., None], ship=ship, subs=subs, still=dict(rgb=np.zeros_like(im[..., :3]), alb=im[..., 3:6], nrm=nq, depth=dq))

# ================================================================== atmosphere, backdrop, energy
def backdrop(cam, W, H):
    """Stars, Mars with its air and the thin dust of the belt: everything behind the rocks. Computed in screen space, no renderer, no sampling noise. -> scene-linear rgb"""
    c, r, sd = heaven(); L = g.norm(sd); rot = S.face_rot(camera(TP).pos, c, -98, -19, up=basis(TP)[1], roll=-6); x, cov = S.mars_plate(cam, W, H, c, r, sd, rot, E=EM, relief=1.3, albedo=1.65, mist=.55, ss=1.5 if H > 700 else 2.)
    z = np.zeros((H, W, 3), np.float32); st = S.stars(dict(rgb=z, raw=z, nrm=z), cam, 7., 2.2)['rgb']; m = st.max(-1); q = cv2.dilate(m, np.ones((9, 9))); st = st * ((np.maximum(m, 1e-6) / np.maximum(q, 1e-6)) ** np.clip(.8 * np.log1p(q * 2) - .4, 0, 2.2))[..., None]; d = cam.rays(W, H); o = (cam.pos - c) / r * 3389.5; I, Q = S._air(d, o, L @ np.eye(3), 3389.5, S.TOP['mars'], 1, S._ATM['mars'][0] * .62, S._ATM['mars'][1], S._lut('mars') ** .62, S._SR['mars'], 40, S._MS['mars']); a = cov[..., None]
    return ((st @ NEUTRAL * (1 - a) + x) * Q + I * EM * [.70, .75, .88] + haze_rgb(d) * (1 - .8 * a)).astype(np.float32)
NEUTRAL = .35 * np.eye(3) + .65 * np.outer([1., 1., 1.], [.2126, .7152, .0722]).T                 # the Milky Way almost without colour
def haze_rgb(d):
    """Sunlit dust between the rocks along world directions d: a few torn wisps that run to the vanishing point, black in between."""
    ph = np.arctan2(d[..., 1], d[..., 0]); lt = np.log(np.maximum(np.arccos(np.clip(d[..., 2], -1, 1)), .05)); q = np.stack([np.cos(ph) * 2.6, np.sin(ph) * 2.6, lt * 1.5], -1).reshape(-1, 3); f = lambda *a, **k: g.fbm(q * a[0], *a[1:], **k).reshape(d.shape[:-1])
    n = smooth(f([1, 1, 1], 1.1, 3, .5, seed=5), .06, .50) * np.clip(.45 + 1.2 * f([1.3, 1.3, .8], 2.6, 7, .56, seed=9), 0, 2.) ** 1.8; return A([1., .82, .66]) * (.0040 + .085 * n)[..., None]
def motes(o, cam, t, n=2600, seed=0):
    """Chips and dust glinting in the sun, only inside the torn lanes and well away from the lens, streaked by the flight (depth tested)."""
    r = rng(f'motes{seed}'); L = A([54., 54., 70.]); q = r.random((n, 3)); u = r.random((n, 3)); c = cam.pos + cam.f * 34.; p = (q * L + [0, 0, -SPEED * t] - (c - L / 2)) % L + (c - L / 2); w0 = p + [0, 0, SPEED * t]; lane = smooth(g.fbm(w0 / [9., 9., 30.], 1., 3, .5, seed=21), .02, .22); ds = np.linalg.norm(p - cam.pos, axis=1); ok = (np.linalg.norm(p - hero_pos(t), axis=1) > 1.8) & (ds > 9.) & (lane > .02) & (_planet(p, 0., cam) > .3); p, u, ds, lane = p[ok], u[ok], ds[ok], lane[ok]
    b = 10 ** (-1.9 + 1.9 * u[:, 0] ** 3) * lane; w = .0010 + .0030 * u[:, 1] ** 7; col = E * A([1., .88, .74]) * b[:, None]; h = A([0, 0, -SPEED * SHUTTER * .5]); f = np.linspace(-1, 1, 5); c = np.cos(f * np.pi / 2) ** .8
    return V_.lines(o, cam, np.concatenate([p + h * x for x in f[:-1]]), np.concatenate([p + h * x for x in f[1:]]), np.tile(w, 4), np.concatenate([col * x for x in c[:-1]]), np.concatenate([col * x for x in c[1:]]))
@nb.njit(parallel=True, fastmath=True, cache=True)
def _jet(O, D, Z, J, Q, T, t, C, out):
    """Tapered exhaust of a fast engine in thin air, in nozzle radii: cool white core with shock cells, thin crossed shock lines, streaky golden sheath, torn tail. Emission only, adds to out (h,w,3).
    Q rows: 0-2 nozzle | 3-5 axis | 6-8 u | 9-11 v | 12 radius | 13 length (radii) | 14 brightness | 15 seed"""
    h, w = Z.shape; ss = lambda x: x * x * (3 - 2 * x)
    for j in nb.prange(h):
        for i in range(w):
            for q in range(len(Q)):
                R = Q[q, 12]; L = Q[q, 13]; P = np.zeros((2, 3))
                for a in range(3):
                    for c in range(3): P[0, a] += (O[c] - Q[q, c]) / R * Q[q, 3 + 3 * a + c]; P[1, a] += D[j, i, c] * Q[q, 3 + 3 * a + c]
                A_ = P[1, 1] ** 2 + P[1, 2] ** 2 + 1e-9; B_ = P[0, 1] * P[1, 1] + P[0, 2] * P[1, 2]; e = B_ * B_ - A_ * (P[0, 1] ** 2 + P[0, 2] ** 2 - 9.)
                if e <= 0: continue
                e = np.sqrt(e) / A_; sm = -B_ / A_; s0 = sm - e; s1 = sm + e; ax = P[1, 0] if abs(P[1, 0]) > 1e-6 else 1e-6; a = (-.3 - P[0, 0]) / ax; b = (L - P[0, 0]) / ax; s0 = max(s0, min(a, b), 0.); s1 = min(s1, max(a, b), (Z[j, i] if Z[j, i] > 0 else 1e8) / R)
                if s1 <= s0: continue
                n = 40; r0 = r1 = r2 = 0.
                for k in range(n):
                    v = (k + J[j % 128, i % 128]) / n * 2 - 1; s = sm + e * (.3 * v + .7 * v * v * v); ds = e * (.3 + 2.1 * v * v) * 2 / n          # dense around the axis
                    if s < s0 or s > s1: continue
                    x = P[0, 0] + P[1, 0] * s; y = P[0, 1] + P[1, 1] * s; z = P[0, 2] + P[1, 2] * s; xp = max(x, 0.); u = min(xp / L, 1.); y += .22 * u * u * np.sin(xp * .33 - t * 47 + Q[q, 15] * 9); z += .22 * u * u * np.sin(xp * .29 - t * 41 + Q[q, 15] * 17)
                    rb = (1.02 + .26 * (1 - np.exp(-xp / 1.1))) * (1 - .66 * u); rho = np.sqrt(y * y + z * z) / rb
                    U = x * .012 - t * 2.9 + Q[q, 15]; n0 = V_._tri(T, U, y / rb * .30 + 3 * Q[q, 15], z / rb * .30, 0) - .5; n1 = V_._tri(T, U * 1.9, y / rb * .85, z / rb * .85 + Q[q, 15], 3) - .5; st = 1 - abs(2 * V_._tri(T, U * 1.6 + .3, y / rb * 1.15, z / rb * 1.15, 0) - 1); st = st * st
                    g_ = rho * (1 - (1.2 * n0 + .9 * n1) * (.18 + 1.3 * u)); lim = 1 - ss(min(max((g_ - .72 + .30 * u) / (.30 + .20 * u), 0.), 1.)); end = (1 - u) ** 1.25 * (1 - ss(min(max((u - .50 + .9 * n0 + .5 * n1) / .5, 0.), 1.)) * .85)
                    ph = xp / (3.0 - .9 * u) + .12 + .10 * n0 * u; f = ph - np.floor(ph); am = np.exp(-u * 2.9); cell = am * np.exp(-(rho / max(.50 * (1 - .75 * f), .08)) ** 2) * np.exp(-3.4 * f) * (1 - np.exp(-22 * f)); lin = am * np.exp(-((rho - .86 * abs(2 * f - 1)) / .075) ** 2) * (rho < 1)
                    core = np.exp(-(rho / (.46 - .16 * u)) ** 2) * np.exp(-u * 3.2); shell = np.exp(-((g_ - .70) / .21) ** 2) * (.25 + 1.6 * st) * np.exp(-u * 1.5); tail = np.exp(-(g_ / .62) ** 2) * ss(min(u / .35, 1.)) * max(.35 + 2.1 * n0 + 1.4 * n1 + .5 * st, 0.); lip = np.exp(-((g_ - .78) / .26) ** 2) * np.exp(-xp / 2.4); halo = .050 * np.exp(-(rho * rb / (.95 + .9 * u)) ** 2) * np.exp(-u * 1.9) * (1 - u) * min(max((x + .3) / .6, 0.), 1.) * ds * Q[q, 14]
                    m = lim * end * min(max((x + .3) / .3, 0.), 1.) * ds * Q[q, 14]; wc = min(u * 2.6, 1.); mt = min(u * 1.3, 1.)
                    for c in range(3):
                        v = (1.45 * core + 6.2 * cell + .8 * lin) * (C[0, c] * (1 - wc) + (.35 * C[0, c] + .65 * C[1, c]) * wc) + 1.15 * shell * (C[1, c] * (1 - .6 * mt) + C[2, c] * .6 * mt) + .85 * tail * (C[1, c] * (1 - mt) + C[2, c] * mt) + .55 * lip * C[3, c]
                        v = v * m + halo * (.4 * C[1, c] + .6 * C[2, c])
                        if c == 0: r0 += v
                        elif c == 1: r1 += v
                        else: r2 += v
                out[j, i, 0] += r0; out[j, i, 1] += r1; out[j, i, 2] += r2
def jets(o, cam, t, N, C, length, brightness):
    """N = [(exit centre, flow direction, radius, throttle)] -> radiance (h,w,3), depth tested against o."""
    H, W = o['depth'].shape; Q = []
    for i, (p, d, r, h) in enumerate(N): B = g.frame(g.norm(d))[:3, :3]; k = t * 11.3 + i * 5.1; Q.append([*p, *B[:, 2], *B[:, 0], *B[:, 1], r, length * (.3 + .7 * h) * (1 + .03 * np.sin(k * 3.1)), brightness * h * (1 + .05 * np.sin(k * 2.1) + .03 * np.sin(k * 4.7)), (i * .37) % 1 + .1])
    out = np.zeros((H, W, 3), np.float32); _jet(np.asarray(cam.pos, float), cam.rays(W, H), np.asarray(o['depth'], np.float32), V_._blue(), A(Q, float), V_._tex(), float(t), A(C, float), out); return out
def energy(o, cam, t):
    """Exhaust of both ships (ours golden, the rival's blue-white) and the thin golden filaments that our ship leaves behind. Additive layer, tested against the ships and the rocks behind them."""
    a, b = nozzles(t); h = thrust(t); z = dict(o, rgb=np.zeros_like(o['rgb'])); L = jets(o, cam, t, [(p, d, r * .95, h) for p, d, r in a], GOLD, 17.5, .92) + jets(o, cam, t + 3, [(p, d, r * .92, .95) for p, d, r in b], ICE, 16., .85)
    for s in (1, -1): L = L + V_.trail(z, cam, trail_path(t, side=s, length=3.9)[::-1], t, width=.10, strands=60, palette=HONEY, brightness=.021 * h, speed=TRAIL_V * 2.2, twist=.7, sparkle=20, seed=s + 2)
    return L
GRADE = dict(lift=(.0034, .0036, .0042), exposure=.47, contrast=1.16, sat=1.10, split=((.86, .97, 1.16), (1.03, 1., .95)), vignette=.32, bloom_s=.16, bloom_t=1., grain=.008, k=.015, ca=.0010)
def plate(t, W, H, spp, subs=None):
    """Path-traced layer and its camera. With RACE_PLATES=<dir> in the environment finished plates are kept there and an interrupted trace goes on where it stopped (delete them after any change of the scene)."""
    c = camera(t); d = os.environ.get('RACE_PLATES'); f = f'{d}/race_{t:g}_{W}x{H}_{spp}.npz' if d else None
    if f and os.path.exists(f):
        with np.load(f) as q: q = dict(q)
        o = {k: v for k, v in q.items() if not k.startswith('still_')}; o['still'] = {k[6:]: v for k, v in q.items() if k.startswith('still_')}; return o, c
    o = trace(build(t, c, H), c, W, H, spp, subs or spp, seed=int(t * 60), ckpt=f and f + '.part'); _trim(); _release()
    if f: np.savez(f, **{k: v for k, v in o.items() if k != 'still'}, **{'still_' + k: v for k, v in o['still'].items()}); os.remove(f + '.part') if os.path.exists(f + '.part') else None
    return o, c
def _soft(L, d):
    """The additive layer is depth tested once per pixel: anti-alias its cut edges (blur in a compressed scale, only along depth steps)."""
    d = np.where(d > 0, d, 1e4).astype(np.float32); k = np.ones((3, 3)); e = cv2.GaussianBlur((cv2.dilate(d, k) > 1.03 * cv2.erode(d, k)).astype(np.float32), (0, 0), .6)[..., None]; q = L / (1 + L); q = cv2.GaussianBlur(q.astype(np.float32), (0, 0), .85); return L * (1 - e) + q / np.maximum(1 - q, .02) * e
def _smear(x, o, c, W, H):
    """Closes the steps between the shutter positions of near rocks: a short blur along the flight, exactly as long as one step, everywhere but on the ships."""
    d = c.rays(W, H); ax = d @ c.f; u = -c.r[2] + d @ c.r / ax * c.f[2]; v = -c.u[2] + d @ c.u / ax * c.f[2]; n = np.hypot(u, v) + 1e-6; l = np.where((o['cov'][..., 0] > 0) & (o['ship'] < .5), SPEED * SHUTTER / o['subs'] / np.maximum(o['z'] * ax, 1.) * n * F * H / 36, 0).clip(0, H / 40).astype(np.float32); k = int(l.max()) | 1
    if k < 2: return x
    l = cv2.blur(cv2.dilate(l, np.ones((k, k))), (k, k)); X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)); f = 1 - cv2.dilate((o['ship'] > 0).astype(np.float32), np.ones((5, 5))); s = 0.; a = 1e-6
    for q in np.linspace(-.5, .5, 9): m = [(X + u / n * l * q).astype(np.float32), (Y - v / n * l * q).astype(np.float32)]; w = cv2.remap(f, *m, cv2.INTER_LINEAR)[..., None]; s = s + w * cv2.remap(x, *m, cv2.INTER_LINEAR); a = a + w
    b = (np.clip(l - .5, 0, 1) * f)[..., None]; return (x * (1 - b) + s / a * b).astype(np.float32)
def comp(o, c, t, W, H):
    """Plate + backdrop + haze + dust + energy -> scene-linear picture. The noisy plate is composited first and denoised afterwards; pure sky keeps the clean backdrop."""
    from ..rendering.oidn import denoise
    sky = backdrop(c, W, H); z = o['z'][..., None]; T = np.exp(-z / 1500.); cov = o['cov']; fog = haze_rgb(c.rays(W, H)) + A([.010, .0085, .0075]); x = (o['raw'] * T + cov * fog * (1 - T) + (1 - cov) * sky).astype(np.float32); x = np.where(cv2.dilate(cov, np.ones((3, 3)))[..., None] > 0, denoise(np.maximum(x, 0), o['alb'], o['nrm']), sky)
    x = _smear(x, o, c, W, H); st = o['still']; L = _soft(energy(st, c, t) + motes(st, c, t), st['depth']); f = cv2.GaussianBlur(o['front'], (0, 0), .6 * H / 960 + .3)[..., None]; x = x + L * (1 - f)
    k = np.maximum(cv2.resize(x, (W // 4, H // 4), interpolation=cv2.INTER_AREA) - 2.5, 0); k = cv2.GaussianBlur(np.minimum(k, 6), (0, 0), sigmaX=W * .030, sigmaY=H * .0009); return x + cv2.resize(k, (W, H), interpolation=cv2.INTER_CUBIC).clip(0) * A([1., .80, .62], np.float32) * .07      # faint anamorphic streak of the burners
def race(t, W, H, spp):
    from ..postprocessing import post
    o, c = plate(t, W, H, spp); return post.finish(comp(o, c, t, W, H), seed=int(t * 60), **GRADE)
SHOTS = {'race': race}
