"""Scene 5 (20-28 s): the space race.  Our ship overtakes the silver rival through the asteroid belt, Mars ahead.  t = 0..3 s, neck and neck at TP.
FRAME  The origin rides with our ship: flight direction +Z, up +Y; the belt streams towards -Z at SPEED.  Camera and ships are fixed during the shutter, only the rocks move (one built scene, two instanced groups shifted per sub-frame).
LAYERS  path-traced ships and rocks (trace) + clean backdrop: Mars, air, stars, dust (backdrop, haze_rgb) + additive energy and glinting dust (energy, motes), depth tested (comp)."""
import functools, os, time, cv2, numpy as np, mitsuba as mi
from scipy.interpolate import CubicSpline
from ..core import geo as g
from ..core.timeline import smooth, smoother, rng
from ..rendering import render as R
from ..environments import space as S
from ..particles import volumes as V_, jets as J
A = np.array; TP = 1.5; F = 28.; SPEED = 56.; SHUTTER = 1 / 72; TRAIL_V = 9.                    # poster time | lens mm | m/s | s | m/s the trail drifts back
HONEY = ((1., .70, .28), (1., .45, .085), (1., .20, .02)); WARM = A([1., .60, .22]); BLUE = A([.45, .66, 1.])

# ================================================================== motion (all of it closed form or splines of t)
def _key(T, V): return CubicSpline(A(T, float), A(V, float), bc_type='natural')
ROLL = _key((-1.5, -.2, .4, 1.0, 1.55, 2.1, 2.7, 3.3, 4.5), (36, 31, 30, 37, 44, 40, 33, 33, 34)); TRIM = 36.       # bank, + = towards the camera: rolls in first, the path follows | bank of straight flight, chosen so that the lens always sees the deck and the box
@functools.lru_cache(None)
def _path():
    """A banked turn: sideways acceleration = lift of the bank angle, integrated twice; the nose follows the velocity with a lag."""
    t = np.linspace(-1.5, 4.5, 1201); dt = t[1] - t[0]; a = 7.5 * np.tan(np.radians(ROLL(t) - TRIM)); v = np.cumsum(a) * dt; v -= np.interp(TP, t, v) - .5; x = np.cumsum(v) * dt; x -= np.interp(TP, t, x); return t, x, v
def hero_pos(t): T, x, _ = _path(); return A([np.interp(t, T, x), .22 * np.sin(1.7 * t + .5) - .22 * np.sin(1.7 * TP + .5), 0.])
def buffet(t, a=1.): return a * (np.sin(41 * t) + .6 * np.sin(67 * t + 1.3) + .4 * np.sin(97 * t + 2.1)) / 2
def hero_tf(t):
    """World matrix of our ship (rest frame, before hero.lift); it turns about its own centre of mass (0, .75, 0)."""
    T, _, v = _path(); r = float(ROLL(t)); yaw = np.degrees(np.arctan2(np.interp(t - .10, T, v), 26.)) + .13 * float(ROLL(t + .06)); pitch = 2.5 + .085 * abs(r) + buffet(t, .22)
    return g.T(*hero_pos(t)) @ g.R('y', yaw) @ g.R('x', -pitch) @ g.R('z', -(r + buffet(t + .3, .35))) @ g.T(0, -.75, 0)
def gap(t): return 6.8 * (.5 - smoother(t, -.1, 3.7))                                           # the rival relative to us along the flight: ahead before TP, neck and neck around 1.7, a length behind at the end
def rival_tf(t):
    u = t - TP; p = _lane() + A([.30 * np.sin(1.1 * u) - 1.9 * smoother(t, 1.5, 2.3), .22 * np.sin(1.6 * u), gap(t) - gap(TP)]); r = 20 + 14 * np.sin(1.9 * u); return g.T(*p) @ g.R('y', -3 + 2. * np.sin(1.3 * t)) @ g.R('x', -1.5 + buffet(t + 5, .15)) @ g.R('z', -r + buffet(t + 9, .25))
# camera: composed in the frame. TH = angle between view axis and flight axis, PH = direction of flight in the picture, EL = how much we look down on a level ship, D = distance, HX/HY = place of our ship on the film (mm, 20.25 x 36)
_K = (-.5, .5, 1.5, 2.5, 3.5); TH = _key(_K, (52, 56, 61, 65, 69)); PH = _key(_K, (120, 119, 118, 116, 114)); EL = _key(_K, (16, 16, 15, 14, 15)); D = _key(_K, (6.3, 5.9, 5.7, 6.2, 6.6)); HX = _key(_K, (-2.4, -3.2, -3.75, -4.7, -5.0)); HY = _key(_K, (-4.5, -2., .2, 1.2, 2.))
def basis(t):
    """Camera axes in world space (rows: right, up, forward)."""
    th, ph, e = np.radians([TH(t), PH(t), EL(t)]); d = A([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]); n = A([np.sin(ph), -np.cos(ph), 0]); b = g.norm(d[2] * d - A([0, 0, 1.])); y = np.cos(e) * n + np.sin(e) * b; return np.stack([-np.cross(y, d), y, d], 1)
def ray(B, x, y): return g.norm(A([x, y, F])) @ B
def camera(t):
    B = basis(t); c = (hero_tf(t) @ [0, .80, -.05, 1])[:3] - ray(B, HX(t) + buffet(t, .03), HY(t) + buffet(t + 2, .03)) * D(t); return R.Camera(c, c + B[2], F, up=B[1])
RV = (5.2, 2.1, 10.3)                                                                                # rival at TP: film x, y (mm), distance
@functools.lru_cache(None)
def _lane(): return camera(TP).pos + ray(basis(TP), *RV[:2]) * RV[2]
@functools.lru_cache(None)
def heaven():
    """Mars and the one sun of the scene (right, high, slightly behind the ships), fixed directions chosen for the poster frame. -> centre, radius, to_sun"""
    B = basis(TP); r = 1e6; return ray(B, -.8, 12.6) * r / np.sin(np.radians(15.5)), r, g.norm(A([.90, .37, .23]) @ B)

# ================================================================== light
E = S.SUN * 2.1; EM = S.SUN * 1.9                                                              # sun on the ships and rocks | sun on the planet (its own exposure)
def ambient(d):
    """Radiance of everything that is not the sun disc: the glow of Mars from above (exaggerated), the dusty glow around the sun (its bright core draws the rim on glass and paint), a strip on the sun side that draws one long highlight along the hulls. The side towards the lens stays dark: only a faint cool sky."""
    c, _, L = heaven(); B = basis(TP); x = d @ g.norm(c); s = d @ L; o = .014 * A([.86, .97, 1.16]) + np.zeros(d.shape); l = lambda q, w: np.exp((q - 1) / w)[..., None]
    o = o + A([1.30, .66, .32]) * (l(x, .13) * 1.25 + l(x, .6) * .07) + A([1., .92, .82]) * (l(s, .006) * 45. + l(s, .05) * 1.4 + l(s, .30) * .22); k = d @ g.norm(-B[0] * .30 + B[1] * .75 - B[2] * .60); o = o + A([.78, .90, 1.]) * l(k, .12) * SKY; k = d @ g.norm(-B[2] * .70 - B[0] * .62 + B[1] * .35); o = o + A([.90, .95, 1.]) * l(k, .30) * FILL
    a, e = np.arctan2(d @ B[0], d @ B[2]), d @ B[1]; o = o + A([1., .93, .82]) * (np.exp(-((a - .64) / .07) ** 2 - ((e - .10) / .50) ** 4) * RIM)[..., None]       # rim card just outside the right edge of the picture, behind the ships: grazing reflections on the canopies and every right-hand edge
    u = d @ g.norm(B[1] * .82 + B[0] * .57); v = d @ B[2]; return o + A([1., .95, .88]) * (np.exp(-((u - .80) / .055) ** 2) * (.5 + .5 * np.tanh((v + .25) / -.2)) * .60)[..., None]
FILL, SKY, RIM = .16, .22, 7.
def env(cam):
    """Light map for camera cam: ambient() everywhere, but inside the picture the true backdrop (Mars, haze), so that the view through the canopy glass continues the background."""
    k = 1.32; w = R.Camera(cam.pos, cam.pos + cam.f, F / k, up=cam.u); h = 1024; q = backdrop(w, h * 9 // 16, h); _trim()
    def sky(d):
        o = ambient(d); z = d @ cam.f; x, y = (np.where(z > .2, F * (d @ a) / np.maximum(z, .2), 99.) for a in (cam.r, cam.u)); e = np.maximum(abs(x) / 10.125, abs(y) / 18.); m = (z > .2) * (1 - smooth(e, 1.03, k - .03)); s = h / 36. / k; b = cv2.remap(q, (x * s + q.shape[1] / 2 - .5).astype(np.float32), (h / 2 - y * s - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); return o * (1 - m[..., None]) + b * m[..., None]
    return R.envmap(3072, sky, [(heaven()[2], .55, E)])
def point(sc, name, p, I, w=1.): sc.light(name, {'type': 'point', 'position': [float(v) for v in p], 'intensity': {'type': 'rgb', 'value': [float(v) for v in I]}, 'sampling_weight': w})

# ================================================================== rocks that pass close to the lens
SC = ('namaqualand_boulder_04', 'namaqualand_boulder_06', 'rock_07', 'moon_rock_05')
HAND = [(1.50, -8.6, -15.6, 12., 1.75, 1, 7), (1.503, 10.2, -16.4, 2.6, .16, 0, 11), (1.49, 10.4, 14.2, 17., .95, 1, 12), (1.505, -10.6, 8.4, 2.5, .15, 3, 13), (1.497, -7.6, 17.4, 4.5, .23, 1, 15)]      # time it crosses, film x, y (mm), distance, radius, scan, seed: the poster frame, one dark corner piece and four that rush past the lens
@functools.lru_cache(None)
def flybys():
    """[(centre in the ship frame at t = 0, radius, scan, rotation, spin axis, deg/s)]: hand placed at the poster frame, random elsewhere, none within reach of the ships."""
    o = []; way = [(t, camera(t), hero_pos(t), rival_tf(t)[:3, 3]) for t in np.linspace(-.2, 3.2, 69)]
    def add(tk, x, y, dist, rad, k, seed, hand=False):
        r = rng(f'fly{seed}'); c = camera(tk); p = c.pos + ray(basis(tk), x, y) * dist + [0, 0, SPEED * tk]
        for t, c, h, v in way:                                                                       # clearance to camera and both ships over the whole shot
            q = p - [0, 0, SPEED * t]; d = min(np.linalg.norm(q - c.pos) - .35, np.linalg.norm(q - h) - 2.0, np.linalg.norm(q - v) - 2.8)
            if d < rad * 1.05 or not hand and _planet(q, rad, c) < 0: return False
        q = p - c.pos - np.outer(tk + np.linspace(-.2, .2, 81), [0, 0, SPEED]); z = q @ c.f; mm = F / np.maximum(z, .1)
        if not hand and (_busy(dict(pos=p, vel=np.zeros(3), radius=rad), 9.) or ((z > 0) & (z < D(tk)) & (abs((q @ c.r) * mm - HX(tk) - 1.) < 7.5 + rad * mm) & (abs((q @ c.u) * mm - HY(tk) + .5) < 7.4 + rad * mm)).any()): return False       # nor in front of our ship: a rock there lasts one frame and only veils it
        o.append((p, rad, k, g.R(g.norm(r.normal(size=3)), r.uniform(0, 360)), g.norm(r.normal(size=3)), r.uniform(-50, 50))); return True
    for h in HAND: add(*h, True)
    r = rng('flybys')
    for i in range(260):
        u = r.random(6); tk = -.1 + 3.5 * u[0]; a = u[1] * 6.283; q = 1.02 + .7 * u[2]; x, y = 10.1 * q * np.cos(a), 18 * q * np.sin(a); dist = 2.6 + 26 * u[3] ** 1.6; rad = min(.16 * (1 - .93 * u[4]) ** (-1 / 1.5), .09 * dist + .5)
        if abs(tk - TP) > .10: add(tk, x, y, dist, rad, int(u[5] * 4) if rad > .11 * dist else 2 + int(u[5] * 2), 100 + i)
    return o
def _planet(p, r, cam):
    """Angle (deg) between the edge of a rock and the edge of the disc of Mars, negative in front of it."""
    v = np.asarray(p) - cam.pos; d = np.linalg.norm(v, axis=-1); return np.where(v @ cam.f > 0, np.degrees(np.arccos(np.clip(v @ g.norm(heaven()[0]) / d, -1, 1)) - np.arcsin(np.clip(np.asarray(r) / d, 0, 1))) - 15.5, 9.)
def _shy(cam): return lambda P, r: smooth(_planet(P, r, cam), .1, 1.8)                             # rocks shrink away before they reach the planet: they would be black pebbles on its bright face
def drift(t, cam, n=420):
    """The middle distance (32-420 m): sharp sunlit rocks in loose swarms that give the field its depth. -> {shape: [(4x4, level of detail)]}, in view at time t only"""
    r = rng('drift'); G = {}
    for i in range(n):
        u = r.random(6); tk = -.8 + 4.6 * u[0]; c = camera(tk); dist = 32 * 13 ** u[1]; rf = .11 * (1 - .97 * u[2]) ** (-1 / 1.75); x, y = 13 * (2 * u[3] - 1), 21 * (2 * u[4] - 1); p = c.pos + ray(basis(tk), x, y) * dist + [0, 0, SPEED * tk]; rad = rf * dist / F; R0 = g.R(g.norm(r.normal(size=3)), r.uniform(0, 360)) @ g.R(g.norm(r.normal(size=3)), r.uniform(-25, 25) * t); q = p - [0, 0, SPEED * t] - cam.pos; z = q @ cam.f; e = rad * F / max(z, 1.) * 1.2
        if z < 25 or g.fbm(p[None] / 60., 1., 3, .5, seed=8)[0] < .04 or abs(q @ cam.r) / z * F > 10.3 + e or abs(q @ cam.u) / z * F > 18.2 + e or (rf > .1 and _busy(dict(pos=p, vel=np.zeros(3), radius=rad), .3)): continue
        k = float(_shy(cam)(q + cam.pos, rad))
        if k > .03: G.setdefault(int(u[5] * 14), []).append((g.T(*(q + cam.pos)) @ R0 @ g.S(rad * k), 5 if rf > .45 else 4 if rf > .2 else 3))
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
@functools.lru_cache(None)
def _burners():
    from ..vehicles import hero, rival
    return hero.lift(1.), hero.nozzles(1.), rival.NOZZLES
def nozzles(t):
    y, a, b = _burners(); X = hero_tf(t) @ g.T(0, y, 0); Y = rival_tf(t); f = lambda M, L: [((M @ [*p, 1])[:3], M[:3, :3] @ A(d, float), r) for p, d, r in L]; return f(X, a), f(Y, b)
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
@functools.lru_cache(None)
def sooty():
    """The yellow of wings, winglets and engine cheeks as it looks after a flight: panel joints, fasteners, a tone per panel, soot that streams aft from the engines. One tile of 1.3 m seen from above: |x| .2 to 1.5, z -1.35 to -.05."""
    from ..vehicles import hero; from ..rendering.materials import Mat, micro
    n, m = 2048, 1.3; y, x = np.mgrid[:n, :n].astype(np.float32) / n * m; x += .2; z = y - 1.35; big = lambda a: cv2.resize(a.astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC); st, sm, sc = big(micro('brushed').T), big(micro('smudge')), big(micro('scratch')); st = cv2.GaussianBlur(np.clip((st - .5) * 2.4 + .5, 0, 1), (0, 0), sigmaX=2.4, sigmaY=12); st = .7 * st + .3 * sm; P = lambda a, b: (int((a - .2) / m * n * 16), int((b + 1.35) / m * n * 16)); ln = np.zeros((n, n), np.float32); dot = ln.copy(); tone = ln + 1.
    X = (.30, .53, .665, .83, .935, 1.03, 1.18, 1.42, 1.6)
    for i, a in enumerate(X[:-1]): cv2.line(ln, P(a, -1.35), P(a - .02, -.05), 1., 3, cv2.LINE_AA, 4); [cv2.circle(dot, P(a + e, b), 26, 1., -1, cv2.LINE_AA, 4) for e in (-.011, .011) for b in np.arange(-1.34, -.05, .030)]; tone *= 1 + (.055 * (-1) ** i) * (x > a)
    for i, b in enumerate((-1.16, -.965, -.845, -.70, -.56)): f = lambda a: b + .14 * (a - .2) / m + .05 * (i % 2); [cv2.line(ln, P(u, f(u)), P(v, f(v)), 1., 3, cv2.LINE_AA, 4) for j, (u, v) in enumerate(zip(X, X[1:])) if (i + j) % 2]; [cv2.circle(dot, P(a, f(a) + .011), 26, 1., -1, cv2.LINE_AA, 4) for a in np.arange(.2, 1.5, .030) if (i + sum(a > q for q in X) - 1) % 2]; tone *= 1 + (.04 * (-1) ** i) * (z > b + .14 * (x - .2) / m)
    so = np.exp(-(np.maximum(x - .36, 0) / .24) ** 1.6) * smooth(z, -.55, -1.02) * (.45 + .95 * st) + .40 * smooth(z, -.80, -1.10) * st * (.4 + sm); so = np.clip(so * (.62 + .6 * sm), 0, .90)[..., None]
    c = hero.YL * (tone * (.94 + .10 * sm))[..., None] * (1 - .35 * np.clip(sc * 1.4 - .5, 0, 1))[..., None]; c = c * (1 - so) + A([.030, .026, .022]) * so; c = c * (1 - .86 * ln)[..., None] * (1 - .55 * dot)[..., None]
    return Mat(raw={'type': 'twosided', 'bsdf': {'type': 'roughplastic', 'distribution': 'ggx', 'alpha': .30, 'int_ior': 1.5, 'nonlinear': False, 'diffuse_reflectance': {'type': 'bitmap', 'bitmap': mi.Bitmap(np.ascontiguousarray(c, np.float32)), 'raw': True, 'wrap_mode': 'clamp', 'format': 'fp16'}}})
def build(t, cam, H, ships=True, faces=9e5):
    """-> compiled scene. Everything that streams past during the shutter sits in two instanced groups."""
    sc = R.Scene(); sc.env_array(env(cam)); sc.sun(heaven()[0], A([1.30, .60, .25]) * .75, 'bounce'); sh = np.array([0, 0, -SPEED * t]); S.asteroid_field(sc, t, cam, H, clear=9., density=11., seed='race', keep=lambda a: _seen(a, t, cam), max_faces=faces, name='belt', shift=sh, split=260., size=_shy(cam), extra=drift(t, cam), fixed=True); add_flybys(sc, t, cam); sc.extra['env']['sampling_weight'] = 20.
    if ships:
        from ..vehicles import hero, rival; from ..characters import rider
        X = hero_tf(t); q = R.Scene(); fl = 9 * np.clip((float(ROLL(t + .1)) - float(ROLL(t - .1))) / 25, -1, 1)
        kw = dict(power=.36, throttle=.55 * thrust(t), jets=0., gear=1., petal=3., flap=(-fl, fl), dash=dash()); M = hero.M.get
        matt = {id(M('box_shell')): hero.paint(A(hero.YL) * .86, .28, 1.42)}; yel = {id(M('hero_yellow')), id(M('wing_yellow'))}      # satin finish on the box: large flat panels that would mirror the sun and burn out while the ship rolls
        dress = lambda m, k: (g.Mesh(m.V, m.F, m.N, np.c_[(abs(m.V[:, 0]) - .2) / 1.3, (m.V[:, 2] + 1.35) / 1.3]), sooty()) if id(k) in yel and m.V[:, 2].max() < -.2 else (m, matt.get(id(k), k)); q.add_parts([dress(m, k) for m, k in hero.parts(1., skip=set(HIDDEN), **kw)], X @ g.T(0, hero.lift(1.), 0)); fine = set(q.items); q.add_parts(rider.parts(pose='ride', t=t, **hero.rider_kw(1., root=X))); mid = set(q.items); q.add_parts(rival.parts(t, .9, strobe=0., lod=1), rival_tf(t))
        for i, k in enumerate(list(q.items)):                                                       # one material at a time, so the numpy copies never pile up
            mat, ms = q.items.pop(k); m = g.join(ms); m = m if k in fine else _thin(m, .003 if k in mid else .005); x = _half(lambda: R.to_mi(m, mat, 1000 + i)); del ms, m
            sc.light(f'ship{i}', x)
        a, b = nozzles(t); h = thrust(t); P = trail_path(t); B = basis(t); c = rival_tf(t)[:3, 3]
        sc.softbox(cam.pos + ray(B, 18.5, 5.) * 15., c, 4.4, 4.4, A([.80, .91, 1.]) * 4., 'coolR')       # card beside the picture, on the side of the sun: long highlights on the hulls
        for i, (s, I) in enumerate(((.6, 3.), (1.2, 10.), (2.0, 16.), (2.9, 14.), (4.0, 8.))): point(sc, f'trl{i}', _along(P, s), WARM * I * h)
        for i, (s, I) in enumerate(((.8, 10.), (2.0, 18.))): p = _along(P, s); point(sc, f'gold{i}', p + g.norm(c - p) * 1.5, WARM * I * h * np.clip((np.linalg.norm(c - p) - 3.3) / 2.9, 0, 1) ** 2, 1.5)       # the glow of the exhaust that reaches the rival, weaker as it closes in
        C = X @ g.T(0, hero.lift(1.), 0)
        for i, (p, I) in enumerate((((-.18, 1.44, -.24), A([1., .93, .82]) * 1.3), ((.0, 1.12, .55), A([.62, .80, 1.]) * 2.2))): point(sc, f'cab{i}', (C @ [*p, 1])[:3], I, .5)      # cabin light behind the pilot's right shoulder, glow of the instruments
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
    """Weld vertices inside cells of h metres (same facing, same patch of the texture; the normals are averaged, or curved parts glitter): below one pixel, saves memory."""
    if m.N is None or m.UV is None: return m
    k = np.floor(m.V / h + .5).astype(np.int64); k -= k.min(0); n = np.round(m.N * 1.4).astype(np.int64) + 2; u = np.floor(m.UV * 8).astype(np.int64) % 64; q = (((k[:, 0] * 4099 + k[:, 1]) * 4099 + k[:, 2]) * 125 + n[:, 0] * 25 + n[:, 1] * 5 + n[:, 2]) * 4096 + u[:, 0] * 64 + u[:, 1]
    _, i, j = np.unique(q, return_index=True, return_inverse=True); j = j.reshape(-1); f = j[m.F]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]; return g.Mesh(m.V[i], f, g.norm(np.stack([np.bincount(j, m.N[:, c]) for c in range(3)], 1)), m.UV[i]) if len(f) else m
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
    """Stars, the dust veil, Mars with its air: everything behind the rocks. Computed in screen space, no renderer, no sampling noise. -> scene-linear rgb"""
    c, r, L = heaven(); rot = S.face_rot(camera(TP).pos, c, *VIEW[:2], up=basis(TP)[1], roll=VIEW[2]); x, cov = S.mars_plate(cam, W, H, c, r, L, rot, E=EM, relief=1.1, albedo=1.65, mist=.55, fill=.32, ss=1.5 if H > 700 else 2.)
    z = np.zeros((H, W, 3), np.float32); st = S.stars(dict(rgb=z, raw=z, nrm=z), cam, 8., 0., size=.2, sat=1.35)['rgb']; m = st.max(-1); q = cv2.dilate(m, np.ones((9, 9))); st = st * ((np.maximum(m, 1e-6) / np.maximum(q, 1e-6)) ** np.clip(.8 * np.log1p(q * 2) - .4, 0, 2.2))[..., None]; d = cam.rays(W, H); o = (cam.pos - c) / r * 3389.5; I, Q = S._air(d, o, L @ np.eye(3), 3389.5, S.TOP['mars'], 1, S._ATM['mars'][0] * .62, S._ATM['mars'][1], S._lut('mars') ** .62, S._SR['mars'], 40, S._MS['mars']); a = cov[..., None]
    k = 2; v = cv2.resize(veil(d[::k, ::k]).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC); return ((st * np.exp(-9. * v[..., 2:]) + v) * (1 - a) * Q + x * Q + I * EM * [.70, .75, .88] + haze_rgb(d) * (1 - .8 * a)).astype(np.float32)
VIEW = (-98, -19, -6)                                                                              # longitude, latitude, roll of the face of Mars
def veil(d):
    """A far band of dust and unresolved stars behind the ships, along the flight: cool grey, torn, with dark lanes; never brighter than 8 percent on screen."""
    B = basis(TP); n = g.norm(np.cross(ray(B, -10.1, 9.), ray(B, 10.1, -9.))); c = d @ n; P = d.reshape(-1, 3); f = lambda k, *a, **q: g.fbm(P * k, *a, **q).reshape(c.shape); w = f(2.2, 1., 3, .5, seed=31); c = c + .16 * w
    b = np.exp(-(c / .30) ** 2) + .22; cl = np.clip(.62 + 1.25 * f(3.1, 1., 6, .55, seed=32), 0, 2.) ** 1.5; lane = smooth(f(4.3, 1., 6, .58, seed=33) + .30 * np.exp(-((c - .03) / .07) ** 2), .08, .42); t = np.clip(.5 + 1.6 * f(1.4, 1., 2, .5, seed=34), 0, 1)[..., None]
    return A([.70, .86, 1.16]) * (1 - t) * (VEIL * b * cl * (1 - .80 * lane))[..., None] + A([1.06, .92, .90]) * t * (VEIL * b * cl * (1 - .80 * lane))[..., None]
VEIL = .042
def haze_rgb(d):
    """Sunlit dust between the rocks along world directions d: a few torn wisps that run to the vanishing point."""
    ph = np.arctan2(d[..., 1], d[..., 0]); lt = np.log(np.maximum(np.arccos(np.clip(d[..., 2], -1, 1)), .05)); q = np.stack([np.cos(ph) * 2.6, np.sin(ph) * 2.6, lt * 1.5], -1).reshape(-1, 3); f = lambda *a, **k: g.fbm(q * a[0], *a[1:], **k).reshape(d.shape[:-1])
    n = smooth(f([1, 1, 1], 1.1, 3, .5, seed=5), .06, .50) * np.clip(.45 + 1.2 * f([1.3, 1.3, .8], 2.6, 7, .56, seed=9), 0, 2.) ** 1.8; return A([1., .90, .80]) * (.0030 + .075 * n)[..., None]
def motes(o, cam, t, n=2600, seed=0, box=(54., 54., 70.), near=9., far=34., gain=1., wide=1.):
    """Chips and dust glinting in the sun, only inside the torn lanes, streaked by the flight (depth tested)."""
    r = rng(f'motes{seed}'); L = A(box); q = r.random((n, 3)); u = r.random((n, 3)); c = cam.pos + cam.f * far; p = (q * L + [0, 0, -SPEED * t] - (c - L / 2)) % L + (c - L / 2); w0 = p + [0, 0, SPEED * t]; lane = smooth(g.fbm(w0 / [9., 9., 30.], 1., 3, .5, seed=21), .02, .22); ds = np.linalg.norm(p - cam.pos, axis=1); ok = (np.linalg.norm(p - hero_pos(t), axis=1) > 1.8) & (ds > near) & (lane > .02) & (_planet(p, 0., cam) > .3); p, u, ds, lane = p[ok], u[ok], ds[ok], lane[ok]
    b = gain * 10 ** (-1.9 + 1.9 * u[:, 0] ** 3) * lane; w = wide * (.0010 + .0030 * u[:, 1] ** 7); col = E * A([1., .88, .74]) * b[:, None]; h = A([0, 0, -SPEED * SHUTTER * .5]); f = np.linspace(-1, 1, 7); c = np.cos(f * np.pi / 2) ** .8; m = len(f) - 1
    return V_.lines(o, cam, np.concatenate([p + h * x for x in f[:-1]]), np.concatenate([p + h * x for x in f[1:]]), np.tile(w, m), np.concatenate([col * x for x in c[:-1]]), np.concatenate([col * x for x in c[1:]]))
def flames(o, cam, t):
    """Exhaust of both ships, the same model: amber for ours, blue for the rival (red and blue swapped). -> [(radiance, transmittance)], back to front"""
    a, b = nozzles(t); f = lambda N, t, **k: J.layer(o, cam, J.fx(o, cam, N, t, 'cruise', None, True, **k), t, aa=True); S_, K = f([(p, d, r, .92) for p, d, r in b], t + 3, brightness=.36, width=.94, length=.85); S_ = S_[..., ::-1] * A([.80, .86, 1.05], np.float32); S_[..., 0] = np.minimum(S_[..., 0], S_[..., 1]); return [(S_, K), f([(p, d, r, thrust(t)) for p, d, r in a], t, brightness=.38, width=.94)]
def energy(o, cam, t):
    """The thin golden filaments that our ship leaves behind. Additive layer, tested against the ships and the rocks behind them."""
    z = dict(o, rgb=np.zeros_like(o['rgb'])); return sum(V_.trail(z, cam, trail_path(t, side=s, length=3.9)[::-1], t, width=.10, strands=60, palette=HONEY, brightness=.0105 * thrust(t), speed=TRAIL_V * 2.2, twist=.7, sparkle=20, seed=s + 2) for s in (1, -1))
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
    d = c.rays(W, H); ax = d @ c.f; u = -c.r[2] + d @ c.r / ax * c.f[2]; v = -c.u[2] + d @ c.u / ax * c.f[2]; n = np.hypot(u, v) + 1e-6; l = np.where((o['cov'][..., 0] > 0) & (o['ship'] < .5), SPEED * SHUTTER / o['subs'] / np.maximum(o['z'] * ax, 1.) * n * F * H / 36, 0).clip(0, H / 24).astype(np.float32); k = int(l.max()) | 1
    if k < 2: return x
    l = cv2.blur(cv2.dilate(l, np.ones((k, k))), (k, k)); X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)); f = 1 - cv2.dilate((o['ship'] > 0).astype(np.float32), np.ones((5, 5))); b = (np.clip(l - .5, 0, 1) * f)[..., None]
    for h, k in ((l, 9), (l / 8, 5)):                                                               # the second pass closes the gaps between the taps of the first
        s = 0.; a = 1e-6
        for q in np.linspace(-.5, .5, k): m = [(X + u / n * h * q).astype(np.float32), (Y - v / n * h * q).astype(np.float32)]; w = cv2.remap(f, *m, cv2.INTER_LINEAR)[..., None]; s = s + w * cv2.remap(x, *m, cv2.INTER_LINEAR); a = a + w
        x = (x * (1 - b) + s / a * b).astype(np.float32)
    return x
def comp(o, c, t, W, H):
    """Plate + backdrop + haze + dust + energy -> scene-linear picture. The noisy plate is composited first and denoised afterwards; pure sky keeps the clean backdrop."""
    from ..rendering.oidn import denoise
    sky = backdrop(c, W, H); z = o['z'][..., None]; T = np.exp(-z / 1500.); cov = o['cov']; fog = haze_rgb(c.rays(W, H)) + A([.010, .0085, .0075]); x = (o['raw'] * T + cov * fog * (1 - T) + (1 - cov) * sky).astype(np.float32); x = np.where(cv2.dilate(cov, np.ones((3, 3)))[..., None] > 0, denoise(np.maximum(x, 0), o['alb'], o['nrm']), sky)
    x = _smear(x, o, c, W, H); st = o['still']; L = _soft(energy(st, c, t) + motes(st, c, t) + motes(st, c, t, 420, 1, (16., 16., 26.), 1.6, 9., .30, 2.2), st['depth']); f = 1 - cv2.GaussianBlur(o['front'], (0, 0), .6 * H / 960 + .3)[..., None]
    for S_, K in flames(st, c, t): x = x * (1 - (1 - K) * f) + S_ * f
    x = x + L * f
    k = np.maximum(cv2.resize(x, (W // 4, H // 4), interpolation=cv2.INTER_AREA) - 2.5, 0); k = cv2.GaussianBlur(np.minimum(k, 6), (0, 0), sigmaX=W * .030, sigmaY=H * .0009); return x + cv2.resize(k, (W, H), interpolation=cv2.INTER_CUBIC).clip(0) * A([1., .80, .62], np.float32) * .07      # faint anamorphic streak of the burners
def race(t, W, H, spp):
    from ..postprocessing import post
    o, c = plate(t, W, H, spp); return post.finish(comp(o, c, t, W, H), seed=int(t * 60), **GRADE)
SHOTS = {'race': race}
