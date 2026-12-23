"""HERO: delivery motorcycle that IS the spacecraft. Every part exists in both forms; parts(p) rigidly moves them (no swaps, no fades, no scaling; pistons telescope).

  from src.vehicles import hero; from src.characters import rider
  scene.add_parts(hero.parts(p, throttle=..), X @ g.T(0, hero.lift(p), 0)); scene.add_parts(rider.parts(pose='ride', t=t, **hero.rider_kw(p, root=X)))
  render(..., volpath=True) from p .08 on: the canopy is real thin glass, key light only reaches the cockpit through volpath.
Frame: ground y=0, faces +Z, rider's left = +X, bike rest pose; the ship keeps the same frame and is raised by lift(p) (0 .. .13 m).
size bike  (p=0): length 2.23, width .74 (mirrors .92), height 1.40 windscreen / 1.44 box handle, wheelbase 1.46 m.
size ship  (p=1): length 3.18 (nose z +1.68, nozzles z -1.50), span 2.90, height 1.69 on its legs / 1.38 gear up, hull width .84, belly clearance .32 m, legs' footprint 1.0 x 0.8 m.
Order over p: .00-.10 belly plates slide out, legs plant | .06-.14 lift | .05-.18 covers open, the panniers swing out as wing roots | .10-.31 wheels retract, the mudguard rolls under the flat front wheel, cowl goes forward | .22-.36 belly closes under the engine | .24-.37 side fairings lift on their rams | .18-.50 wings telescope |
.28-.62 engines emerge, cowls close, petals set | .34-.52 rider tucks | .40-.68 nose | .44-.58 lower side armour drops over the motor | .50-.71 canopy sweeps over the rider | .58-.77 hull closes and locks | .74-.86 power lines. p >= .86 is fully locked."""
import numpy as np, functools
from ..core import geo as g
from ..core import brandlogo as BL
from ..core.timeline import ramp, smoother, smooth
from ..rendering import materials as M
from ..rendering.materials import Mat, reg, micro, worn, srgb
from . import hero_wheels as W
from . import hero_ship as SH
from .panels import panel, sheet, folded, field, frame_at, off, skin, crease_line, screws, _up
A = np.array; YL = A([.80, .543, .012])          # brand yellow #FFD700 as paint albedo (measured on the client's reference images, scaled to a physical .80): one value for bike, box, wings and suit
def paint(rgb, alpha=.035, ior=1.53):
    """Automotive finish: clean pigment under a real varnish layer (dielectric coat over a diffuse base, energy conserving). alpha .03 = polished, .12 = satin."""
    m = Mat(raw={'type': 'twosided', 'bsdf': {'type': 'roughplastic', 'distribution': 'ggx', 'alpha': float(alpha), 'int_ior': float(ior), 'nonlinear': False, 'diffuse_reflectance': {'type': 'rgb', 'value': [float(x) for x in rgb]}}}); m.look = tuple(rgb); return m
HULL = A([.0232, .0212, .0194])         # charcoal satin of the ship, sRGB 42,40,38: a pigment, not a metal, so bright surroundings stay a thin sheen instead of white patches
GRAPHITE = dict(color=tuple(HULL), rough=.36, spec=.38)
# ---------------------------------------------------------------- materials
reg('rubber_road')(lambda: Mat(color=(.020, .019, .018), rough=worn(.74, .2), uv=.2))
reg('brake_steel')(lambda: Mat(color=(.5, .49, .47), metal=1., rough=.22 + .2 * micro('brushed'), uv=.12))
reg('fork_gold')(lambda: Mat(color=(.68, .42, .12), metal=1., rough=worn(.2), uv=.2))
reg('radiator')(lambda: Mat(color=core_tex(), metal=.8, rough=.42, uv=.06))
reg('seat')(lambda: Mat(color=(.02, .02, .021), rough=worn(.66, .1), bump=micro('grip') * .0008, uv=.16))
reg('mirror')(lambda: Mat(color=(.85, .86, .88), metal=1., rough=.02))
reg('box_shell')(lambda: paint(YL * .94, .11))
reg('wing_dark')(lambda: Mat(color=(.055, .058, .064), metal=.8, rough=.33, coat=.6))
reg('lens')(lambda: Mat(color=(.9, .92, .95), rough=.03, coat=1., alpha=.18))
reg('reflector')(lambda: Mat(color=(.86, .87, .88), metal=1., rough=.10))
reg('head_lens')(lambda: Mat(color=(.62, .66, .70), rough=.03, coat=1., emit=(1.6, 1.7, 1.85)))
reg('head_core')(lambda: Mat(color=(.9, .9, .9), emit=(90., 87., 80.)))
reg('liner')(lambda: Mat(color=(.026, .0262, .028), rough=.52))
reg('hose')(lambda: Mat(color=(.018, .018, .018), rough=.55, bump=micro('grip') * .0005, uv=.05))
@functools.lru_cache(None)
def hull_tex(n=2048, seed=8):
    """Skin of the charcoal hull, tile = 1 m: (colour sRGB, roughness, height). Offset panel joints 2.5 mm wide, flush fasteners along them, access hatches, slight wear and handling marks."""
    import cv2; r = np.random.default_rng(seed); ln = np.zeros((n, n), np.float32); dot = ln.copy(); ys = [0, 330, 760, 1130, 1610, n]; one = lambda im, a, b, w: cv2.line(im, a, b, 1., w, cv2.LINE_AA)
    for y0, y1 in zip(ys, ys[1:]):
        xs = [int(r.uniform(80, 420))]
        while xs[-1] < n - 420: xs.append(xs[-1] + int(r.uniform(330, 720)))
        one(ln, (0, y0 % n), (n, y0 % n), 5); [cv2.circle(dot, (x, y0 + 16), 5, 1., -1, cv2.LINE_AA) for x in range(20, n, 92)]
        for x in xs: one(ln, (x, y0), (x, y1), 5); [cv2.circle(dot, (x + 16, y), 5, 1., -1, cv2.LINE_AA) for y in range(y0 + 50, y1 - 20, 92)]
        x = xs[len(xs) // 2] + 60; h = y1 - y0; q = (x, y0 + int(h * .30), x + 190, y0 + int(h * .72)); cv2.rectangle(ln, q[:2], q[2:], 1., 4, cv2.LINE_AA); [cv2.circle(dot, (a, b), 6, 1., -1, cv2.LINE_AA) for a in (q[0] + 16, q[2] - 16) for b in (q[1] + 16, q[3] - 16)]
    ln, soft = cv2.GaussianBlur(ln, (0, 0), .8), cv2.GaussianBlur(ln, (0, 0), 5.); s, m = micro('smudge', n, 4), micro('smudge', n, 9); wear = np.clip(soft * 1.6 - ln * 2, 0, 1) * np.clip((m - .52) * 5, 0, 1)
    c = HULL[None, None] * ((1 + .30 * (s - .5)) * (1 - .72 * ln) * (1 + .5 * dot))[..., None] + np.array([.060, .056, .050]) * (wear * .55)[..., None]; e = np.where(c <= .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055)
    return e.astype(np.float32), np.clip(.35 + .16 * (s - .5) + .10 * (m - .5) + .35 * ln, .2, .9).astype(np.float32), (1 - ln - .35 * dot).astype(np.float32)
def hull_mat(): c, r, h = hull_tex(); return Mat(**{**GRAPHITE, 'color': c, 'rough': r}, bump=h * .0007, uv=1.)
reg('hero_yellow')(lambda: paint(YL))
@functools.lru_cache(None)
def core_tex(n=512):
    """Radiator core, tile = 60 mm: flat tubes every 10 mm, folded fins between them (colour only, so that it stays bright at any distance)."""
    y, x = np.mgrid[0:n, 0:n] / n; tube = np.abs((y * 6) % 1 - .5) < .13; fin = .5 + .5 * np.cos(2 * np.pi * (x * 26 + .5 * np.abs((y * 6) % 1 - .5) * 2)); c = np.where(tube, .60, .10 + .34 * fin ** 2); return np.repeat(c[..., None], 3, 2).astype(np.float32) ** (1 / 2.2) * np.float32([1., 1., 1.02])
reg('wing_yellow')(lambda: paint(YL, .05))
reg('wing_skin')(hull_mat)
S = SH.S
# ---------------------------------------------------------------- shared body skins (side view (z,y)->x)
SIDE = skin([(.80, .98, .10), (.80, .86, .125), (.74, .74, .10), (.62, 1.0, .165), (.62, .84, .205), (.60, .66, .17), (.45, 1.02, .19), (.45, .84, .25), (.42, .64, .235), (.40, .46, .17), (.22, 1.0, .165), (.22, .84, .235), (.20, .64, .25), (.20, .44, .215), (.18, .26, .15), (0, .9, .15), (0, .78, .20), (0, .6, .235), (0, .42, .215), (0, .24, .15), (-.25, .82, .125), (-.25, .7, .16), (-.25, .5, .18), (-.25, .3, .14), (-.6, .93, .115), (-.6, .82, .145), (-.6, .72, .13), (-1., 1.0, .07), (-1., .93, .095), (-1., .87, .08)])
TOP = skin([(0, .50, 1.045), (.1, .50, 1.02), (.17, .50, .955), (0, .30, 1.075), (.1, .30, 1.05), (.175, .30, .965), (0, .08, 1.035), (.1, .08, 1.0), (.165, .08, .90), (0, -.08, .945), (.08, -.08, .915), (.14, -.08, .83), (0, -.2, .86), (.07, -.2, .85), (.12, -.2, .79)] + [(-x, z, y) for x, z, y in [(.1, .50, 1.02), (.17, .50, .955), (.1, .30, 1.05), (.175, .30, .965), (.1, .08, 1.0), (.165, .08, .90), (.08, -.08, .915), (.14, -.08, .83), (.07, -.2, .85), (.12, -.2, .79)]])
FACE = skin([(x * s, y, z) for x, y, z in [(0, 1.06, .74), (.09, 1.05, .70), (.17, 1.03, .60), (0, .96, .835), (.09, .95, .79), (.18, .93, .64), (0, .86, .86), (.09, .85, .80), (.17, .83, .65), (0, .75, .80), (.07, .75, .755), (.13, .75, .67)] for s in ((1,) if x == 0 else (1, -1))])
def _nose_curves(n=81):
    """Edge (3 mm shut line in front of the side fairings) and centre line of the nose, chin -> windscreen base."""
    E = g.catmull([(y, z) for z, y in ((.7425, .765), (.7515, .820), (.7600, .875), (.7690, .930), (.7775, .980), (.722, .9985), (.640, 1.0120), (.560, 1.0170))], n); C = g.catmull([(y, z) for z, y in ((.803, .757), (.853, .812), (.872, .870), (.864, .928), (.835, .980), (.780, 1.022), (.710, 1.052), (.630, 1.070))], n); cr = crease_line((.70, .86), (-.02, .80), .010, .045); q = E[:, ::-1]; return np.c_[SIDE(q) + cr(q) - .0012, E], np.c_[np.zeros(n), C]
@functools.lru_cache(None)
def _nose(): from scipy.interpolate import CubicSpline; E, C = _nose_curves(); u = np.linspace(0, .40, len(E)); return CubicSpline(u, E), CubicSpline(u, C)
def NOSE(P, th=np.radians(66.)):
    """(a, b): a = -.13 .. .13 around the nose (elliptic arcs, tangent to the flanks), b = 0 .. .40 from the chin over the lamp to the windscreen."""
    E, C = _nose(); P = np.asarray(P, float); t = np.clip(P[:, 1], -.008, .408); e, c = E(t), C(t); q = P[:, 0] / .13 * th; k = ((np.cos(q) - np.cos(th)) / (1 - np.cos(th)))[:, None]; o = e * [0, 1, 1] * (1 - k) + c * k; o[:, 0] = e[:, 0] * np.sin(q) / np.sin(th); return o
def both(m): return m.sym()
def brand_plate(w):
    """Framed brand mark cut to its own outline: x right, y up, normal +z, centred, w metres wide."""
    P = BL.polys('badge')[0][1][0]; h = P[:, 1].max(); V = np.r_[[[0, 0, 0.]], np.c_[(P[:, 0] - .5) * w, (h / 2 - P[:, 1]) * w, np.zeros(len(P))]]; UV = np.r_[[[.5, .5]], np.c_[P[:, 0], 1 - P[:, 1] / h]]; i = np.arange(len(P)); j = (i + 1) % len(P); F = np.c_[np.zeros(len(P), int), j + 1, i + 1]
    F = F if np.cross(V[F[0, 1]] - V[0], V[F[0, 2]] - V[0])[2] > 0 else F[:, ::-1]; return g.Mesh(V, F, np.tile([0, 0, 1.], (len(V), 1)), UV)
# ---------------------------------------------------------------- parts (bike rest coordinates)
@functools.lru_cache(None)
def build():
    """Geometry cache keyed by the source text (rebuilds itself after any edit)."""
    import os, pickle, hashlib; d = os.path.dirname(__file__); h = hashlib.md5(b''.join(open(f'{d}/{f}', 'rb').read() for f in ('hero.py', 'hero_ship.py', 'hero_wheels.py', 'panels.py'))).hexdigest()[:12]; c = f'/dev/shm/hs_cache/hero_{h}.pkl'; os.makedirs(os.path.dirname(c), exist_ok=True)
    if os.path.exists(c): return pickle.load(open(c, 'rb'))
    r = _build(); t = f'{c}.{os.getpid()}'; pickle.dump(r, open(t, 'wb'), 5); os.replace(t, c); return r
def _straps():
    """Two webbing belts over the lid with steel cam buckles, beside the logo plates (frame of the box centre)."""
    a = np.linspace(0, np.pi / 2, 9); hz, hy, r = .1965, .2150, .034; L = np.r_[[[-hz, -.150], [-hz, -.02], [-hz, .10]], np.c_[-hz + r - r * np.cos(a), hy - r + r * np.sin(a)], np.c_[np.linspace(-.10, .10, 9), np.full(9, hy)], np.c_[hz - r + r * np.sin(a), hy - r + r * np.cos(a)], [[hz, .10], [hz, -.150]]]
    d = np.gradient(L, axis=0); n = np.c_[-d[:, 1], d[:, 0]]; n /= np.linalg.norm(n, axis=1)[:, None]; n = n * np.sign((n * (L - [0, .05])).sum(1))[:, None]; belt = lambda w, h, o=0.: [np.c_[[-w, w, w, -w], *(np.stack([p + q * o, p + q * o, p + q * (o + h), p + q * (o + h)]).T[::-1])] for p, q in zip(L, n)]; X = (-.147, .147)
    return [(g.join([g.loft(belt(.0170, .0032)).move(x) for x in X]).smooth(40), 'rubber'), (g.join([m for x in X for m in [g.loft(belt(.0011, .0008, .0030)).move(x + e) for e in (-.0128, .0128)] + [g.box(.050, .010, .034, .003).move(x, hy + .006, -.112), g.box(.040, .008, .010, .002).move(x, hy + .0135, -.124)]]).smooth(40), 'steel'), (g.join([g.box(.034, .011, .020, .003).move(x, hy + .010, -.101) for x in X]).smooth(), 'plastic_black')]
def _cradle():
    """Front frame, readable as soon as the fairings open: two down tubes from the steering head, a cross tube, and the cast nodes that carry the rams of fork and side fairing."""
    dn = g.tube(g.catmull([[.040, .865, .500], [.090, .770, .478], [.114, .690, .484], [.118, .600, .514], [.126, .520, .540], [.142, .440, .538]], 60), .0160, 28); brace = g.tube([[-.116, .628, .507], [.116, .628, .507]], .0115, 20); gus = g.tube(g.catmull([[.116, .628, .505], [.136, .600, .440], [.150, .565, .330], [.152, .540, .200]], 40), .0115, 20)
    node = g.join([g.box(.058, .100, .040, .010).move(.156, .452, .520), g.box(.050, .030, .055, .008).move(.186, .400, .505), g.cyl(.020, .052, .003, 32, 'x').move(.156, .455, .548), g.cyl(.019, .050, .003, 32, 'x').move(.152, .486, .545)] + [g.bolt(.0055, .0045).tf(g.T(x, y, .5405) @ g.R('x', 90)) for x in (.138, .174) for y in (.412, .430)]); w = g.join([g.torus(.0165, .0035, 28, 8, 'z').tf(g.T(*c) @ g.frame(d)) for c, d in (((.044, .858, .497), (.5, -.9, -.2)), ((.118, .600, .514), (.06, -1, .3)))])
    return [(both(dn).smooth(), 'frame_alu'), (g.join([brace, both(gus)]).smooth(), 'frame_alu'), (both(g.join([node, w])).smooth(), 'cast_alu')]
def _build():
    P = {}
    def add(n, *mm): P.setdefault(n, []).extend(mm)
    # ---- front assembly (moves with fork)
    ax = A([0, .305, .76]); u = g.norm(A([0, .9063, -.4226])); fr = lambda s, x=0., o=.03: ax + u * s + A([x, 0, 0]) + np.cross([1, 0, 0], u) * -o
    leg = lambda a, b, r, x, bev=.002: g.tube([fr(a, x), fr(b, x)], r, 48)
    add('wheel_f', *[(m.move(*ax), k) for m, k in W.wheel(.30, .12, .216, (-.064, .064))])
    lo = []; up = []; blk = []
    for x in (-.104, .104):
        lo.append(leg(.03, .46, .0215, x)); up += [leg(.36, .76, .0285, x), g.torus(.0285, .003, 48, 10, 'z').tf(g.T(*fr(.362, x)) @ g.frame(u)), g.cyl(.030, .02, .003, 48, 'z').tf(g.T(*fr(.765, x)) @ g.frame(u)), g.cyl(.012, .012, .002, 6, 'z').tf(g.T(*fr(.779, x)) @ g.frame(u))]
        foot = g.join([g.cyl(.030, .085, .006, 40, 'z').tf(g.T(*fr(.045, x)) @ g.frame(u)), g.box(.034, .062, .056, .010).tf(g.T(*(ax + A([x, 0, 0]))) @ g.frame(u)), g.box(.016, .05, .11, .006).tf(g.T(*(ax + A([x * .9, .035, -.065]))) @ g.frame(u))]); blk.append(foot)
        cb, pads = W.caliper(); C = g.T(np.sign(x) * .064, *(ax[1:] + .128 * A([np.sin(np.radians(10)), -np.cos(np.radians(10))]))) @ g.R('x', -80) @ g.S(1.18); add('fork_lo', (cb.tf(C), 'caliper'), (pads.tf(C), 'gunmetal'), (g.join([g.cyl(.0085, .010, .001, 6, 'x').move(np.sign(x) * .104, .372, .642), g.box(.014, .020, .012, .003).move(np.sign(x) * .098, .368, .646)]).smooth(), 'steel'))
        add('fork_lo', (g.tube(g.catmull([ax + A([x, .067, -.118]), ax + A([x * 1.10, .13, -.135]), ax + A([x * 1.28, .23, -.135]), fr(.44, x * 1.30, -.02), fr(.62, x * 1.1, -.04)], 60), .0050, 12), 'hose'))
    add('fork_lo', (g.join(lo).smooth(), 'chrome'), (g.join(blk).smooth(), 'cast_alu')); add('fork_up', (g.join(up).smooth(), 'fork_gold'))
    for s, t, w in ((.56, .034, .275), (.735, .026, .27)):
        q = A([[-w / 2, -.03], [-w * .3, -.045], [0, -.062], [w * .3, -.045], [w / 2, -.03], [w / 2, .036], [w * .25, .03], [0, .024], [-w * .25, .03], [-w / 2, .036]]); add('fork_up', (g.extrude(q, t, .005).tf(g.T(*fr(s, 0, .0)) @ g.frame(u, (0, 0, 1)) @ g.R('z', 180)).smooth(), 'cast_alu'))
    add('fork_up', (g.tube([fr(.52, 0, -.03), fr(.75, 0, -.03)], .021, 40).smooth(), 'steel'))
    # fender: pressed shell with a folded lip, 25 mm clear of the tread; (a, b) = across, along the arc (metres)
    def fender(R_, hw, a0, a1, c, tip=.8, mat='hero_yellow', drop=.075):
        b0, b1 = np.radians([a0, a1]) * R_; tt = np.linspace(0, 1, 40); wd = hw * (1 - (1 - tip) * np.clip((tt - .55) / .45, 0, 1) ** 2) * (1 - .12 * np.clip((.25 - tt) / .25, 0, 1) ** 2); bb = b0 + (b1 - b0) * tt; O = np.r_[np.c_[wd, bb], np.c_[-wd, bb][::-1]]
        def Sf(P): q = P[:, 0] / hw; r = R_ - drop * np.abs(q) ** 2.6 + .0035 * np.exp(-(q / .16) ** 2); t = P[:, 1] / R_; return c + np.c_[hw * np.sin(np.clip(q, -1.02, 1.02) * 1.508) / .998, r * np.cos(t), r * np.sin(t)]
        return folded(O, Sf, mat, thick=.0036, h=.011, r=.036, away=c, lip=.008, pitch=0)
    add('fender_f', *fender(.330, .080, -50, 58, ax), (both(g.tube(g.catmull([ax + A([.076, .20, .02]), ax + A([.097, .12, -.01]), ax + A([.104, .045, -.02])], 24), .006, 14)).smooth(), 'satin_black'))
    # ---- handlebar, controls, dash
    bar = g.tube(g.catmull([[-.43, 1.03, .405], [-.28, 1.035, .43], [-.16, 1.045, .452], [-.05, 1.05, .46], [.05, 1.05, .46], [.16, 1.045, .452], [.28, 1.035, .43], [.43, 1.03, .405]], 90), .0112, 24); L = []; K = []; B_ = []
    for s in (-1, 1):
        D = g.T(s * .36, 1.031, .4175) @ g.R('y', s * 9.5); gr = g.lathe([(0, -.062), (.0165, -.062), (.0175, -.058)] + [(.0165 + .0009 * (i % 2), -.056 + .0035 * i) for i in range(32)] + [(.0205, .058), (.0205, .062), (0, .062)], 48, 'x'); sd = 'L' if s > 0 else 'R'; L, K, B_ = [], [], []; add('bar' + sd, (gr.tf(D).smooth(25), 'grip')); K.append(g.cyl(.0165, .03, .004, 40, 'x').tf(g.T(s * .445, 1.029, .401) @ g.R('y', s * 9.5)))
        pod = g.join([g.box(.046, .040, .040, .010), g.box(.030, .05, .03, .008).move(y=.004, z=.014)]); L.append(pod.tf(g.T(s * .272, 1.033, .434) @ g.R('y', s * 9))); L.append(g.cyl(.017, .045, .005, 36, 'x').tf(g.T(s * .235, 1.046, .472))); L.append(g.cyl(.022, .035, .004, 36, 'y').move(s * .222, 1.082, .49)); K.append(g.cyl(.0225, .006, .002, 36, 'y').move(s * .222, 1.102, .49))
        for i, (dx, dy) in enumerate(((-.010, .010), (.010, .010), (0, -.008))): B_.append((g.cyl(.0052, .006, .0015, 20, 'z').tf(g.T(s * .272 + dx, 1.037 + dy, .4125)).smooth(), ('led_red', 'plastic_grey', 'led_yellow')[i]))
        K.append(g.tube(g.catmull([[s * .245, 1.036, .478], [s * .30, 1.034, .486], [s * .37, 1.030, .474], [s * .425, 1.027, .452]], 40), np.linspace(.0062, .0045, 40), 14)); 
        for k, (a, b) in enumerate((((.235, 1.04, .475), (.07, .93, .56)), ((.272, 1.02, .44), (.05, .90, .50)), ((.25, 1.03, .46), (.04, .95, .54)))): add('cables' + sd, (g.tube(g.catmull([A(a) * [s, 1, 1], (A(a) * .55 + A(b) * .45) * [s, 1, 1] + [0, .035 - .03 * k, .055 - .02 * k], A(b) * [s, 1, 1], A(b) * [s, 1, 1] + [0, -.10, -.03]], 60), (.0042, .0032, .0026)[k], 10).smooth(), 'hose'))
        add('bar' + sd, (g.join(L).smooth(), 'plastic_black'), (g.join(K).smooth(), 'steel'), *B_); st = g.tube(g.catmull([[s * .225, 1.10, .49], [s * .27, 1.17, .51], [s * .335, 1.215, .505]], 30), np.linspace(.0065, .005, 30), 16); hd = g.loft([np.c_[g.superellipse(.150 * k, .082 * k, 3) , np.full(48, z)] for k, z in ((.90, -.010), (.985, -.008), (1, -.002), (.97, .010), (.8, .020), (.45, .027))]); H = g.T(s * .37, 1.245, .50) @ g.R('y', s * -13) @ g.R('z', s * 5); add(f'mirror{"L" if s > 0 else "R"}', (g.join([st, hd.tf(H)]).smooth(), 'satin_black'), (g.loft([np.c_[g.superellipse(.132, .068, 3), np.full(48, z)] for z in (-.0112, -.0101)]).tf(H).smooth(), 'mirror'))
    hb = g.catmull([[-.43, 1.03, .405], [-.28, 1.035, .43], [-.16, 1.045, .452], [-.05, 1.05, .46], [.05, 1.05, .46], [.16, 1.045, .452], [.28, 1.035, .43], [.43, 1.03, .405]], 90)
    for sd, q in (('L', hb[44:]), ('R', hb[:46])): add('bar' + sd, (g.tube(q, .0112, 24).smooth(), 'satin_black'))
    add('dash', (g.join([g.box(.05, .035, .04, .006).move(x, 1.048, .458) for x in (-.05, .05)]).smooth(), 'cast_alu'))
    Dm = g.T(0, 1.108, .515) @ g.R('x', 38); add('dash', (g.box(.205, .122, .018, .008).tf(Dm).smooth(), 'plastic_black'), (g.Mesh([[-.093, -.052, -.0095], [.093, -.052, -.0095], [.093, .052, -.0095], [-.093, .052, -.0095]], [[0, 2, 1], [0, 3, 2]], np.tile([0, 0, -1.], (4, 1)), [[1, 0], [0, 0], [0, 1], [1, 1]]).tf(Dm), 'dash_screen'), (g.join([g.tube([[x, 1.05, .47], [x, 1.10, .515]], .007, 14) for x in (-.05, .05)]).smooth(), 'gunmetal'))
    # ---- frame, engine, cooling, exhaust
    sp = g.catmull([[.045, .915, .47], [.125, .85, .33], [.168, .74, .12], [.165, .58, -.08], [.125, .42, -.20], [.11, .33, -.215]], 60); prof = g.rrect(.034, .092, .012, 5)[:, ::1]; spar = g.tube(sp, np.ones(60), profile=prof[:, [1, 0]], up=(1, 0, 0)); add('frame', (both(spar).smooth(), 'frame_alu'), *_cradle()); add('fork_up', (both(g.join([g.cyl(.036, .034, .004, 48, 'z').tf(g.T(*fr(.392, .104)) @ g.frame(u)), g.box(.030, .034, .030, .005).tf(g.T(*fr(.39, .112, .045)) @ g.frame(u))])).smooth(), 'cast_alu')); add('frame', (g.cyl(.036, .13, .006, 48, 'z').tf(g.T(*fr(.65, 0, -.03)) @ g.frame(u)).smooth(), 'cast_alu'))
    sub = [g.tube(g.catmull(q, 40), .0115, 18) for q in ([[.13, .70, -.12], [.115, .80, -.40], [.095, .885, -.78], [.08, .935, -1.0]], [[.135, .56, -.14], [.12, .70, -.40], [.10, .84, -.66]])]; add('frame', (both(g.join(sub)).smooth(), 'satin_black'), (g.join([g.tube([[-.1, y, z], [.1, y, z]], .009, 14) for y, z in ((.86, -.62), (.93, -.98), (.76, -.30))]).smooth(), 'satin_black'))
    cc = g.loft([np.c_[g.rrect(w, h, .045, 6) + [0, y], np.full(24, z)] for z, w, h, y in ((-.19, .20, .15, .42), (-.17, .27, .20, .42), (-.02, .31, .24, .42), (.12, .32, .25, .41), (.24, .29, .22, .40), (.27, .24, .17, .40))]); cov = []
    for s in (-1, 1):
        for (z, y, r, d) in ((.03, .43, .088, .035), (.185, .41, .058, .030), (-.12, .45, .045, .024)): cov += [g.cyl(r, d, .009, 72, 'x').move(s * (.155 + d / 2 - .006), y, z), g.cyl(r * .62, .006, .002, 60, 'x').move(s * (.155 + d - .004), y, z), g.torus(r * .80, .0022, 72, 8, 'x').move(s * (.155 + d - .005), y, z)] + [g.bolt(.0052, .005).tf(g.T(s * (.155 + d * .55), y + (r + .001) * np.cos(a), z + (r + .001) * np.sin(a)) @ g.R('z', -90 * s)) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    J = g.T(0, .50, .10) @ g.R('x', 24); cyls = [g.extrude(g.rrect(.29, .20, .03, 6), .0042, .001, 1).tf(g.R('x', 90)).move(y=.055 + .0125 * i) for i in range(11)]; head = [g.box(.27, .16, .17, .012).move(y=.12), g.box(.30, .055, .20, .014).move(y=.215), g.box(.25, .045, .15, .018).move(y=.258)] + [g.bolt(.006, .006).move(x, .243, z) for x in np.linspace(-.13, .13, 5) for z in (-.085, .085)] + [g.cyl(.020, .03, .004, 24, 'y').move(x, .285, 0) for x in (-.085, 0, .085)]
    add('engine', (cc.smooth(40), 'cast_alu'), (g.join(cov).smooth(), 'gunmetal'), (g.join(cyls).tf(J).smooth(), 'satin_black'), (g.join(head).tf(J).smooth(), 'cast_alu')); ex = []
    for x in (-.095, -.032, .032, .095): ex.append(g.tube(g.catmull([[x, .655, .285], [x * 1.02, .64, .345], [x, .54, .385], [x * .95, .36, .36], [x * .75, .235, .25], [x * .5, .205, .06]], 80), .0185, 28))
    ex += [g.tube(g.catmull([[0, .205, .08], [.02, .20, -.06], [.085, .23, -.20], [.125, .38, -.30], [.13, .60, -.40], [.12, .76, -.50], [.12, .80, -.58]], 110), .027, 32), g.tube(g.catmull([[.02, .20, -.06], [-.085, .23, -.20], [-.125, .38, -.30], [-.13, .60, -.40], [-.12, .76, -.50], [-.12, .80, -.58]], 100), .027, 32)]; add('exhaust', (g.join(ex).smooth(), 'titanium_heat'), (g.join([g.torus(.0215, .004, 40, 10, 'z').move(x, .655, .29) for x in (-.095, -.032, .032, .095)] + [g.torus(.030, .0035, 48, 10, 'y').move(s * .127, .50, -.355) for s in (-1, 1)]).smooth(), 'steel'))
    Rm = g.T(0, .60, .475) @ g.R('x', -14); add('radiator', (g.box(.27, .30, .022, .002).tf(Rm).smooth(), 'radiator'), (g.join([g.box(.022, .31, .034, .006).move(x=s * .145) for s in (-1, 1)] + [g.box(.30, .014, .034, .004).move(y=s * .156) for s in (-1, 1)]).tf(Rm).smooth(), 'satin_black'), (both(g.tube(g.catmull([[.128, .735, .470], [.150, .700, .502], [.158, .640, .530], [.158, .580, .552], [.150, .530, .560], [.120, .505, .535]], 60), .0105, 20)).smooth(), 'hose'), (both(g.join([g.torus(.0112, .0022, 24, 8, 'z').tf(g.T(*c) @ g.frame(d)) for c, d in (((.142, .714, .492), (.5, -.8, .7)), ((.140, .520, .554), (-.6, -.5, -.4)))])).smooth(), 'steel'), (both(g.tube(g.catmull([[.145, .70, .46], [.17, .69, .38], [.15, .62, .28], [.10, .60, .24]], 40), .015, 24)).smooth(), 'hose'))
    # ---- swingarm, rear wheel, shock, chain
    rx = A([0, .325, -.70]); pv = A([0, .42, -.215]); q = g.rrect(1, 1, .28, 6)
    for s in (-1, 1): pt = g.catmull([[s * .105, .42, -.215], [s * .128, .425, -.34], [s * .132, .39, -.52], [s * .126, .332, -.70], [s * .124, .318, -.76]], 40); tk = np.linspace(0, 1, 40); add('swing', (g.loft([np.c_[c[0] + q[:, 0] * .034, c[1] + q[:, 1] * h, np.full(24, c[2])] for c, h in zip(pt, .095 - .035 * tk + .03 * np.sin(np.pi * tk) * (tk < .7))]).smooth(40), 'cast_alu'), (g.box(.012, .036, .065, .004).move(s * .147, .325, -.71).smooth(), 'gunmetal'))
    add('swing', (g.box(.20, .06, .08, .014).move(0, .425, -.32).smooth(), 'cast_alu'), *fender(.352, .100, -80, -10, rx, .8, 'satin_black', .06))
    add('wheel_r', *[(m.move(*rx), k) for m, k in W.wheel(.325, .185, .216, (-.098,), .115)]); cb, pads = W.caliper(); add('swing', (cb.scale(.72).tf(g.T(-.098, .325 + .075, -.70 + .075) @ g.R('x', 45)), 'fork_gold')); a = np.linspace(0, 2 * np.pi, 44 * 4, endpoint=False); teeth = .100 + .0045 * np.cos(a * 44); add('wheel_r', (g.extrude(np.c_[teeth * np.cos(a), teeth * np.sin(a)], .006, .001, 1, holes=[np.c_[.02 * np.cos(a[::8]) + .066 * np.cos(k), .02 * np.sin(a[::8]) + .066 * np.sin(k)] for k in np.linspace(0, 2 * np.pi, 5, endpoint=False)]).tf(g.R('y', 90)).move(.108, *rx[1:]).smooth(), 'anodized_gold'))
    c1, c2 = A([.424, -.115]), rx[1:]; r1, r2 = .036, .104; pathc = np.r_[[c1 + r1 * A([np.cos(t), np.sin(t)]) for t in np.linspace(np.pi / 2 + .0, np.pi / 2 - np.pi, 14)][::1], [c2 + r2 * A([np.cos(t), np.sin(t)]) for t in np.linspace(-np.pi / 2, -np.pi / 2 - np.pi, 34)]]; 
    pathc = np.r_[[c1 + r1 * A([np.sin(t), np.cos(t)]) for t in np.linspace(0, np.pi, 14)], [c2 + r2 * A([np.sin(t), np.cos(t)]) for t in np.linspace(np.pi, 2 * np.pi, 34)]]; pc = np.r_[pathc, pathc[:1]]; dl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pc, axis=0), axis=1))]; n = int(dl[-1] / .0159); n -= n % 2; tt = np.arange(n) * dl[-1] / n; C_ = np.c_[np.interp(tt, dl, pc[:, 0]), np.interp(tt, dl, pc[:, 1])]; ln = []
    for i in range(n): a0, b0 = C_[i], C_[(i + 1) % n]; mid = (a0 + b0) / 2; an = np.degrees(np.arctan2(b0[0] - a0[0], b0[1] - a0[1])); w = .0085 if i % 2 else .0055; ln += [g.box(.0018, .0125, .0225, .0008, 1).tf(g.T(.108 + k * w, *mid) @ g.R('x', -an)) for k in (-1, 1)]; ln.append(g.cyl(.0042, .02, 0, 8, 'x').move(.108, *a0))
    add('chain', (g.join(ln).smooth(), 'steel'))
    a0, b0 = A([0, .665, -.205]), A([0, .44, -.33]); d = b0 - a0; F = g.T(*((a0 + b0) / 2)) @ g.frame(d); add('shock', (g.coil(.032, .0055, .165, 7.5, 28, 'z').tf(F).smooth(60), 'hero_yellow'), (g.join([g.cyl(.015, .26, .003, 32, 'z'), g.cyl(.037, .012, .003, 40, 'z').move(z=.088), g.cyl(.037, .012, .003, 40, 'z').move(z=-.088)]).tf(F).smooth(), 'gunmetal'))
    # ---- bodywork
    cr = crease_line((.70, .86), (-.02, .80), .010, .045); shard = [(.775, .985), (.60, 1.015), (.44, 1.005), (.22, .955), (-.02, .83), (.0, .755), (.14, .66), (.27, .50), (.36, .475), (.44, .56), (.58, .70), (.74, .775)]; vent = [(.42, .70), (.18, .755), (.15, .715), (.26, .60), (.36, .575)]
    for s, nme in ((1, 'L'), (-1, 'R')):
        add('shard' + nme, *folded(shard, field(SIDE, 'zy', s, cr), 'hero_yellow', holes=[vent], h=.012, away=_up('zy', s), lip=.010, pitch=.10), (panel([(z, y) for z, y in vent], lambda P: SIDE(P) - .022, sign=s, thick=.004, r=.004), 'carbon'), (g.join([panel([(.415 - .05 * k, .705 + .012 * k), (.395 - .05 * k, .708 + .012 * k), (.335 - .05 * k, .585 + .02 * k), (.355 - .05 * k, .58 + .02 * k)], lambda P: SIDE(P) - .008, sign=s, thick=.004, r=.003, h=.008) for k in range(4)]).smooth(), 'satin_black'), (screws([(.72, .81), (.50, .985), (.24, .935), (.03, .80), (.33, .50)], lambda P: SIDE(P) + cr(P), sign=s), 'steel'))
        add('shard' + nme, (panel([(.755, .845), (.50, .815), (.30, .80), (.30, .792), (.50, .803), (.752, .83)], lambda P: SIDE(P) + cr(P) + .0025, sign=s, thick=.003, r=.0015, h=.006), 'power_line'))
        tail = [(-.16, .80), (-.40, .875), (-.70, .945), (-1.12, 1.035), (-1.15, .995), (-1.02, .935), (-.70, .84), (-.46, .77), (-.28, .735)]; add('tail' + nme, *folded(tail, field(SIDE, 'zy', s, crease_line((-.2, .79), (-1.1, 1.0), .006, .03)), 'hero_yellow', h=.012, away=_up('zy', s), lip=.022, thick=.007, pitch=.09), (screws([(-.30, .79), (-.72, .90)], SIDE, sign=s), 'steel'), (panel([(-1.010, .945), (-1.128, .987), (-1.136, 1.020), (-1.015, .995), (-.85, .953), (-.85, .919)], lambda P: SIDE(P) + .0016, sign=s, thick=.004, r=.006, h=.008), 'satin_black'), (panel([(-1.02, .960), (-1.118, .996), (-1.122, 1.008), (-1.02, .980), (-.865, .941), (-.865, .930)], lambda P: SIDE(P) + .0034, sign=s, thick=.004, r=.003, h=.006), 'tail_led'))
        # thruster: twin under-tail silencer becomes the engine
        E = lambda m: m.tf(g.T(s * .122, .803, 0)); add('can' + nme, (E(g.lathe([(0, -.55), (.030, -.55), (.040, -.56), (.066, -.60), (.071, -.63), (.071, -.98), (.068, -1.0), (.058, -1.0), (.058, -.97), (0, -.97)][::-1], 72, 'z')).smooth(), 'titanium'), (E(g.join([g.torus(.0715, .0028, 72, 8, 'z').move(z=z) for z in (-.65, -.66, -.955, -.965)] + [g.box(.010, .012, .20, .003).move(y=-.073, z=-.80)])).smooth(), 'gunmetal'), (E(g.join([g.box(.004, .05, .16, .002).move(x=s * .0705, z=-.80)])).smooth(), 'carbon'))
        add('sleeve' + nme, (E(g.lathe([(.045, -.70), (.0565, -.70), (.0565, -.985), (.052, -.99), (.045, -.985)], 72, 'z', closed=True)).smooth(), 'wing_dark'), (E(g.join([g.torus(.0568, .0016, 60, 8, 'z').move(z=z) for z in np.linspace(-.93, -.75, 7)])).smooth(), 'steel'), (E(g.lathe([(0, -.90), (.018, -.94), (.026, -.90), (.012, -.80), (0, -.79)][::-1], 48, 'z')).smooth(), 'steel'), (E(g.cyl(.043, .004, .001, 48, 'z').move(z=-.86)).smooth(), 'engine_glow'))
        for i in range(12): b = g.loft([np.c_[A([[-w, 0], [w, 0], [w, .003], [-w, .003]]) + [0, r], np.full(4, z)] for z, w, r in ((-.978, .0130, .0505), (-1.03, .0150, .0500), (-1.085, .0135, .0485), (-1.092, .010, .0480))]); rib = g.box(.004, .006, .09, .0015).move(y=.0555, z=-1.030); add(f'petal{i}' + nme, (E(g.join([b, rib]).tf(g.R('z', 30 * i))).smooth(), 'nozzle'))
    # tank / top cover
    tank = [(-.148, .50), (-.172, .34), (-.165, .12), (-.125, -.05), (-.085, -.115), (.085, -.115), (.125, -.05), (.165, .12), (.172, .34), (.148, .50)]; tc = lambda P: TOP(P); add('tank', (panel([(-.052, .505), (-.165, .505), (-.178, .33), (-.166, .10), (-.12, -.07), (-.060, -.10)], tc, 'xz', thick=.006), 'hero_yellow'), (panel([(.052, .505), (.165, .505), (.178, .33), (.166, .10), (.12, -.07), (.060, -.10)], tc, 'xz', thick=.006), 'hero_yellow'), (panel([(-.047, .505), (.047, .505), (.054, -.10), (-.054, -.10)], lambda P: tc(P) - .003, 'xz', thick=.006, holes=[[(.030, .30), (.030, .20), (-.030, .20), (-.030, .30)]]), 'hull_dark'))
    add('tank', (g.join([g.cyl(.036, .010, .003, 60, 'y').move(0, 1.069, .25), g.torus(.029, .0016, 60, 8, 'y').move(0, 1.075, .25)] + [g.bolt(.0032, .003).move(.0325 * np.cos(a), 1.072, .25 + .0325 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]).smooth(), 'gunmetal'), (g.loft([np.c_[g.superellipse(w, h, 3.2, 40) + [0, y], np.full(40, z)] for z, w, h, y in ((.46, .16, .12, .93), (.42, .24, .20, .91), (.25, .29, .24, .91), (.06, .28, .21, .86), (-.08, .20, .14, .80), (-.14, .12, .08, .775))]).smooth(60), 'satin_black'))
    # seat
    ss = []
    for z, w, y, h in ((.0, .13, .885, .05), (-.05, .20, .868, .07), (-.13, .26, .845, .085), (-.25, .29, .838, .09), (-.38, .29, .848, .09), (-.47, .27, .878, .10), (-.53, .23, .925, .11), (-.56, .17, .955, .09)): c = g.superellipse(w, h, 2.7, 44); c[:, 1] -= .10 * (c[:, 0] / w * 1.6) ** 2 * h / .09 * .45; ss.append(np.c_[c + [0, y - h * .5 + .01], np.full(44, z)])
    add('seat', (g.loft(ss).subdiv(1).smooth(70), 'seat'), (g.join([g.tube([[s * w * .5, y, z] for z, w, y in ((-.05, .195, .835), (-.13, .255, .812), (-.25, .285, .804), (-.38, .285, .814), (-.47, .265, .838))], .0022, 8) for s in (-1, 1)]).smooth(), 'hero_yellow'))
    # front cowl: one continuous nose surface between the side fairings (tangent to them), cut into brow, mask, light slots and headlight
    m_ = lambda q: [(-x, y) for x, y in q[::-1]]; fl = lambda q, mat, **k: folded(q, NOSE, mat, away=(0, .88, .55), **{**dict(h=.009, r=.006, thick=.0045, pitch=0), **k}); O_ = lambda d: off(NOSE, d, (0, .88, .55)); half = lambda q: q + m_(q)
    slot = [(.024, .1600), (.050, .1800), (.090, .2015), (.1275, .2190), (.1275, .1985), (.090, .1840), (.052, .1625), (.031, .1470)]; hl = g.superellipse(.098, .056, 2.7, 64) + [0, .1050]
    add('cowl', *fl(half([(.1300, .0010), (.1300, .2140), (.1235, .2125), (.1235, .1965), (.090, .1810), (.052, .1595), (.028, .1420), (.014, .1475)]), 'gloss_black', holes=[hl], h=.007, r=.003), *fl(half([(.012, .1535), (.024, .1640), (.050, .1840), (.090, .2055), (.1300, .2235), (.1300, .3990)]), 'hero_yellow', r=.004, lip=0))
    add('cowl', *[(sheet(q, O_(-.013), (), .004, .008, .0008, (0, .88, .55), 3), 'satin_black') for q in (slot, m_(slot))], *[(sheet(q, O_(-.0065), (), .005, .006, .0006, (0, .88, .55), 4), 'led_white') for q in ((lambda q: (q, m_(q)))([(.034, .1575), (.052, .1715), (.090, .1930), (.1170, .2065), (.1170, .2015), (.090, .1880), (.053, .1665), (.037, .1530)]))])
    n = len(hl); rim, Nn, _ = frame_at(NOSE, hl, (0, .88, .55)); rg = [rim - Nn * .003, rim - Nn * .010] + [np.c_[A([.118, .068]) * k * (hl - [0, .105]) / A([.098, .056]) + [0, .866], np.full(n, z)] for k, z in ((.93, .846), (.80, .824), (.58, .806), (.34, .797), (.10, .794))]; bowl = g.loft(rg, caps=False); bowl = bowl if (bowl.fn() * (A([0, .866, .93]) - bowl.V[bowl.F].mean(1))).sum() > 0 else g.Mesh(bowl.V, bowl.F[:, ::-1]); flute = 1 + .012 * np.cos(np.arctan2(bowl.V[:, 1] - .866, bowl.V[:, 0]) * 36) * (bowl.V[:, 2] < .85); bowl.V[:, :2] = (bowl.V[:, :2] - [0, .866]) * flute[:, None] + [0, .866]
    add('cowl', (bowl.smooth(60), 'reflector'), (sheet(hl * [.985, .97] + [0, .003], O_(-.0012), (), .003, .008, 0, (0, .88, .55), 3, 60), 'canopy_glass'), (g.tube(rim - Nn * .0022, .0020, 10, closed=True).smooth(), 'satin_black'))
    add('cowl', (g.join([g.cyl(.0245, .030, .003, 48, 'z', bore=.0185).move(0, .866, .822), *[g.cyl(.0125, .020, .002, 36, 'z', bore=.0095).move(x * .0375, .866, .826) for x in (-1, 1)]]).smooth(), 'gunmetal'), (g.sphere(.0185, 40, 20).scale(1, 1, .62).move(0, .866, .826).smooth(), 'head_lens'), (g.join([g.sphere(.0095, 28, 14).scale(1, 1, .55).move(x * .0375, .866, .831) for x in (-1, 1)]).smooth(), 'head_lens'), (g.cyl(.0088, .002, .0006, 32, 'z').move(0, .866, .8385).smooth(), 'head_core'))
    chin = [(x, z) for x, z in NOSE(np.c_[np.linspace(-.124, .124, 25), np.full(25, .006)])[:, [0, 2]]]; add('ctray', *folded(chin + [(.150, .625), (-.150, .625)], lambda P: np.c_[P[:, 0], .7700 + .10 * np.clip(.70 - P[:, 1], 0, 1), P[:, 1]], 'plastic_black', thick=.004, h=.014, r=.004, away=(0, 9, 0), pitch=0, lip=0))
    add('cowl', (both(g.tube([[.06, .93, .50], [.075, .945, .62]], .010, 16)).smooth(), 'gunmetal'))
    guard = [g.join([g.extrude(o, .010, .003).move(.206, 0, z) for z, o in ((.511, [(-.050, .262), (.030, .268), (.050, .290), (.050, .505), (.036, .522), (-.030, .535), (-.050, .515)]), (.014, [(-.050, .262), (.036, .262), (.050, .280), (.050, .480), (.030, .500), (-.050, .500)]))] + [g.tube([[.150, .275, .015], [.150, .275, .51]], .008, 16), g.tube([[.150, .505, .015], [.150, .505, .51]], .008, 16)] + [g.bolt(.006, .004).tf(g.T(x, y, .5165) @ g.R('x', 90)) for x, y in ((.180, .28), (.240, .28), (.180, .50), (.240, .49))])]; add('frame', (both(guard[0]).smooth(), 'satin_black'))      # engine guard: end plates that enclose the stacked hull panels
    # rear rack + delivery box (the thermal bag docks here)
    add('rack', (g.join([g.box(.30, .014, .30, .005).move(0, .982, -.84)] + [g.tube(g.catmull([[s * .09, .92, z], [s * .11, .95, z], [s * .13, .978, z]], 14), .009, 14) for s in (-1, 1) for z in (-.72, -.95)]).smooth(), 'satin_black'))
    lr_ = g.rrect(.250, .064, .016, 6); add('rack', (g.join([g.extrude(lr_, .052, .003, 3, holes=[g.rrect(.226, .040, .009, 6)]).move(0, .944, -1.098), g.box(.242, .056, .006, .002).move(0, .944, -1.080), g.box(.200, .030, .16, .010).move(0, .950, -1.00)]).smooth(), 'plastic_black'), (g.extrude(g.rrect(.224, .038, .008, 6), .008, .002, 3).move(0, .944, -1.098).smooth(), 'tail_lens'), (g.join([g.box(.200, .0042, .004, .0012, 2).move(0, .944 + y, -1.1032) for y in (-.0095, .0095)]).smooth(), 'tail_led'), (g.join([g.extrude(g.rrect(.030, .016, .004, 4), .008, .0012, 2).move(x, .901, -1.094) for x in (-.09, .09)]).smooth(), 'led_amber'))      # tail lamp: housing with depth, red lens set back inside, two light bars
    bx = g.box(.44, .40, .38, .045, 5); lid = g.box(.452, .085, .392, .036, 5).move(y=.172); parts = [(bx.smooth(), 'box_shell'), (g.join([g.box(.446, .010, .386, .003).move(y=.127), g.box(.446, .012, .386, .003).move(y=-.165)]).smooth(), 'rubber'), (lid.smooth(), 'box_shell')]
    parts += [(g.join([g.box(.028, .39, .012, .004).move(x=s * .215, z=t * .188) for s in (-1, 1) for t in (-1, 1)] + [g.box(.09, .03, .020, .006).move(y=.115, z=-.196), g.box(.05, .022, .016, .005).move(y=.10, z=-.204)]).smooth(), 'plastic_black'), (g.join([g.box(.36, .010, .003, .001).move(y=-.10, z=-.1905), *[g.box(.003, .010, .30, .001).move(x=s * .2205, y=-.10) for s in (-1, 1)]]).smooth(), 'reflective'), (g.join([g.tube(g.catmull([[-.06, .213, 0], [-.05, .235, 0], [.05, .235, 0], [.06, .213, 0]], 24), .008, 14)]).smooth(), 'plastic_black')]
    for s in (-1, 1): parts.append((g.Mesh([[s * .2212, -.075, -.13], [s * .2212, -.075, .13], [s * .2212, .095, .13], [s * .2212, .095, -.13]], [[0, 1, 2], [0, 2, 3]] if s < 0 else [[0, 2, 1], [0, 3, 2]], np.tile([s, 0, 0.], (4, 1)), [[0, 0], [1, 0], [1, 1], [0, 1]] if s < 0 else [[1, 0], [0, 0], [0, 1], [1, 1]]), 'box_shell'))
    parts.append((g.Mesh([[-.13, -.075, -.1912], [.13, -.075, -.1912], [.13, .095, -.1912], [-.13, .095, -.1912]], [[0, 2, 1], [0, 3, 2]], np.tile([0, 0, -1.], (4, 1)), [[1, 0], [0, 0], [0, 1], [1, 1]]), 'box_shell')); q = g.rrect(.264, .174, .010, 6); ring = lambda r, d=0.: g.tube(np.c_[q[:, 0], q[:, 1] + .010, np.full(len(q), d)], r, 10, closed=True).smooth()      # pressed edge around the logo panels
    for r, k, d in ((.0019, 'box_shell', .0002), (.0008, 'satin_black', .0014)): parts.append((g.join([ring(r, d).rot('y', 90).move(.2212), ring(r, d).rot('y', -90).move(-.2212), ring(r, d).rot('y', 180).move(z=-.1912)]), k))
    parts += _straps()
    if BL.available():      # the framed mark on both sides, the back and the lid (there it reads from behind and above)
        b = brand_plate(.24); parts.append((g.join([b.rot('y', 90).move(.2216, .010, 0), b.rot('y', -90).move(-.2216, .010, 0), b.rot('y', 180).move(0, .010, -.1916), brand_plate(.200).tf(np.array([[-1., 0, 0, 0], [0, 0, 1, .2152], [0, 1, 0, -.090], [0, 0, 0, 1]]))]), 'logo'))
    add('box', *[(m.move(0, 1.192, -.84), k) for m, k in parts])
    # pegs
    for s, sd in ((1, 'L'), (-1, 'R')): add('peg' + sd, (g.join([g.cyl(.013, .100, .002, 24, 'x').move(s * .215, .325, -.12), g.cyl(.017, .006, .002, 24, 'x').move(s * .263, .325, -.12), g.cyl(.0095, .150, .001, 20, 'x').move(s * .125, .325, -.12)] + [g.torus(.0134, .0018, 24, 6, 'x').move(s * (.176 + .009 * i), .325, -.12) for i in range(9)]).smooth(), 'steel'))
    add('pegs', (both(g.extrude([(-.03, 0), (.02, .02), (.05, .13), (.03, .15), (.0, .05), (-.04, .03)], .010, .003).tf(g.R('y', -90)).move(.168, .315, -.13)).smooth(), 'cast_alu'))
    ST = SH.build(add); SH.stencil(P, add); o = {}
    for k, v in P.items():
        o[k] = []
        for m, mt in v: m = m if m.N is not None else m.smooth(35); uv = M.get(mt).uv if mt in M.REG else None; o[k].append((m.boxuv(uv) if uv and m.UV is None else m, mt))       # texture projection is baked in the rest pose: it must not swim while parts move
    return o, ST
reg('plastic_grey')(lambda: Mat(color=(.25, .25, .26), rough=.5)); reg('reflective')(lambda: Mat(color=(.75, .76, .78), metal=.6, rough=.28)); reg('titanium_heat')(lambda: Mat(color=(.36, .27, .22), metal=1., rough=worn(.26, .2), uv=.3)); reg('nozzle')(lambda: Mat(color=(.34, .30, .27), metal=1., rough=worn(.34, .25), uv=.08)); 
def print_mat(tex, alpha=.11, ior=1.53):
    """Print under the same satin varnish as the shell around it. tex: sRGB image, top row first."""
    m = Mat(raw={'type': 'twosided', 'bsdf': {'type': 'roughplastic', 'distribution': 'ggx', 'alpha': float(alpha), 'int_ior': float(ior), 'nonlinear': False, 'diffuse_reflectance': {'type': 'bitmap', 'bitmap': M.mi.Bitmap(M.srgb(np.clip(tex, 0, 1)[::-1]).astype(np.float32) * .92), 'raw': True, 'wrap_mode': 'clamp'}}}); m.look = tuple(YL); return m
_srgb = lambda c: np.where(np.asarray(c) <= .0031308, np.asarray(c) * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055)
reg('logo')(lambda: print_mat(BL.raster('badge', 1024, bg=BL.rgb(BL.COL['brown']))[..., :3], .11) if BL.available() else paint(YL * .94, .11))      # brand plates of the delivery box
reg('badge')(lambda: print_mat(BL.panel(BL.aspect(), 1024, _srgb(GRAPHITE['color']), 1.), .16) if BL.available() else Mat(**GRAPHITE))      # framed mark on the flanks of the ship
reg('gloss_black')(lambda: paint((.0085, .0085, .0095), .035))      # gloss black of the lamp mask and wing bands
# ship materials
reg('canopy_glass')(lambda: Mat(raw={'type': 'thindielectric', 'int_ior': 1.50, 'specular_transmittance': {'type': 'rgb', 'value': [.94, .94, .94]}}))       # neutral smoke: a pane mirrors about 8 % of the sky (more at the rim) and lets 87 % through; needs render(volpath=True) so that key light reaches the cockpit
reg('canopy_frame')(lambda: Mat(color=(.026, .025, .024), rough=.40, spec=.45)); reg('steel_dark')(lambda: Mat(color=(.095, .098, .106), metal=.9, rough=.38)); reg('erosion')(lambda: Mat(color=(.44, .44, .45), metal=1., rough=worn(.34, .22), uv=.2))
reg('hull_dark')(hull_mat); reg('motor_alu')(lambda: Mat(color=(.27, .27, .28), metal=1., rough=.40)); reg('nose_under')(lambda: paint(YL * [.95, 1.09, 1.3], .16)); reg('caliper')(lambda: paint(YL, .08)); reg('tail_lens')(lambda: Mat(color=(.32, .008, .006), rough=.12, coat=1., emit=(1.5, .03, .02))); reg('tail_led')(lambda: Mat(color=(.5, .01, .01), emit=(11., .16, .08)))
reg('edge_metal')(lambda: Mat(color=(.20, .185, .165), metal=1., rough=.34)); reg('ram_body')(lambda: Mat(color=(.10, .10, .105), metal=.75, rough=.32)); reg('ram_rod')(lambda: Mat(color=(.80, .80, .81), metal=1., rough=.16)); reg('frame_alu')(lambda: Mat(color=(.52, .52, .53), metal=1., rough=.33))
reg('nacelle')(lambda: Mat(color=(.27, .265, .26), metal=1., rough=np.clip(.27 + .10 * (micro('brushed').T - .5), .05, 1), uv=.3))
reg('heat')(lambda: Mat(color=heat_tex(), metal=1., rough=worn(.30, .22), uv=1.)); reg('heat_dark')(lambda: Mat(color=(.16, .13, .115), metal=1., rough=worn(.42, .2), uv=.1))
def _marking(ink, panel):
    """Painted marking: outside the letters the texture carries the colour of the plate below, so the albedo guide of the denoiser stays right although the tile is transparent there."""
    a = np.asarray(_atlas()[::-1], np.float32); a = a[..., None] if a.ndim == 2 else a[..., :1]; c = np.asarray(panel) * (1 - a) + np.asarray(ink) * a; return Mat(color=np.where(c <= .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055).astype(np.float32), rough=.50, alpha=a[..., 0])
for _k, _c, _p in (('w', (.66, .66, .64), GRAPHITE['color']), ('k', (.018, .018, .018), YL), ('y', YL * .95, GRAPHITE['color'])): reg('stencil_' + _k)(lambda _c=_c, _p=_p: _marking(_c, _p))
@functools.lru_cache(None)
def _atlas(): return SH.stencil_atlas()
reg('nav_red')(lambda: Mat(color=(.5, .02, .01), rough=.15, coat=1., emit=(16, .5, .25))); reg('nav_green')(lambda: Mat(color=(.02, .5, .1), rough=.15, coat=1., emit=(.5, 13, 2.6)))
def heat_tex(n=512):
    """Annealing colours along v: bare titanium -> straw -> bronze -> purple -> blue -> sooty lip."""
    v = np.linspace(0, 1, n); k = (0, .30, .46, .58, .70, .84, 1.); c = np.array([(.40, .385, .37), (.42, .385, .33), (.50, .36, .17), (.36, .18, .13), (.20, .115, .20), (.13, .17, .32), (.10, .10, .11)]); j = .06 * (micro('smudge', n, 4) - .5) + .03 * (micro('brushed', n, 2).T - .5); x = np.clip(v[:, None] + j, 0, 1); return np.stack([np.interp(x, k, c[:, i]) for i in range(3)], -1).astype(np.float32) ** (1 / 2.2)
_dyn = {}
def glow(name, rgb, base=(.12, .10, .03)):
    k = (name, tuple(base)); v = tuple(np.round(rgb, 3)); o = _dyn.get(k)      # one surface per lamp, shared by every brightness: a new one per frame would renumber the materials and compile a new kernel
    if o is None or o[0] != v:
        m = Mat(color=base, rough=.35, coat=.6, emit=tuple(max(float(x), 1e-3) for x in rgb))        # never switched off: the list of lights must stay the same for every frame
        if o is not None: m._b = o[1].bsdf()
        _dyn[k] = o = (v, m)
    return o[1]
# ---------------------------------------------------------------- rig
STEER = A([0, .84, .485]); RP = A([0, .42, -.215]); UF = g.norm(A([0, .9063, -.4226])); FAX = A([0, .305, .76]); RAX = A([0, .325, -.70])
def peg(p): return .055 * S(p, .16, .28) - .040 * S(p, .44, .52)          # the foot pegs slide out on their tubes and carry the boots clear of the opening engine, then back in
def lift(p): return .10 * S(p, .06, .14) + .03 * S(p, .30, .46)          # legs jack the bike up before the wheels leave the ground
def grips(p): x = S(p, .36, .48); return [A([s * (.36 - .11 * x), 1.031, .4175]) for s in (1, -1)]
def transforms(p, steer=0., spin_f=0., spin_r=0., susp=0., petal=0., strut=0., gear=0., flap=(0., 0.)):
    """{part: 4x4} in the hull frame (bike rest frame); `lift`, take-off motion and lean are applied by the caller to the whole craft."""
    T, R = g.T, g.R; cw = SH.path(p, A([0, .90, .72]), np.eye(4), (.13, .27, MASK)); out = SH.motion(p, build()[1], cw, MASK, lift(p), gear, strut, flap, petal); about = SH.about; FL = SH.FL
    def lr(n, M_): out[n + 'L'] = M_; out[n + 'R'] = FL @ M_ @ FL
    # front end: the fork swings up into the nose while it telescopes in, the wheel turns flat, the mudguard rolls under it
    st = about(STEER, R(UF, np.degrees(steer))); fx = .60 * S(p, .16, .31) + .40 * S(p, .40, .47); tl = S(p, .14, .25); F = about(STEER, R('x', -57 * fx)) @ st; tele = T(*(UF * (.255 * tl + susp))); wf = about(FAX, R(UF, 90 * S(p, .20, .32)))
    out.update(fork_up=F, fork_lo=F @ tele, wheel_f=F @ tele @ wf @ about(FAX, R('x', np.degrees(spin_f)))); out['fender_f'] = F @ tele @ about(FAX, R('x', -64 * S(p, .10, .21) - 84 * S(p, .20, .33))) @ T(0, -.125 * S(p, .26, .36), 0)       # the mudguard rolls back around the tyre until it cradles the flat wheel from below; the frame stays in view
    bz = .11 * S(p, .36, .48); mf, ml = S(p, .28, .35), S(p, .255, .30)
    for s, n in ((1, 'L'), (-1, 'R')): out['bar' + n] = out['cables' + n] = q = st @ T(-s * bz, 0, 0); out['mirror' + n] = q @ about([s * .225, 1.10, .49], R('x', 64 * ml) @ R('y', s * -94 * mf) @ R('z', s * -10 * mf))
    out['dash'] = st; out['exhaust'] = T(0, .026 * S(p, .40, .52), 0)       # the collector tucks in behind the belly plates
    # rear end
    sw = about(RP, R('x', 15 * S(p, .16, .30) - np.degrees(susp) * .6)); d = g.norm(RAX - RP); out['swing'] = out['chain'] = sw; out['wheel_r'] = sw @ about(RAX, R(d, 90 * S(p, .34, .46))) @ about(RAX, R('x', np.degrees(spin_r))); out['shock'] = about([0, .665, -.205], R('x', 6 * S(p, .16, .30)))
    out['cowl'] = cw
    lr('shard', SH.path(p, A([.20, .80, .40]), np.eye(4), (.05, .16, T(.060, .010, .02) @ about([.17, .98, .4], R('z', 5))), (.24, .37, T(*(A(SH.SHARD) + [.030, .035, .060])) @ about([.17, .99, .4], R('z', 21))), (.60, .72, T(*SH.SHARD)))); lr('tail', SH.path(p, A([.13, .88, -.65]), np.eye(4), (.23, .37, T(.068, .013, 0) @ TAIL), (.64, .74, TAIL)))
    for sd in 'LR': out['sill' + sd] = out['shard' + sd] @ T(*(A(SH.SHARD) * ([-1, 1, 1] if sd == 'R' else 1) * -1)) @ T(0, -.050 * (1 - S(p, .76, .86)), .085 * (1 - S(p, .76, .86)))
    po = peg(p); out['pegL'], out['pegR'] = T(po, 0, 0), T(-po, 0, 0)
    C = out.pop('core'); e = S(p, .28, .44); lr('can', K := T(*(CORE * e))); sl = T(0, 0, -.035 * S(p, .48, .57)); lr('sleeve', K @ sl); pt = 17 * S(p, .54, .61) + petal
    for i in range(12): a = np.radians(30 * i); rad = A([-np.sin(a), np.cos(a), 0]); lr(f'petal{i}', K @ sl @ about(A([.122, .803, -.978]) + rad * .052, R(np.cross([0, 0, -1.], rad), pt)))
    bx = S(p, .50, .60); out['box'] = out['rack'] = T(0, -.055 * bx, .02 * bx); return SH.links(out)
MASK = g.T(0, .040, .205) @ SH.about([0, 1.06, .74], g.R('x', -25)); TAIL = g.T(.300, -.020, -.06) @ SH.about([.13, .80, -.20], g.R('x', -6)); CORE = A([.113, -.103, -.34])
def parts(p=0., power=None, throttle=0., logo=None, dash=None, skip=(), jets=None, nav=None, **k):
    """-> [(Mesh, material)] of the whole craft at transformation progress p (0 bike, 1 spacecraft).
    power 0..1 yellow energy lines (None: lights up at p .74-.86); throttle 0..1 main engine core glow; jets 0..1 belly lift-jet glow (default = throttle * .6); nav 0..1 red/green wingtip lights (None: come on as the winglets lock, p .50-.58); logo/dash: Mat overrides (box panels / instrument);
    skip: part names to leave out (e.g. 'box'). Transform args: steer, spin_f, spin_r (rad), susp (m), petal (deg, + closes the nozzles), strut (m of leg compression), gear (0 legs down .. 1 folded into the belly, doors shut), flap=(left, right) deg."""
    B = build()[0]; X = transforms(p, **k); power = S(p, .74, .86, 0) if power is None else power; jets = .6 * throttle if jets is None else jets; nav = S(p, .50, .58, 0) if nav is None else nav
    dy = {'nav_red': glow('nr', tuple(A([16, .5, .25]) * nav), (.30, .02, .015)), 'nav_green': glow('ng', tuple(A([.5, 13, 2.6]) * nav), (.02, .22, .06)), 'power_line': glow('pl', tuple(A([30, 17, .7]) * power), (.016, .016, .015)), 'engine_glow': glow('eg', tuple(A([90, 52, 14]) * throttle), (.03, .03, .03)), 'burner_glow': glow('bg', tuple(A([58, 28, 6.5]) * throttle), (.05, .045, .04)), 'jet_glow': glow('jg', tuple(A([60, 36, 11]) * jets), (.03, .03, .03)), 'dash_screen': dash or glow('ds', (.6, .75, .9)), 'logo': logo or M.get('logo')}; out = []
    for n, ms in B.items():
        if n in skip: continue
        Q = X.get(n); out += [((m if Q is None else m.tf(Q)), dy.get(mt) or M.get(mt)) for m, mt in ms]
    return out
def nozzles(p=1., gear=0.):
    """Main thrusters [(exit centre, flow direction, radius)] L, R in the hull frame (add lift(p) / the craft matrix)."""
    X = transforms(p); return [((X['cowl0' + n] @ [s * SH.NAC[0], SH.NAC[1], SH.NZ1 - .165, 1])[:3], A([0, 0, -1.]), .118) for s, n in ((1, 'L'), (-1, 'R'))]
def down_nozzles(p=1.):
    """Vertical-thrust nozzles in the belly [(exit centre, flow direction, radius)]: front L, front R, rear L, rear R. Hull frame."""
    X = transforms(p); o = []
    for k, c in ((0, (.292, .60)), (3, (.300, -.62))):
        y = float(SH.BYF(A([c]))[0]) - .004
        for s, n in ((1, 'L'), (-1, 'R')): m = X[f'bS{k}{n}']; o.append(((m @ [s * c[0], y, c[1], 1])[:3], m[:3, :3] @ A([0, -1., 0]), .040))
    return o
def rider_kw(p, root=None):
    """Every keyword that places the rider at progress p: rider.parts(pose='ride', t=t, **hero.rider_kw(p)). root = world matrix of the craft (without lift); default identity."""
    e = S(p, .34, .52, 0); return dict(grips=tuple(map(tuple, grips(p))), pegs=((.2 + peg(p), .34, -.12), (-.2 - peg(p), .34, -.12)), seat=(0, .82, -.25 - .08 * e), lean=25 + 11 * e, hip_pitch=14 + 36 * e, tuck=e, head_pitch=4 * e, suit_morph=float(ramp(p, .14, .62)), root=(np.eye(4) if root is None else np.asarray(root, float)) @ g.T(0, lift(p), 0))
