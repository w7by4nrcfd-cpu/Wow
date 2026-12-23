"""Spacecraft hardware of the hero vehicle. Every part is modelled in its FINAL hull position (bike rest frame, metres) and knows where it is stowed on the bike.
build(add) -> STOW {part: (4x4 stow matrix, centre)}; motion(p, ST, ...) -> {part: 4x4}. Left (+X) parts are modelled, right parts are their mirror image.
Stowage at p=0: hull side plates nested behind the side covers and fairings, wing hanging as the pannier with engine cowl segments and rear hull plates behind it,
canopy glass nested in the windscreen, side windows under the tank, belly plates stacked in the engine pan, landing legs folded under the engine.
Every moving plate hangs on a telescopic arm (LINKS): the arm must reach both ends for all p."""
import numpy as np
from scipy.interpolate import PchipInterpolator as Pch
from scipy.spatial.transform import Rotation as Ro
from shapely.geometry import Polygon, box as shapely_box
from ..core import geo as g
from ..core.timeline import ramp, smoother
from ..rendering import materials as M
from .panels import skin, sheet, folded, edging, off, field, fasteners, rivets, region, frame_at
A = np.array; FL = np.diag([-1., 1, 1, 1])
def S(p, a, b, over=.03):
    """Hydraulic move: eased start, firm stop, tiny damped settle."""
    x = float(ramp(p, a, b)); return smoother(x) + over * np.sin(3 * np.pi * x) * x * (1 - x) ** 1.5 * 2
# ---------------------------------------------------------------- hull skins
SHARD = A([.195, -.010, .10])          # final shift of the bike's side fairing; the hull runs 11 mm underneath it
_sh = [(.80, .98, .10), (.80, .86, .125), (.74, .74, .10), (.62, 1.0, .165), (.62, .84, .205), (.60, .66, .17), (.45, 1.02, .19), (.45, .84, .25), (.42, .64, .235), (.40, .46, .175), (.22, 1.0, .165), (.22, .84, .235), (.20, .64, .25), (.20, .44, .215), (0, .9, .15), (0, .78, .20), (0, .6, .235)]
HX = skin([(z + SHARD[2], y + SHARD[1], x + SHARD[0] - .011) for z, y, x in _sh] + [(1.02, .93, .205), (1.05, .76, .262), (1.05, .50, .245), (1.05, .42, .225), (1.30, .84, .128), (1.30, .70, .186), (1.30, .55, .172), (1.30, .48, .155), (1.55, .755, .078), (1.55, .68, .102), (1.55, .58, .088), (.90, .40, .285), (.80, .55, .325), (.50, .32, .370), (.10, .40, .408), (.0, .29, .392),
    (-.25, 1.0, .365), (-.25, .80, .432), (-.25, .60, .424), (-.25, .42, .408), (-.25, .29, .388), (-.6, .98, .352), (-.6, .80, .418), (-.6, .60, .414), (-.6, .42, .398), (-.6, .30, .372), (-.9, .95, .325), (-.9, .78, .390), (-.9, .60, .386), (-.9, .37, .355), (-1.2, .92, .29), (-1.2, .75, .355), (-1.2, .55, .32)], 1e-4)
_yk = Pch(*zip((-1.25, .50), (-1.0, .345), (-.85, .262), (-.5, .200), (0, .188), (.45, .200), (.8, .268), (1.05, .355), (1.3, .455), (1.52, .575), (1.56, .597)))
_xc = Pch(*zip((-1.25, .30), (-.9, .358), (-.5, .384), (0, .395), (.5, .368), (.86, .295), (1.05, .226), (1.3, .158), (1.52, .088), (1.56, .076)))
_yc = Pch(*zip((-1.25, .55), (-.9, .372), (-.5, .305), (0, .292), (.5, .322), (.86, .395), (1.05, .425), (1.3, .487), (1.52, .598), (1.56, .618)))
BYF = lambda P: _yk(P[:, 1]) + (_yc(P[:, 1]) - _yk(P[:, 1])) * (P[:, 0] / _xc(P[:, 1])) ** 2          # belly y(x, z)
_yd = Pch(*zip((.40, 1.02), (.95, .960), (1.1, .918), (1.3, .858), (1.5, .786), (1.7, .69))); DECK = lambda P: _yd(P[:, 1]) - .42 * P[:, 0] ** 2      # nose deck y(x, z)
# ---------------------------------------------------------------- canopy: revolved arc about CP (x axis) with a crowned section, side windows down to the sill
CP = A([0, .475, .05]); CR = 1.10; TH0, TH1, NC = 36., 124., 4; DT = (TH1 - TH0) / NC
_drop = lambda x: .68 * (1 - (1 - np.minimum(np.abs(x) / .42, .97) ** 2.2) ** (1 / 2.2))
def _xr(th): u = np.clip((np.asarray(th, float) - TH0) / 20., 0, 1); v = np.clip((np.asarray(th, float) - 104) / 20., 0, 1); return .205 + .095 * u * u * (3 - 2 * u) - .025 * v * v * (3 - 2 * v)
def _arc(P, off=0.): th = P[:, 0] / CR; r = CR - _drop(P[:, 1]) - off; return np.c_[P[:, 1], CP[1] + r * np.sin(th), CP[2] + r * np.cos(th)]
_t = np.linspace(TH0, TH1, 200); _e = _arc(np.c_[np.radians(_t) * CR, _xr(_t)]); _yr = lambda z: np.interp(z, _e[::-1, 2], _e[::-1, 1]); _xz = lambda z: np.interp(z, _e[::-1, 2], _e[::-1, 0])
SILL = lambda z: 1.0 - .03 * np.clip((np.asarray(z) - .55) / .33, 0, 1) ** 2 - .035 * (lambda u: u * u * (3 - 2 * u))(np.clip((.25 - np.asarray(z)) / .55, 0, 1))
_sx = Pch(np.linspace(-.7, 1., 60), HX(np.c_[np.linspace(-.7, 1., 60), SILL(np.linspace(-.7, 1., 60))]))
def WX(P): z, y = P.T; y0, y1 = SILL(z), _yr(z); s = (y - y0) / np.maximum(y1 - y0, .04); return _sx(z) - .006 + (_xz(z) - _sx(z) + .006) * s + .115 * (y1 - y0) * 4 * np.clip(s, 0, 1) * (1 - np.clip(s, 0, 1)) * .8
# ---------------------------------------------------------------- wing: one straight-tapered swept planform cut into three telescoping spans
WY, WXR, SEG = .52, .395, ((0, .39), (.375, .70), (.685, .98)); STOWS = (0, .315, .600)
chord = lambda s: .68 - .47 * s; zle = lambda s: -.27 - .66 * s
def foil(c0=0., c1=1., n=30):
    """Closed airfoil slice between two chord fractions: (x from the leading edge, half thickness), slight camber."""
    x = c0 + (c1 - c0) * (.5 - .5 * np.cos(np.linspace(0, np.pi, n))); q = lambda a: np.clip(a, 0, 1) * np.pi / 2; th = lambda x: .0440 * np.sin(q(x / .20)) ** .72 * (1 - .93 * (1 - np.cos(q((x - .60) / .40)))) + .0012; cam = lambda x: .006 * np.sin(np.pi * x); return np.r_[np.c_[x, cam(x) + th(x)], np.c_[x[::-1], cam(x[::-1]) - th(x[::-1])]]
def wing(s0, s1, c0=0., c1=1., k=0, off=0., root=False, n=9, side=0):
    """Loft of a wing slice. off = skin offset (paint bands, erosion strip); side +-1 = only that face; root = flared root fairing."""
    q = foil(c0, c1); q = q if side == 0 else (q[:30] if side > 0 else q[30:]); out = []
    for s in (np.r_[np.linspace(s0, s0 + .055, 8), np.linspace(s0 + .09, s1, n)] if root else np.linspace(s0, s1, n)):
        c = chord(s); f = (1 + .35 * max(0, 1 - (s - s0) / .055) ** 2 if root else 1.) * (1 - .05 * k); t = q[:, 1] * c * f; out.append(np.c_[np.full(len(q), WXR + s), WY + t + off * np.sign(q[:, 1]) + .03 * s, zle(s) - q[:, 0] * c + (off if c0 == 0 else 0)])
    if side: V = A(out); m = g.Mesh(V.reshape(-1, 3), g.grid_faces(len(out), len(q))); return m if (m.fn()[:, 1].sum() * side > 0) else g.Mesh(m.V, m.F[:, ::-1])
    return g.loft(out)
# ---------------------------------------------------------------- engines
NAC = A([.235, .70, 0]); NR = .150; NZ0, NZ1 = -.72, -1.34; NSTOW = A([.066, .572, .345])
def cowl(R): return lambda P: (lambda r: np.c_[NAC[0] + r * np.cos(P[:, 0] / NR), NAC[1] + r * np.sin(P[:, 0] / NR), P[:, 1]])(R - .010 * np.clip((P[:, 1] - NZ0 + .10) / .10, 0, 1) ** 2 - .008 * np.clip((NZ1 + .14 - P[:, 1]) / .14, 0, 1) ** 2)
# ---------------------------------------------------------------- build
NUP0 = ((.143, .852, .385), (.93, .34, -.10), (0, .16, 1)); SCUT0 = ((.076, .930, .585), (.30, .95, 0), (0, 0, 1), (.2, 1, 0))
def basis(n, l): n = g.norm(A(n, float)); l = A(l, float); l = g.norm(l - n * (l @ n)); return np.stack([n, np.cross(l, n), l], 1)
def stow_fit(m, c0, n0=(1, 0, 0), l0=(0, 0, 1), n1=(1, 0, 0), l1=(0, 0, 1)):
    """Rigid matrix that lays a finished panel flat into its stowage: mean normal -> n0, long axis -> l0, box centre -> c0."""
    f = m.fn(); V = m.V - m.V.mean(0); w, v = np.linalg.eigh(V.T @ V); n = v[:, 0]; n = n if n @ A(n1, float) > 0 else -n; F1, F0 = basis(n, l1), basis(n0, l0); q = m.V @ F1; c = F1 @ ((q.min(0) + q.max(0)) / 2); M = np.eye(4); M[:3, :3] = F0 @ F1.T; M[:3, 3] = A(c0, float) - M[:3, :3] @ c; return M, c
def pane(poly, S, away):
    """Glass as one single surface (thindielectric already models both faces of the pane)."""
    from .panels import _mesh2d; P, D, _ = _mesh2d(region(poly), .0065); V, N, s = frame_at(S, P, away); return g.Mesh(V, D if s > 0 else D[:, ::-1], N)
def boss(c, n, r=.021):
    """Riveted pick-up point of an actuator on a panel or on the frame."""
    return g.join([g.cyl(r, .010, .0025, 32, 'z'), g.cyl(r * .55, .022, .002, 24, 'z')] + [g.bolt(.0032, .0026).tf(g.R('z', a) @ g.T(r * .74, 0, .005) @ g.R('x', 90)) for a in range(0, 360, 90)] + [g.bolt(.0032, .0026).tf(g.R('z', a) @ g.T(r * .74, 0, -.005) @ g.R('x', -90)) for a in range(0, 360, 90)]).tf(g.T(*c) @ g.frame(n)).smooth()
def clevis(r, s):
    """Rod eye on a pin between two cheeks and their foot; s = side of the foot along z."""
    return g.join([g.cyl(r * 1.05, r * 1.05, .0015, 24, 'x'), g.cyl(r * .42, r * 3.1, .0008, 16, 'x')] + [g.cyl(r * .66, r * .24, .0006, 6, 'x').move(x=q * r * 1.5) for q in (-1, 1)] + [g.box(r * .55, r * 1.9, r * 2.9, r * .2, 2).move(q * r * .90, 0, s * r * .70) for q in (-1, 1)] + [g.box(r * 2.5, r * 2.2, r * .8, r * .2, 2).move(z=s * r * 2.1)]).smooth()
def build(add):
    """add(name, *(mesh, material)). Returns the stow table."""
    ST = {}; side = field(HX); IN = (-9e2, .6, 0)
    def pair(n, parts, stow=None):
        """Left part + mirrored right part; stow = arguments of stow_fit (after the mesh)."""
        for m, k in parts: add(n + 'L', (m, k)); add(n + 'R', (m.mirror(), k))
        if stow is not None: M, c = stow_fit(parts[0][0], *stow) if isinstance(stow, tuple) else (stow['M'], A(stow['c'], float)); ST[n + 'L'] = (M, c); ST[n + 'R'] = (FL @ M @ FL, c * [-1, 1, 1])
    def tile(n, out, mat, stow, S_=side, away=IN, holes=(), thick=.006, h=.016, r=.012, riv=.05, extra=(), inset=.013, lip=.010, pitch=.10):
        """Standard hull plate with a flush rivet row."""
        p = folded(out, S_, mat, holes, thick, h, r, away, lip, pitch); q = region(out, holes, r); p = [(flat(p[0][0], mat), mat)] + ([(edging(q, S_, away), 'edge_metal')] if mat == 'hull_dark' and lip else []) + ([(rivets(out, S_, inset, riv, away=away, rad=r), 'steel_dark')] if riv else []) + p[1:] + list(extra); pair(n, p, stow)
    strip = lambda out, off=.0022, S_=HX, h=.007, th=.003, r=.0016: sheet(out, field(S_, off=off), (), th, h, r, IN)
    # ---- nose: upper skins, lower skins, deck, chin
    nu_ = lambda z: float(np.interp(z, (.84, 1.02, 1.30, 1.565), (.985, .932, .842, .752))); nl_ = lambda z: float(np.interp(z, (.84, 1.04, 1.30, 1.565), (.775, .752, .715, .705))); pl = lambda z, d=0.: float(np.interp(z, (.90, 1.20, 1.52), (.838, .782, .722))) - d
    rail = lambda y0, y1: g.join([g.tube(np.c_[HX(q := np.c_[np.linspace(.99, 1.36, 20), np.linspace(y0, y1, 20)]) - .017, q[:, 1], q[:, 0]], 1., profile=g.rrect(.010, .016, .003, 3), up=(0, 1, 0))]).smooth()
    for n, z0, z1, st in (('nup', .84, 1.192, NUP0), ('nup2', 1.195, 1.5405, None)):
        zz = np.linspace(z0, z1, 5); q = (max(z0 + .02, .90), min(z1 - .012, 1.52)); tile(n, [(z, nu_(z)) for z in zz] + [(z, nl_(z)) for z in zz[::-1]], 'hero_yellow', st, h=.013, riv=0, thick=.005, r=.005, pitch=.075, extra=[(strip([(z, pl(z)) for z in np.linspace(*q, 4)] + [(z, pl(z, .011)) for z in np.linspace(*q[::-1], 4)], r=.0008), 'power_line'), (fasteners([(z0 + .022, nu_(z0 + .022) - .018), (z1 - .022, nu_(z1 - .022) - .018), (z0 + .022, nl_(z0 + .022) + .018), (z1 - .022, nl_(z1 - .022) + .018)], side, .0040, .0006, IN), 'steel')] + ([(g.join([rail(.865, .795), rail(.775, .742)]), 'steel')] if n == 'nup2' else []))
    lip = lambda z0, z1: (sheet([(z, float(_yc(z)) - .002) for z in np.linspace(z0, z1, 9)] + [(z, float(_yc(z)) + .042) for z in np.linspace(z1, z0, 9)], field(HX, off=-.010), (), .003, .012, .002, IN), 'hull_dark')      # inner flange: closes the seam to the chin plate
    tile('nlo1', [(.80, .765), (1.04, .745), (1.165, .730), (1.165, .468), (1.04, .436), (.80, .392)], 'hull_dark', ((.204, .385, .27), (1, 0, 0), (0, 0, 1)), holes=[[(1.10, .66), (.94, .685), (.92, .63), (1.08, .60)]], extra=[(sheet([(1.12, .68), (.92, .705), (.89, .61), (1.09, .58)], field(HX, off=-.020), (), .004, .02, .008, IN), 'carbon')] + [(sheet([(1.10 - .028 * k, .672 + .004 * k), (1.088 - .028 * k, .674 + .004 * k), (1.068 - .028 * k, .59 + .006 * k), (1.080 - .028 * k, .588 + .006 * k)], field(HX, off=-.006), (), .004, .009, .003, IN), 'satin_black') for k in range(6)] + [lip(.815, 1.155)])
    tile('nlo2', [(1.169, .728), (1.30, .711), (1.5405, .702), (1.5405, .602), (1.30, .500), (1.169, .468)], 'hull_dark', None, r=.006, extra=[lip(1.145, 1.525)])
    dk = field(DECK, 'xz'); UP = (0, -9e2, 0); w = lambda z: float(np.interp(z, (1.0, 1.05, 1.3, 1.56), (.192, .178, .116, .066)))
    for k, (z0, z1) in enumerate(((1.02, 1.215), (1.205, 1.385), (1.375, 1.5405))):
        zz = np.linspace(z0, z1, 6); o = [(w(z), z) for z in zz] + [(-w(z), z) for z in zz[::-1]]; m = sheet(o, field(DECK, 'xz', off=-.0045 * k), (), .005, .014, .008, UP); add(f'hood{k}', (m, 'carbon' if k != 1 else 'hull_dark'), (rivets(o, field(DECK, 'xz', off=-.0045 * k), .010, .04, away=UP, rad=.008), 'steel_dark'))
    sc = skin([(.05, .90, 1.105), (.10, .90, 1.098), (.205, .868, 1.066), (.262, .862, .992), (.262, .95, .955), (.232, .96, .958), (.205, 1.03, .928), (.15, 1.03, .944), (.15, .95, 1.030), (.10, .95, 1.075), (.10, 1.03, .975)], 1e-4); tile('scut', [(.110, .900), (.205, .872), (.262, .868), (.248, .945), (.212, 1.030), (.110, 1.030)], 'hull_dark', SCUT0, S_=field(sc, 'xz'), away=(0, -9e2, 0), thick=.005, h=.010, r=.010, riv=.035, inset=.010)
    # ---- lower hull: four nested sliding plates; the outer one is the bike's side cover
    yl = lambda z: float(_yc(z)) + .004
    for k, (n, z0, z1) in enumerate((('wallM', -.03, .435), ('wallA', -.485, -.022), ('wallR', -.94, -.477), ('wallF', .440, .793))):
        yt = dict(wallA=.488, wallR=.488, wallM=.566, wallF=.583)[n]; zz = np.linspace(z0, z1, 7); cut = .05 if n == 'wallM' else 0.; o = [(z1, yt), (z0, yt), (z0, yl(z0) + cut), (z0 + cut, yl(z0 + cut))] + [(z, yl(z)) for z in zz[1:-1]] + [(z1 - cut, yl(z1 - cut)), (z1, yl(z1) + cut)]; ho = []; ex = []
        if n == 'wallM': ex = motor_cover()
        if n == 'wallA': z_ = z0 + .11; ho = [[(z_ + .20, .45), (z_, .45), (z_ - .02, .39), (z_ + .17, .39)]]; ex = [(sheet([(z_ + .22, .465), (z_ - .02, .465), (z_ - .04, .375), (z_ + .19, .375)], field(HX, off=-.016), (), .004, .02, .008, IN), 'carbon'), (g.join([sheet([(z_ + .198 - .006 * j, .444 - .0125 * j), (z_ - .001 - .006 * j, .444 - .0125 * j), (z_ - .003 - .006 * j, .437 - .0125 * j), (z_ + .195 - .006 * j, .437 - .0125 * j)], field(HX, off=-.004), (), .004, .012, .001, IN) for j in range(5)]).smooth(), 'satin_black')]
        ex += [(strip([(z1 - .02, .538), (z0 + .02, .538), (z0 + .02, .531), (z1 - .02, .531)], .0018), 'power_line'), (strip([(z1 - .012, .552), (z0 + .012, .552), (z0 + .012, .548), (z1 - .012, .548)], .0010), 'hero_yellow')] if n == 'wallM' else []
        tile(n, o, 'hull_dark', ((.236 - .0085 * k, .383, .265), (1, 0, 0), (0, 0, 1)), holes=ho, thick=.0055, extra=ex, r=.010)
    tile('under', [(.40, .589), (.790, .800), (.790, .589)], 'hull_dark', ((.202, .728, .363), (.980, -.143, .137), (-.061, .441, .895)), riv=.045)
    tile('sill', [(.075, .870), (.140, .978), (.50, .986), (.56, .960), (.32, .925), (.20, .862), (.10, .815)], 'hull_dark', None, S_=field(HX, off=-.010), thick=.004, h=.012, r=.006, riv=0)      # closes the wedge under the side window, slides out of the shoulder panel
    # ---- rear upper hull (raked parallelograms, stowed behind the pannier)
    rk = lambda y: -(y - .572) * .66
    for k, (n, z0, z1) in enumerate((('flankF', -.18, .42), ('flankB', -.745, -.17))):
        y1 = [float(SILL(z0)) - .006, float(SILL(z1)) - .006]; o = [(z1, .572), (z1 + rk(y1[1]), y1[1]), (z0 + rk(y1[0]), y1[0]), (z0, .572)]
        ex = [(strip([(z1 + rk(.80) - .012, .806), (z0 + rk(.80) + .012, .806), (z0 + rk(.80) + .012, .795), (z1 + rk(.80) - .012, .795)]), 'power_line')]
        hz = (z0 + z1) / 2 + rk(.69); hh = [(hz + .10, .725), (hz - .08, .725), (hz - .04, .655), (hz + .14, .655)]; ex += [(sheet(region(hh, (), .012).buffer(-.0025), field(HX, off=-.0006), (), .005, .014, .012, IN), 'wing_dark'), (fasteners([(hz + .10, .712), (hz - .066, .712), (hz - .03, .668), (hz + .125, .668)], side, .0045, .0008, IN), 'steel')]
        tile(n, o, 'hull_dark', ((.250 - .008 * k, .548, -.700), (-1, 0, 0), (0, 0, 1)), holes=[hh], extra=ex, r=.010, thick=.0055)
    za = -.946; tile('aft', [(za, .600), (za, yl(za)), (-1.04, yl(-1.04)), (-1.13, yl(-1.13)), (-1.225, yl(-1.225)), (-1.225, .612)], 'hull_dark', ((.238, .60, -.82), (1, 0, 0), (0, 0, 1)), thick=.0055, r=.010)
    # ---- box cheeks (dorsal fairing beside the delivery box)
    CX = skin([(-.50, .98, .362), (-.50, 1.18, .305), (-.50, 1.30, .262), (-.585, 1.28, .272), (-.70, 1.24, .262), (-.85, 1.15, .258), (-.62, .98, .345), (-.62, 1.15, .298), (-.80, .94, .310), (-.80, 1.08, .270), (-1.0, .92, .285), (-1.0, 1.06, .248), (-1.25, .92, .270), (-1.25, 1.04, .236)], 1e-4)
    tile('cheek', [(-.535, .985), (-.535, 1.178), (-.62, 1.165), (-.74, 1.105), (-1.20, 1.052), (-1.27, .985), (-1.22, .925), (-.80, .945)], 'hero_yellow', ((.082, .966, -.835), (0, 1, 0), (.03, 0, 1)), S_=field(CX), riv=0, r=.018, thick=.007, extra=[(sheet([(-.60, 1.085), (-.60, 1.105), (-.78, 1.055), (-1.10, 1.022), (-1.10, 1.010), (-.78, 1.038)], field(CX, off=.0022), (), .003, .01, .004, IN), 'satin_black'), (fasteners([(-.565, 1.01), (-.565, 1.15), (-.85, .965), (-1.20, .955), (-1.18, 1.03)], field(CX), .0045, .0008, IN), 'steel')])
    tile('quart', [(-.585, 1.186), (-.585, 1.292), (-.64, 1.284), (-.73, 1.232), (-.83, 1.160), (-.96, 1.098), (-1.06, 1.078), (-.745, 1.114), (-.625, 1.173)], 'hull_dark', ((.080, .945, -.835), (0, 1, 0), (0, 0, 1)), S_=field(CX), riv=.045, r=.008, inset=.012, extra=[(strip([(-.600, 1.262), (-.640, 1.252), (-.735, 1.196), (-.82, 1.140), (-.82, 1.132), (-.735, 1.187), (-.640, 1.243), (-.600, 1.253)], S_=CX), 'power_line')])
    # ---- belly
    B_ = field(BYF, 'xz'); DN = (0, 9e2, 0); bs = lambda y, x=0., z=.04: ((x, y, z), (0, -1, 0), (0, 0, 1), (0, -1, 0))
    def mid(n, o, mat, stow, holes=(), extra=()):
        m = flat(sheet(o, B_, holes, .0055, .018, .010, DN), mat); add(n, (m, mat), (rivets(o, B_, .012, .05, away=DN, rad=.010), 'steel_dark'), *extra); ST[n] = stow if isinstance(stow, tuple) and np.shape(stow[0]) == (4, 4) else stow_fit(m, *stow)
    rect = lambda x, z0, z1: [(x, z0), (x, z1), (-x, z1), (-x, z0)]
    mid('bC1', rect(.060, .015, .395), 'hull_dark', (g.T(0, -.022, 0), A([0, .19, .2]))); mid('bC2', rect(.060, -.375, .008), 'hull_dark', (g.T(0, -.022, 0), A([0, .19, -.2])))
    mid('bC0', rect(.108, .402, .880), 'hull_dark', bs(.196)); mid('bC3', rect(.108, -.855, -.382), 'hull_dark', bs(.201)); mid('bC4', rect(.108, -1.235, -.862), 'hull_dark', bs(.206), extra=[(g.box(.212, .115, .006, .002).tf(g.T(0, .535, -1.205) @ g.R('x', -22)).smooth(), 'hull_dark')])
    for n, z0, z1 in (('door1', .015, .395), ('door2', -.375, .008)): tile(n, [(.066, z0), (.066, z1), (.168, z1), (.168, z0)], 'hull_dark', dict(M=g.T(0, -.022, 0), c=(.117, .19, (z0 + z1) / 2)), S_=B_, away=DN, r=.008, thick=.0055, extra=[(g.join([g.cyl(.0055, .045, .001, 16, 'z').move(.063, .1935, q) for q in (z0 + .05, (z0 + z1) / 2, z1 - .05)] + [g.box(.030, .004, .016, .001).move(.080, .1965, q) for q in (z0 + .05, (z0 + z1) / 2, z1 - .05)]).smooth(), 'steel')])
    for k, (z0, z1) in enumerate(((.402, .866), (.015, .395), (-.375, .008), (-.855, -.382), (-1.235, -.862))):
        zz = np.linspace(z0, z1, 7); xi = .174 if k in (1, 2) else .114; o = [(xi, z0), (xi, z1)] + [(float(_xc(z)) - .004, z) for z in zz[::-1]]; ho = []; ex = []
        if k in (0, 3): c = A([.292 if k == 0 else .300, (.60 if k == 0 else -.62)]); ho = [Polygon(np.c_[.050 * np.cos(q) + c[0], .050 * np.sin(q) + c[1]]) for q in [np.linspace(0, 2 * np.pi, 40, endpoint=False)]]; ex = lift_jet(c, float(BYF(c[None])[0]))
        tile(f'bS{k}', o, 'hull_dark', ((.108, .181 + .0052 * k, .04), (0, -1, 0), (0, 0, 1), (0, -1, 0)), S_=B_, away=DN, holes=ho, extra=ex, r=.008, thick=.0045, riv=.055, lip=0)
    zz = np.linspace(.872, 1.5405, 9); tile('chin', [(.003, .872), (.003, 1.5405)] + [(float(_xc(z)) - .004, z) for z in zz[::-1]], 'hull_dark', None, S_=B_, away=DN, r=.008, thick=.0045)
    # ---- leading-edge strake
    st = [(.400, .235), (.430, .235), (.615, -.41), (.400, -.41)]; tile('strake', st, 'hull_dark', ((.189, .375, .245), (1, 0, 0), (0, .10, 1), (0, 1, 0)), S_=lambda P: np.c_[P[:, 0], WY + .012 + 0 * P[:, 0], P[:, 1]], away=UP, thick=.013, r=.010, riv=.045)
    # ---- wings
    W0 = g.T(.302, .740, 0) @ g.R('z', -90) @ g.T(-WXR, -WY, 0); M0 = [W0 @ g.T(-d, -.03 * d, .66 * d) for d in STOWS]
    for k, (s0, s1) in enumerate(SEG):
        cut = .765 if k < 2 else 1.; fl = (.12, .985) if k == 0 else (.03, .97); body = ('wing_skin', 'wing_yellow', 'wing_skin')[k]; L = s1 - s0; a, b = s0 + L * fl[0], s0 + L * fl[1]
        pr = [(wing(s0, s1, 0, cut, k, root=k == 0).smooth(35), body), (wing(s0 + (.055 if k == 0 else .001), s1 - .002, 0, .045, k, .0007).smooth(50), 'erosion')]
        if k < 2: pr += [(g.join([wing(s0, a - .003, cut + .002, 1, k), wing(b + .003, s1, cut + .002, 1, k)]).smooth(35), body)]; pair(f'flap{k}', [(wing(a, b, .782, 1., k).smooth(35), 'wing_yellow' if k == 0 else 'wing_skin'), (g.join([g.cyl(.0055, .05, .001, 14, 'x').tf(g.T(WXR + q, WY + .03 * q - .010, zle(q) - .79 * chord(q))) for q in (a + .05, b - .05)]).smooth(), 'steel')], dict(M=M0[k], c=(WXR + (a + b) / 2, WY, zle((a + b) / 2) - .78 * chord((a + b) / 2))))
        if k == 0:
            band = [wing(.240, .262, .05, .755, 0, .0006, side=q) for q in (1, -1)]; pr += [(g.join(band).smooth(60), 'hero_yellow')]; hub = g.join([g.cyl(.013, .07, .003, 28, 'z').move(WXR - .010, WY - .004, z) for z in (-.40, -.60, -.80)] + [g.box(.020, .020, .05, .004).move(WXR - .002, WY - .004, z) for z in (-.40, -.60, -.80)] + [g.box(.030, .010, .055, .003).move(WXR + .085, WY + .0345, zle(.09) - .26 * k * chord(.09) - .09) for k in (.4, 2.1)]).smooth(); pr += [(hub, 'gunmetal')]
            pr += [(wing(.375, .389, .02, .75, 0, .0030).smooth(35), 'gunmetal')]
        if k == 1: pr += [(wing(.687, .699, .02, .75, 1, .0026).smooth(35), 'gunmetal'), (g.join([wing(.40, .43, .05, .755, 1, .0006, side=q) for q in (1, -1)]).smooth(60), 'gloss_black')]
        if k == 2: pr += [(wing(.70, .945, .982, 1.004, 2, .0012).smooth(50), 'power_line')]
        pair(f'wing{k}', pr, dict(M=M0[k], c=(WXR + (s0 + s1) / 2, WY, zle((s0 + s1) / 2) - .3)))
    # winglet: blade hinged on the tip chord
    c = chord(.98); q = foil(); bl = lambda tt, f, off: g.loft([np.c_[np.full(len(q), WXR + .985 + t * .185), WY + .029 + np.sign(q[:, 1]) * (np.abs(q[:, 1]) * c * (1 - .5 * t) * .9 + off), zle(.98) - .19 * t - (q[:, 0] * f - (off * 5)) * c * (1 - .45 * t)] for t in tt]); wl = bl(np.linspace(0, 1, 8), 1., 0); lamp = bl(np.linspace(.35, .85, 6), .10, .0014)
    hinge = g.cyl(.0065, c * .8, .002, 18, 'z').move(WXR + .982, WY + .029, zle(.98) - c * .52).smooth()
    for s, sd in ((1, 'L'), (-1, 'R')): f = (lambda m: m) if s > 0 else (lambda m: m.mirror()); add('tip' + sd, (f(wl.smooth(40)), 'hero_yellow'), (f(lamp.smooth(50)), 'nav_red' if s > 0 else 'nav_green'), (f(hinge), 'steel'))
    ST['tipL'] = (M0[2], A([WXR + .982, WY + .029, zle(.98) - .1])); ST['tipR'] = (FL @ M0[2] @ FL, ST['tipL'][1] * [-1, 1, 1])
    I0 = np.linalg.inv(ST['wing0L'][0]); [add('wing0' + sd, *[((m.tf(I0) if sd == 'L' else m.tf(I0).mirror()), k) for m, k in pannier()]) for sd in 'LR']
    # ---- engine cowls: four nested arc segments per side, each carrying four sliding nozzle petals
    for k in range(4):
        R_ = NR - .0042 * k; h = 50.5 / 57.2958 * NR; o = [(-h, NZ0), (h, NZ0), (h, NZ1), (-h, NZ1)]; sf = cowl(R_); axn = lambda P: None; ho = []; ex = []; ctr = (NAC[0], NAC[1], -1.03)
        if k in (0, 3): ho = [[(-.055, z), (.055, z), (.055, z - .012), (-.055, z - .012)] for z in (-.86, -.885, -.91, -.935)]; ex += [(sheet([(-.065, -.85), (.065, -.85), (.065, -.96), (-.065, -.96)], cowl(R_ - .012), (), .003, .02, .004, None), 'satin_black')]
        m = sheet(o, sf, ho, .0036, .014, .007, None); m = m if ((m.V - A(ctr)) * [1, 1, 0] * m.N).sum() > 0 else g.Mesh(m.V, m.F[:, ::-1]).smooth(40)
        ex += [(rivets(o, sf, .009, .050, .0026, None, (), .007), 'steel_dark'), (sheet([(-h + .004, NZ0 - .055), (h - .004, NZ0 - .055), (h - .004, NZ0 - .066), (-h + .004, NZ0 - .066)], cowl(R_ + .0026), (), .003, .012, .001, None), 'gunmetal'), (sheet([(-h + .004, NZ1 + .055), (h - .004, NZ1 + .055), (h - .004, NZ1 + .046), (-h + .004, NZ1 + .046)], cowl(R_ + .0026), (), .003, .012, .001, None), 'gunmetal')]
        if k == 0: ex += [(sheet([(-.075, -.985), (.075, -.985), (.045, -1.20), (-.045, -1.20)], cowl(R_ + .0016), (), .0025, .013, .006, None), 'hero_yellow')]
        # burner behind the petals: hot liner with cooling rings, glowing annulus between radial vanes
        rl = lambda z, k=k: .124 - .0042 * k - .020 * np.clip((-1.12 - z) / .22, 0, 1); lin = lambda off, k=k: (lambda P: (lambda r: np.c_[NAC[0] + r * np.cos(P[:, 0] / NR), NAC[1] + r * np.sin(P[:, 0] / NR), P[:, 1]])(rl(P[:, 1]) - off)); hb = 45.2 / 57.2958 * NR; arc = lambda z0, z1: [(-hb, z0), (hb, z0), (hb, z1), (-hb, z1)]
        ann = lambda z: (lambda P: np.c_[NAC[0] + P[:, 1] * np.cos(P[:, 0] / NR), NAC[1] + P[:, 1] * np.sin(P[:, 0] / NR), np.full(len(P), z - .003 * k)]); BK_ = (NAC[0], NAC[1], 9e2)
        ex += [(sheet(arc(-1.14, -1.345), lin(0), (), .0025, .012, 0, None), 'heat_dark'), (g.join([sheet(arc(z, z - .007), lin(.0016), (), .002, .012, 0, None) for z in (-1.20, -1.25, -1.30)]), 'burner_glow'), (sheet(arc(.076, .118 - .0042 * k), ann(-1.155), (), .002, .010, 0, BK_), 'burner_glow'),
            (g.join([g.box(.0055, .046, .030).tf(g.T(NAC[0], NAC[1], -1.172 - .003 * k) @ g.R('z', a - 90) @ g.T(0, .098, 0) @ g.R('y', 24)) for a in np.linspace(-40, 40, 8)]).smooth(), 'heat_dark')]
        M = g.T(*(NSTOW - NAC)); pair(f'cowl{k}', [(m, 'nacelle')] + ex, dict(M=M, c=NAC + [0, 0, -1.03]))
        for j, ph in enumerate((-33.75, -11.25, 11.25, 33.75)):
            hw = lambda t: .0318 * (1 - .20 * t ** 1.6); rr = NR - .0062 - .0042 * k; tt = np.linspace(0, 1, 7); P = [(hw(t), NZ1 + .012 - .175 * t) for t in tt] + [(-hw(t), NZ1 + .012 - .175 * t) for t in tt[::-1]]
            f = lambda P, rr=rr, ph=ph: (lambda r, a: np.c_[NAC[0] + r * np.cos(a), NAC[1] + r * np.sin(a), P[:, 1]])(rr - .010 * ((NZ1 + .012 - P[:, 1]) / .175) ** 2, np.radians(ph) + P[:, 0] / NR)
            pm = sheet(P, f, (), .0032, .011, .005, None); rib = g.box(.007, .0055, .125, .0018).tf(g.T(NAC[0], NAC[1], NZ1 - .070) @ g.R('z', ph - 90) @ g.T(0, rr - .0005, 0) @ g.R('x', 2.0)).smooth(); hg = g.cyl(.0042, .044, .001, 14, 'x').tf(g.T(NAC[0], NAC[1], NZ1 + .004) @ g.R('z', ph - 90) @ g.T(0, rr + .0005, 0)).smooth()
            uv = lambda q: g.Mesh(q.V, q.F, q.N, np.c_[np.arctan2(q.V[:, 1] - NAC[1], q.V[:, 0] - NAC[0]) * NR * 6, np.clip((NZ1 + .03 - q.V[:, 2]) / .20, .01, .99)]); pair(f'pet{k}{j}', [(uv(pm), 'heat'), (uv(rib), 'heat'), (hg, 'steel')], dict(M=M, c=NAC + [0, 0, -1.03]))
    # ---- canopy
    for k in range(NC):
        t0, t1 = TH0 + DT * k - (.9 if k else 0), TH0 + DT * (k + 1) + .9 * (k < NC - 1); tt = np.linspace(t0, t1, 16); a = np.radians(tt) * CR; o = [(q, x) for q, x in zip(a, _xr(tt))] + [(q, -x) for q, x in zip(a[::-1], _xr(tt[::-1]))]; off = .0062 * k; sf = lambda P, off=off: _arc(P, off); full = region(o, (), .022 if k else .030); W = tuple(CP); hoops = [e for e, on in ((0, k == 0), (1, k in (1, 3))) if on]; cut = lambda e, w: shapely_box(*((a[0] - .1, -1, a[0] + w, 1) if e == 0 else (a[-1] - w, -1, a[-1] + .1, 1)))
        x_ = _xr(tt) - .015; mid_ = Polygon([(a[0] - .1, x_[0]), *zip(a, x_), (a[-1] + .1, x_[-1]), (a[-1] + .1, -x_[-1]), *zip(a[::-1], -x_[::-1]), (a[0] - .1, -x_[0])]); band = full.difference(mid_)
        for e in hoops: band = band.union(full.intersection(cut(e, .027)))
        band = band.buffer(.011).buffer(-.011).intersection(full); geoms = lambda q: [x for x in getattr(q, 'geoms', [q]) if x.geom_type == 'Polygon' and x.area > 1e-5]; gl = pane(full.buffer(-.003), sf, W)
        fr = g.join([sheet(region(q), lambda P, off=off: _arc(P, off - .0024), (), .0060, .012, 0, W, 5) for q in geoms(band)]); jt = g.join([sheet(region(q), lambda P, off=off: _arc(P, off - .0008), (), .0030, .012, 0, W, 3) for e in (0, 1) if e not in hoops for q in geoms(full.intersection(cut(e, .0045)).difference(band))])      # glass meets glass in a thin dark joint, without a hoop
        add(f'canopy{k}', (gl, 'canopy_glass'), (fr, 'canopy_frame'), (jt, 'rubber'), (fasteners([(a[0] + .012 + (a[-1] - a[0] - .024) * f, q * (float(_xr(t0 + (t1 - t0) * f)) - .0075)) for f in np.linspace(.04, .96, 6) for q in (1, -1)], lambda P, off=off: _arc(P, off - .0024), .0027, .0004, W, 'rivet'), 'steel_dark'))
    zb, dzb = .135, -.10; top = lambda z: float(_yr(z)) - .010
    for n, z0, z1, d0, d1, sw in (('paneF', zb + .006, .872, dzb, 0, ((.062, .700, .285), (-1, 0, 0), (0, .208, .978))), ('paneB', -.545, zb - .006, -.02, dzb, ((.202, .572, -.66), (1, 0, 0), (0, 0, 1)))):
        zt = np.linspace(z1 + d1, z0 + d0, 14); zb_ = np.linspace(z0, z1, 12); o = [(z, float(SILL(z)) + .004) for z in zb_] + [(z, max(top(z), float(SILL(z)) + .03)) for z in zt]; full = region(o, (), .012); sf = field(WX); se = field(WX, off=.0024); inn = full.buffer(-.0135).buffer(-.012).buffer(.012)
        pair(n, [(pane(full.buffer(-.003), sf, IN), 'canopy_glass'), (sheet(full, se, [inn], .0062, .012, 0, IN, 5), 'canopy_frame'), (sheet(inn.buffer(.001), field(WX, off=.0004), [inn.buffer(-.0024)], .0030, .013, 0, IN, 3), 'rubber')], sw)
    # rear bulkhead hoop behind the seat = canopy lock ring
    zh = -.575; xs = np.linspace(0, float(_xz(zh)), 12); yt_ = CP[1] + np.sqrt(np.maximum((CR - .012 - _drop(xs)) ** 2 - (zh - CP[2]) ** 2, 0)); yy = np.linspace(float(_yr(zh)) - .02, .97, 8); o = [(.004, .93), (.004, yt_[0])] + list(zip(xs[1:], yt_[1:])) + [(float(WX(A([[zh, y]]))[0]) - .008, y) for y in yy] + [(.33, .93)]; BK = lambda P: np.c_[P[:, 0], P[:, 1], np.full(len(P), zh)]; FW = (0, 1, 9e2)
    inner = region(o, (), .02).buffer(-.040); rail = sheet(o, BK, [inner], .016, .014, .020, (0, 1, -9e2)); web = sheet(inner.buffer(.004), lambda P: BK(P) - [0, 0, .006], (), .004, .02, 0, (0, 1, -9e2))
    pair('hoop', [(rail, 'gunmetal'), (web, 'carbon'), (fasteners([(.03, 1.0), (.03, 1.18), (.03, 1.36), (.18, 1.335), (.30, 1.12), (.32, .98)], lambda P: BK(P) + 0, .005, .0008, (0, 1, -9e2)), 'steel'), (g.box(.05, .03, .022, .006).move(.10, 1.345, zh + .008).smooth(), 'hero_yellow')], dict(M=g.T(-.120, .0, -.055), c=(.17, 1.15, zh)))
    # ---- landing legs (local frame: trunnion at the origin, leg along +Z)
    cyl = g.join([g.cyl(.0325, .30, .004, 56, 'z').move(z=.155), g.cyl(.0385, .036, .005, 56, 'z').move(z=.302), g.cyl(.0365, .020, .004, 56, 'z').move(z=.09), g.cyl(.0365, .012, .003, 56, 'z').move(z=.215), g.cyl(.037, .078, .007, 40, 'x'), g.box(.054, .052, .08, .010).move(z=.035)] + [g.bolt(.0055, .004).tf(g.R('z', a) @ g.T(0, .0375, .302)) for a in range(0, 360, 60)]).smooth()
    rod = g.join([g.cyl(.0235, .35, .002, 56, 'z').move(z=.180)]).smooth(); eye = g.join([g.sphere(.026, 32, 16).move(z=.368), g.cyl(.031, .022, .004, 40, 'z').move(z=.346)]).smooth(); hoseL = g.tube(g.catmull([[.032, .016, .06], [.044, .020, .12], [.042, .020, .22], [.034, .014, .29]], 30), .0055, 10).smooth()
    pad = g.join([g.extrude(g.rrect(.118, .180, .034, 6), .013, .004).tf(g.R('x', 90)).move(y=-.012), g.box(.050, .022, .070, .008).move(y=.004), g.cyl(.026, .020, .005, 32, 'y').move(y=.012)] + [g.box(.006, .012, .13, .002).move(x, -.002, 0) for x in (-.036, .036)]).smooth(); sole = g.join([g.extrude(g.rrect(.125, .187, .036, 6), .008, .003).tf(g.R('x', 90)).move(y=-.021)] + [g.box(.10, .006, .010, .002).move(0, -.026, z) for z in np.linspace(-.066, .066, 6)]).smooth()
    for t in 'FB':
        for sd in 'LR': add(f'leg{t}{sd}', (cyl, 'cast_alu'), (hoseL, 'hose')); add(f'rod{t}{sd}', (rod, 'chrome'), (eye, 'gunmetal')); add(f'pad{t}{sd}', (pad, 'gunmetal'), (sole, 'rubber'))
    # ---- telescopic hydraulic arms between frame and panels: cylinder, middle stage, rod
    for n, (a_, pa, b_, pb, r, L, *ns) in LINKS.items():
        st = (ns or [3])[0]; k = 32 if r > .014 else 20; stage = lambda q, z0: g.join([g.cyl(q, L, .0008, k, 'z').move(z=z0 + L / 2), g.cyl(q * 1.16, .012, .0016, k, 'z').move(z=z0 + L - .006)]).smooth()
        body = g.join([g.cyl(r, L - r, .0015, k, 'z').move(z=(L + r) / 2), g.cyl(r * 1.14, .010, .002, k, 'z').move(z=r * 1.3)]).smooth(); head = g.join([g.cyl(r * 1.20, r * 1.3, .0022, k, 'z').move(z=L - r * .65), g.cyl(r * 1.02, r * .5, .0015, k, 'z').move(z=L + r * .15), clevis(r, -1)] + [g.cyl(r * .22, r * .5, .0006, 6, 'x').move(x=r * 1.25, z=L - r * .65)]).smooth()
        rod = g.cyl(r * .60, L - r, .0008, k, 'z').move(z=-(L + r) / 2).smooth(); band = g.cyl(r * 1.045, r * .5, .0004, k, 'z').move(z=L - r * 1.9).smooth()
        for sd in 'LR': add(f'lk{n}a{sd}', (body, 'ram_body'), (head, 'cast_alu'), (band, 'hero_yellow')); add(f'lk{n}b{sd}', (rod, 'ram_rod'), (clevis(r * .92, 1), 'cast_alu')); [add(f'lk{n}{i}{sd}', (stage(r * (1 - .40 * i / (st - 1)), -L / 2), 'ram_rod')) for i in range(1, st - 1)]
        if pb in PADS:
            w = A(PADS[pb], float); q = boss(A(b_) - g.norm(w) * .015, w)
            for sd, f in (('L', q), ('R', q.mirror())): add(pb + sd, (f, 'gunmetal'))
    # ---- engine pylon and nose sensor
    py = g.join([g.box(.030, .20, .22, .010).move(.075, .74, -.86), g.box(.06, .035, .20, .008).move(.105, .80, -.88), g.box(.06, .03, .16, .008).move(.105, .655, -.88)] + [g.bolt(.006, .005).tf(g.T(.091, y, z) @ g.R('z', -90)) for y in (.70, .74, .78) for z in (-.80, -.92)]).smooth(); pair('pylon', [(py, 'cast_alu')], dict(M=g.T(-.03, .02, .24), c=(.09, .74, -.86)))
    z = 1.5440; yt, ys = float(DECK(A([[0, z]]))[0]) - .008, np.linspace(.735, .615, 6); half = np.r_[[[0, yt], [.045, yt - .001], [.072, yt - .008]], np.c_[HX(np.c_[np.full(6, z), ys]), ys], [[.066, float(_yc(z)) + .001], [.036, .602], [0, .594]]]; ring = g.catmull(np.r_[half, half[1:-1][::-1] * [-1, 1]], 120, closed=True); cy = .688
    tt = np.r_[-.006, 0, np.linspace(.004, 1, 44) ** 1.0]; sec = [np.c_[(ring[:, 0]) * f, cy - .016 * t + (ring[:, 1] - cy) * f, np.full(120, z + .138 * max(t, 0) + (.004 if t < 0 else 0))] for t, f in ((t, (.965 if t < 0 else 1.) * max(1 - max(t, 0) ** 1.12, 1e-4) ** .60) for t in tt)]; t0 = lambda q: (q.V[:, 2] - z) / .138; T1 = .70; k1 = int(np.searchsorted(tt, T1)); fy = lambda t: np.maximum(1 - np.clip(t, 0, 1) ** 1.12, 1e-4) ** .60; body = g.loft(sec[:k1]).smooth(50); dome = g.loft(sec[k1:]).smooth(50); neck = g.loft([sec[i] * [.972, .972, 1] + [0, cy * .028, 0] for i in range(k1 - 2, k1 + 2)]).smooth(50)
    yy = cy + (body.V[:, 1] - cy + .016 * t0(body)) / fy(t0(body)); low = yy[body.F].mean(1) < .664; part = lambda m, k: g.Mesh(m.V, m.F[k], m.N, m.UV); i0 = [int(np.argmin(np.abs(ring[:, 1] - .664) + 9 * (ring[:, 0] * s < .03))) for s in (1, -1)]; seam = g.join([g.tube(np.array([sec[j][i] for j in range(2, k1, 3)]), .0012, 8) for i in i0]).smooth()
    lens = g.join([g.torus(.0135, .0026, 40, 12, 'z')]).move(0, cy - .016 * .9, z + .1335).smooth(); eye_ = g.sphere(.0125, 32, 16).scale(1, 1, .55).move(0, cy - .016 * .9, z + .1335).smooth(); hx = fasteners([(z + .018, .72), (z + .018, .635)], field(HX), .0036, .0006, IN); hx = g.join([hx, hx.mirror()])
    seat = g.loft([np.c_[ring * [.93, .93] + [0, cy * .07], np.full(120, q)] for q in (z - .036, z + .006)]).smooth(40); add('nosecone', (part(body, ~low), 'hero_yellow'), (part(body, low), 'nose_under'), (dome, 'gloss_black'), (g.join([neck, seam]), 'satin_black'), (lens, 'steel'), (eye_, 'visor_dark'), (seat, 'satin_black'), (g.join([g.cyl(.017, .010, .003, 40, 'z').tf(g.T(0, .6205, z + .036) @ g.R('x', 52))]).smooth(), 'gunmetal'), (g.sphere(.0125, 32, 16).tf(g.T(0, .6185, z + .038) @ g.R('x', 52)).smooth(), 'visor_dark'))
    return ST
def pannier():
    """Square hard-case lid of the left side in bike coordinates: raised frame, ribbed field, bare metal edge, yellow band, two latches, corner guards. It is bolted to the inner wing: the case swings out and becomes the armour of the wing root."""
    C = g.T(.354, .553, -.655); L_, H_ = .492, .328; ring = lambda w, h, d, t, r: g.extrude(g.rrect(w, h, r, 8), d, .0014, 3, holes=[g.rrect(w - 2 * t, h - 2 * t, max(r - t, .003), 8)]).rot('y', 90)
    lid = g.join([ring(L_, H_, .016, .026, .020).move(x=.008), g.box(.010, H_ - .044, L_ - .044, .003).move(x=.004)] + [g.box(.005, .010, L_ - .11, .002).move(x=.010, y=y) for y in (-.092, -.062, -.032)]).smooth()
    corner = g.join([g.box(.016, .046, .036, .006, 3).move(.0105, sy * (H_ / 2 - .020), sz * (L_ / 2 - .015)) for sy in (-1, 1) for sz in (-1, 1)]).smooth()
    latch = lambda z: [g.box(.008, .050, .034, .0025).move(.018, H_ / 2 - .030, z), g.box(.007, .022, .024, .0025).move(.0235, H_ / 2 - .040, z)]
    return [(m.tf(C), k) for m, k in ((lid, 'satin_black'), (ring(L_ + .003, H_ + .003, .0030, .004, .021).move(x=.0005).smooth(), 'edge_metal'), (g.box(.0036, .018, L_ - .070, .0012).move(.0095, .048, 0).smooth(), 'hero_yellow'), (corner, 'plastic_black'), (g.join(latch(-.13) + latch(.13)).smooth(), 'cast_alu'))]
def motor_cover():
    """What the eye reads as the engine of the bike and as a cooler on the hull of the ship: a bolted round motor cover with cooling ribs beside a finned casing, both cast on the outer side cover."""
    at = lambda z, y: (lambda V, N, s: g.T(*V[0]) @ np.block([[np.stack([np.cross(u := g.norm(np.cross(N[0], g.norm(np.cross([0, 1., 0], N[0])))), N[0]), u, N[0]], 1), np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]))(*frame_at(field(HX), A([[z, y]]), (-9e2, .6, 0)))
    M = at(.312, .428); a = np.linspace(0, 2 * np.pi, 8, endpoint=False); disc = g.lathe([(0, .0), (0, .0175), (.030, .0175), (.034, .0160), (.036, .0100), (.056, .0085), (.058, .0120), (.0655, .0120), (.0675, .0100), (.0680, .0050), (.0790, .0045), (.0805, .0030), (.0805, -.004), (0, -.004)][::-1], 96, 'z').smooth(28)
    ribs = g.join([g.box(.0040, .021, .0085, .0012, 2).move(0, .0465, .0115).rot('z', q) for q in np.arange(0, 360, 15)]).smooth(); bolts = g.join([g.bolt(.0046, .0040).tf(g.T(.0742 * np.cos(q), .0742 * np.sin(q), .0045) @ g.R('x', 90)) for q in a] + [g.bolt(.0032, .0026).tf(g.T(.024 * np.cos(q), .024 * np.sin(q), .0175) @ g.R('x', 90)) for q in a[::2]])
    B = at(.105, .432); base = g.box(.196, .128, .010, .004).move(z=.003); fins = g.join([g.box(.182, .0042, .017, .0014, 2).move(0, y, .011) for y in np.linspace(-.052, .052, 11)] + [g.box(.010, .118, .013, .003).move(x, 0, .009) for x in (-.088, 0., .088)]); hx = g.join([g.bolt(.0040, .0034).tf(g.T(x, y, .0155) @ g.R('x', 90)) for x in (-.088, 0., .088) for y in (-.050, .050)])
    return [(g.join([disc, ribs]).tf(M), 'motor_alu'), (g.torus(.0615, .0016, 72, 8, 'z').move(z=.0122).tf(M).smooth(), 'hero_yellow'), (bolts.tf(M).smooth(), 'steel'), (g.join([base, fins]).tf(B).smooth(), 'motor_alu'), (hx.tf(B).smooth(), 'steel')]
def lift_jet(c, y):
    """Vertical-thrust nozzle set into a belly plate: ring, throat, four vanes, core."""
    m = lambda q: q.move(c[0], y, c[1]); th = g.lathe([(.047, -.002), (.0535, -.004), (.0535, .004), (.049, .006), (.040, .030), (.037, .046), (.034, .046), (.037, .029), (.045, .004)], 60, closed=True).smooth(40)
    return [(m(th), 'nacelle'), (m(g.cyl(.036, .004, .001, 48).move(y=.040)).smooth(), 'jet_glow'), (m(g.join([g.box(.082, .014, .0035, .001).move(y=.012).rot('y', a) for a in (45, 135)] + [g.cyl(.010, .020, .003, 24).move(y=.012)])).smooth(), 'heat_dark'), (m(g.array_ring(g.bolt(.0035, .0022).rot('x', 180).move(.0505, -.0035, 0), 8)).smooth(), 'steel')]
# ---------------------------------------------------------------- motion
# hydraulic arms: name: (anchor on the frame, anchor part, eye on the panel, its part, radius, stage length, stages = 3); points in the parts' own final coordinates, left side.
# nested stages: length <= shortest and stages * length >= longest distance over the whole move
LINKS = dict(sh=((.168, .455, .535), None, (.188, .600, .455), 'shard', .020, .160, 3), fk=((.150, .475, .548), None, (.124, .640, .556), 'fork_up', .018, .165, 3), nz=((.088, .800, .440), None, (.100, .768, .700), 'cowl', .015, .24, 3), s2=((.12, .55, .12), None, (.222, .640, .20), 'shard', .013, .150, 4), wm=((.06, .46, .26), None, (.390, .48, .24), 'wallM', .012, .168, 3), wa=((.12, .24, -.25), None, (.375, .33, -.25), 'wallA', .012, .238, 3), wr=((.14, .24, -.10), None, (.362, .34, -.58), 'wallR', .012, .205, 3), wf=((.10, .46, .42), None, (.326, .48, .62), 'wallF', .010, .170, 3),
    fb=((.13, .60, -.20), None, (.400, .620, -.250), 'flankB', .018, .185, 3), f2=((.12, .70, -.30), None, (.400, .66, -.33), 'flankB', .013, .172, 3), wg=((.140, .400, -.290), None, (.392, .506, -.60), 'wing0', .019, .30, 2), nc=((.09, .80, -.60), None, (.20, .815, -.98), 'pylon', .014, .140), nu=((.09, .78, .40), None, (.236, .855, .98), 'nup', .012, .084, 8), nl=((.09, .52, .38), None, (.235, .60, .95), 'nlo1', .012, .160, 4), nt=((.03, .60, .40), None, (.03, .68, 1.512), 'nosecone', .012, .25, 5),
    pb=((.18, .95, -.72), None, (.338, 1.01, -.50), 'paneB', .008, .200), ck=((.06, .86, -.55), None, (.285, 1.02, -.70), 'cheek', .010, .105, 4), ta=((.09, .73, -.50), None, (.122, .85, -.52), 'tail', .010, .125, 4), b0=((.09, .240, .26), None, (.26, .297, .55), 'bS0', .010, .215, 3), b2=((.09, .240, -.12), None, (.28, .266, -.20), 'bS2', .010, .127, 3), b3=((.09, .245, -.22), None, (.26, .285, -.52), 'bS3', .010, .225, 3), b4=((.09, .250, -.26), None, (.22, .40, -.95), 'bS4', .010, .232, 4),
    c0=((.04, .255, -.15), None, (.055, .247, .60), 'bC0', .012, .130, 6), c4=((.04, .262, .27), None, (.055, .363, -.98), 'bC4', .012, .130, 10), gF=((.105, .268, .485), None, (.0, .0, .235), 'legF', .015, .125, 3), gB=((.105, .268, -.435), None, (.0, .0, .235), 'legB', .015, .125, 3))
PADS = dict(shard=(1, .2, 0), wallM=(1, 0, 0), wallA=(1, 0, 0), wallR=(1, 0, 0), wallF=(1, 0, 0), flankB=(1, .1, 0), nup=(1, .3, .3), nlo1=(1, 0, .4), cheek=(1, .2, 0), tail=(1, 0, 0), bS0=(0, -1, 0), bS2=(0, -1, 0), bS3=(0, -1, 0), bS4=(0, -1, 0))
def interp(M0, M1, e, c):
    """Rigid blend: the point c travels straight, the rotation follows the shortest arc."""
    if abs(e) < 1e-9: return M0
    if abs(e - 1) < 1e-9: return M1
    q0, q1 = M0[:3, :3] @ c + M0[:3, 3], M1[:3, :3] @ c + M1[:3, 3]; R_ = Ro.from_rotvec(Ro.from_matrix(M1[:3, :3] @ M0[:3, :3].T).as_rotvec() * e).as_matrix() @ M0[:3, :3]; M = np.eye(4); M[:3, :3] = R_; M[:3, 3] = q0 + (q1 - q0) * e - R_ @ c; return M
def path(p, c, M0, *keys):
    """Chain of eased rigid moves: keys (a, b, matrix)."""
    M = M0
    for a, b, K in keys: M = interp(M, K, S(p, a, b), c)
    return M
def T(v): return g.T(*v)
def about(c, M_): return g.T(*c) @ M_ @ g.T(*-A(c, float))
I4 = np.eye(4)
# plate: [(window, matrix kind, offset)]; kind 's' = stowage + offset, 'f' = final place + offset
_side = lambda dx, t0, t1, off, c=0.: [((.06, .17), 's', (dx, .0, .055)), ((t0, t1), 'f', off), ((.62 + c, .72 + c), 'f', (0, 0, 0))]
PLATES = dict(
    wallM=_side(.070, .46, .56, (.050, 0, 0)), wallA=_side(.066, .44, .55, (.034, -.005, 0), .01), wallR=_side(.062, .44, .57, (.026, -.010, 0), .02), wallF=_side(.058, .46, .57, (.036, 0, 0)), nlo1=_side(.054, .46, .58, (.034, -.010, 0), -.01), strake=[((.06, .17), 's', (.045, .0, .055)), ((.43, .54), 'f', (.03, 0, 0)), ((.54, .62), 'f', (0, 0, 0))],
    nup=[((.05, .16), 's', (.045, .010, .04)), ((.43, .55), 'f', (.035, .010, 0)), ((.60, .70), 'f', (0, 0, 0))], under=[((.05, .16), 's', (.05, .015, .02)), ((.45, .57), 'f', (.03, -.01, 0)), ((.60, .70), 'f', (0, 0, 0))],
    flankB=[((.12, .22), 's', (.055, .12, .02)), ((.23, .375), 'f', (.055, .015, 0)), ((.64, .74), 'f', (0, 0, 0))],
    cheek=[((.36, .46), 's', (.24, .0, 0)), ((.46, .58), 'f', (.050, -.005, -.02)), ((.62, .72), 'f', (0, 0, 0))], quart=[((.40, .49), 's', (.22, 0, 0)), ((.49, .61), 'f', (.045, .01, -.015)), ((.65, .75), 'f', (0, 0, 0))], pylon=[((.28, .44), 'f', (0, 0, 0))],
    hoop=[((.46, .58), 'f', (0, 0, 0))], paneB=[((.37, .47), 's', (.12, .28, .30)), ((.52, .64), 'f', (.05, 0, 0)), ((.66, .75), 'f', (0, 0, 0))])
MID = dict(bC1=[((.64, .74), 'f', (0, 0, 0))], bC2=[((.64, .74), 'f', (0, 0, 0))], bC0=[((.36, .52), 'f', (0, -.022, 0)), ((.64, .74), 'f', (0, 0, 0))], bC3=[((.36, .52), 'f', (0, -.022, 0)), ((.65, .75), 'f', (0, 0, 0))], bC4=[((.36, .54), 'f', (0, -.022, 0)), ((.66, .76), 'f', (0, 0, 0))])
SKIRT = ((.346, .305, .345), (.353, .305, .135), (.360, .305, -.110), (.367, .300, -.135), (.374, .295, -.150))      # the belly side plates swing out and up against the flanks while the legs unfold
NEST = dict(nup2=('nup', (.112, .060, -.345), .50, .60), nlo2=('nlo1', (.078, -.022, -.345), .52, .61), flankF=('flankB', (.006, 0, -.580), .40, .52), aft=('wallR', (.028, -.105, .375), .54, .63))      # telescoping spans: part: (carrier, retracted offset, window)
ROLL = (0, 91, -91, 180)
LEG = dict(F=(.375, -1), B=(-.325, 1))     # trunnion z, stowed direction along z
def group(p): e = S(p, .13, .27); return T(A([0, .6476, -.3097]) + (CP - A([0, .6476, -.3097])) * e) @ g.R('x', 19.5 * (1 - e)) @ T(-CP)       # canopy stack: windscreen pose -> ship pose
leg_rest = lambda t: T((.115, .262, LEG[t][0])) @ g.frame(A([0, 0., LEG[t][1]]))
def legs(p, lift, gear, strut, out):
    """Four telescoping legs; the length follows the ground while the hull rises, `gear` folds them back into the belly bay."""
    dep = S(p, .035, .095, 0) * (1 - S(gear, .15, .75, 0)); ext = S(p, .05, .10, 0) * (1 - S(gear, 0., .35, 0))
    for t, (z0, dr) in LEG.items():
        d0, d1 = A([0, 0., dr]), g.norm(A([.27, -.385, -dr * .10])); ax = g.norm(np.cross(d0, d1)); an = np.degrees(np.arccos(d0 @ d1)); R_ = g.R(ax, an * dep); org = A([.115 + .03 * dep, .300 - .053 * dep, z0]); d = R_[:3, :3] @ d0; L = .368 + max(0., min((org[1] + lift - .034) / max(-d[1], .2), .62) - .368 - strut / -d1[1]) * ext
        M = T(org) @ R_ @ g.frame(d0); P = M[:3, 3] + d * L; tilt = g.norm(np.cross([0, 1., 0], -d0)) * 78 * (1 - dep) ** 1.5
        for sd, F in (('L', I4), ('R', FL)): out[f'leg{t}{sd}'] = F @ M @ F; out[f'rod{t}{sd}'] = F @ M @ g.T(0, 0, L - .368) @ F; out[f'pad{t}{sd}'] = F @ T(P) @ (g.R(tilt, np.linalg.norm(tilt)) if np.linalg.norm(tilt) > .1 else I4) @ F
def motion(p, ST, cowl, mask, lift=.1, gear=0., strut=0., flap=(0., 0.), petal=0.):
    """cowl: matrix of the bike's nose cowl at p; mask: its final matrix. The nose deck, the cheeks beside the lamp pod and the nose tip are stowed in the cowl and travel with it."""
    X = {}; U = np.linalg.inv(mask)
    def run(n, ks, sd=''):
        M0, c = ST[n + sd]; return path(p, c, M0, *[(*w, T(o) @ M0 if k == 's' else T(o)) for w, k, o in ks])
    for n, ks in PLATES.items(): M = run(n, ks, 'L'); X[n + 'L'] = M; X[n + 'R'] = (T((0, -.0125 * (1 - S(p, *ks[0][0])), 0)) if n == 'cheek' else I4) @ FL @ M @ FL       # the cheeks lie on top of each other under the box
    def lr(n, M): X[n + 'L'] = M; X[n + 'R'] = FL @ M @ FL
    for n, (c, o, a, b) in NEST.items(): lr(n, X[c + 'L'] @ T((A(o) + [(-.056 * S(p, .23, .36) if n == 'flankF' else 0.), 0, 0]) * (1 - S(p, a, b))))       # the front flank plate waits behind the rear one, with the mark still covered, then slides out
    for k in range(5):
        M0, c = ST[f'bS{k}L']; q = M0[:3, :3] @ c + M0[:3, 3]; sk = T(SKIRT[k]) @ g.R('z', 90) @ T(-q) @ M0; lr(f'bS{k}', path(p, c, M0, (.004, .060, sk), (.22 + .006 * k, .33 + .006 * k, T((.050, -.030, 0))), (.64 + .007 * k, .74 + .007 * k, I4)))
    cN = A([.14, .42, 1.18]); lr('chin', X['bS0L'] @ interp(T((0, -.142, -.56)) @ about(cN, g.R('x', 22)), I4, S(p, .50, .62), cN))
    M0, c = ST['scutL']; M = cowl @ interp(M0, U, S(p, .40, .50), c); lr('scut', M)
    H0 = cowl @ U @ T(A([0, -.080, -.215]) * (1 - S(p, .43, .53))); H1 = H0 @ T(A([0, .046, -.180]) * (1 - S(p, .49, .57))); X.update(hood0=H0, hood1=H1, hood2=H1 @ T(A([0, .050, -.163]) * (1 - S(p, .53, .61))))
    ct = A([0, .69, 1.61]); X['nosecone'] = path(p, ct, cowl @ T((0, .180, -.881)), (.435, .490, T((0, -.055, -.50))), (.485, .62, I4)); X['ctray'] = cowl @ about((0, .770, .628), g.R('x', 96 * S(p, .37, .43)))
    for n, ks in MID.items(): X[n] = run(n, ks)
    # wings: the hanging pannier swings up, spans telescope, winglet unfolds, elevons free
    W0 = ST['wing0L'][0]; rc = A([WXR, WY, -.60]); half = T((.10, -.04, 0)) @ about((.302, .74, 0), g.R('z', 34)) @ W0; W = path(p, rc, W0, (.06, .15, half), (.18, .31, I4)); e = [0, 1 - S(p, .30, .43), 1 - S(p, .34, .50)]
    for k in range(3):
        M = W @ T(A([-1, -.03, .66]) * STOWS[k] * e[k]); X[f'wing{k}L'] = M; X[f'wing{k}R'] = FL @ M @ FL
        if k < 2:
            m = .375 * SEG[k][1] + .625 * SEG[k][0]; hp = A([WXR + m, WY + .03 * m, zle(m) - .775 * chord(m)]); ha = g.norm(A([1., .03, -(.66 - .47 * .775)]))
            for i, sd in enumerate('LR'): Q = M @ about(hp, g.R(ha, flap[i])); X[f'flap{k}' + sd] = Q if sd == 'L' else FL @ Q @ FL
    hp = A([WXR + .982, WY + .029, 0]); M = X['wing2L'] @ about(hp, g.R('z', -90 + 158 * S(p, .46, .57))); X['tipL'] = M; X['tipR'] = FL @ M @ FL
    # engines: cowl stack moves out and aft, segments roll around the core, petals slide out and set
    c = path(p, NAC * 0, T(NSTOW - NAC), (.28, .44, I4)); s_ = S(p, .40, .53); pt = 7 * S(p, .55, .62) + petal; sl = 1 - S(p, .49, .57)
    for k in range(4):
        M = c @ about(NAC, g.R('z', ROLL[k] * s_)); X[f'cowl{k}L'] = M; X[f'cowl{k}R'] = FL @ M @ FL
        for j, ph in enumerate((-33.75, -11.25, 11.25, 33.75)): a = np.radians(ph); r = A([np.cos(a), np.sin(a), 0]); Q = M @ T((0, 0, .160 * sl)) @ about(NAC + r * (NR - .006 - .0042 * k) + [0, 0, NZ1], g.R(np.cross([0, 0, -1.], -r), pt)); X[f'pet{k}{j}L'] = Q; X[f'pet{k}{j}R'] = FL @ Q @ FL
    X['core'] = c @ T((.113 * 0, 0, 0))
    # canopy: nested glass sweeps back over the rider on its own arc
    G = group(p)
    for k in range(NC): X[f'canopy{k}'] = G @ about(CP, g.R('x', DT * k * (1 - S(p, .52 + .015 * k, .66 + .015 * k, .015))))
    legs(p, lift, gear, strut, X)
    dn = S(p, .02, .08, 0) * (1 - S(gear, .55, .98, 0))
    for n in ('door1', 'door2'): lr(n, T((0, -.022 * (1 - S(p, .64, .74)), 0)) @ about((.063, .1935, 0), g.R('z', -88 * dn)))       # bay doors hang from the keel and stay open while the legs are out
    M0, c = ST['paneFL']; lr('paneF', path(p, c, M0, (.47, .62, T((.045, .0, 0))), (.66, .75, I4)))       # quarter lights wait under the tank cover
    return X
def links(X):
    for n, (a, pa, b, pb, _, L, *ns) in LINKS.items():
        for sd, s in (('L', 1.), ('R', -1.)):       # both sides on their own: fork and nose are not mirror images while the bars are turned
            t = lambda q, k: ((X[k + sd] if k + sd in X else X[k]) @ [s * q[0], q[1], q[2], 1])[:3] if k else A(q, float) * [s, 1, 1]; P, Q = t(a, pa), t(b, pb); F = g.frame(Q - P)
            st = (ns or [3])[0]; u = g.norm(Q - P); half = (np.linalg.norm(Q - P) - L) / 2; X[f'lk{n}a{sd}'] = T(P) @ F; X[f'lk{n}b{sd}'] = T(Q) @ F
            for i in range(1, st - 1): X[f'lk{n}{i}{sd}'] = T((P + Q) / 2 + u * half * (2 * i / (st - 1) - 1)) @ F
    return X
# ---------------------------------------------------------------- stencils: one atlas (alpha only), generic technical markings, no branding
CELL = dict(step=(0, 0, 4, 1), lift=(0, 1, 4, 1), blast=(0, 2, 4, 1), num=(4, 0, 2, 2), arrow=(4, 2, 2, 1), chev=(0, 3, 6, 1), data=(6, 0, 2, 2), ring=(6, 2, 2, 2))          # x, y, w, h in cells of an 8 x 4 grid
def stencil_atlas(c=192):
    """Alpha mask of the marking sheet, image rows top-down (flip for the renderer)."""
    import cv2; im = np.zeros((4 * c, 8 * c), np.uint8); f = cv2.FONT_HERSHEY_DUPLEX; f2 = cv2.FONT_HERSHEY_SIMPLEX; u = c / 128
    def tx(t, x, y, h, th=2, font=f): cv2.putText(im, t, (int(x * u), int(y * u)), font, h * u, 255, max(1, int(th * u)), cv2.LINE_AA)
    tri = lambda x, y, r: cv2.polylines(im, [(A([(x, y - r), (x + r, y + r * .75), (x - r, y + r * .75)]) * u).astype(np.int32)], True, 255, int(6 * u), cv2.LINE_AA)
    tx('NO STEP', 44, 91, 3.2, 10); cv2.rectangle(im, (int(10 * u), int(12 * u)), (int(500 * u), int(116 * u)), 255, int(5 * u)); tx('LIFT POINT', 118, 128 + 86, 2.1, 7); cv2.fillConvexPoly(im, (A([(62, 146), (102, 196), (22, 196)]) * u).astype(np.int32), 255, cv2.LINE_AA); cv2.rectangle(im, (int(48 * u), int(196 * u)), (int(76 * u), int(236 * u)), 255, -1)
    tri(62, 256 + 66, 44); tx('!', 53, 256 + 88, 1.8, 7); tx('JET BLAST', 124, 256 + 88, 2.2, 7); tx('07', 522, 184, 6.3, 22); cv2.arrowedLine(im, (int(530 * u), int(320 * u)), (int(750 * u), int(320 * u)), 255, int(22 * u), cv2.LINE_AA, 0, .32)
    for i in range(12): x = 8 + i * 63; cv2.fillConvexPoly(im, (A([(x, 508), (x + 32, 508), (x + 62, 392), (x + 30, 392)]) * u).astype(np.int32), 255, cv2.LINE_AA)
    for i, t in enumerate(('P/N 40-217-03', 'MASS 118 KG', '28V DC  40A', 'TORQUE 24 NM', 'SEAL CLASS B', 'INSP 500 H')): tx(t, 784, 40 + i * 37, .98, 3, f2)
    cv2.circle(im, (int(896 * u), int(384 * u)), int(104 * u), 255, int(9 * u), cv2.LINE_AA); cv2.circle(im, (int(896 * u), int(384 * u)), int(20 * u), 255, -1, cv2.LINE_AA)
    for a in range(0, 360, 90): q = np.radians(a); cv2.line(im, tuple(int(k) for k in (896 * u + 74 * u * np.cos(q), 384 * u + 74 * u * np.sin(q))), tuple(int(k) for k in (896 * u + 122 * u * np.cos(q), 384 * u + 122 * u * np.sin(q))), 255, int(9 * u), cv2.LINE_AA)
    m = im.astype(np.float32) / 255; w = g.fbm(np.stack(np.meshgrid(np.arange(8 * c), np.arange(4 * c)), -1).reshape(-1, 2) * (1 / 26), 1., 4, seed=5).reshape(m.shape); return m * np.clip(1.25 - 1.6 * np.maximum(w - .12, 0) * 3, .25, 1)
# part, approximate centre (left side), up, width, cell, material suffix (w light on dark, k dark on yellow), sides
Y_ = (0, 1, 0)
DECALS = [('wallF', (.36, .53, .62), Y_, .100, 'step', 'w', 'LR'), ('nup', (.19, .845, 1.10), Y_, .080, 'num', 'k', 'LR'), ('nlo2', (.17, .60, 1.24), Y_, .080, 'arrow', 'w', 'LR'),
    ('cowl0', (.385, .70, -1.06), Y_, .115, 'blast', 'k', 'LR'), ('cheek', (.31, .985, -.95), Y_, .120, 'blast', 'k', 'LR'), ('hood1', (0, .86, 1.29), (0, 0, -1), .11, 'step', 'w', ''), ('hood0', (0, .92, 1.12), (0, 0, -1), .16, 'chev', 'y', '')]
BADGES = [('flankF', (.40, .888, -.165), Y_, .245, 'LR')]          # framed brand mark on the flanks: part, centre (left side), up, width, sides
def flat(m, mat):
    """One planar texture projection per plate, u along the hull: per-face box mapping shatters the grain on surfaces near 45 degrees."""
    n = g.norm(np.linalg.svd(m.V - m.V.mean(0), full_matrices=False)[2][2]); f = A([0, 0, 1.]); u = g.norm(f - n * (f @ n)); u = u if abs(n[2]) < .95 else A([1., 0, 0]); m = m if m.N is not None else m.smooth(35); uv = M.get(mat).uv; m.UV = np.c_[m.V @ u, m.V @ np.cross(n, u)] / uv if uv else None; return m
def patch(m, c, n, up, w, h, lift=.0024):
    """Fine grid draped over the facing side of a mesh (the hull plates are too coarse to clip a marking out of)."""
    from scipy.interpolate import LinearNDInterpolator as LI
    x = g.norm(np.cross(A(up, float), n)); y = np.cross(n, x); q = m.V - c; k = (m.N @ n > .35) & (np.abs(q @ x) < w * 1.2 + .03) & (np.abs(q @ y) < h * 1.2 + .03) & (np.abs(q @ n) < .5 * max(w, h) + .01)
    if k.sum() < 4: return None
    nu, nv = max(4, int(w / .005)), max(3, int(h / .005)); u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv)); P2 = np.c_[(u.ravel() - .5) * w, (v.ravel() - .5) * h]; d = LI(np.c_[q[k] @ x, q[k] @ y], q[k] @ n)(P2)
    if np.isnan(d).mean() > .2: return None
    ok = ~np.isnan(d); V = c + P2[:, :1] * x + P2[:, 1:] * y + (np.nan_to_num(d)[:, None] + lift) * n; i = np.arange(nu * nv).reshape(nv, nu); a, b, e, f = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel(); F = np.r_[np.c_[a, b, e], np.c_[a, e, f]]; F = F[ok[F].all(1)]
    r = g.Mesh(V, F, None, np.c_[u.ravel(), v.ravel()]).smooth(60); return r
def stencil(P, add):
    """Projects the markings on the finished parts (own text for each side, never mirrored)."""
    for n, c, up, w, cell, col, sides in DECALS:
        for sd in sides or ('',):
            m = P[n + sd][0][0]; m = m if m.N is not None else m.smooth(35); q = A(c, float) * ([-1, 1, 1] if sd == 'R' else 1); i = np.argmin(((m.V - q) ** 2).sum(1)); cx, cy, cw, ch = CELL[cell]; d = patch(m, m.V[i], m.N[i], up, w, w * ch / cw)
            if d is not None and np.linalg.norm(m.V[i] - q) < .12: d.UV = np.c_[(cx + d.UV[:, 0] * cw) / 8, 1 - (cy + (1 - d.UV[:, 1]) * ch) / 4]; add(n + sd, (d, 'stencil_' + col))
            else: print('stencil misses', n + sd, m.V[i].round(3))
    from ..core import brandlogo as BL
    if not BL.available(): return
    for n, c, up, w, sides in BADGES:
        for sd in sides:
            m = P[n + sd][0][0]; m = m if m.N is not None else m.smooth(35); q = A(c, float) * ([-1, 1, 1] if sd == 'R' else 1); i = np.argmin(((m.V - q) ** 2).sum(1)); d = patch(m, m.V[i], m.N[i], up, w, w / BL.aspect(), .0030)
            if d is not None and np.linalg.norm(m.V[i] - q) < .12: add(n + sd, (d, 'badge'))
            else: print('badge misses', n + sd, m.V[i].round(3))
