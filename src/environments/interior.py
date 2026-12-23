"""Pressurised Mars habitat: galley + reception + inner airlock.   build(scene, t=0., fridge_open=1., door_open=0., light=1., sun=1., view=None, plants=True)
Layout (metres, Y up). The module is a tube along X, floor y=0, ceiling ~2.46.
  FRIDGE    origin = bottom centre of the refrigerator front, body in -Z, faces +Z. Cavity x+-.250, y .16-1.885, z -.56..-.04, thick walls with empty shelf guides, LED column on each side next to the rubber lip. Hinge on the viewer's LEFT (x=-.40); fully open the door
            stands along +Z at x=-.40...-.70, z 0-.76, bins facing +X.
  STAND     (0,0,1.10) astronaut spot, facing -Z. Over-the-shoulder camera: (.46,1.66,2.30) -> (-.04,1.12,-.2) 35 mm. Camera INSIDE the fridge looking at the face: see interior_cam() in scenes/s01_hungry.py.
  GALLEY    wall plane z=0 from x=-3.5 to 1.8: plant rack (-3.45..-2.35), counter with uppers (-2.3..-.46), fridge, pantry lockers (.46..1.16), oven stack (1.18..1.80).
  FAR WALL  z~3.6 (quilted pads, handrails, fold table at x=-1.2).   Aisle grating z 1.35-2.25.
  RECEPTION x 1.9..5.4.  WINDOW centre (3.0,1.42,3.6), 1.25 x .86 clear, looks out along +Z to Mars (WINDOW2: same unit in the galley bay, centre x=.60, opposite the fridge).  Sun direction SUN enters through it (patch on the floor near x 2.1, z 1.1).
  DOOR      inner airlock door: opening .96 x 1.98 in the bulkhead x=5.4, centre (5.4,1.01,1.80), faces -X; slides to +Z behind the bulkhead. Chamber x 5.5-7.2 (visitor stands at (6.2,.0,1.8)).
  Wide hero camera: wide_cam() 18 mm.
light scales the habitat lamps (0 = blackout, .25-.35 = night: the fridge becomes the key light on the face), the fridge lamp follows fridge_open. sun = strength of the shaft through the window. view = (H,W,3) linear picture for the window (default: own rendered plate; mars_view() = the shared colony view), view_at places it.
Use shoot(scene, cam, W, H, spp) (= render in small passes, < 2.5 GB, volpath=False); all glass is thin and passes light. Finish with post.finish(..., k=0, ca=0): the Lanczos lens warp rings black
next to bright LEDs in scene-linear.
build_cut() = the same place for the camera INSIDE the refrigerator (a third of the triangles, static part converted once per process); fridge_parts(open, lamp, cut) = refrigerator alone. Upper compartment = one painted shell (cavity_mat), change its geometry -> raise V."""
import os, glob, functools, numpy as np, cv2
from PIL import Image, ImageDraw
from ..core import geo as g, gltf
from ..core.timeline import rng, smooth, smoother, lerp, mech
from ..rendering import materials as M
from ..rendering.materials import Mat, srgb
from .food import uvf, cached, cmesh, gridm, ss, mixc, to_srgb, worley, v_up
X0, X1, BAY, ZF = -3.6, 5.4, 1.2, 3.6
FRIDGE, STAND, WINDOW, DOOR = (0, 0, 0), (0, 0, 1.1), dict(center=(3.0, 1.42, 3.6), w=1.25, h=.86), dict(center=(5.4, 1.01, 1.8), w=.96, h=1.98); WINDOW2 = dict(WINDOW, center=(.60, 1.42, 3.6))
SHELVES = (.605, .86, 1.09); BINS = ((.27, .125), (.66, .105), (1.05, .105), (1.42, .095), (1.72, .10)); RAIL = (.0065, .010)   # glass shelf heights (the last one is satin and carries the noodles; the guides above it are empty); door bins (y, height); half thickness / half height of a bin's front rail (local z=-.128)
SUN = g.norm(np.array([.30, .47, .83])); V = 'i23'
RIBS = [X0 + BAY * i for i in range(9)][:-1] + [X1]

# ------------------------------------------------------------------ materials
def dirt(color, rough, amt=.22, seed=1, uv=1.4, scr=.25, n=768, **k):
    """Painted/composite surface with grime clouds, rubbed patches, fine scratches."""
    sm, s2, sc = M.micro('smudge', seed=seed), M.micro('smudge', seed=seed + 9), M.micro('scratch', seed=seed); f = lambda a: cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA); sm, s2, sc = f(sm), f(s2), f(sc); d = ss(sm, .50, .78) * .7 + ss(s2, .55, .8) * .4; c = np.asarray(color)[None, None] * (1 - amt * d - .10 * sc * scr * 2)[..., None]; c = c * (1 + .25 * amt * d[..., None] * np.array([.35, .05, -.5])); return Mat(color=to_srgb(c), rough=np.clip(rough + .22 * (sm - .5) + .15 * d - .18 * scr * sc, .05, 1), uv=uv, **k)
def pbr1k(name, uv, rgb, res=1024, **k):
    """Poly Haven set at 1K (memory), re-tinted: keeps the texture's luminance detail, average colour becomes linear rgb."""
    t = M.ph(name); rd = lambda f, fl: cv2.resize(cv2.imread(f, fl), (res, res), interpolation=cv2.INTER_AREA).astype(np.float32) / 255; c = srgb(rd(t['diff'], 1)); c = c.mean(-1, keepdims=True) * .85 + c[..., ::-1] * .15; c = np.clip(c / c.mean((0, 1)) * np.asarray(rgb), 0, .95); return Mat(color=to_srgb(c), rough=rd(t['rough'], 0), normal=rd(t['nor'], 1)[..., ::-1].copy(), uv=uv, **k)
# plain parts share ONE palette material (few BSDF instances = small kernels, little memory): name -> rgb, roughness, metal
PAL = {'strap': ((.050, .052, .058), .85, 0), 'strapy': (srgb('#D9A414'), .8, 0), 'grate': ((.33, .335, .34), .45, 0), 'under': ((.030, .030, .032), .8, 0), 'towel': ((.42, .20, .10), .95, 0), 'scrdim': ((.02, .025, .03), .12, 0), 'steel': ((.56, .55, .53), .28, 1), 'gun': ((.13, .135, .145), .36, 1), 'duct': ((.60, .60, .60), .40, 1), 'rubber': ((.022, .021, .020), .78, 0), 'cblack': ((.020, .020, .022), .5, 0), 'cgrey': ((.24, .245, .25), .5, 0), 'corange': (srgb('#C95A18'), .45, 0), 'cblue': (srgb('#2B5A8C'), .45, 0), 'mug': ((.80, .79, .76), .18, 0), 'linerd': ((.36, .375, .37), .42, 0), 'gasket': ((.36, .37, .38), .6, 0), 'trim': ((.72, .73, .74), .22, 1), 'edge': ((.22, .52, .45), .12, 0), 'soil': ((.035, .024, .017), .95, 0), 'ovenglass': ((.010, .010, .011), .06, 0)}
ALIAS = {'cabd': 'dark', 'fdoor': 'shell2', 'pot': 'shell', 'worktop': 'dark'}
def palmat(): v = list(PAL.values()); return Mat(color=to_srgb(np.array([q[0] for q in v]))[None], rough=np.array([[q[1] for q in v]], np.float32), metal=np.array([[q[2] for q in v]], np.float32), uv=1., coat=.12, coat_gloss=.8)
def pal(k, m): return g.Mesh(m.V, m.F, m.N, np.tile([(list(PAL).index(k) + .5) / len(PAL), .5], (len(m.V), 1)))
def put(scene, k, m):
    """Add mesh m with material name k (palette aware)."""
    k = ALIAS.get(k, k); scene.add(pal(k, m), mat('pal')) if k in PAL else scene.add(m, mat(k))
MATS = {
    'shell': lambda: dirt((.76, .745, .71), .44, .09, 1, coat=.15, coat_gloss=.7), 'shell2': lambda: dirt((.36, .365, .37), .46, .14, 2), 'dark': lambda: dirt((.052, .054, .060), .44, .2, 3, uv=.8), 'cab': lambda: dirt((.80, .79, .765), .27, .045, 4, uv=2.2, coat=.45, coat_gloss=.88), 'yellow': lambda: dirt(srgb('#F2B90C') * .95, .42, .3, 6, uv=.5, coat=.2), 'pad': lambda: pbr1k('leather_white', .45, (.60, .59, .565), sheen=.3), 'pad2': lambda: pbr1k('leather_white', .45, (.105, .118, .140), sheen=.3),
    'floor': lambda: pbr1k('rubber_tiles', 1.1, (.105, .108, .115)), 'alu': lambda: Mat(color=(.52, .52, .53), metal=1., rough=np.clip(.26 + .20 * M.micro('brushed'), 0, 1), aniso=.4, uv=.3), 'pal': palmat, 'liner': lambda: Mat(color=(.76, .78, .79), rough=np.clip(.30 + .12 * M.micro('smudge'), 0, 1), uv=.5, coat=.35, coat_gloss=.85), 'glass': lambda: Mat(raw={'type': 'thindielectric', 'int_ior': 1.5, 'specular_transmittance': {'type': 'rgb', 'value': [.93, .97, .955]}}), 'glassf': lambda: Mat(raw={'type': 'thindielectric', 'int_ior': 1.5, 'specular_reflectance': {'type': 'rgb', 'value': [.35, .36, .37]}, 'specular_transmittance': {'type': 'rgb', 'value': [.93, .97, .955]}}), 'satin': lambda: satin(), 'dew': lambda: Mat(color=(.62, .67, .70), rough=.06, spec=.7, coat=.6), 'clear': lambda: clear_plastic(.10), 'clearf': lambda: clear_plastic(.42),
    'cavity': lambda: cavity_mat(), 'linerc': lambda: Mat(color=(.31, .322, .32), rough=np.clip(.36 + .16 * M.micro('smudge') - .10 * M.micro('scratch'), 0, 1), uv=.5, coat=.2, coat_gloss=.8),
    'frost': lambda: Mat(color=(.40, .43, .445), rough=.6, sheen=.3), 'frostfilm': lambda: frost_film(), 'label': lambda: label_mat(), 'paper': lambda: paper_mat(), 'tape': lambda: Mat(color=(.62, .585, .47), rough=.42, coat=.4), 'led_off': lambda: Mat(color=(.6, .6, .6), rough=.4)}
@functools.lru_cache(None)
def mat(k): return MATS[k]()
def clear_plastic(w): return Mat(raw={'type': 'blendbsdf', 'weight': w, 'a': {'type': 'thindielectric', 'int_ior': 1.5, 'specular_transmittance': {'type': 'rgb', 'value': [.95, .97, .98]}}, 'b': {'type': 'twosided', 'bsdf': {'type': 'principled', 'base_color': {'type': 'rgb', 'value': [.80, .84, .86]}, 'roughness': .28}}})
def satin(w=.74):
    """Etched shelf glass: things standing on it mirror clearly at their foot, everything further away melts. Uneven frost, wiped arcs, dried drops, a few rings and scratches."""
    import mitsuba as mi; n = 1024; y, x = np.mgrid[:n, :n] / n; P = np.c_[x.ravel(), y.ravel(), np.zeros(n * n)]; f = lambda q, o, sd, **k: g.fbm(P, q, o, seed=sd, **k).reshape(n, n); arc = np.hypot(x - .62, y + .35); wipe = ss(np.sin(arc * 70 + 2 * f(5, 3, 8)), .2, 1.) * ss(np.abs(arc - .95), .28, .10); drop = ss(f(46, 2, 9), .52, .60) - .8 * ss(f(46, 2, 9), .60, .70); r = rng('shelf'); ring = np.zeros((n, n))
    for cx, cy, q, a in ((.80, .30, .072, .8), (.755, .36, .070, .45), (.24, .74, .060, .5)): d = np.hypot(x - cx, (y - cy) * .89) + .002 * f(9, 3, 11); ring += a * np.exp(-((d - q) / .0035) ** 2) * ss(f(6, 3, 12), -.45, .25)
    sc = np.zeros((n, n), np.float32)
    for _ in range(46): p = r.uniform(0, n, 2); t = r.normal(np.pi / 2, .35); L = r.exponential(90) + 20; cv2.line(sc, tuple(int(v) for v in p), tuple(int(v) for v in p + L * np.array([np.cos(t), np.sin(t)])), float(r.uniform(.2, .8)), 1, cv2.LINE_AA)
    edge = ss(np.abs(x - .5), .40, .50) + .8 * ss(y, .12, 0); k = w + .10 * f(3.5, 5, 7) + .10 * drop + .12 * edge * (.5 + f(12, 4, 6)) + .2 * ring; T_ = lambda a: {'type': 'bitmap', 'bitmap': mi.Bitmap(np.clip(a, .05, .95).astype(np.float32)[..., None] if np.ndim(a) == 2 else np.clip(a, 0, 1).astype(np.float32)), 'raw': True, 'wrap_mode': 'clamp'}
    col = np.array([.135, .155, .162]) * (1 + .10 * f(4, 4, 21) + .16 * drop - .10 * wipe + .30 * edge * (.4 + f(12, 4, 6)))[..., None]; col = mixc(col, np.array([.25, .215, .165]), np.clip(.55 * ring, 0, 1))
    return Mat(raw={'type': 'blendbsdf', 'weight': T_(k), 'a': {'type': 'thindielectric', 'int_ior': 1.5, 'specular_reflectance': {'type': 'rgb', 'value': [.10, .10, .105]}, 'specular_transmittance': {'type': 'rgb', 'value': [.90, .955, .945]}}, 'b': {'type': 'twosided', 'bsdf': {'type': 'principled', 'base_color': T_(col), 'roughness': T_(.080 + .035 * f(9, 4, 5) + .05 * wipe + .10 * np.clip(ring + drop, 0, 1) - .06 * sc), 'specular': 1.}}}, uv=1.)
# the refrigerator cavity from the shelf upwards: one painted shell. s = arclength from (+x0, CY0) up the wall, across the ceiling and down to (-x0, CY0); d = depth from the front lip
CX, CY0, CY1, CZF, CZB = .250, 1.05, 1.885, -.045, -.56; LEDGES = (1.16, 1.235, 1.31, 1.385, 1.46, 1.535, 1.61, 1.685, 1.76); CS = 2 * (CY1 - CY0) + 2 * CX
def cav(s_, d, off=0.):
    """(arclength, depth, offset into the cavity) -> world points; sharp-cornered twin of the liner."""
    h = CY1 - CY0; s_, d = np.asarray(s_, float), np.asarray(d, float); x = np.clip(CX - (s_ - h), -CX, CX); y = np.where(s_ < h, CY0 + s_, np.where(s_ < h + 2 * CX, CY1, CY1 - (s_ - h - 2 * CX))); nx = np.where(s_ < h, -1., np.where(s_ < h + 2 * CX, 0., 1.)); return np.stack([x + nx * off, y - (nx == 0) * off, np.broadcast_to(CZF - d, x.shape)], -1)
def _corner(s_): h = CY1 - CY0; return np.minimum(np.abs(s_ - h), np.abs(s_ - h - 2 * CX))
def _frost_cover(s_, d, seed=61):
    """0..1 amount of rime: creeps in from the cold rear, sits in the top corners and round the air slots."""
    s_, d = np.broadcast_arrays(np.asarray(s_, float), np.asarray(d, float)); P = cav(s_, d); y = P[..., 1]; Q = P.reshape(-1, 3); f = lambda q, o, sd, **k: g.fbm(Q, q, o, seed=sd, **k).reshape(s_.shape); return ss(.80 * f(11, 3, seed) + .10 * f(70, 3, seed + 3) + .85 * ss(d, .13, .42) * ss(y, 1.22, 1.80) + .75 * np.exp(-_corner(s_) / .030) * ss(d, .05, .30) + .20 * ss(d, .30, .50) - .74, 0, .75)
def cavity_mat(W=3072, H=768):
    """Aged liner paint: grime in the corners, along the lip and under the guides, dried run-down stains, scuffs from sliding shelves, thin rime. Nothing here is lit or baked light."""
    def f():
        s_ = (np.arange(W) + .5) / W * CS; d = (np.arange(H) + .5) / H * (CZF - CZB); S_, D = np.meshgrid(s_, d); P = cav(S_, D); y = P[..., 1]; Q = P.reshape(-1, 3); n = lambda q, o, sd, **k: g.fbm(Q, q, o, seed=sd, **k).reshape(H, W); wall = np.abs(P[..., 0]) > CX - 1e-6; r = rng('cavity'); low, fine = n(5, 4, 1), n(70, 3, 2)
        led = np.min([np.where((y < q - .004), q - .004 - y, 9.) for q in LEDGES], 0); g_ = .50 * np.exp(-_corner(S_) / .018) + .38 * np.exp(-np.abs(D - .003) / .010) + .34 * np.exp(-led / .013) * wall * (D > .08) + .32 * np.exp(-np.clip(y - 1.092, 0, 1) / .013) * wall + .26 * np.exp(-_corner(S_) / .075); g_ = g_ * (.65 + .9 * np.clip(n(18, 4, 3) + .35, 0, 1)) + .14 * ss(low, -.1, .5)
        st = np.zeros((H, W)); tone = np.zeros((H, W))
        for i in range(30):
            sg = i % 2; q = r.choice(LEDGES[1:]) - .006 if i % 3 else r.uniform(1.5, 1.82); d0 = r.uniform(.05, .40) if i % 5 else .066; L = r.uniform(.05, .20); w = r.uniform(.0011, .0034); h = CY1 - CY0; s0 = (q - CY0) if sg else CS - (q - CY0); t = (s0 - S_) if sg else (S_ - s0); k = np.flatnonzero((np.abs(d - d0) < .03)); a, b = k[0], k[-1] + 1; tt = t[a:b]; dz = np.abs(D[a:b] - d0 - .0016 * np.sin(tt * 55 + i) - .0010 * np.sin(tt * 170 + 2 * i)) / (w * (1 + .5 * ss(tt, L * .8, L))); on = ss(tt, 0, .004) * ss(tt, L + .006, L); v = on * (.40 * np.exp(-((dz - 1) / .30) ** 2) + .55 * ss(dz, 1.15, .5) * (.7 + .5 * fine[a:b])) * (.5 + .5 * ss(tt, 0, L)); st[a:b] = np.maximum(st[a:b], v * r.uniform(.45, 1.)); tone[a:b] = np.where(v > .05, i % 3 == 0, tone[a:b])
        for i in range(9):          # splashes that dried on the walls
            s0, d0, R0 = r.uniform(.02, .16) if i < 5 else r.uniform(.2, CS - .2), r.uniform(.05, .44), r.uniform(.004, .013); s0 = CS - s0 if i % 2 else s0; q = np.hypot(S_ - s0, D - d0) * (1 + .7 * n(75, 4, 30 + i)); st = np.maximum(st, .42 * np.exp(-((q - R0) / (.16 * R0 + .0005)) ** 2) + .26 * ss(q, R0 * 1.02, R0 * .9))
        sc = cv2.resize(M.micro('scratch', seed=5), (W, H), interpolation=cv2.INTER_AREA); sc = sc * ss(n(9, 3, 9), .0, .4); fr = _frost_cover(S_, D); ic = n(150, 4, 12, ridged=True); rime = np.clip(fr * (.55 + .55 * ic) + .12 * ss(fr, .25, .50) * ss(n(230, 2, 13), .05, .35), 0, 1)
        c = np.array([.31, .322, .32]) * (1 + .05 * low + .03 * fine)[..., None]; c = mixc(c, np.array([.32, .305, .255]), .35 * ss(n(3.2, 3, 4), -.1, .5)); c = c * (1 - g_[..., None] * np.array([.80, .90, 1.05])); c = mixc(c, c * np.array([.72, .56, .36]), np.clip(st * (.95 + .9 * tone), 0, 1)); c = mixc(c, np.array([.27, .28, .28]), .40 * sc); c = mixc(c, np.array([.42, .455, .47]), .70 * rime)
        return dict(c=to_srgb(c).astype(np.float32), r=np.clip(.34 + .10 * (M_ := cv2.resize(M.micro('smudge', seed=3), (W, H))) + .22 * np.clip(g_, 0, 1) + .12 * st - .10 * sc + .30 * rime, .08, .95).astype(np.float32))
    d = cached(('cavity', 13, W, H), f); return Mat(color=np.asarray(d['c'], np.float32), rough=np.asarray(d['r'], np.float32), uv=1., clamp=True, coat=.15, coat_gloss=.8)
def frost_film():
    n = 512; y, x = np.mgrid[:n, :n] / n; P = np.c_[x.ravel(), y.ravel(), np.zeros(n * n)]; a = g.fbm(P, 9, 6, seed=3, ridged=True).reshape(n, n); b = g.fbm(P, 60, 4, seed=4).reshape(n, n); return Mat(color=(.92, .95, .98), rough=.6, flat=1., alpha=np.clip(ss(1 - y, .52, 1.) * (ss(a, .35, .95) * .55 + .5 * ss(b, -.1, .5)) * .62, 0, .8).astype(np.float32), uv=1.)
@functools.lru_cache(None)
def glow(rgb): return Mat(color=(.75, .75, .75), rough=.5, emit=tuple(rgb))

# ------------------------------------------------------------------ labels and screens
FNT = os.path.join(os.path.dirname(__file__), '../../assets/fonts/IBMPlexSansArabic-%s.ttf')
def _spec():
    s = {'galley': ('sign', '02', 'المطبخ', 'GALLEY', 420, 130), 'airlock': ('sign', 'A1', 'غرفة معادلة الضغط', 'AIRLOCK', 620, 130), 'recep': ('sign', '03', 'الاستقبال', 'RECEPTION', 470, 130), 'press': ('warn', 'تنبيه: باب ضغط', 'CAUTION  PRESSURE DOOR', '', 420, 110), 'hand': ('warn', 'أبقِ الممر خالياً', 'KEEP CLEAR', '', 300, 90), 'stripe': ('stripe', '', '', '', 620, 40), 'd1': ('data', 'HAB-03 / ECLSS', 'أكسجين  O2', '21.0 kPa', 150, 90), 'd2': ('data', 'PWR-B2 / 120 V', 'طاقة', 'DO NOT OPEN', 150, 90), 'd3': ('data', 'H2O / POTABLE', 'مياه شرب', 'LINE 4', 150, 90), 'arrow': ('arrow', '', '', '', 160, 60), 'plant': ('sign', '01', 'الزراعة', 'GROWTH', 420, 130)}
    for i, (a, e) in enumerate((('غذاء', 'FOOD'), ('مياه', 'WATER'), ('أدوات', 'TOOLS'), ('أدوية', 'MEDICAL'), ('ملابس', 'CREW'), ('نظافة', 'HYGIENE'), ('قطع غيار', 'SPARES'), ('غذاء', 'FOOD'), ('نفايات', 'WASTE'), ('حبوب', 'GRAIN'), ('طوارئ', 'EMERGENCY'), ('عينات', 'SAMPLES'))): s[f'L{i}'] = ('tag', f'L-{i + 11:02d}', a, e, 190, 52)
    return s
@functools.lru_cache(None)
def atlas():
    """(rgba image 2048^2, {key: (u0,v0,u1,v1,w_m,h_m)})"""
    from .phone import ar; from PIL import ImageFont; n = 2048; S = dict(sign=1.25, warn=1.8, stripe=1.5, tag=2.9, data=2.5, arrow=1.2); im = Image.new('RGBA', (n, n), (0, 0, 0, 0)); d = ImageDraw.Draw(im); reg = {}; x = y = rowh = 0; fo = lambda px, w='SemiBold': ImageFont.truetype(FNT % w, int(px), layout_engine=ImageFont.Layout.BASIC); ink = (28, 29, 32, 255); yl = (242, 188, 14, 255)
    for k, (st, a, b, c, wmm, hmm) in sorted(_spec().items(), key=lambda q: -q[1][5] * S[q[1][0]]):
        w, h = int(wmm * S[st]), int(hmm * S[st])
        if x + w + 8 > n: x = 0; y += rowh + 8; rowh = 0
        rowh = max(rowh, h); assert y + h <= n, 'label atlas full'; X, Y_ = x + 2, y + 2; R = X + w - 4; B = Y_ + h - 4; my = (Y_ + B) / 2
        if st == 'sign': d.rounded_rectangle((X, Y_, R, B), 14, fill=(236, 234, 228, 255)); d.rounded_rectangle((X, Y_, X + h * .95, B), 14, fill=yl); d.text((X + h * .475, my), a, font=fo(h * .62, 'Bold'), fill=ink, anchor='mm'); d.text((X + h * 1.12, my - h * .20), c, font=fo(h * .36, 'Bold'), fill=ink, anchor='lm'); d.text((X + h * 1.12, my + h * .22), ar(b), font=fo(h * .34), fill=ink, anchor='lm')
        elif st == 'warn': d.rounded_rectangle((X, Y_, R, B), 12, fill=yl); d.rounded_rectangle((X + 7, Y_ + 7, R - 7, B - 7), 8, outline=ink, width=4); d.polygon([(X + h * .55, Y_ + h * .20), (X + h * .20, B - h * .20), (X + h * .90, B - h * .20)], fill=ink); d.text((X + h * .55, my + h * .08), '!', font=fo(h * .40, 'Bold'), fill=yl, anchor='mm'); d.text((R - h * .22, my - h * .18), ar(a), font=fo(h * .30, 'Bold'), fill=ink, anchor='rm'); d.text((R - h * .22, my + h * .20), b, font=fo(h * .20), fill=ink, anchor='rm')
        elif st == 'stripe': d.rectangle((X, Y_, R, B), fill=yl); [d.polygon([(q, B), (q + h, Y_), (q + h * 1.7, Y_), (q + h * .7, B)], fill=ink) for q in range(X - h, R - h, int(h * 1.45))]
        elif st == 'tag': d.rounded_rectangle((X, Y_, R, B), 8, fill=(236, 234, 228, 255)); d.rectangle((X, Y_, X + h * .28, B), fill=yl); d.text((X + h * .45, my), a, font=fo(h * .46, 'Bold'), fill=ink, anchor='lm'); d.text((R - 10, my - h * .20), ar(b), font=fo(h * .36, 'Bold'), fill=ink, anchor='rm'); d.text((R - 10, my + h * .24), c, font=fo(h * .24), fill=(90, 92, 98, 255), anchor='rm')
        elif st == 'arrow': d.rounded_rectangle((X, Y_, R, B), 6, fill=(236, 234, 228, 255)); d.rectangle((X, my - h * .12, R - h * .5, my + h * .12), fill=ink); d.polygon([(R, my), (R - h * .7, Y_), (R - h * .7, B)], fill=ink)
        else:
            r = np.random.default_rng(len(k) + ord(k[1])); d.rounded_rectangle((X, Y_, R, B), 8, fill=(232, 231, 226, 255), outline=(120, 122, 126, 255), width=2); d.text((X + 14, Y_ + h * .16), a, font=fo(h * .15, 'Bold'), fill=ink, anchor='lm'); d.text((R - 14, Y_ + h * .40), ar(b), font=fo(h * .19, 'Bold'), fill=ink, anchor='rm'); d.text((R - 14, Y_ + h * .62), c, font=fo(h * .13), fill=ink, anchor='rm'); q = h * .46 / 13; ox, oy = X + 14, Y_ + h * .32; [d.rectangle((ox + i * q, oy + j * q, ox + (i + 1) * q - 1, oy + (j + 1) * q - 1), fill=ink) for i in range(13) for j in range(13) if r.uniform() < .5]; px = X + 14
            while px < R - 16: bw = r.integers(1, 5); d.rectangle((px, B - h * .14, px + bw, B - 8), fill=ink); px += bw + r.integers(2, 5)
        reg[k] = (x / n, 1 - (y + h) / n, (x + w) / n, 1 - y / n, wmm / 1000, hmm / 1000); x += w + 8
    a = np.asarray(im, np.float32) / 255; wr = cv2.resize(M.micro('scratch', seed=5), (n, n)); sm = cv2.resize(M.micro('smudge', seed=6), (n, n)); a[..., 3] *= 1 - .7 * ss(wr, .35, .8) * ss(sm, .45, .6); a[..., :3] *= (1 - .22 * ss(sm, .5, .8))[..., None]; return a, reg
def label_mat(): a, _ = atlas(); return Mat(color=a[..., :3], alpha=a[..., 3], rough=.5, uv=1., clamp=True)
def quad(p, n, up, w, h, uv=(0, 0, 1, 1)):
    n = g.norm(np.asarray(n, float)); x = g.norm(np.cross(np.asarray(up, float), n)); y = np.cross(n, x); p = np.asarray(p, float); c = [p + x * a * w / 2 + y * b * h / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; u0, v0, u1, v1 = uv; return uvf(g.Mesh(c, [[0, 1, 2], [0, 2, 3]], [n] * 4, [[u0, v0], [u1, v0], [u1, v1], [u0, v1]]))
def lab(k, p, n=(0, 0, 1), up=(0, 1, 0), s=1.): u0, v0, u1, v1, w, h = atlas()[1][k]; return quad(p, n, up, w * s, h * s, (u0, v0, u1, v1))
PAPER = {'list': (0, 0, .5, .7, .148, .210), 'plan': (.5, 0, 1, .36, .210, .148), 'photo': (.5, .36, .86, .62, .102, .076), 'yel': (.5, .62, .75, .87, .076, .076), 'yel2': (.75, .62, 1, .87, .076, .076), 'card': (0, .7, .36, .95, .105, .074), 'tick': (.86, .36, 1, .62, .040, .076)}   # u0 v0 u1 v1 (top-left origin), metres
@functools.lru_cache(None)
def paper_img():
    """Hand-made office paper: scribbled lines that cannot be read, a check list, a route sketch, a dune snapshot, sticky notes. Row 0 = top."""
    n = 1024; r = np.random.default_rng(12); im = Image.new('RGB', (n, n), (228, 225, 214)); d = ImageDraw.Draw(im); ink = [(38, 52, 104), (34, 34, 38), (150, 40, 34)]
    def scrib(x0, x1, y, a, col, w=2, q=5.):
        x = x0
        while x < x1 - 8:
            L = min(r.uniform(16, 62), x1 - x); k = max(5, int(L / 2.2)); u = np.linspace(0, 1, k); f = np.cumsum(r.normal(size=k)) * .5; yy = y + a * np.sin(u * L / q + f) * (.55 + .45 * np.sin(u * 7 + r.uniform(0, 6))) - (a * 1.1 * (r.random(k) < .10)); d.line([(x + L * p_, float(v)) for p_, v in zip(u, yy)], fill=col, width=w, joint='curve'); x += L + r.uniform(8, 15)
    box_ = lambda k: [int(v * n) for v in PAPER[k][:4]]
    x0, y0, x1, y1 = box_('list'); d.rectangle((x0, y0, x1, y1), fill=(232, 230, 220)); [d.line((x0, y, x1, y), fill=(186, 200, 214), width=1) for y in range(y0 + 96, y1, 38)]; d.line((x0 + 62, y0, x0 + 62, y1), fill=(222, 150, 146), width=2); scrib(x0 + 80, x1 - 150, y0 + 58, 11, ink[1], 4, 8)
    for i, y in enumerate(range(y0 + 124, y1 - 40, 38)):
        d.rectangle((x0 + 26, y - 16, x0 + 46, y + 4), outline=ink[1], width=2); scrib(x0 + 78, x0 + 78 + r.uniform(180, 380), y - 6, 7, ink[0], 2)
        if i % 5 != 3: d.line([(x0 + 27, y - 8), (x0 + 35, y + 2), (x0 + 54, y - 24)], fill=ink[2], width=4)
        if i in (2, 5, 6, 9): d.line((x0 + 74, y - 6, x0 + 380, y - 9 + r.uniform(-3, 3)), fill=ink[1], width=3)
    x0, y0, x1, y1 = box_('plan'); d.rectangle((x0, y0, x1, y1), fill=(214, 222, 224)); [d.line((x, y0, x, y1), fill=(176, 194, 204), width=1) for x in range(x0, x1, 26)]; [d.line((x0, y, x1, y), fill=(176, 194, 204), width=1) for y in range(y0, y1, 26)]
    for k in range(5): a = np.linspace(0, 2 * np.pi, 40); R_ = 34 + 26 * k; d.line([(x0 + 190 + R_ * 1.25 * np.cos(q) + 10 * np.sin(3 * q + k), y0 + 190 + R_ * .95 * np.sin(q) + 8 * np.cos(2 * q)) for q in a], fill=(120, 96, 80), width=2)
    d.line([(x0 + 60, y1 - 60), (x0 + 150, y0 + 220), (x0 + 260, y0 + 200), (x1 - 80, y0 + 70)], fill=ink[2], width=5); [d.ellipse((a - 11, b - 11, a + 11, b + 11), outline=ink[2], width=4) for a, b in ((x0 + 60, y1 - 60), (x1 - 80, y0 + 70))]; scrib(x0 + 330, x1 - 20, y1 - 52, 8, ink[0], 2)
    x0, y0, x1, y1 = box_('photo'); W_, H_ = x1 - x0, y1 - y0; yy = np.linspace(0, 1, H_)[:, None, None]; sky = np.array([250, 190, 120]) * (1 - yy) * .0 + np.array([96, 142, 188]) * (1 - yy) + np.array([246, 196, 140]) * yy; xx = np.linspace(0, 1, W_); dn = .56 + .10 * np.sin(xx * 5 + .6) + .03 * np.sin(xx * 13); dn2 = .70 + .12 * np.sin(xx * 3.2 + 2.6); Y_ = np.linspace(0, 1, H_)[:, None]; ph_ = np.where((Y_ > dn)[..., None], np.array([206, 142, 86]) * (.75 + .25 * np.sin(xx * 22)[None, :, None] * .2 + .2), sky); ph_ = np.where((Y_ > dn2)[..., None], np.array([150, 90, 52]), ph_); im.paste(Image.fromarray(np.clip(ph_, 0, 255).astype(np.uint8)), (x0, y0)); d.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(240, 238, 232), width=14)
    for k, c in (('yel', (240, 206, 84)), ('yel2', (236, 150, 92))): x0, y0, x1, y1 = box_(k); d.rectangle((x0, y0, x1, y1), fill=c); [scrib(x0 + 26, x1 - r.uniform(30, 110), y, 10, ink[1], 4, 7) for y in range(y0 + 56, y1 - 40, 48)]
    x0, y0, x1, y1 = box_('card'); d.rectangle((x0, y0, x1, y1), fill=(238, 236, 230)); d.rectangle((x0, y0, x1, y0 + 42), fill=(52, 60, 74)); [scrib(x0 + 24, x1 - r.uniform(40, 160), y, 7, ink[1], 2) for y in range(y0 + 84, y1 - 20, 36)]
    x0, y0, x1, y1 = box_('tick'); d.rectangle((x0, y0, x1, y1), fill=(206, 226, 208)); [scrib(x0 + 14, x1 - 20, y, 6, ink[0], 2) for y in range(y0 + 34, y1 - 14, 34)]
    a = np.asarray(im, np.float32) / 255; sm = cv2.resize(M.micro('smudge', seed=15), (n, n)); return a * (1 - .16 * ss(sm, .48, .8))[..., None] * np.array([1, .985, .95])
def paper_mat(): return Mat(color=paper_img().astype(np.float32), rough=.82, uv=1., clamp=True)
def note(k, p, n=(0, 0, 1), up=(0, 1, 0), s=1., roll=0., curl=.010, seed=0):
    """Sheet of PAPER hanging on a wall point p (centre) with outward normal n: lifted, curled lower edge; returns (paper mesh, [tape meshes])."""
    u0, v0, u1, v1, w, h = PAPER[k]; w, h = w * s, h * s; n = g.norm(np.asarray(n, float)); up = np.asarray(up, float); x = g.norm(np.cross(up, n)); x = g.R(n, roll)[:3, :3] @ x; y = np.cross(n, x); p = np.asarray(p, float); U, W_ = np.meshgrid(np.linspace(0, 1, 15), np.linspace(0, 1, 15), indexing='ij'); q = 1 - W_; lift = .0012 + curl * (q ** 2.2) * (1 + .8 * np.sin(U * 3 + seed)) + .0016 * np.sin(U * 9 + seed * 2 + q * 5) * q; P = p + (U - .5)[..., None] * w * x + (W_ - .5)[..., None] * h * y + lift[..., None] * n
    m = gridm(P); m.UV = np.c_[(u0 + (u1 - u0) * U).ravel(), (1 - (v0 + (v1 - v0) * q)).ravel()]; m = m if (m.N @ n).mean() > 0 else g.Mesh(m.V, m.F[:, ::-1], -m.N, m.UV); T_ = np.eye(4); T_[:3, 0], T_[:3, 1], T_[:3, 2] = x, y, n; tp = [g.box(.052, .017, .0007, .0003, 1).rot('z', a).tf(T_).move(*(p + x * dx * w + y * h * .485 + n * .0021)) for dx, a in ((-.30, 5 + 9 * np.sin(seed)), (.30, -7 + 8 * np.cos(seed * 2)))]; return uvf(m), tp
@functools.lru_cache(None)
def screens():
    """Atlas with three quiet UI pages: 0 habitat status, 1 galley/food stock, 2 airlock."""
    from .phone import ar; from PIL import ImageFont; W, H = 1536, 512; im = Image.new('RGB', (W, H), (5, 9, 13)); d = ImageDraw.Draw(im); fo = lambda px, w='Medium': ImageFont.truetype(FNT % w, int(px), layout_engine=ImageFont.Layout.BASIC); cy, am, wh, dimc, rd = (92, 196, 214), (244, 190, 40), (206, 216, 222), (52, 78, 92), (232, 74, 50); r = np.random.default_rng(4)
    def head(x, a, e, q=24): d.rectangle((x + 16, 18, x + 24 + (q > 30) * 4, 62), fill=am); d.text((x + 38 + (q > 30) * 6, 40), e, font=fo(q, 'Bold'), fill=wh, anchor='lm'); d.text((x + 494, 40), ar(a), font=fo(q + 2, 'SemiBold'), fill=wh, anchor='rm'); d.line((x + 16, 78, x + 496, 78), fill=dimc, width=2)
    head(0, 'المحطة', 'HABITAT 03', 48)
    for i, (a, v, k) in enumerate((('O2', '20.9%', .8), ('CO2', '412', .3), ('TEMP', '21.5°', .55))): y = 126 + i * 68; d.text((20, y), a, font=fo(46, 'SemiBold'), fill=cy, anchor='lm'); d.rounded_rectangle((160, y - 9, 330, y + 9), 9, fill=(18, 32, 40)); d.rounded_rectangle((160, y - 9, 160 + 170 * k, y + 9), 9, fill=cy); d.text((494, y), v, font=fo(48, 'SemiBold'), fill=wh, anchor='rm')
    P = np.cumsum(r.normal(size=95)) * 4; P -= P.mean(); d.rounded_rectangle((16, 318, 496, 494), 10, outline=dimc, width=2); [d.line((16, 318 + 44 * i, 496, 318 + 44 * i), fill=(16, 28, 36), width=1) for i in range(1, 4)]; d.line([(20 + i * 5, 406 + float(np.clip(v, -70, 70))) for i, v in enumerate(P)], fill=am, width=6)
    x = 512; head(x, 'مخزون الطعام', 'GALLEY 02'); d.arc((x + 150, 110, x + 362, 322), -90, 270, fill=(30, 40, 46), width=20); d.arc((x + 150, 110, x + 362, 322), -90, -80, fill=rd, width=20); d.text((x + 256, 204), '0%', font=fo(62, 'Bold'), fill=rd, anchor='mm'); d.text((x + 256, 258), ar('فارغ'), font=fo(30, 'SemiBold'), fill=wh, anchor='mm')
    for i, (a, v) in enumerate((('الثلاجة', '0'), ('المخزن الجاف', '0'), ('المياه', '64%'))): y = 366 + i * 46; d.text((x + 494, y), ar(a), font=fo(26), fill=cy, anchor='rm'); d.text((x + 20, y), v, font=fo(26, 'Bold'), fill=wh if i == 2 else rd, anchor='lm'); d.line((x + 16, y + 23, x + 496, y + 23), fill=(20, 34, 42))
    x = 1024; head(x, 'البوابة الداخلية', 'AIRLOCK A1'); d.rounded_rectangle((x + 176, 108, x + 336, 368), 40, outline=cy, width=6); d.rounded_rectangle((x + 196, 128, x + 316, 348), 28, outline=dimc, width=3); d.ellipse((x + 232, 160, x + 280, 208), outline=cy, width=4); d.text((x + 256, 408), ar('الضغط متعادل'), font=fo(32, 'SemiBold'), fill=(110, 214, 130), anchor='mm'); d.text((x + 256, 460), '101.3 kPa', font=fo(28), fill=wh, anchor='mm'); a = np.asarray(im, np.float32) / 255; return a
@functools.lru_cache(None)
def screen_mat(light=1.):
    import mitsuba as mi; b = (srgb(screens()) * 3.2 * max(light, .4)).astype(np.float32); return Mat(color=(.006, .007, .008), rough=.08, coat=1., spec=.5, uv=1., emit={'type': 'bitmap', 'bitmap': mi.Bitmap(b), 'raw': True, 'wrap_mode': 'clamp'})

# ------------------------------------------------------------------ shell geometry
@functools.lru_cache(None)
def section():
    """Inner skin outline from the top of the galley cabinets over the ceiling to the far floor edge: s, (z,y), inward normal."""
    K = np.array([(-.02, 2.07), (.02, 2.19), (.14, 2.33), (.46, 2.425), (1.1, 2.468), (1.8, 2.475), (2.5, 2.455), (3.08, 2.37), (3.43, 2.17), (3.575, 1.82), (3.60, 1.35), (3.56, .75), (3.46, .2), (3.42, 0)]); P = g.catmull(np.c_[K, 0 * K[:, :1]], 1600)[:, :2]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = g.norm(np.gradient(P, axis=0)); n = np.c_[t[:, 1], -t[:, 0]]; n *= np.sign(((np.array([1.8, 1.2]) - P) * n).sum(1))[:, None]; return s, P, n
def at(s, off=0.):
    S, P, N = section(); s = np.asarray(s, float); f = lambda a: np.stack([np.interp(s, S, a[:, 0]), np.interp(s, S, a[:, 1])], -1); p, n = f(P), g.norm(f(N)); return p + n * np.asarray(off)[..., None], n
def s_at(y): S, P, _ = section(); i = np.flatnonzero(P[:, 0] > 3.0); return float(np.interp(-y, -P[i, 1], S[i]))       # arclength on the far wall at height y
SL = lambda: float(section()[0][-1])
def egrid(a, b, bev, n): q = bev * (1 - np.cos(np.linspace(0, np.pi / 2, 5))); return np.r_[a + q[:-1], np.linspace(a + bev, b - bev, n), (b - q[::-1])[1:]]
def panel(x0, x1, s0, s1, h=.018, bev=.007, nx=2, ns=None, fn=None, off=0., corner=.03):
    """Curved slab lying on the skin with rolled edges and rounded corners; fn(x,s,d) adds relief (d = distance to the rim)."""
    ns = ns or max(3, int((s1 - s0) / .05)); x, s = egrid(x0, x1, bev, max(nx, 2)), egrid(s0, s1, bev, ns); X, S = np.meshgrid(x, s, indexing='ij'); d = np.minimum(np.minimum(X - x0, x1 - X), np.minimum(S - s0, s1 - S)); q = np.sqrt(np.clip(1 - (1 - np.clip(d / bev, 0, 1)) ** 2, 0, 1)); H = off - .004 + (h + .004) * q
    if fn is not None: H = H + fn(X, S, d) * q
    p, _ = at(S, H); m = gridm(np.stack([X, p[..., 1], p[..., 0]], -1)); m.UV = None; c = np.array([(x0 + x1) / 2, 1.2, 1.8]); return m if ((c - m.V) * m.N).sum(1).mean() > 0 else g.Mesh(m.V, m.F[:, ::-1], -m.N)
def quilt(d0=.115, amp=.024):
    def f(X, S, d): a, b = (X + S) / d0, (X - S) / d0; sa, sb = np.abs(np.sin(np.pi * a)), np.abs(np.sin(np.pi * b)); pil = (sa * sb) ** .42; e = ss(d, .012, .05); Q = np.stack([X, S, 0 * X], -1).reshape(-1, 3); w = g.fbm(Q * [1, 1, 1], 26, 3, seed=7).reshape(X.shape); w2 = g.fbm(Q, 9, 2, seed=8).reshape(X.shape); return e * (amp * pil * (1 + .25 * w2) + .0040 * w * (1 - pil * .6)) + (1 - e) * .004 * ss(d, 0, .010)
    return f
def sweep_section(x, prof, s0=0., s1=None, n=150):
    """Sweep a closed (x, inward offset) profile along the skin outline at station x."""
    s = np.linspace(s0, s1 or SL(), n); secs = []
    for a, b in prof: p, _ = at(s, np.full(n, b)); secs.append(np.stack([np.full(n, x + a), p[:, 1], p[:, 0]], -1))
    return g.loft(np.stack(secs, 1))
def rprof(w, h, r, base=-.02): q = g.rrect(w, h - base, r, 4); return np.c_[q[:, 0], q[:, 1] + (h + base) / 2]
def cbolts(pts, nrm, r=.0055):
    b = g.join([g.cyl(r, .0032, .0008, 14, seg=2).move(y=.0016), g.cyl(r * .42, .0036, n=6).move(y=.0017)]).smooth(35); return g.join([b.tf(_o(p, n)) for p, n in zip(pts, nrm)])
def _o(p, n): F_ = g.frame(n, (.1, .2, .97)) @ g.R('x', 90); F_[:3, 3] = p; return F_
def box(x0, x1, y0, y1, z0, z1, b=.004, seg=2): return g.box(abs(x1 - x0), abs(y1 - y0), abs(z1 - z0), b, seg).move((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
class Bag(dict):
    def a(s, k, *m): s.setdefault(k, []).extend(x if x.N is not None else x.smooth(32) for x in m if x is not None and len(x.F)); return s
def handrail(p0, p1, n, r=.0145, st=.052):
    p0, p1, n = (np.asarray(v, float) for v in (p0, p1, n)); d = g.norm(p1 - p0); q = n * st; bend = .03; path = g.catmull([p0, p0 + q * .7, p0 + q + d * bend, p1 + q - d * bend, p1 + q * .7, p1], 60); foot = [g.cyl(.027, .008, .002, 24).tf(_o(p + n * .003, n)) for p in (p0, p1)]; return g.tube(path, r, 14), g.join(foot)
def latch(p, n=(0, 0, 1), up=(0, 1, 0)):
    M_ = g.frame(n, up); M_[:3, 3] = p; a = g.join([g.cyl(.019, .006, .0015, 28, 'z').move(z=.003), g.box(.012, .032, .008, .0025, 2).move(z=.009)]); return a.tf(M_)
def locker(B, x0, x1, y0, y1, z=0., tag=None, col='cab', lat='gun', strap=False):
    """Bevelled locker door with raised field, quarter-turn latches, pull loop and tag; front face at z."""
    gp = .0035; B.a(col, box(x0 + gp, x1 - gp, y0 + gp, y1 - gp, z - .022, z, .006, 3)); m = min(.032, .16 * min(x1 - x0, y1 - y0)); B.a(col, box(x0 + m, x1 - m, y0 + m, y1 - m, z - .004, z + .0045, .004, 2)); w, h = x1 - x0, y1 - y0; zz = z + .0045
    for y in ((y0 + y1) / 2,) if h < .34 else (y0 + .28 * h, y0 + .72 * h): B.a(lat, latch((x1 - m - .034, y, zz)))
    if strap: c = (x0 + x1) / 2; P = g.catmull([(c - .055, y0 + m + .035, zz), (c - .045, y0 + m + .032, zz + .014), (c, y0 + m + .026, zz + .026), (c + .045, y0 + m + .032, zz + .014), (c + .055, y0 + m + .035, zz)], 30); B.a('strap', g.tube(P, 1., profile=[(.011, .0009), (-.011, .0009), (-.011, -.0009), (.011, -.0009)], up=(0, 1, 0)), g.box(.022, .024, .003, .001).move(c - .058, y0 + m + .035, zz + .001), g.box(.022, .024, .003, .001).move(c + .058, y0 + m + .035, zz + .001))
    if tag: B.a('label', lab(tag, (x0 + m + .10 * min(1, w / .5) + .012, y1 - m - .038, zz + .0006), s=min(1, w / .52)))
    B.a('gun', cbolts([(x, y, zz) for x in (x0 + m + .012, x1 - m - .012) for y in (y0 + m + .012, y1 - m - .012)], [(0, 0, 1)] * 4, .0042))
def shell(B):
    S = SL(); sm = s_at; wc = sorted(q['center'][0] for q in (WINDOW, WINDOW2)); e_ = [X0, *[c + q for c in wc for q in (-.60, .60)], X1]; B.a('dark', *[panel(e_[k] - .01 * (k > 0) * (1 - k % 2), e_[k + 1] + .01 * (k < 4) * (1 - k % 2), 0, sm(2.09) if k % 2 else S, h=.0, bev=.004, nx=3, ns=70, off=-.020) for k in range(5)])
    for i in range(len(RIBS)):
        x = RIBS[i]; e = 0 if 0 < i < len(RIBS) - 1 else (.045 if i == 0 else -.045); B.a('shell2', sweep_section(x + e, rprof(.100, .052, .010))); B.a('shell', sweep_section(x + e, rprof(.046, .064, .006))); s = np.arange(.12, S, .17); p, n = at(s, np.full(len(s), .0525))
        for sx in (-.036, .036): B.a('gun', cbolts([(x + e + sx, q[1], q[0]) for q in p], [(0, a[1], a[0]) for a in n], .0050))
    s1, s2, s3, s4 = sm(2.02), sm(1.42), sm(.86), sm(.42); r = rng('shell')
    for i in range(len(RIBS) - 1):
        a, b = RIBS[i] + .056, RIBS[i + 1] - .056; win = min(abs((a + b) / 2 - q_) for q_ in wc) < .3; q = quilt(); c = (a + b) / 2
        B.a('shell', panel(a, b, .015, .605), panel(a, b, 3.030, s1 - .02)); cq = quilt(.095, .015)
        if i % 2: B.a('shell', panel(a, b, .617, 1.52), panel(a, c - .005, 2.10, 3.018), panel(c + .005, b, 2.10, 3.018)); pc_, nc_ = at(2.62, .0205); B.a('gun', *[latch((c + q, pc_[1], pc_[0]), (0, nc_[1], nc_[0]), (0, 0, 1)) for q in (-.05, .05)]); B.a('strap', *[g.tube(g.catmull([(c + q * 2 + e_, at(2.36, h_)[0][1], at(2.36, h_)[0][0]) for e_, h_ in ((-.07, .019), (-.06, .032), (0, .046), (.06, .032), (.07, .019))], 24), 1., profile=[(.011, .001), (-.011, .001), (-.011, -.001), (.011, -.001)], up=(0, 0, 1)) for q in (-.14, .14)])
        else: B.a('shell', panel(a, c - .005, .617, 1.52), panel(c + .005, b, .617, 1.52)); B.a('pad', panel(a, b, 2.10, 3.018, .008, .014, 110, 86, cq))
        B.a('dark', panel(a, b, 1.545, 2.075, h=.004))
        B.a('shell2', panel(a + .02, b - .02, 1.56, 1.66, h=.030), panel(a + .02, b - .02, 1.96, 2.06, h=.030)); p, n = at(np.array([1.10, 2.56]), np.array([.0185, .0185]))
        for k in range(2): B.a('gun', cbolts([(u, p[k][1] + dy, p[k][0] + dz) for u in (a + .04, b - .04) for dz, dy in ((-.38, 0), (.38, 0))], [(0, -1, 0)] * 4, .0045))
        for u in np.linspace(a + .16, b - .16, 14):                                # return-air slots in the ceiling panel
            if i % 2: pz, _ = at(2.30, .019); B.a('dark', box(u - .010, u + .010, pz[1] - .002, pz[1] + .002, pz[0] - .075, pz[0] + .075, .0008, 1))
        if win: continue
        kind = i % 3
        if kind == 1: B.a('pad', panel(a, b, s1, s2, .012, .014, 110, 66, quilt()), panel(a, b, s2 + .016, s3, .012, .014, 110, 64, quilt()))
        elif kind == 0: B.a('pad', panel(a, b, s1, s2, .012, .014, 110, 66, quilt())); B.a('shell', panel(a, b, s2 + .016, s3, .020))
        else: B.a('shell', panel(a, b, s1, s2, .020)); B.a('pad2', panel(a, b, s2 + .016, s3, .012, .014, 110, 64, quilt()))
        B.a('shell', panel(a, b, s3 + .016, s4, .020)); B.a('shell2', panel(a, b, s4 + .014, S - .01, .012)); pr, nr = at((s2 + s2 + .016) / 2, .012); rl, ft = handrail((a + .10, pr[1], pr[0]), (b - .10, pr[1], pr[0]), (0, nr[1], nr[0]), st=.075); B.a('yellow', rl); B.a('gun', ft)
        pn, nn = at(s3 + .20, .0208); B.a('gun', *[latch((x, pn[1], pn[0]), (0, nn[1], nn[0])) for x in (a + .07, b - .07)]); B.a('label', lab(('d1', 'd2', 'd3')[i % 3], (a + .24, pn[1], pn[0]), (0, nn[1], nn[0]))); pt, nt = at(s1 + .10, .0208) if kind == 2 else at(s3 + .10, .0208); B.a('label', lab('arrow', (b - .26, pt[1], pt[0]), (0, nt[1], nt[0])))
def window_unit(B, win=None, sign=True):
    win = win or WINDOW; cx, cy, _ = win['center']; w, h = win['w'], win['h']; a, b = cx - .6 + .056 + 0, cx + .6 - .056; z = 3.585; hole = g.rrect(w - .17, h, .16, 12); zt = .05
    out = np.array([(a - cx, -.80), (b - cx, -.80), (b - cx, .66), (a - cx, .66)]); hw = (b - a) / 2 - .055; hole = g.rrect(2 * hw, h, .15, 12); pl = g.diff(g.box(b - a, 1.46, .05, .008).move(0, -.07, 0), g.extrude(hole, .3)).smooth(30); B.a('shell', pl.move(cx, cy, z)); rings = []
    for sc, dz, dep, bv in ((.075, -.040, .050, .012), (.030, -.066, .020, .006)): o = g.rrect(2 * hw + 2 * sc, h + 2 * sc, .15 + sc, 14); rings.append(g.diff(g.extrude(o, dep, bv, 3), g.extrude(hole, .3)).smooth(30).move(cx, cy, z + dz + .0))
    B.a('shell2', rings[0]); B.a('dark', rings[1]); e = g.rrect(2 * hw, h, .15, 14); n = len(e); dep = np.array([-.06, .10, .30]); P = np.stack([np.c_[e * k, np.full(n, d)] for d, k in zip(dep, (1, 1., 1.05))], 1); t = gridm(P, True); t.UV = None; t = t.move(cx, cy, z); c = np.array([cx, cy, z]); t = t if (((c - t.V) * [1, 1, 0]) * t.N).sum(1).mean() > 0 else g.Mesh(t.V, t.F[:, ::-1], -t.N); B.a('shell2', t)
    for d in (.09, .13): o = g.rrect(2 * hw + .02, h + .02, .16, 14); i_ = g.rrect(2 * hw - .035, h - .035, .135, 14); B.a('dark' if d > .1 else 'alu', g.diff(g.extrude(o, .012, .003, 2), g.extrude(i_, .1)).smooth(30).move(cx, cy, z + d))
    oc = g.rrect(2 * hw + .105, h + .105, .20, 7); seg = np.r_[oc, oc[:1]]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))]; q = np.linspace(0, L[-1], 28, endpoint=False); B.a('gun', cbolts([(cx + np.interp(v, L, seg[:, 0]), cy + np.interp(v, L, seg[:, 1]), z - .0655) for v in q], [(0, 0, -1)] * 28, .0068))
    rl, ft = handrail((cx - .42, cy - h / 2 - .16, z - .027), (cx + .42, cy - h / 2 - .16, z - .027), (0, 0, -1), st=.075); B.a('yellow', rl); B.a('gun', ft); B.a('shell', box(a, b, 0.02, .56, 3.46, 3.56, .012)); B.a('label', lab('recep' if sign else 'arrow', (cx - .22, cy + h / 2 + .175, z - .0258), (0, 0, -1), s=.8), lab('d1', (b - .13, cy + h / 2 + .175, z - .0258), (0, 0, -1), s=.9)); B.a('pad2', *[g.box(b - a - .04, .10, .40, .04, 5).move(cx, .47, 3.27)]); B.a('shell2', box(a + .03, b - .03, .04, .42, 3.10, 3.44, .012)); [locker(B2 := Bag(), a + .05, cx - .01, .08, .40, 0, 'L4'), locker(B2, cx + .01, b - .05, .08, .40, 0, 'L6')]; F_ = g.T(0, 0, 3.10) @ g.T(cx, 0, 0) @ g.R('y', 180) @ g.T(-cx, 0, 0); [B.a(k, *[m.tf(F_) for m in v]) for k, v in B2.items()]
def floor(B):
    z0, z1 = 1.35, 2.25; B.a('under', box(X0, X1, -.32, -.30, 0, 3.6, 0)); B.a('under', box(X0, X1, -.30, -.02, z0 - .06, z0 - .04, 0), box(X0, X1, -.30, -.02, z1 + .04, z1 + .06, 0))
    for i in range(len(RIBS) - 1):
        a, b = RIBS[i] + .003, RIBS[i + 1] - .003
        for za, zb in ((.012, z0 - .045), (z1 + .045, 3.44)): B.a('floor', box(a, b, -.035, 0, za, zb, .004)); B.a('gun', cbolts([(x, 0, z) for x in (a + .05, b - .05) for z in (za + .05, zb - .05)], [(0, 1, 0)] * 4, .0085))
        B.a('grate', box(a, b, -.045, -.0015, z0 - .035, z0 - .027, .001), box(a, b, -.045, -.0015, z1 + .027, z1 + .035, .001), box(a, a + .008, -.045, -.0015, z0 - .03, z1 + .03, .001), box(b - .008, b, -.045, -.0015, z0 - .03, z1 + .03, .001))
    B.a('alu', box(X0, X1, -.03, .0015, z0 - .043, z0 - .037, .0012), box(X0, X1, -.03, .0015, z1 + .037, z1 + .043, .0012)); br = [box(X0, X1, -.040, -.002, z - .0022, z + .0022, .0008, 1) for z in np.linspace(z0, z1, 31)]; xb = [box(x - .0028, x + .0028, -.012, -.003, z0 - .03, z1 + .03, .001, 1) for x in np.arange(X0 + .05, X1, .10)]; B.a('grate', *br, *xb); r = rng('pipes')
    for z, y, rr_, k in ((1.45, -.17, .035, 'duct'), (1.58, -.20, .020, 'corange'), (1.66, -.19, .012, 'cblue'), (1.95, -.16, .055, 'cgrey'), (2.12, -.2, .016, 'cblack'), (2.17, -.2, .016, 'cblack')): B.a(k, g.cyl(rr_, X1 - X0, 0, 20, 'x').move((X0 + X1) / 2, y, z))
    B.a('dark', box(X0, 1.85, .001, .085, -.045, -.03, .002)); B.a('shell2', box(X0, X1, 0, .055, 3.40, 3.43, .004))
def overhead(B):
    r = rng('cab')
    for z, y in ((.27, 2.22), (3.27, 2.115)):
        w = .20; B.a('alu', box(X0 + .1, X1 - .1, y, y + .045, z - w / 2 - .0015, z - w / 2 + .0015, .0008, 1), box(X0 + .1, X1 - .1, y, y + .045, z + w / 2 - .0015, z + w / 2 + .0015, .0008, 1), *[box(x - .011, x + .011, y, y + .004, z - w / 2, z + w / 2, .001, 1) for x in np.arange(X0 + .15, X1 - .1, .145)])
        for i in range(9):
            R_ = r.uniform(.0055, .0125); k = r.choice(['cblack', 'cgrey', 'cblack', 'corange', 'cblue', 'cgrey']); xs = np.linspace(X0 + .06, X1 - .06, 130); zz = z - .075 + .15 * i / 8; P = np.c_[xs, y + .006 + R_ + r.uniform(0, .022) + .010 * g.fbm(np.c_[xs * 1.7, np.full((130, 2), i)], 1, 2, seed=20 + i), zz + .022 * g.fbm(np.c_[xs * 1.2, np.full((130, 2), i + 30)], 1, 2, seed=21)]; B.a(k, g.tube(P, R_, 9))
        for x in RIBS[1:-1]: B.a('strap', g.box(.022, .072, w + .016, .008, 2).move(x + .30, y + .030, z)); B.a('gun', *[g.box(.03, .16, .004, .001).move(x, y + .10, z + q * (w / 2 + .004)) for q in (-1, 1)])
    # corrugated supply duct along the far cove + diffusers
    p, n = at(3.55, .115); k = 1500; xs = np.linspace(X0 + .12, X1 - .12, k); rad = .066 + .0030 * np.sin(xs * 2 * np.pi / .024); a = np.linspace(0, 2 * np.pi, 22, endpoint=False); P = np.stack([np.broadcast_to(xs, (22, k)), p[1] + rad * np.sin(a)[:, None], p[0] + .0 + rad * np.cos(a)[:, None]], -1); d = gridm(P, True); d.UV = None; d = d if ((d.V - [0, p[1], p[0]]) * d.N * [0, 1, 1]).sum(1).mean() > 0 else g.Mesh(d.V, d.F[:, ::-1], -d.N); B.a('duct', d); [B.a('gun', g.cyl(.074, .03, .003, 32, 'x', bore=.066).move(x, p[1], p[0])) for x in RIBS[1:-1]]
def lamps(B):
    """Lamp housings + emitting strips. Strips go in the bags led_* (material chosen at build time)."""
    for i in range(len(RIBS) - 1):
        a, b = RIBS[i] + .10, RIBS[i + 1] - .10; p, _ = at(1.81, .010); B.a('led_ceil', box(a, b, p[1] - .004, p[1] + .004, p[0] - .115, p[0] + .115, .002, 1))
    S = SL()
    for x in RIBS[1:-1]:                                   # wash light along one flank of every frame (far wall)
        s = np.linspace(s_at(1.98), s_at(.50), 60); p, _ = at(s, np.full(60, .030)); P = np.c_[np.full(60, x - .0535), p[:, 1], p[:, 0]]; B.a('led_rib', g.tube(P, 1., profile=[(.0035, .009), (-.0035, .009), (-.0035, -.009), (.0035, -.009)], up=(0, 0, 1)))
    B.a('led_cove', box(-3.50, 5.30, 2.101, 2.106, -.012, .006, .001, 1)); pc, _ = at(np.linspace(3.86, 3.86, 2), np.full(2, .03)); B.a('led_cove', *[box(RIBS[i] + .10, RIBS[i + 1] - .10, pc[0, 1] - .003, pc[0, 1] + .003, pc[0, 0] - .03, pc[0, 0] - .012, .001, 1) for i in range(len(RIBS) - 1)])
    B.a('led_floor', box(X0 + .1, X1 - .1, -.030, -.022, 1.312, 1.318, 0), box(X0 + .1, X1 - .1, -.030, -.022, 2.282, 2.288, 0))
def galley(B):
    # carcass
    B.a('shell2', box(-3.52, -.455, 0.085, .10, -.62, -.02, .002), box(-3.55, 1.85, 2.045, 2.10, -.64, .018, .010)); B.a('dark', box(-3.55, 1.85, 0, 2.1, -.70, -.66, 0), box(-3.55, 1.85, 0, .085, -.10, -.06, 0)); B.a('cab', *[box(x - .009, x + .009, .02, 2.05, -.64, .0, .003) for x in (-3.50, -2.325, -.452, .452, 1.17, 1.812)])
    # --- counter bay x -2.31..-.46
    xs = np.linspace(-2.312, -.462, 5); B.a('worktop', box(-2.315, -.462, .872, .908, -.62, .022, .007, 3)); [locker(B, xs[i], xs[i + 1], .10, .47 if i % 2 else .865, 0., f'L{i}', 'cabd' if i == 2 else 'cab', strap=i in (0, 3)) or (locker(B, xs[i], xs[i + 1], .475, .865, 0., f'L{i + 4}', 'cab') if i % 2 else None) for i in range(4)]
    B.a('shell', box(-2.31, -.462, .905, 1.42, -.50, -.485, .003)); r = rng('tile'); [B.a('cab', box(-2.31 + .1545 * i + .002, -2.31 + .1545 * (i + 1) - .002, .912 + .167 * j, .912 + .167 * (j + 1) - .004, -.487, -.480, .0025, 2)) for i in range(12) for j in range(3)]
    xu = np.linspace(-2.312, -.462, 4); [locker(B, xu[i], xu[i + 1], 1.43, 2.04, -.16, f'L{(8, 9, 1)[i]}', 'cab') for i in range(3)]; B.a('shell2', box(-2.312, -.462, 1.405, 1.428, -.60, -.165, .003)); B.a('led_under', box(-2.25, -.52, 1.3985, 1.4055, -.235, -.215, .001, 1)); rl, ft = handrail((-2.2, .80, .0047), (-.60, .80, .0047), (0, 0, 1), st=.05) if 0 else (None, None)
    # tap + sink + dispenser
    B.a('alu', g.diff(box(-1.32, -.86, .899, .911, -.44, -.08, .005, 2), box(-1.295, -.885, .85, 1.0, -.415, -.105, .03, 3)).smooth(30)); B.a('alu', _inside(box(-1.295, -.885, .76, .905, -.415, -.105, .03, 4))); B.a('trim', g.tube(g.catmull([(-1.09, .905, -.455), (-1.09, 1.12, -.455), (-1.09, 1.20, -.43), (-1.09, 1.225, -.36), (-1.09, 1.19, -.29), (-1.09, 1.165, -.283)], 50), .011, 18), g.cyl(.022, .02, .004, 28).move(-1.09, .918, -.455), g.cyl(.006, .07, .002, 14, 'x').move(-1.05, 1.0, -.455))
    # mugs, canisters, tray, kettle
    mug = g.join([g.lathe([(0, 0), (.036, 0), (.040, .003), (.041, .05), (.041, .092), (.0395, .0935), (.038, .092), (.0375, .05), (.036, .008), (0, .006)], 48), g.tube([(.039 + .026 * np.sin(a), .048 + .028 * np.cos(a), 0) for a in np.linspace(.12, np.pi - .12, 24)], .0048, 10)]).smooth(35); B.a('mug', mug.rot('y', 30).move(-.62, .908, -.20), mug.rot('y', 200).move(-.735, .908, -.30)); B.a('yellow', mug.rot('y', -40).move(-.60, .908, -.36))
    for x, z, h, R_ in ((-1.55, -.38, .20, .050), (-1.68, -.36, .16, .050), (-1.80, -.39, .24, .046)): B.a('clearf', g.cyl(R_, h, .006, 40).move(x, .908 + h / 2, z).smooth(35)); B.a('gun', g.cyl(R_ + .002, .022, .004, 40).move(x, .908 + h + .008, z)); B.a('label', lab('L0', (x, .908 + h * .5, z + R_ + .0012), s=.42))
    B.a('alu', g.lathe([(0, .001), (.10, .001), (.135, .012), (.138, .012), (.102, -.0005), (0, -.0005)], 64).smooth(40).move(-2.05, .909, -.16)); B.a('strapy', g.box(.30, .010, .20, .004, 2).rot('y', 6).move(-.78, .913, -.12))
    # --- pantry .46..1.16
    ys = [.10, .56, 1.02, 1.36, 1.70, 2.04]; [locker(B, .462, 1.161, ys[i], ys[i + 1], 0., f'L{(10, 0, 7, 9, 3)[i]}', 'cabd' if i == 2 else 'cab', strap=i in (0, 1)) for i in range(5)]
    # --- oven stack 1.18..1.80
    locker(B, 1.179, 1.803, .10, .62, 0., 'L5', 'cab', strap=True); B.a('cabd', box(1.182, 1.80, .63, 1.10, -.03, -.004, .006, 3), box(1.182, 1.80, 1.11, 1.50, -.03, -.004, .006, 3)); B.a('ovenglass', box(1.235, 1.665, .70, 1.03, -.006, -.001, .006, 3)); B.a('trim', g.cyl(.009, .43, .003, 18, 'x').move(1.45, 1.058, .034), *[g.cyl(.006, .036, .001, 12, 'z').move(x, 1.058, .014) for x in (1.28, 1.62)], *[g.cyl(.015, .022, .003, 30, 'z').move(1.735, y, .006) for y in (.78, .86, .94)]); locker(B, 1.179, 1.803, 1.51, 2.04, 0., 'L2', 'cab')
    B.a('dark', box(1.21, 1.772, 1.135, 1.475, -.006, .004, .006, 2)); B.a('scr', quad((1.491, 1.305, .0046), (0, 0, 1), (0, 1, 0), .50, .30, (1 / 3, .06, 2 / 3, 1.))); B.a('label', lab('galley', (.83, 2.073, .0186), s=.40)); B.a('label', lab('hand', (1.49, .055, -.0296), s=.0001))
    # --- plant rack -3.49..-2.335
    for y in (.10, .72, 1.34): B.a('shell2', box(-3.49, -2.335, y, y + .022, -.62, -.01, .004)); B.a('cab', box(-3.49, -2.335, y + .022, y + .112, -.045, -.015, .006, 2)); B.a('soil', box(-3.48, -2.345, y + .02, y + .096, -.60, -.05, 0)); B.a('label', lab(('d3', 'd1', 'd3')[int(y * 1.7)], (-3.30, y + .067, -.0145), s=.62)); B.a('trim', g.cyl(.006, 1.12, .001, 12, 'x').move(-2.91, y + .118, -.02))
    for y in (.72, 1.34, 1.99): B.a('led_grow', box(-3.42, -2.40, y - .008, y - .002, -.42, -.38, .001, 1), box(-3.42, -2.40, y - .008, y - .002, -.20, -.16, .001, 1))
    B.a('cab', box(-3.49, -2.335, 1.99, 2.045, -.05, 0, .006)); B.a('liner', box(-3.49, -2.335, .1, 2.0, -.645, -.635, 0)); B.a('label', lab('plant', (-3.10, 2.073, .0186), s=.38))
def _inside(m): m = m.smooth(35); return g.Mesh(m.V, m.F[:, ::-1], -m.N)
def farside(B):
    """Fold-down table and two seats, wall screen, props on the far wall."""
    x = -1.2; B.a('worktop', g.extrude(g.rrect(.98, .56, .07, 8), .026, .006, 3).rot('x', 90).move(x, .755, 3.12)); B.a('alu', *[g.tube([(x + s * .36, .742, 2.95), (x + s * .36, .40, 3.49)], .013, 14) for s in (-1, 1)], g.box(.90, .05, .03, .006).move(x, .735, 3.42))
    for sx in (-.27, .30): B.a('pad2', g.cyl(.165, .065, .028, 48, seg=6).move(x + sx, .455, 2.56).smooth(50)); B.a('dark', g.cyl(.150, .02, .004, 40).move(x + sx, .415, 2.56)); B.a('alu', g.cyl(.024, .40, .002, 24).move(x + sx, .205, 2.56), g.cyl(.12, .014, .004, 40).move(x + sx, .008, 2.56))
    p, n = at(s_at(1.72), .045); n3 = (0, n[1], n[0]); M_ = g.frame(n3); M_[:3, 3] = (4.2 + .60, p[1], p[0]); B.a('dark', g.box(.86, .52, .030, .010, 3).tf(M_)); c = np.array([4.8, p[1], p[0]]) + np.array(n3) * .0155; B.a('scr', quad(c, n3, (0, 1, 0), .82, .47, (0, .03, 1 / 3, 1.))); 
    M2 = g.frame(n3); M2[:3, 3] = (-.375, p[1], p[0]); B.a('dark', g.box(.56, .40, .030, .010, 3).tf(M2)); B.a('scr', quad(np.array([-.375, p[1], p[0]]) + np.array(n3) * .0155, n3, (0, 1, 0), .53, .365, (0, .03, 1 / 3, 1.)))
    # galley side of the reception: lockers and a padded niche
    B.a('shell2', box(1.83, 5.36, 2.03, 2.10, -.30, .018, .010)); B.a('dark', box(1.83, 5.38, 0, 2.08, -.33, -.05, 0))
    for i, (a, b) in enumerate(((1.835, 2.36), (2.36, 2.885), (4.27, 4.80), (4.80, 5.33))): locker(B, a, b, .06, .78, 0., f'L{(4, 6, 10, 5)[i]}', 'cab', strap=i % 2 == 0); locker(B, a, b, .785, 1.42, 0., f'L{(5, 2, 3, 8)[i]}', 'cabd' if i == 1 else 'cab'); locker(B, a, b, 1.425, 2.03, 0., f'L{(11, 9, 1, 6)[i]}', 'cab')
    q = quilt(.105, .022); a, b, y0, y1 = 2.905, 4.25, .60, 1.98; xx, yy = egrid(a, b, .02, 120), egrid(y0, y1, .02, 120); X, Y = np.meshgrid(xx, yy, indexing='ij'); d = np.minimum(np.minimum(X - a, b - X), np.minimum(Y - y0, y1 - Y)); h = np.sqrt(np.clip(1 - (1 - np.clip(d / .02, 0, 1)) ** 2, 0, 1)) * (.016 + q(X, Y, d)); m = gridm(np.stack([X, Y, h - .045], -1)); m.UV = None; m = m if m.N[:, 2].mean() > 0 else g.Mesh(m.V, m.F[:, ::-1], -m.N); B.a('pad', m); B.a('shell2', box(2.885, 4.27, .05, .59, -.05, .0, .01)); B.a('pad2', g.box(1.33, .10, .42, .042, 6).move(3.577, .475, .215).smooth(50)); B.a('shell', box(2.93, 4.225, .05, .42, .0, .40, .014, 3)); [B.a('gun', latch((x_, .24, .401))) for x_ in (3.05, 4.10)]; B.a('label', lab('L10', (3.32, .36, .4006), s=.9))
    rl, ft = handrail((3.05, 1.99 + .0, -.01), (4.10, 1.99, -.01), (0, 0, 1), st=.07); B.a('yellow', rl); B.a('gun', ft)
def soft_bag(w, h, d, seed, k='pad'):
    """Cargo transfer bag: sagging padded cube with piping, webbing and a handle. -> [(material, Mesh)], base y=0."""
    b = min(w, h, d) * .20; m = g.box(w, h, d, b, 9); m = m.weld().smooth(180); Q = m.V; sag = .10 * d * (1 - (2 * Q[:, 1] / h) ** 2)[:, None] * g.norm(Q * [1, 0, 1]) * np.array([.35, 0, .8]); Q = Q + sag + m.N * (.010 * g.fbm(Q + seed, 7, 3, seed=seed) + .0035 * g.fbm(Q + seed, 30, 3, seed=seed + 1, ridged=True))[:, None]; m = g.Mesh(Q, m.F).smooth(60); e = g.rrect(w - .5 * b, d - .5 * b, b, 8); out = [(k, m)]
    for y in (.5 * h - .28 * b, -.5 * h + .28 * b): P = np.c_[e[:, 0], np.full(len(e), y), e[:, 1]] * [1.02, 1, 1.03]; out.append(('strap', g.tube(P, .0042, 8, closed=True)))
    for x in (-.27 * w, .27 * w): pr = g.rrect(h + .010, d * 1.155 + .004, b * .95, 8); out.append(('strapy' if seed % 2 else 'strap', g.tube(np.c_[np.full(len(pr), x), pr[:, 0], pr[:, 1]], 1., closed=True, profile=[(.019, .0012), (-.019, .0012), (-.019, -.0012), (.019, -.0012)], up=(1, 0, 0))))
    q = g.catmull([(-.10, .06 * h, d * .60), (-.08, .10 * h, d * .60 + .03), (0, .12 * h, d * .60 + .042), (.08, .10 * h, d * .60 + .03), (.10, .06 * h, d * .60)], 30); out.append(('strap', g.tube(q, 1., profile=[(.013, .003), (-.013, .003), (-.013, -.003), (.013, -.003)], up=(0, 1, 0)))); out.append(('label', lab(f'L{seed % 12}', (.0, -.20 * h, d * .5 + .10 * d * .8 * .85 + .012), s=.8))); return [(k_, x.move(y=h / 2)) for k_, x in out]
def stow(B):
    T = g.T; Ry = lambda a: g.R('y', a)
    for i, (w, h, d, x, y, z, a, k) in enumerate(((.50, .36, .34, 2.02, 0, 3.12, 184, 'pad'), (.44, .30, .32, 2.04, .345, 3.13, 172, 'pad2'), (.46, .34, .34, -1.95, 0, 3.10, 178, 'pad2'), (.40, .28, .30, -2.0, .325, 3.12, 190, 'pad'), (.50, .36, .34, -3.05, 0, 3.02, 160, 'pad'), (.42, .30, .32, 4.55, 0, .30, 12, 'pad'), (.38, .24, .28, 3.86, .528, .20, -8, 'pad2'), (.46, .34, .34, 1.45, 0, 3.14, 176, 'pad'))):
        for k_, m in soft_bag(w, h, d, i, k): B.a(k_, m.tf(T(x, y, z) @ Ry(a)))
    for sz, off in ((1.42, 0), (2.18, 1)):                      # overhead rails, speakers, detectors, conduit
        for i in range(off, len(RIBS) - 1, 2): p, n = at(sz, .018); rl, ft = handrail((RIBS[i] + .16, p[1], p[0]), (RIBS[i + 1] - .16, p[1], p[0]), (0, n[1], n[0]), st=.07); B.a('yellow', rl); B.a('gun', ft)
    for i in range(len(RIBS) - 1):
        x = (RIBS[i] + RIBS[i + 1]) / 2; p, n = at(1.02, .018); nn = (0, n[1], n[0]); M_ = g.frame(nn) ; M_[:3, 3] = (x, p[1], p[0])
        if i % 2 == 0: B.a('shell2', g.cyl(.085, .014, .004, 48, 'z').tf(M_)); B.a('gun', *[g.torus(r_, .0032, 48, 8, 'z').move(z=.008).tf(M_) for r_ in (.02, .036, .052, .068)])
        else: B.a('cab', g.cyl(.055, .035, .010, 40, 'z').move(z=.014).tf(M_)); B.a('led_red', g.cyl(.004, .004, n=12, axis='z').move(.03, 0, .033).tf(M_))
        if i % 2: p2, n2 = at(2.72, .018); B.a('label', lab(('d2', 'arrow', 'd3', 'hand')[i % 4], (x, p2[1], p2[0]) + np.array([0, n2[1], n2[0]]) * .0012, (0, n2[1], n2[0]), (0, 0, 1), s=1.1))
    for q, k, r_ in ((.70, 'cgrey', .011), (.735, 'cblack', .009), (2.92, 'cgrey', .013)): p, n = at(q, .030); B.a(k, g.cyl(r_, X1 - X0 - .1, 0, 14, 'x').move((X0 + X1) / 2, p[1], p[0]))
def lived_in(B):
    """Human traces on the far wall opposite the fridge (x -1.8..1.2): taped paper, patch cables, clamps, a hanging towel and headset, table clutter."""
    r = rng('lived')
    def on(y, x, h=.021): p, n = at(s_at(y), h); return np.array([x, p[1], p[0]]), np.array([0, n[1], n[0]])
    def pin(k, x, y, roll=0., s=1., i=0, h=.021): p, n = on(y, x, h); m, tp = note(k, p, n, (0, 1, 0), s, roll, .013, i); B.a('paper', m); B.a('tape', *tp)
    for i, (k, x, y, ro, s) in enumerate((('list', -1.03, 1.78, 2.5, 1.0), ('yel', -1.045, 1.60, -5, 1.), ('photo', -.80, 1.80, -4, 1.25), ('yel2', -.80, 1.67, 6, 1.), ('plan', -.56, 1.40, 1.5, 1.15), ('tick', -.30, 1.455, -3, .9), ('card', -.95, 1.44, 4, 1.1), ('list', -1.55, 1.70, -2, 1.1), ('photo', -1.40, 1.84, 5, 1.2))): pin(k, x, y, ro, s, i, .028)
    pn = on(1.05, .60, .0)[0]; [B.a('paper', m) or B.a('tape', *tp) for m, tp in (note('yel', (1.085, 1.12, 3.5585), (0, 0, -1), s=1., roll=-6, seed=3), note('card', (.115, 1.93, 3.5585), (0, 0, -1), s=1., roll=3, seed=4))]
    def cable(pts, rad, k): B.a(k, g.tube(g.catmull(np.array(pts, float), 60), rad, 9))
    W = lambda x, y, h=.03: tuple(on(y, x, h)[0])
    for i in range(7): x0 = -1.05 + .135 * i + r.uniform(-.03, .03); x1 = x0 + r.uniform(-.25, .25); dy = .085 * (i > 3); cable([W(x0, 2.10 + dy / 2, .10), W(x0 + .01, 2.02 + dy, .045), W(x0 * .5 + x1 * .5 + .04, 1.93 - .03 * (i % 3) * (i < 4) + dy, .05), W(x1, 1.96 + dy, .035), W(x1 + .02, 1.90 + dy, .024)], r.uniform(.0028, .0048), ('cblack', 'corange', 'cgrey', 'cblue')[i % 4]); B.a('cblack', g.box(.020, .034, .014, .003).move(*W(x1 + .02, 1.885 + dy, .024)))
    cable([W(-.36, 1.70, .02), W(-.34, 1.45, .05), W(-.42, 1.22, .06), W(-.55, 1.02, .04), W(-.62, .92, .03)], .0045, 'cblack'); cable([W(-.92, 1.72, .02), W(-.96, 1.50, .045), W(-.90, 1.25, .05), W(-1.02, .98, .03)], .0036, 'corange'); cable([W(-1.52, 2.09, .09), W(-1.50, 1.6, .05), W(-1.46, 1.2, .06), W(-1.40, .95, .03)], .0055, 'cgrey')
    # towel over the handrail, elastic net with rolled clothes above the table, headset
    p, n = on(1.075, -.30, .10); X, S_ = np.meshgrid(np.linspace(-.11, .11, 40), np.linspace(0, 1, 60), indexing='ij'); yy = np.where(S_ < .5, p[1] - .34 * (1 - S_ * 2), p[1] - .27 * (S_ * 2 - 1)); zz = np.where(S_ < .5, .018, -.018) * np.clip(np.abs(S_ - .5) * 14, 0, 1); hw = 1 + .06 * np.sin(yy * 21); fold = .011 * np.sin(X * 60 + 2 * np.sin(yy * 9)) * ss(p[1] - yy, .02, .20); top = .018 * np.sqrt(np.clip(1 - (np.abs(S_ - .5) * 14) ** 2, 0, 1)); m = gridm(np.stack([p[0] + X * hw, yy + top, p[2] - zz - fold], -1)); m.UV = None; B.a('towel', m, g.Mesh(m.V + m.N * .002, m.F, m.N), g.Mesh(m.V, m.F[:, ::-1], -m.N))
    tb = -1.2; [B.a('mug', m) for m in (g.lathe([(0, 0), (.036, 0), (.040, .003), (.041, .05), (.041, .092), (.0395, .0935), (.038, .092), (.0375, .05), (.036, .008), (0, .006)], 40).smooth(35).move(tb + .34, .769, 3.02),)]
    B.a('dark', g.box(.30, .018, .21, .005).rot('y', 14).move(tb + .02, .778, 3.07)); B.a('scrdim', g.box(.285, .195, .010, .004).rot('x', -18).rot('y', 14 + 180).move(tb + .045, .882, 3.20)); B.a('paper', *[note(k, (tb + dx, .770 + .001 * i, 3.03 + dz), (0, 1, 0), (0, 0, 1), 1., ro, .004, i)[0] for i, (k, dx, dz, ro) in enumerate((('list', -.30, .04, 12), ('plan', .28, .12, -24), ('card', -.16, -.10, 40)))]); B.a('strapy', g.cyl(.010, .15, .003, 16, 'x').rot('y', 35).move(tb - .12, .781, 2.95)); B.a('duct', g.lathe([(.047, 0), (.050, .006), (.049, .012), (.028, .012), (.027, 0)], 40).smooth(35).move(tb + .22, .769, 2.94))
def bulkheads(B, doors=True):
    S, P, _ = section(); prof = np.r_[P[::20], P[-1:], [[3.42, -.05]], [[-.70, -.05]], [[-.70, 2.07]]]; prof = prof[:, ::1]; out = np.c_[prof[:, 0], prof[:, 1]]; cy, cz = DOOR['center'][1], DOOR['center'][2]; dw, dh = DOOR['w'], DOOR['h']
    e = g.extrude(out[::-1], .06).smooth(20); turn = lambda x: g.T(x, 0, 0) @ np.array([[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1.]]); hole = g.rrect(dw, dh, .20, 14); hz = lambda z, y: g.T(z, y, 0); e2 = g.diff(g.extrude(out[::-1], .06), g.extrude(hole, .3).tf(hz(cz, cy))).smooth(20); B.a('shell2', e.tf(turn(X0 - .03)), e2.tf(turn(X1 + .03)))
    def plates(x, sgn, cols):
        for z0, z1, y0, y1, k in cols: B.a(k, box(x, x + sgn * .020, y0, y1, z0, z1, .008, 3)); B.a('gun', cbolts([(x + sgn * .0205, y, z) for y in (y0 + .035, y1 - .035) for z in (z0 + .035, z1 - .035)], [(sgn, 0, 0)] * 4))
    plates(X1, -1, [(.03, 1.13, .06, .70, 'shell'), (.03, 1.13, .715, 1.45, 'shell'), (.03, 1.13, 1.465, 2.10, 'shell'), (2.47, 3.40, .06, .70, 'shell'), (2.47, 3.40, .715, 1.45, 'shell'), (2.47, 3.38, 1.465, 2.02, 'shell'), (1.16, 2.44, 2.17, 2.37, 'shell')])
    plates(X0, 1, [(.03, 1.13, .06, 1.0, 'shell'), (.03, 1.13, 1.015, 2.10, 'shell'), (1.145, 2.445, 2.02, 2.36, 'shell'), (1.145, 2.445, .06, .34, 'shell'), (2.46, 3.38, .06, 1.0, 'shell'), (2.46, 3.38, 1.015, 2.02, 'shell')])
    fr = lambda s0, s1, dep, bv: g.diff(g.extrude(g.rrect(dw + 2 * s1, dh + 2 * s1, .20 + s1, 16), dep, bv, 3), g.extrude(g.rrect(dw + 2 * s0, dh + 2 * s0, .20 + s0, 16), .4)).smooth(28); A = lambda m, x: m.tf(turn(x) @ hz(cz, cy)); B.a('shell2', A(fr(-.012, .110, .085, .014), X1 - .035)); B.a('yellow', A(fr(.022, .062, .012, .003), X1 - .080)); B.a('rubber', A(fr(-.030, -.010, .040, .010), X1 + .030)); o = g.rrect(dw + .185, dh + .185, .29, 8); sg = np.r_[o, o[:1]]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(sg, axis=0), axis=1))]; q = np.linspace(0, L[-1], 40, endpoint=False); B.a('gun', cbolts([(X1 - .0776, cy + np.interp(v, L, sg[:, 1]), cz + np.interp(v, L, sg[:, 0])) for v in q], [(-1, 0, 0)] * 40, .0085))
    B.a('led_door', A(fr(-.006, .002, .006, .001), X1 - .079)); B.a('label', lab('airlock', (X1 - .0212, 2.27, cz), (-1, 0, 0), s=.62), lab('press', (X1 - .0208, 1.62, .60), (-1, 0, 0), s=.95), lab('stripe', (X1 - .0208, 1.75, .60), (-1, 0, 0), s=.65), lab('d2', (X1 - .0208, 1.62, 2.9), (-1, 0, 0), s=1.2)); B.a('dark', box(X1 - .048, X1 - .02, 1.02, 1.36, .82, 1.06, .008, 3)); B.a('scr', quad((X1 - .0485, 1.21, .94), (-1, 0, 0), (0, 1, 0), .215, .215, (2 / 3, .0, 1., 1.))); B.a('led_red', g.cyl(.014, .008, .003, 24, 'x').move(X1 - .05, 1.06, .89)); B.a('led_green', g.cyl(.014, .008, .003, 24, 'x').move(X1 - .05, 1.06, .99))
    # chamber behind the door
    c0, c1 = X1 + .16, X1 + 1.8; cb = _inside(box(c0, c1, 0, 2.3, 1.0, 2.6 + 1.2, .10, 5)); cb.UV = None; cb = g.Mesh(cb.V, cb.F[cb.V[cb.F][:, :, 0].min(1) > c0 + .001], cb.N); B.a('shell', cb); B.a('led_lock', box(c0 + .2, c1 - .2, 2.284, 2.292, 1.55, 1.68, 0), box(c0 + .2, c1 - .2, 2.284, 2.292, 1.95, 2.08, 0)); o2 = g.rrect(.92, 1.9, .2, 14); B.a('shell2', g.extrude(o2, .06, .015).smooth(30).tf(turn(c1 - .04) @ hz(cz, 1.02))); B.a('yellow', A(fr(.0, .05, .02, .004), c1 - .03)); B.a('grate', *[box(c0, c1, .01, .03, z - .003, z + .003, 0) for z in np.linspace(1.2, 2.5, 30)])
def aft_hatch(B):
    """Round pressure hatch on the x=-3.6 bulkhead, centre (-3.6,1.18,1.795), plus quilted flanks."""
    c = np.array([X0, 1.18, 1.795]); A = lambda m, dx=0.: m.rot('y', 90).move(c[0] + dx, c[1], c[2]); B.a('shell2', A(g.diff(g.box(1.29, 1.66, .030, .008).smooth(30), g.cyl(.70, .2, n=96, axis='z')).smooth(30), .015), A(g.lathe([(.60, -.01), (.60, .055), (.612, .066), (.735, .066), (.75, .052), (.75, -.01)], 96, 'z', closed=True).smooth(30))); B.a('yellow', A(g.cyl(.652, .010, .003, 96, 'z', bore=.622).smooth(30), .068)); B.a('gun', cbolts([c + [.0665, .70 * np.sin(q), .70 * np.cos(q)] for q in np.linspace(0, 2 * np.pi, 32, endpoint=False)], [(1, 0, 0)] * 32, .0085))
    B.a('cab', A(g.lathe([(0, .052), (.20, .050), (.40, .038), (.56, .012), (.585, -.004), (.585, -.03), (0, -.03)], 96, 'z').smooth(40))); B.a('shell2', *[A(g.box(.050, .36, .026, .009, 3).move(0, .375, .030).rot('z', q)) for q in range(0, 360, 60)], A(g.cyl(.12, .034, .010, 64, 'z').smooth(35), .062)); B.a('yellow', A(g.torus(.205, .0135, 80, 14, 'z').smooth(60), .135)); B.a('gun', *[A(g.cyl(.009, .41, .002, 14, 'x').rot('z', q), .135) for q in (0, 60, 120)], A(g.cyl(.032, .085, .006, 40, 'z').smooth(35), .105)); B.a('rubber', A(g.torus(.590, .010, 96, 10, 'z').smooth(60), .004)); B.a('led_door', A(g.cyl(.6005, .004, n=96, axis='z', bore=.594).smooth(30), .046))
    B.a('label', lab('recep', (X0 + .0212, 2.19, 1.795), (1, 0, 0), s=.0001), lab('stripe', (X0 + .0212, .20, 1.795), (1, 0, 0), s=1.5), lab('hand', (X0 + .0212, 2.19, 1.795), (1, 0, 0), s=1.2), lab('d2', (X0 + .0212, 1.72, .58), (1, 0, 0), s=1.4), lab('d1', (X0 + .0212, 1.52, 2.92), (1, 0, 0), s=1.4)); B.a('dark', box(X0 + .018, X0 + .050, 1.22, 1.62, .30, .86, .010, 3)); B.a('scr', quad((X0 + .0505, 1.42, .58), (1, 0, 0), (0, 1, 0), .52, .36, (0, .03, 1 / 3, 1.)))
    for z in (.20, .96): rl, ft = handrail((X0 + .02, .62, z), (X0 + .02, 1.12, z), (1, 0, 0), st=.07); B.a('yellow', rl); B.a('gun', ft)
def airlock_door(open_):
    """Sliding pressure door slab (local z shift) with porthole, ribs and lever."""
    B = Bag(); w, h = DOOR['w'] + .10, DOOR['h'] + .10; port = g.rrect(.30, .42, .13, 12); body = g.diff(g.extrude(g.rrect(w, h, .24, 16), .055, .010, 3), g.extrude(port, .2).move(0, .42, 0)).smooth(28); B.a('cab', body); ring = lambda a, b, d, bv: g.diff(g.extrude(g.rrect(.30 + 2 * b, .42 + 2 * b, .13 + b, 14), d, bv, 3), g.extrude(g.rrect(.30 + 2 * a, .42 + 2 * a, .13 + a, 14), .2)).smooth(28); B.a('shell2', ring(-.006, .050, .022, .006).move(0, .42, .034)); o = g.rrect(.30 + .058, .42 + .058, .16, 5); sg = np.r_[o, o[:1]]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(sg, axis=0), axis=1))]; B.a('gun', cbolts([(np.interp(v, L, sg[:, 0]), .42 + np.interp(v, L, sg[:, 1]), .045) for v in np.linspace(0, L[-1], 16, endpoint=False)], [(0, 0, 1)] * 16, .0062)); B.a('glass', quad((0, .42, .02), (0, 0, 1), (0, 1, 0), .34, .46))
    fld = lambda x0, x1, y0, y1: B.a('cab', box(x0, x1, y0, y1, .024, .040, .010, 3)); fld(-.40, .40, -.88, -.50); fld(-.40, .40, -.46, -.08); [B.a('shell2', box(x - .022, x + .022, -.90, .14, .026, .052, .009, 3)) for x in (-.455, .455)]; B.a('yellow', g.box(.34, .036, .030, .010, 3).rot('z', -24 + 78 * smooth(open_, 0, .15)).move(.05, .04, .086)); B.a('gun', g.cyl(.058, .040, .008, 40, 'z').move(.05, .04, .052)); B.a('label', lab('press', (0, -.27, .0406), s=.80), lab('stripe', (0, -.69, .0406), s=1.1), lab('d1', (-.26, .06, .0282), s=.9)); return B
# ------------------------------------------------------------------ refrigerator
FRONTZ = -.004
def fridge_box():
    """Everything of the refrigerator that does not move."""
    B = Bag(); x0, y0, y1, zb, zf = .250, .16, 1.885, -.56, -.045; e = g.rrect(2 * x0, y1 - y0, .030, 8); cy = (y0 + y1) / 2; n = len(e); zz = np.r_[zf, np.linspace(zf - .01, zb + .03, 8), zb + .03 - .03 * np.sin(np.linspace(.2, np.pi / 2, 6))]; ins = np.r_[np.zeros(9), .03 * (1 - np.cos(np.linspace(.2, np.pi / 2, 6)))]
    for part in (0, 1):                                                                    # upper half (painted shell) and lower half (plain)
        q = np.r_[[[x0, CY0 - cy]], e[:16], [[-x0, CY0 - cy]]] if part == 0 else np.r_[[[-x0, CY0 - cy]], e[16:], [[x0, CY0 - cy]]]; P = np.stack([np.c_[q * (1 - i / np.array([x0, (y1 - y0) / 2])), np.full(len(q), z)] for i, z in zip(ins, zz)], 1); m = gridm(P); m = m.move(0, cy, 0); c = np.array([0, cy, 0]); m = m if (((c - m.V) * [1, 1, 0]) * m.N).sum(1).mean() > 0 else g.Mesh(m.V, m.F[:, ::-1], -m.N, m.UV)
        if part: m.UV = None; B.a('linerc', m)
        else: h = CY1 - CY0; X_, Y_ = m.V[:, 0], m.V[:, 1]; sl = np.where(np.repeat(np.arange(len(q)), len(zz)) <= 8, np.where(X_ > x0 - .031, np.minimum(Y_ - CY0, h) + np.clip(x0 - X_, 0, .03) * .9, h + x0 - X_), np.where(X_ < -x0 + .031, h + 2 * x0 + np.minimum(CY1 - Y_, h) - np.clip(x0 + X_, 0, .03) * .9, h + x0 - X_)); m.UV = np.c_[sl / CS, (CZF - m.V[:, 2]) / (CZF - CZB)]; B.a('cavity', m)
    bk = g.rrect(2 * x0 - .06, y1 - y0 - .06, .02, 6); B.a('linerc', g.Mesh(np.c_[bk, np.zeros(n if 0 else len(bk))], g.triangulate(bk), np.tile([0, 0, 1.], (len(bk), 1))).move(0, cy, zb + .0002))
    # outer frame (between niche and liner), gasket land, toe grille
    o = g.box(.90, 1.97, .05, .004).move(0, 1.045 + .015, -.030 - .001); B.a('cab', g.diff(o, g.extrude(e, .3).move(0, cy, 0)).smooth(28)); B.a('trim', g.diff(g.extrude(g.rrect(2 * x0 + .020, y1 - y0 + .020, .038, 10), .006, .002), g.extrude(e, .3)).smooth(28).move(0, cy, -.0045)); B.a('dark', box(-.43, .43, .0, .10, -.04, -.02, .003)); [B.a('gun', box(-.40, .40, .022 + .016 * i, .029 + .016 * i, -.021, -.014, .002)) for i in range(4)]
    # back wall: ribbed evaporator cover with air column
    for x in np.linspace(-.20, .20, 21):
        if abs(x) > .062: B.a('linerc', g.box(.0075, 1.46, .008, .0032, 2).move(x, 1.07, zb + .003))
    B.a('linerc', box(-.052, .052, .30, 1.82, zb, zb + .024, .008, 3)); [B.a('dark', box(-.034, .034, y - .0035, y + .0035, zb + .0235, zb + .0246, .0004, 1)) for y0_ in (.78, 1.08, 1.40, 1.72) for y in (y0_, y0_ + .014, y0_ + .028)]
    # shelf rails and glass shelves
    sy = list(SHELVES)
    for y in sy + [.425]:
        B.a('linerc', *[box(s * x0, s * (x0 - .013), y - .020, y - .008, zb + .02, -.075, .004, 2) for s in (-1, 1)]); g_ = [quad((0, y, (zb - .075) / 2 + .012), (0, 1, 0), (0, 0, -1), 2 * x0 - .016, .43)]; B.a('clearf' if y == .605 else 'satin' if y == SHELVES[-1] else 'glassf', *g_); q = quad((0, y + .0012, (zb - .075) / 2 - .01), (0, 1, 0), (0, 0, -1), 2 * x0 - .03, .42); B.a('frostfilm', *([q] if y != SHELVES[-1] else [])); B.a('edge', box(-x0 + .008, x0 - .008, y - .0045, y + .0002, -.0935, -.0925, 0)); B.a('trim', box(-x0 + .006, x0 - .006, y - .013, y + .0035, -.092, -.079, .003, 3), box(-x0 + .010, x0 - .010, y - .006, y + .012, zb + .020, zb + .026, .002, 1))
    # crisper drawers (two) + wide chiller
    def drawer(xa, xb, ya, yb, zf_=-.088):
        t = .0028; zb_ = zb + .05; B.a('clear', box(xa, xb, ya, ya + t, zb_, zf_, 0), box(xa, xa + t, ya, yb, zb_, zf_, 0), box(xb - t, xb, ya, yb, zb_, zf_, 0), box(xa, xb, ya, yb, zb_, zb_ + t, 0)); B.a('clearf', box(xa, xb, ya, yb, zf_ - .004, zf_, .0015, 2)); B.a('liner', box(xa - .002, xb + .002, yb - .022, yb + .003, zf_ - .010, zf_ + .012, .005, 3)); c = (xa + xb) / 2; B.a('linerd', box(c - .06, c + .06, yb - .017, yb - .006, zf_ + .011, zf_ + .0135, .001, 1))
    drawer(-x0 + .012, -.004, y0 + .012, .395); drawer(.004, x0 - .012, y0 + .012, .395); drawer(-x0 + .012, x0 - .012, .438, .580)
    # frost: crystals creeping from the back corners and round the air slots
    n1, n2 = 260, 520; X, Y = np.meshgrid(np.linspace(-x0 + .012, x0 - .012, n1), np.linspace(.20, 1.84, n2), indexing='ij'); Q = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)]; f = g.fbm(Q, 5.5, 5, seed=61).reshape(X.shape); f2 = g.fbm(Q, 120, 4, seed=62, ridged=True).reshape(X.shape); f3 = g.fbm(Q, 420, 2, seed=63).reshape(X.shape); slot = max_exp(X, Y); cov = f * 1.2 + .55 * ss(np.abs(X), .12, .235) + .35 * ss(Y, .75, .25) + .95 * slot - .30; h = ss(cov, 0, .5); H_ = h * (.0085 + .0095 * f2 + .0030 * f3); P = np.stack([X, Y, zb + .0065 + H_ - .012 * (cov < .02)], -1); fm = gridm(P); fm.UV = None; fm = fm if fm.N[:, 2].mean() > 0 else g.Mesh(fm.V, fm.F[:, ::-1], -fm.N); k = (h.ravel()[fm.F] > .015).any(1); fm = g.Mesh(fm.V, fm.F[k], fm.N); B.a('frost', fm)
    # empty shelf guides moulded into the side walls (rounded ledges with a stop at the front), slim support columns, condensation
    for sg in (-1, 1):
        for i, y in enumerate(LEDGES):
            B.a('linerc', box(sg * (x0 + .004), sg * (x0 - .011), y - .0055, y + .0055, zb + .03, -.140, .0052, 5), box(sg * (x0 + .004), sg * (x0 - .013), y + .002, y + .013, -.149, -.138, .0045, 4))
            if i % 4 == 0: screw(B, (sg * (x0 - .0004), y + .021, -.158), (-sg, 0, 0), i * 40 + 20 * sg)
        # condensate channel: two beads with a dark gully between them, down the wall behind the lamp column and into a weep hole over the shelf
        B.a('linerc', *[box(sg * (x0 + .002), sg * (x0 - .0032), 1.118, 1.850, z - .0014, z + .0014, .0014, 3) for z in (-.1010, -.1130)]); B.a('linerd', box(sg * (x0 + .002), sg * (x0 - .0004), 1.118, 1.850, -.1118, -.1022, 0)); B.a('dark', g.cyl(.0034, .0016, .0005, 20, 'x').move(sg * (x0 - .0006), 1.124, -.107)); screw(B, (sg * (x0 - .0004), 1.846, -.090), (-sg, 0, 0), 35); screw(B, (sg * (x0 - .0004), 1.128, -.090), (-sg, 0, 0), 80)
    # ceiling: raised evaporator cover with a rolled edge, intake slots, sensor pip and four screws, and the drip channel in front of it
    cv_ = g.extrude(g.rrect(.330, .205, .022, 8), .006, .0028, 3).rot('x', 90).smooth(40).move(0, y1 - .0022, -.350); B.a('linerc', cv_); B.a('dark', *[box(-.100, .100, y1 - .0056, y1 - .0050, z - .0024, z + .0024, 0) for z in np.linspace(-.420, -.300, 11)]); [screw(B, (x, y1 - .0053, z), (0, -1, 0), 50 * x * 100 + 900 * z) for x in (-.148, .148) for z in (-.435, -.265)]; B.a('linerd', g.cyl(.0055, .016, .003, 20, 'y').move(.128, y1 - .012, -.352)); B.a('linerc', *[box(-.232, .232, y1 - .0040, y1 + .002, z - .0014, z + .0014, .0014, 3) for z in (-.2130, -.2010)]); B.a('linerd', box(-.232, .232, y1 - .0005, y1 + .002, -.2118, -.2022, 0))
    # rime with real relief on the rear of the walls and of the ceiling
    n1, n2 = 900, 230; S_, D = np.meshgrid(np.linspace(.05, CS - .05, n1), np.linspace(.10, .50, n2), indexing='ij'); fc = _frost_cover(S_, D); h = ss(fc, .30, 1.) * ss(D, .20, .36); Q = cav(S_, D); q3 = Q.reshape(-1, 3); f2 = g.fbm(q3, 120, 4, seed=62, ridged=True).reshape(S_.shape); f3 = g.fbm(q3, 420, 2, seed=63).reshape(S_.shape); lift = h * (.0012 + .0034 * np.clip(f2 + .3, 0, 1.3) + .0012 * f3) - .0010 * (h < .02) - .0004; fm = gridm(cav(S_, D, lift)); fm.UV = None; c = np.array([0, 1.4, 0]); fm = fm if (((c - fm.V) * [1, 1, 0]) * fm.N).sum(1).mean() > 0 else g.Mesh(fm.V, fm.F[:, ::-1], -fm.N); k = (h.ravel()[fm.F] > .02).any(1); B.a('frost', g.Mesh(fm.V, fm.F[k], fm.N))
    B.a('dew', _dew(x0, y1)); lip = g.rrect(2 * x0 + .004, y1 - y0 + .004, .032, 10); lip = np.c_[lip, 0 * lip[:, 0]] + [0, cy, -.036]; B.a('gasket', *[g.tube(lip + [0, 0, q], .0034, 8, closed=True) for q in (-.0055, 0, .0055)])          # ribbed rubber lip round the opening
    # lamps: one diffuser across the ceiling, one column in each side wall next to the gasket
    B.a('led_fridge', box(-.175, .175, y1 - .0045, y1 - .001, -.170, -.115, .001, 1)); [B.a('led_side', box(s * x0, s * (x0 - .0032), .24, 1.80, -.0800, -.0610, .0014, 2)) for s in (-1, 1)]; [B.a('linerc', box(s * (x0 + .002), s * (x0 - .0055), .23, 1.81, z - .0030, z + .0030, .0022, 3)) for s in (-1, 1) for z in (-.0835, -.0575)]; B.a('linerc', box(-.19, .19, y1 - .010, y1, -.180, -.172, .002, 2), box(-.19, .19, y1 - .010, y1, -.113, -.105, .002, 2), *[box(s * .176, s * .206, y1 - .0075, y1 + .001, -.176, -.109, .003, 3) for s in (-1, 1)]); [screw(B, (s * .191, y1 - .0077, -.1425), (0, -1, 0), 70 * s) for s in (-1, 1)]; B.a('linerd', g.cyl(.020, .012, .003, 32, 'y').move(.215, y1 - .006, -.14)); B.a('gun', *[box(-.435, -.36, y - .025, y + .025, -.006, .004, .003) for y in (.13, 1.98)]); return B
def screw(B, p, n, a=0.):
    """Small stainless cross-head screw with a shadowed recess around it."""
    T_ = _o(p, n) @ g.R('y', a); B.a('dark', g.cyl(.0052, .0005, 0, 20).tf(T_)); B.a('steel', g.cyl(.0042, .0016, .0007, 20, seg=2).move(y=.0006).tf(T_)); B.a('dark', *[g.box(.0052 if k else .0010, .0004, .0010 if k else .0052, 0).move(y=.0013).tf(T_) for k in (0, 1)])
def _dew(x0, y1):
    """Condensation: beads on the side walls and on the glass edge, denser near the cold ledges, some of them running down."""
    r = rng('dew'); o = []; th = np.linspace(0, 2 * np.pi, 11)[:-1]; ring = lambda q: np.c_[np.cos(th) * q, np.sin(th) * q]; base = np.r_[np.c_[ring(1.), np.zeros(10)], np.c_[ring(.82), np.full(10, .32)], np.c_[ring(.45), np.full(10, .52)], [[0, 0, .58]]]; F = []
    for k in (0, 1): i = np.arange(10); j = (i + 1) % 10; F += [np.c_[i + 10 * k, j + 10 * k, j + 10 * k + 10], np.c_[i + 10 * k, j + 10 * k + 10, i + 10 * k + 10]]
    F = np.concatenate(F + [np.c_[np.arange(10) + 20, (np.arange(10) + 1) % 10 + 20, np.full(10, 30)]]); V = []; n = 0
    for sg in (-1, 1):
        y, z = r.uniform(.84, y1 - .01, 5200), r.uniform(-.50, -.050, 5200); q = g.fbm(np.c_[y, z, np.full(5200, sg * 3.)], 9, 4, seed=91); k = r.uniform(size=5200) < np.clip(-.10 + 1.1 * q, 0, .45) * (np.abs(z + .0705) > .017); y, z = y[k], z[k]; rad = np.clip(r.lognormal(-7.45, .36, len(y)), .0003, .0014); run = np.where((r.uniform(size=len(y)) < .05) & (rad > .0009), r.uniform(2, 7, len(y)), r.uniform(1., 1.35, len(y)))
        P = np.stack([np.full((len(y), 31), sg * x0) - sg * base[None, :, 2] * rad[:, None] * .9, y[:, None] + base[None, :, 1] * (rad * run)[:, None], z[:, None] + base[None, :, 0] * rad[:, None]], -1); V.append(P.reshape(-1, 3)); f = (F if sg > 0 else F[:, ::-1]); o.append((np.arange(len(y))[:, None, None] * 31 + f[None]).reshape(-1, 3) + n); n += len(y) * 31
    m = g.Mesh(np.concatenate(V), np.concatenate(o)); fn = m.fn(); c = m.V[m.F].mean(1); return (m if (fn[:, 0] * -np.sign(c[:, 0])).mean() > 0 else g.Mesh(m.V, m.F[:, ::-1])).smooth(80)
def max_exp(X, Y): return np.max([np.exp(-((X / .11) ** 2 + ((Y - y) / .07) ** 2)) for y in (.80, 1.09, 1.42, 1.74)], 0)
def fridge_door():
    """Door in closed position (hinge line x=-.40, z=0)."""
    B = Bag(); y0, y1 = .115, 1.995; B.a('fdoor', box(-.398, .398, y0, y1, -.0, .052, .007, 4)); B.a('dark', box(.352, .366, .70, 1.45, .046, .0535, .003, 2)); B.a('trim', box(.366, .372, .70, 1.45, .046, .0545, .002, 2)); B.a('liner', box(-.385, .385, y0 + .012, y1 - .012, -.012, .002, .005, 3)); o = g.rrect(.735, 1.815, .035, 8); path = np.c_[o, np.full(len(o), -.014)] + [0, 1.055, 0]; B.a('gasket', g.tube(path, 1., closed=True, profile=np.c_[np.cos(np.linspace(0, 6.283, 14, endpoint=False)) * .010, np.sin(np.linspace(0, 6.283, 14, endpoint=False)) * .0065]))
    # inner liner: raised frame with side ribs carrying the bins
    B.a('liner', box(-.33, .33, .20, 1.91, -.030, -.010, .012, 4)); [B.a('liner', box(s * .322 - .010, s * .322 + .010, .22, 1.89, -.105, -.028, .008, 3)) for s in (-1, 1)]
    for y, h in BINS:
        a, b, zz = -.309, .309, -.128; B.a('liner', box(a, b, y, y + .007, zz + .006, -.028, .002, 2), box(a - .003, b + .003, y + h - 2 * RAIL[1], y + h, zz - RAIL[0], zz + RAIL[0], .0045, 4)); B.a('clearf', box(a, b, y + .003, y + .024, zz - .001, zz + .002, .0008, 2)); B.a('liner', *[box(x - .005, x + .005, y + .003, y + h - .012, zz + .001, zz + .006, .0015, 2) for x in (a + .004, b - .004)])          # low lip and an open rail: a hand can close round it
        B.a('trim', box(a + .012, b - .012, y + h - .0128, y + h - .0072, zz - RAIL[0] - .0010, zz - RAIL[0] + .001, .0008, 2))
    B.a('clear', box(-.309, .309, 1.83, 1.836, -.118, -.03, 0)); m, tp = note('list', (.14, 1.605, -.0312), (0, 0, -1), s=.86, roll=-2.5, curl=.016, seed=2); B.a('paper', m); B.a('tape', *tp); B.a('label', lab('d1', (.24, 1.60, -.0304), (0, 0, -1), s=.5)); return B
def door_tf(a): return g.T(-.40, 0, .002) @ g.R('y', -112 * a) @ g.T(.40, 0, 0)

# ------------------------------------------------------------------ plants and scanned props
@functools.lru_cache(None)
def _model(n): return gltf.load(glob.glob(f'{M.A}/models/{n}/*.gltf')[0])
@functools.lru_cache(None)
def _small(m, i, res=512):
    """Material i of a scanned model with its maps reduced (memory)."""
    q = m.mat(i); f = lambda x: cv2.resize(np.asarray(x, np.float32), (res, res), interpolation=cv2.INTER_AREA) if isinstance(x, np.ndarray) and x.ndim >= 2 else x; return Mat(**{k: f(v) for k, v in q.__dict__.items() if k not in ('_b', 'name')})
@functools.lru_cache(None)
def ph(n, keep=None, center=True):
    """Poly Haven model parts with upright textures, optionally only nodes whose name contains one of keep.split('|'), recentred on x/z, base y=0."""
    m = _model(n); out = []
    for i, nn, mn, p in m.prims():
        if keep and not any(nn.endswith(k) for k in keep.split('|')): continue
        at_ = p['attributes']; V_ = m.acc(at_['POSITION']).astype(float); uv = m.acc(at_['TEXCOORD_0']).astype(float) * [1, -1] + [0, 1]; out.append((uvf(g.Mesh(V_, m.acc(p['indices']).reshape(-1, 3), m.acc(at_['NORMAL']).astype(float), uv).tf(m.world(i))), _small(m, next((q.get('material') for _, _, mm, q in m.prims() if 'body' in mm), p.get('material')) if n == 'korean_fire_extinguisher_01' else p.get('material'))))
    if center: A = np.concatenate([q.V for q, _ in out]); lo, hi = A.min(0), A.max(0); o = [-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2]; out = [(q.move(*o), mt) for q, mt in out]
    return out
def pot(r=.075, h=.13): return g.lathe([(0, .002), (r * .74, .0), (r * .78, .004), (r, h - .004), (r, h), (r * .93, h), (r * .92, h - .012), (0, h - .012)], 48).smooth(35)
def greenery(sc):
    r = rng('green'); T = g.T
    for i, y in enumerate((.196, .816, 1.436)):
        for j in range(6): n, k = (('calathea_orbifolia_01', '_b'), ('anthurium_botany_01', '_d'), ('calathea_orbifolia_01', '_c'), ('anthurium_botany_01', '_e'))[(i + j) % 4]; sc.add_parts(ph(n, k), T(-3.40 + .185 * j + r.uniform(-.02, .02), y - .01, -.30 + r.uniform(-.10, .08)) @ g.R('y', r.uniform(0, 360)) @ g.S(r.uniform(.72, .95) * (.85 if '_e' in k else .78)))
    sc.add(pot(.062, .11), mat('shell'), T(-.545, .908, -.37)); sc.add_parts(ph('calathea_orbifolia_01', '_e'), T(-.545, .995, -.37) @ g.R('y', 70) @ g.S(1.1)); sc.add(pot(.055, .10), mat('shell2'), T(-1.94, .908, -.40)); sc.add_parts(ph('anthurium_botany_01', '_e'), T(-1.94, .985, -.40) @ g.S(.75)); sc.add_parts(ph('planter_box_01'), T(4.75, 0, 3.10) @ g.R('y', 180) @ g.S(.88)); sc.add_parts(ph('pachira_aquatica_01', '_c'), T(4.92, .32, 3.05) @ g.R('y', 40) @ g.S(1.02)); sc.add_parts(ph('anthurium_botany_01', '_c'), T(4.55, .32, 3.08) @ g.R('y', 160) @ g.S(.62))
    sc.add(pot(.085, .15), mat('shell'), T(-.90, .768, 3.22)); sc.add_parts(ph('anthurium_botany_01', '_d'), T(-.90, .895, 3.22) @ g.S(.7))
def props(sc): sc.add_parts(ph('korean_fire_extinguisher_01'), g.T(4.93, .0, .36) @ g.R('y', -80) @ g.S(.92)); sc.add_parts(ph('medical_box'), g.T(3.35, .530, .22) @ g.R('y', 12) @ g.S(.82))

# ------------------------------------------------------------------ outside view plate
def mars_plate(W=1500, H=840, spp=20):
    """Ground-level Martian afternoon rendered once from the CC0 textures; linear HDR, cached."""
    def f():
        from ..rendering.render import Scene, Camera, render, envmap; from ..postprocessing import post
        n = 700; u = np.linspace(-1, 1, n); x = 170 * np.sign(u) * np.abs(u) ** 1.7; z = 2 + 330 * np.linspace(0, 1, n) ** 2.2; X, Z = np.meshgrid(x, z, indexing='ij'); Q = np.c_[X.ravel(), Z.ravel(), np.zeros(X.size)]; far = ss(Z, 60, 330); h = 1.2 * g.fbm(Q, .03, 5, seed=1).reshape(X.shape) + .09 * g.fbm(Q, .7, 4, seed=2, ridged=True).reshape(X.shape) + far * (46 * np.clip(g.fbm(Q, .010, 5, seed=5, ridged=True).reshape(X.shape) - .25, 0, 1)); m = gridm(np.stack([X, h, Z], -1)); m.UV = None; m = m if m.N[:, 1].mean() > 0 else g.Mesh(m.V, m.F[:, ::-1], -m.N); s = Scene(); s.add(m, M.pbr('red_sand', 4., (1., .74, .56))); r = rng('platerock')
        ht = lambda a, b: float(h[np.abs(x - a).argmin(), np.abs(z - b).argmin()])
        for k in ('moon_rock_01', 'moon_rock_03', 'moon_rock_05', 'moon_rock_07'):
            q = ph(k); L = max(np.ptp(q[0][0].V, 0)); q = [(a, Mat(color=(.30, .13, .065), rough=.9, normal=b.normal, uv=1.)) for a, b in q]; tf = []
            for _ in range(38): zz = 5 + 90 * r.uniform() ** 1.8; xx = r.uniform(-1, 1) * (3 + zz * .75); sz = r.lognormal(-1.1, .6); tf.append(g.T(xx, ht(xx, zz) - sz * .12, zz) @ g.R('y', r.uniform(0, 360)) @ g.S(sz / L))
            s.instance(q, tf)
        to = g.norm(np.array([-.55, .34, .20])); sky = lambda d: np.where(d[..., 1:2] > -.02, np.array([.50, .30, .17]) * (.55 + .75 * np.exp(-np.clip(d[..., 1:2], 0, 1) * 4)), np.array([.16, .08, .045])) + np.array([.5, .42, .36]) * np.exp(-(1 - (d @ to)[..., None]) * 14) * .5
        s.env_array(envmap(1024, sky, [(to, .6, (3.4, 2.7, 1.95))])); cam = Camera((0, 2.6, -1), (0, 3.7, 40), 26); o = render([(s.build(), cam)] * 5, None, W, H, spp, 5); D = cam.rays(W, H); col = sky(D[..., :]) * .95; dep = o['depth']; a = np.exp(-np.where(dep > 0, dep, 0) * .0042)[..., None]; im = np.where(dep[..., None] > 0, o['rgb'] * a + col * (1 - a), sky(D)); return dict(im=im.astype(np.float32))
    return cached(('marsplate', W, H, spp), f)['im']

def mars_view(W=1680, H=640, spp=20):
    """Linear picture for build(view=): the shared one of the colony shot (assets/textures/generated/mars_window.*) if it exists, otherwise the same landscape, haze and low sun rendered here once."""
    fs = [f for f in sorted(glob.glob(f'{M.A}/textures/generated/mars_window.*')) if f.rsplit('.', 1)[1] in ('npz', 'npy', 'exr', 'hdr', 'png', 'jpg')]
    if fs:
        f = fs[0]; e = f.rsplit('.', 1)[1]
        if e in ('npz', 'npy'): a = np.load(f); a = a if e == 'npy' else a[a.files[0]]
        elif e == 'exr': import mitsuba as mi; a = np.array(mi.Bitmap(f).convert(mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.Float32, False))
        else: a = cv2.imread(f, -1)[..., 2::-1]; a = a.astype(np.float32) if e == 'hdr' else srgb_lin(a.astype(np.float32) / (65535. if a.dtype == np.uint16 else 255.))
        return np.asarray(a[..., :3], np.float32)
    def f():
        from . import mars; from ..rendering.render import Scene, Camera, render
        mars.set_look(**mars.LOOK_DUSK)
        try: s = Scene(); c = Camera((-30., mars.height(np.array([-30.]), np.array([70.]))[0] + 2.6, 70.), (30., 26., 560.), 34); mars.build(s, 4., cam=c, colony_=False, rover_=False); o = render(s, c, W, H, spp, 5, volpath=True); im = mars.finish_fog(o, c, 4., **mars.HAZE_DUSK)
        finally: mars.set_look()
        return dict(im=np.asarray(im, np.float32))
    return cached(('marsview', W, H, spp), f)['im']
def srgb_lin(x): return np.where(x < .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)

# ------------------------------------------------------------------ assembly
def _static():
    """Merged static meshes per material name (cached)."""
    def f():
        B = Bag(); shell(B); window_unit(B); window_unit(B, WINDOW2, False); lived_in(B); floor(B); overhead(B); lamps(B); galley(B); farside(B); bulkheads(B); aft_hatch(B); stow(B); d = {}
        for k, v in B.items():
            uv = k in ('label', 'scr', 'paper'); m = g.join([x if uv else g.Mesh(x.V, x.F, x.N) for x in v]); d[k + '|V'], d[k + '|F'], d[k + '|N'] = m.V, m.F.astype(np.int32), m.N
            if uv: d[k + '|U'] = m.UV
        return d
    d = cached(('static', V, v_up()), f); return {k[:-2]: g.Mesh(d[k], d[k[:-1] + 'F'], d[k[:-1] + 'N'], d.get(k[:-1] + 'U')) for k in d if k.endswith('|V')}
@functools.lru_cache(None)
def _fridge(): return fridge_box(), fridge_door()
CEIL = (4.6, 4.5, 4.3)
LED = {'led_cove': (26, 18.5, 10.5), 'led_rib': (22, 15.6, 8.8), 'led_floor': (26, 17, 8), 'led_under': (52, 36, 20), 'led_grow': (30, 25, 27), 'led_door': (9, 6.0, .5), 'led_red': (5, .25, .12), 'led_green': (.3, 4.8, 1.), 'led_lock': (11, 11.4, 12)}
FRIDGE_LED = np.array([38., 49., 59.])
def strips(light):
    import mitsuba as mi; e = (np.array(list(LED.values())) * light)[None].astype(np.float32); return Mat(color=(.7, .7, .7), rough=.5, uv=1., emit={'type': 'bitmap', 'bitmap': mi.Bitmap(e), 'raw': True, 'wrap_mode': 'clamp'})
SIDE_LED = .42          # the two lamp columns next to the lip, relative to the ceiling lamp
def fridge_parts(open_=1., lamp=1., cut=False):
    """Refrigerator alone (same coordinates), e.g. for macro shots. cut=True: only what the camera inside it can see (upper compartment, without the rear wall)."""
    bx, dr = _fridge(); a = float(np.clip(open_, 0, 1)); out = []; T_ = door_tf(a); on = lamp * float(a > .015); see = lambda x: not cut or (x.V[:, 1].max() > 1.02 and x.V[:, 2].max() > -.50)
    for k, v in bx.items(): v = [x for x in v if see(x)]; v and out.append((g.join(v), k))
    for k, v in dr.items(): out.append((g.join(v).tf(T_), k))
    res = []
    for m, k in out: k = ALIAS.get(k, k); res.append((m, glow(tuple(FRIDGE_LED * on * (SIDE_LED if k == 'led_side' else 1.))) if on > 0 else mat('led_off')) if k in ('led_fridge', 'led_side') else (pal(k, m), mat('pal')) if k in PAL else (m, mat(k)))
    return res
CUT = {'shell', 'shell2', 'pad', 'pad2', 'floor', 'cab', 'dark'}          # large surfaces that keep bouncing light when they are out of frame
def _static_cut():
    """The set as the camera inside the refrigerator needs it: everything in its field of view (with margin for the move), beyond that only the big surfaces and the lamps of the neighbouring bays."""
    def f():
        d = {}
        for k, m in _static().items():
            c = m.V[m.F].mean(1); z = c[:, 2] + 1.49; see = (np.abs(c[:, 0] - .02) < .225 * z + .10) & (c[:, 1] < 1.56 + .335 * z + .10) & (c[:, 1] > 1.56 - .475 * z - .10) & (z > 1.3); keep = see | ((np.abs(c[:, 0]) < 2.45) & (k in CUT or k.startswith('led_')))
            if not keep.any(): continue
            u, inv = np.unique(m.F[keep], return_inverse=True); d[k + '|V'], d[k + '|F'], d[k + '|N'] = m.V[u], inv.reshape(-1, 3).astype(np.int32), m.N[u]
            if m.UV is not None: d[k + '|U'] = m.UV[u]
        return d
    d = cached(('cut', V, v_up(), 2), f); return {k[:-2]: g.Mesh(d[k], d[k[:-1] + 'F'], d[k[:-1] + 'N'], d.get(k[:-1] + 'U')) for k in d if k.endswith('|V')}
def _add_static(scene, parts, light):
    sm = strips(light) if light > 0 else None; keys = list(LED)
    for k, m in parts.items():
        if k == 'led_ceil': scene.add(m, glow(tuple(np.array(CEIL) * light)) if light > 0 else mat('led_off'))
        elif k in LED: scene.add(g.Mesh(m.V, m.F, m.N, np.tile([(keys.index(k) + .5) / len(keys), .5], (len(m.V), 1))), sm) if light > 0 else scene.add(m, mat('led_off'))
        elif k == 'scr': scene.add(m, screen_mat(round(light, 1)))
        else: put(scene, k, m)
@functools.lru_cache(2)
def _cut_objects(light):
    """The cut set as finished renderer meshes: they do not change during the shot, so later frames reuse them."""
    from ..rendering.render import Scene, to_mi; S = Scene(); _add_static(S, _static_cut(), light); return [to_mi(g.join(ms), mt, 900 + i) for i, (mt, ms) in enumerate(S.items.values())]
def build_cut(scene, fridge_open=1., light=1., lamp=1., view=None, view_gain=1., view_at=None):
    """Light version of build() for the camera inside the refrigerator: same place, a third of the triangles, static part converted once per process."""
    for i, o in enumerate(_cut_objects(light)): scene.light(f'set{i}', o)
    scene.add_parts(fridge_parts(fridge_open, lamp, True)); _window(scene, view, view_gain, view_at); return scene
def _window(scene, view, view_gain, view_at):
    im = mars_plate() if view is None else np.asarray(view, np.float32); import mitsuba as mi; w = 9.6; k = .5 * (1 - 3.6 / (w * im.shape[0] / im.shape[1])); q = quad((WINDOW['center'][0] + .6, 1.36, 3.6 + 4.2), (0, 0, -1), (0, 1, 0), w, 3.6, (0, k + .03, 1, 1 - k + .03))
    if view_at is not None: uc, vc, x, y, w = view_at; h_ = w * im.shape[0] / im.shape[1]; q = quad((x + (uc - .5) * w, y + (vc - .5) * h_, 7.8), (0, 0, -1), (0, 1, 0), w, h_)
    scene.add(q, Mat(color=(0, 0, 0), rough=1., uv=1., emit={'type': 'bitmap', 'bitmap': mi.Bitmap((im * view_gain).astype(np.float32)), 'raw': True, 'wrap_mode': 'clamp'}))
def build(scene, t=0., fridge_open=1., door_open=0., light=1., sun=1., view=None, plants=True, view_gain=5.5, lamp=1., view_at=None):
    """Adds the whole set to `scene` (geometry, practical lamps, window plate, sun). fridge_open/door_open 0..1 are the animated controls; t adds a very slight lamp flicker (<1 %). view_gain = brightness of the window picture (5.5 = overexposed daylight; ~1.5 keeps the Mars hills readable at night-look exposures). lamp = refrigerator lamp level. view_at = (u, v from the top, x, y, width m): that point of the picture is hung at x, y."""
    fl = 1 + .006 * np.sin(t * 17.3) * np.sin(t * 5.1)
    _add_static(scene, _static(), light * fl)
    scene.add_parts(fridge_parts(fridge_open, lamp)); o = float(np.clip(door_open, 0, 1)); D = g.T(X1 + .112, DOOR['center'][1], DOOR['center'][2] + 1.12 * smoother(o, .10, 1.)) @ g.R('y', -90)
    for k, v in airlock_door(o).items(): put(scene, k, (g.join(v) if k == 'label' or k == 'glass' else g.join([g.Mesh(x.V, x.F, x.N) for x in v])).tf(D))
    props(scene)
    if plants: greenery(scene)
    if sun > 0 or view is not None:
        _window(scene, view, view_gain, view_at); scene.sun(SUN, np.array([74., 54., 35.]) * sun, 'habsun')
    return scene
def fridge_cam(focal=35): from ..rendering.render import Camera; return Camera((.46, 1.66, 2.30), (-.04, 1.12, -.2), focal, fstop=4, focus=2.3)
def wide_cam(focal=18, aft=False):
    """aft=False looks at the airlock; aft=True looks back from the reception at the glowing fridge and the plant rack."""
    from ..rendering.render import Camera; return Camera((3.9, 1.52, 2.75), (-1.2, 1.10, .85), focal) if aft else Camera((-2.2, 1.45, 2.42), (2.4, 1.14, 1.30), focal)
def shoot(scene, cam, W=540, H=960, spp=32, depth=8, rays=3.2e6, **k):
    """render() in small passes: keeps the wavefront (and RAM) low for this heavy set."""
    from ..rendering.render import render, Scene; n = max(1, int(np.ceil(W * H * spp / rays))); ms = scene.build() if isinstance(scene, Scene) else scene; return render([(ms, cam)] * n, None, W, H, spp, depth, **k)
