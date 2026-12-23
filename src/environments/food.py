"""Hero food and packaging at real scale (metres, Y up, every item stands on y=0 centred on the origin, "front" = +Z).
  burger(melt=1, explode=0)  dia .118, height ~.108. melt 0..1 lengthens the cheese drips, explode 0..1 lifts the layers apart (animate freely).
  fries(n=46, t=None)        potato sticks standing inside carton(); same origin, so  scene.add_parts(carton() + fries(), tf).  t: see fries_tf()
  carton()                   yellow scoop carton  .105 w x .16 h x .055 d.    CARTON_LOGO = blank panel (centre, normal, w, h)
  bag(open=0)                yellow kraft delivery bag .27 w x .33 h x .15 d + twisted handle, open 0 (mouth folded over) .. 1 (mouth wide open).  BAG_LOGO = blank panel
  noodle_packet()            torn unbranded instant-noodle packet + brick + crumbs, ~.17 m along x (the only thing left in the astronaut's refrigerator)
  steam(cam,W,H,t,origin)    (H,W) density of rising vapour, composite with  comp_steam(rgb, dens, light_rgb)
All return [(Mesh, Mat)...]. Heavy arrays are cached in /dev/shm/hs_cache."""
import os, functools, hashlib, numpy as np, cv2
from scipy.spatial import cKDTree
from ..core import geo as g
from ..core.timeline import rng, smooth, lerp
from ..rendering import materials as M
from ..rendering.materials import Mat, srgb
CACHE = '/dev/shm/hs_cache'; VER = 'f3'; DETAIL = [1.]          # DETAIL[0] scales grid resolution (set by burger(detail=))
def dn(n): return max(8, int(n * DETAIL[0]))
YEL = srgb('#FFD700')
CARTON_LOGO = dict(center=(0, .062, .0245), normal=(0, .0, 1), w=.05, h=.05)          # flat blank area on the front of carton(); lift .4 mm
BAG_LOGO = dict(center=(0, .15, .0752), normal=(0, 0, 1), w=.15, h=.15)                # blank front panel of bag()

# ------------------------------------------------------------------ helpers (also used by interior.py / phone.py)
@functools.lru_cache(None)
def v_up():
    """True when render.to_mi honours the documented 'UV v up' convention (image row 0 at v=1). Detected so a later core fix does not flip our textures."""
    from ..rendering.render import to_mi, mi
    m = g.Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], [[0, 0, 1]] * 3, [[0, 0], [1, 0], [0, .25]]); uv = np.array(mi.traverse(to_mi(m, M.get('steel')))['vertex_texcoords']).reshape(-1, 2); fm = uv[0, 1] > .5
    b = np.zeros((2, 2, 3), np.float32); b[0] = 1; t = Mat(color=b)._t(b, True)['bitmap']; fb = np.array(t)[0, 0, 0] < .5; return bool(fm ^ fb)
def uvf(m):
    """Mesh whose UV is v-up -> mesh that samples images upright with the current core."""
    return m if v_up() or m.UV is None else g.Mesh(m.V, m.F, m.N, np.c_[m.UV[:, 0], 1 - m.UV[:, 1]])
def cached(key, fn):
    """fn() -> dict of arrays, stored in shared memory."""
    p = f'{CACHE}/{VER}_{hashlib.md5(str(key).encode()).hexdigest()[:14]}.npz'
    if os.path.exists(p):
        try: z = np.load(p); return {k: (z[k].astype(np.float32) if z[k].dtype == np.float16 else z[k]) for k in z.files}
        except Exception: pass
    d = fn(); os.makedirs(CACHE, exist_ok=True); q = f'{p}.{os.getpid()}.npz'; np.savez(q, **{k: (np.asarray(v, np.float16 if k in ('c', 'r') else np.float32) if np.asarray(v).dtype.kind == 'f' else np.asarray(v)) for k, v in d.items()}); os.replace(q, p); return d
def cmesh(key, fn):
    def f(): m = fn(); d = dict(V=m.V, F=m.F.astype(np.int32), N=m.N); d.update({} if m.UV is None else {'UV': m.UV}); return d
    d = cached((key, DETAIL[0]), f); return g.Mesh(d['V'], d['F'], d['N'], d.get('UV'))
def gridm(P, closed=False, uv=None, flip=False):
    """(n,m,3) grid -> smooth Mesh with UV. closed: first axis periodic (last row must NOT repeat the first; it is duplicated here for the seam)."""
    P = np.asarray(P, float)
    if closed: Q = np.concatenate([P[-1:], P, P[:1], P[1:2]]); du = (Q[2:] - Q[:-2]); P = np.concatenate([P, P[:1]])
    else: du = np.gradient(P, axis=0)
    dv = np.gradient(P, axis=1); N = np.cross(du, dv); n, m = P.shape[:2]; bad = np.linalg.norm(N, axis=-1) < 1e-14
    if bad.any(): j = np.where(bad[:, :1], 1, 0); N[:, 0] = np.where(bad[:, :1], N[:, 1], N[:, 0]); N[:, -1] = np.where(bad[:, -1:], N[:, -2], N[:, -1])
    N = g.norm(N); F = g.grid_faces(n, m); s = -1 if flip else 1
    if uv is None: U, V = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m), indexing='ij'); uv = np.stack([U, V], -1)
    return g.Mesh(P.reshape(-1, 3), F[:, ::s], (N * s).reshape(-1, 3), np.asarray(uv, float).reshape(-1, 2))
def outward(m, c=None):
    """Flip a closed-ish blob so that normals point away from its centre."""
    c = m.V.mean(0) if c is None else np.asarray(c, float); return m if ((m.V - c) * m.N).sum(1).mean() > 0 else g.Mesh(m.V, m.F[:, ::-1], -m.N, m.UV)
def worley(P, cell, seed=0, k=2, stretch=(1, 1, 1)):
    """F1..Fk distances (in cells) to jittered feature points + id hash of the nearest one."""
    Q = np.asarray(P, float) / cell / np.asarray(stretch, float); lo = np.floor(Q.min(0)).astype(int) - 2; hi = np.ceil(Q.max(0)).astype(int) + 2; I = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing='ij'), -1).reshape(-1, 3)
    if len(I) > 400000: u = np.unique(np.floor(Q).astype(int), axis=0); I = np.unique((u[:, None] + np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing='ij'), -1).reshape(-1, 3)).reshape(-1, 3), axis=0)
    r = np.random.default_rng(seed + 77); C = I + .5 + r.uniform(-.45, .45, I.shape); d, i = cKDTree(C).query(Q, k=k, workers=2); return d, r.uniform(size=len(C))[i[:, 0]]
def ss(x, a, b): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def mixc(a, b, t): return np.asarray(a) * (1 - np.asarray(t)[..., None]) + np.asarray(b) * np.asarray(t)[..., None]
def to_srgb(x): x = np.clip(x, 0, 1); return np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055).astype(np.float32)
def img(a): return np.asarray(a, np.float32).swapaxes(0, 1)[::-1].copy()     # (u,v) array -> image whose row 0 is v=1
def texgrid(n, m): return np.meshgrid((np.arange(n) + .5) / n, (np.arange(m) + .5) / m, indexing='ij')
def tmat(d, coat=0., gloss=.8, flat=0., spec=.5, bump=1., sheen=0.):
    """Mat from cached textures c (linear rgb), r (rough), b (height in metres), arrays indexed (u,v)."""
    return Mat(color=to_srgb(img(d['c'])), rough=np.clip(img(d['r']), .04, 1), bump=img(d['b']) * bump if 'b' in d else None, coat=coat, coat_gloss=gloss, flat=flat, spec=spec, sheen=sheen, uv=1.)

# ------------------------------------------------------------------ bun
RB = .0585
def bun_shape(th, s, top=True):
    """s 0..1 from the centre of the cut face, round the shoulder, to the pole."""
    if top:
        a = np.interp(s, [0, .22, .34, 1], [-np.pi / 2, -.5, 0, np.pi / 2]); H, h0, R = .047, .013, RB; c = np.maximum(np.cos(a), 0)
        r = np.where(a < 0, R * c ** .32 * .985 + R * .015 * c, R * c ** .84); y = np.where(a < 0, h0 + h0 * np.sin(a), h0 + (H - h0) * np.maximum(np.sin(a), 0) ** 1.04); r = np.where(s < .22, r * 1, r)
    else:
        a = np.interp(s, [0, .3, .5, .7, 1], [-np.pi / 2, -.55, 0, .75, np.pi / 2]); H, R = .021, RB * .985; c = np.maximum(np.cos(a), 0); r = R * c ** .3; y = H / 2 + H / 2 * np.sin(a) * np.where(a < 0, 1, .98)
    P = np.stack([r * np.cos(th), y, r * np.sin(th)], -1); sh = P.shape; Q = P.reshape(-1, 3); k = 3 if top else 11
    lf = g.fbm(Q, 17, 3, seed=k).reshape(sh[:-1]); side = ss(r, .02, .05); d = np.stack([np.cos(th), .55 * np.ones_like(th), np.sin(th)], -1)
    return P + d * (lf * .0034 * side)[..., None], r, a
def bun_mesh(top=True):
    n, m = dn(760), dn(330); th, s = np.meshgrid(np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(0.0005, .9995, m), indexing='ij'); P, r, a = bun_shape(th, s, top); m0 = gridm(P, True); Q = P.reshape(-1, 3); N = m0.N.reshape(n + 1, m, 3)[:-1]
    crust = ss(a, -.75, -.45) if top else ss(a, .95, .55) ; w = g.fbm(Q * [1, 2.1, 1], 95, 4, seed=5, ridged=True).reshape(n, m); w2 = g.fbm(Q, 260, 3, seed=6).reshape(n, m)
    d = crust * (-.00030 * np.clip(w - .62, 0, 1) * (1.5 - 1.3 * ss(a, .25, 1.)) + .00007 * w2)
    if top: d += .0007 * g.fbm(Q, 34, 2, seed=9).reshape(n, m) * crust
    f1, _ = worley(Q, .0032, 3); por = 1 - np.clip(f1[:, 0] / .62, 0, 1) ** 2; f2, _ = worley(Q, .0013, 4); d += (1 - crust) * (-.0011 * por.reshape(n, m) - .0004 * (1 - np.clip(f2[:, 0] / .6, 0, 1) ** 2).reshape(n, m) + .0004 * w2)
    return outward(gridm(P + N * d[..., None], True))
def bun_tex(top=True):
    n, m = (2560, 896) if top else (1536, 384); U, V = texgrid(n, m); P, r, a = bun_shape(U * 2 * np.pi, V, top); Q = P.reshape(-1, 3); R_ = lambda f, o, s, **k: g.fbm(Q, f, o, seed=s, **k).reshape(n, m)
    l, mid, hi, vh = R_(28, 4, 21), R_(110, 4, 22), R_(520, 3, 23), R_(1700, 2, 24); crust = ss(a, -.75, -.45) if top else ss(a, 1.0, .5)
    pale, gold, brown, dark, crumb = (srgb(x) for x in ('#F0CB8E', '#DE9C47', '#BE7124', '#8A4715', '#F3E0B8'))
    if top:
        k = np.clip(ss(a, -.25, 1.0) + .30 * l + .07 * mid, 0, 1.25); c = mixc(pale, gold, ss(k, .02, .34)); c = mixc(c, brown, ss(k, .3, .82)); c = mixc(c, dark, .6 * ss(k + .25 * mid, .86, 1.25)); rough = lerp(.55, .27, ss(k, .1, .6)) + .10 * mid + .08 * hi
    else:
        k = np.clip(.45 + .4 * l + .15 * mid - .35 * ss(a, .1, .6) + .25 * ss(-a, .3, .8), 0, 1); c = mixc(pale, gold, k); c = mixc(c, brown, .5 * ss(-a, .5, 1)); rough = .58 + .1 * mid
    wr = np.clip(g.fbm(Q * [1, 2.1, 1], 95, 4, seed=5, ridged=True).reshape(n, m) - .62, 0, 1); c = c * (1 - .30 * wr * 2)[..., None] * (1 + .10 * hi + .10 * vh)[..., None]
    sp, sid = worley(Q, .0021, 31); fre = ss(sp[:, 0].reshape(n, m), .26, .12) * (sid.reshape(n, m) > .72); c = mixc(c, c * [.62, .5, .42], fre * .7)
    f1, _ = worley(Q, .0032, 3); f2, _ = worley(Q, .0013, 4); pr = np.clip(1.25 - f1[:, 0] / .62, 0, 1).reshape(n, m) * .7 + .3 * np.clip(1.2 - f2[:, 0] / .6, 0, 1).reshape(n, m); toast = np.clip(.35 + .9 * l + .5 * mid + .8 * ss(r, .045, .056), 0, 1); cr = mixc(crumb, srgb('#C98B45'), toast * .8) * (1 - .45 * pr)[..., None]
    c = mixc(cr, c, crust); rough = np.where(crust > .5, rough, .85); b = crust * (.00003 * hi + .00002 * vh) + (1 - crust) * .00008 * hi; return dict(c=c, r=rough, b=b)
@functools.lru_cache(None)
def bun_mat(top): return tmat(cached(('buntex', top), lambda: bun_tex(top)), coat=.55 if top else .08, gloss=.82, flat=.35)
def seed_mesh(k=0):
    n, m = 22, 13; u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(0, np.pi, m), indexing='ij'); x = -np.cos(v); w = np.sin(v) ** 1.05 * (1 - .42 * x) * (1 + .03 * k); P = np.stack([w * np.cos(u) * .00098, w * np.sin(u) * .00052 + .00003 * k * x * x, x * .00172 * (1 + .04 * k)], -1); return outward(gridm(P, True))
def dome_points(n, amin, seed, sep):
    """Poisson-ish points on the crown: positions, normals."""
    q0 = DETAIL[0]; DETAIL[0] = .6; bm = cmesh(('bun', True), lambda: bun_mesh(True)); DETAIL[0] = q0; r = rng(f'dome{seed}'); up = (bm.N[:, 1] > amin) & (bm.V[:, 1] > .017); i = np.flatnonzero(up); w = np.linalg.norm(bm.V[i][:, [0, 2]], axis=1) + .002; i = r.choice(i, 14000, p=w / w.sum()); keep = []; P = bm.V[i]; pr = np.clip((bm.N[i, 1] - amin) * 2.0 + .10, 0, 1); ok = r.uniform(size=len(i)) < pr; P = P[ok]; i = i[ok]
    for q in range(len(P)):
        if not keep or np.min(np.linalg.norm(P[keep] - P[q], axis=1)) > sep * r.uniform(.8, 1.6): keep.append(q)
        if len(keep) >= n: break
    return P[keep], bm.N[i[keep]]
def seeds(n=330):
    P, N = dome_points(n, .16, 1, .0026); r = rng('seeds'); out = [[], [], []]; sm = [seed_mesh(k) for k in (-1, 0, 1, 2)]
    for p, nn in zip(P, N):
        t = g.norm(np.cross(nn, r.normal(size=3))); t = g.norm(t + nn * r.normal() * .16); F = g.frame(t, nn); F[:3, 3] = p + nn * r.uniform(.00012, .00042); k = r.uniform(.88, 1.16); out[r.choice(3, p=[.55, .35, .10])].append(sm[r.integers(4)].tf(F @ g.S(k)))
    return [(g.join(o), seed_mat(i)) for i, o in enumerate(out) if o]
@functools.lru_cache(None)
def seed_mat(i): return Mat(color=srgb(('#F1E2BD', '#E3C283', '#B27B3C')[i]), rough=.38, coat=.35, coat_gloss=.8, flat=.5)

# ------------------------------------------------------------------ patty
RP, HP = .0600, .0205
def patty_base(th, s):
    a = (s - .5) * np.pi; c = np.maximum(np.cos(a), 0); r = RP * c ** .28; y = HP / 2 + HP / 2 * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .9; rl = rim(th); return np.stack([r * rl * np.cos(th), y + .0012 * g.fbm(np.stack([r * np.cos(th), 0 * r, r * np.sin(th)], -1).reshape(-1, 3), 40, 2, seed=44).reshape(th.shape) * ss(c, 0, .3), r * rl * np.sin(th)], -1), a
def rim(th): sh = np.shape(th); return 1 + .035 * g.fbm(np.c_[np.cos(th).ravel(), np.sin(th).ravel(), np.zeros(np.size(th))], 2.2, 3, seed=41).reshape(sh)
def meat(Q):
    """Ground-beef relief: strands/nodules at two scales. -> height 0..1, crack 0..1, id"""
    W = Q + .0011 * np.stack([g.fbm(Q, 210, 2, seed=s) for s in (51, 52, 53)], 1); f, i = worley(W, .0054, 5, 2, (1.25, .8, 1.25)); n1 = 1 - np.clip(f[:, 0] / .8, 0, 1) ** 2; cr = ss(f[:, 1] - f[:, 0], .22, .0); f2, i2 = worley(W, .0023, 6, 2); n2 = 1 - np.clip(f2[:, 0] / .75, 0, 1) ** 2; return .62 * n1 + .38 * n2, np.maximum(cr, .6 * ss(f2[:, 1] - f2[:, 0], .2, 0)), .6 * i + .4 * i2
def patty_mesh():
    n, m = dn(1500), dn(270); th, s = np.meshgrid(np.linspace(0, 2 * np.pi, n, endpoint=False), .02 + .96 * np.linspace(0, 1, m), indexing='ij'); P, a = patty_base(th, s); N = gridm(P, True).N.reshape(n + 1, m, 3)[:-1]; N = N * np.sign((N * (P - [0, HP / 2, 0])).sum(-1, keepdims=True)); Q = P.reshape(-1, 3)
    h, cr, _ = meat(Q); f = g.fbm(Q, 620, 3, seed=55); big = g.fbm(Q, 75, 3, seed=56); hole = ss(g.fbm(Q, 130, 2, seed=57), .28, .5); d = .0030 * (h - .55) - .0013 * cr + .00042 * f + .0019 * big - .0022 * hole; return outward(gridm(P + N * d.reshape(n, m)[..., None], True))
def patty_tex():
    n, m = 2560, 640; U, V = texgrid(n, m); P, a = patty_base(U * 2 * np.pi, .02 + .96 * V); Q = P.reshape(-1, 3); h, cr, i = meat(Q); R_ = lambda f, o, s: g.fbm(Q, f, o, seed=s); l, md, hi = R_(45, 3, 61), R_(240, 4, 62), R_(1200, 2, 63); hole = ss(g.fbm(Q, 130, 2, seed=57), .28, .5)
    flesh, tan, red, char = (srgb(x) for x in ('#6B3D24', '#94603C', '#57261A', '#1B100B')); c = mixc(flesh, tan, np.clip(i * 1.1 - .25 + .5 * md, 0, 1)); c = mixc(c, red, np.clip(cr * .75 + hole, 0, 1)); y = Q[:, 1] / HP; ch = ss(h + .7 * l + .35 * md + .55 * np.abs(y - .5) * 2, .72, 1.25); c = mixc(c, char, .9 * ch)
    fat = ss(R_(300, 2, 65), .34, .5) * (1 - ch); c = mixc(c, srgb('#C79A6C'), fat * .55) * (1 + .22 * hi)[:, None]; r = np.clip(.40 + .22 * ch - .18 * cr + .28 * l + .15 * hi, .16, .85); return dict(c=c.reshape(n, m, 3), r=r.reshape(n, m), b=(.00007 * hi + .00010 * md).reshape(n, m))
@functools.lru_cache(None)
def patty_mat(): return tmat(cached('pattytex', patty_tex), coat=.55, gloss=.78, flat=.15)

# ------------------------------------------------------------------ cheese (melted slice draped over the patty)
def cheese_mesh(melt=1., rot=.5, seed=0, Rp=RP, y0=0.):
    n, mo, mr, mi_ = dn(1200), dn(150), 12, dn(50); th = np.linspace(0, 2 * np.pi, n, endpoint=False); r = rng(f'cheese{seed}'); c, s = np.abs(np.cos(th - rot)), np.abs(np.sin(th - rot)); p = 5; a = .0625; L = a / (c ** p + s ** p) ** (1 / p); circ = np.c_[np.cos(th), np.sin(th), np.full(n, seed * 3.1)]
    L = L + melt * (.0030 * g.fbm(circ, 2.6, 3, seed=71 + seed) + .0016 * g.fbm(circ, 7, 2, seed=72 + seed))
    for _ in range(13): t0 = r.uniform(0, 2 * np.pi); w = r.uniform(.045, .095); dd = np.angle(np.exp(1j * (th - t0))); L = L + melt * r.uniform(.002, .0085) * np.exp(-np.abs(dd / w) ** 2.4)
    rr = Rp * rim(th); r1 = rr - .0052; rb = .0062; amax = 1.50; q = np.linspace(0, 1, mo) ** .8; S_ = L[:, None] * q; TH = .0026 * (1 + .30 * ss(S_, L[:, None] - .009, L[:, None] - .002)) * (1 - .15 * melt)
    def path(S__):
        x = S__ - r1[:, None]; an = np.clip(x / rb, 0, amax); R_ = np.where(x <= 0, S__, r1[:, None] + rb * np.sin(an)); Y_ = np.where(x <= 0, 0, -rb * (1 - np.cos(an))); ex = np.maximum(x - rb * amax, 0); R_ = R_ + ex * np.cos(amax) + .0016 * ss(ex, .004, .018); Y_ = Y_ - ex * np.sin(amax); nr = np.sin(an); ny = np.cos(an); return R_, Y_, nr, ny
    R0, Y0, nr, ny = path(S_); Qx = np.stack([R0 * np.cos(th)[:, None], Y0, R0 * np.sin(th)[:, None]], -1).reshape(-1, 3); bump = (.0011 * g.fbm(Qx, 70, 3, seed=74 + seed) + .0004 * g.fbm(Qx, 230, 2, seed=75)).reshape(n, mo); o = TH / 2 + bump; out = np.stack([R0 + nr * o, Y0 + ny * o], -1); inn = np.stack([R0 + nr * (bump - TH / 2), Y0 + ny * (bump - TH / 2)], -1)
    e_o, e_i = out[:, -1], inn[:, -1]; mid = (e_o + e_i) / 2; v = (e_o - e_i) / 2; tx = np.stack([v[:, 1], -v[:, 0]], -1); fi = np.linspace(0, np.pi, mr + 2)[1:-1]; rim_ = mid[:, None] + v[:, None] * np.cos(fi)[None, :, None] + tx[:, None] * np.sin(fi)[None, :, None] * 1.1; sec = np.concatenate([out, rim_, inn[:, ::-1][:, :mi_]], 1)
    P = np.stack([sec[..., 0] * np.cos(th)[:, None], sec[..., 1] + y0, sec[..., 0] * np.sin(th)[:, None]], -1); k = np.r_[S_.mean(0) / .07, 1 + np.arange(mr) * .002, 1.03 + np.arange(mi_) * .002]; U, V = np.meshgrid(np.linspace(0, 1, n + 1), k / 1.3, indexing='ij'); m = gridm(P, True, np.stack([U, V], -1)); return outward(m, (0, y0 - .06, 0)) if m.N[mo // 3, 1] < 0 else m
@functools.lru_cache(None)
def cheese_mat():
    def f(): n, m = 1024, 512; U, V = texgrid(n, m); Q = np.c_[np.cos(U * 2 * np.pi).ravel(), np.sin(U * 2 * np.pi).ravel(), V.ravel() * 4]; l = g.fbm(Q, 3, 4, seed=81).reshape(n, m); h = g.fbm(Q, 40, 3, seed=82).reshape(n, m); c = mixc(srgb('#FFB21E'), srgb('#F58A07'), np.clip(.45 + 1.1 * l, 0, 1)) * (1 + .05 * h)[..., None]; return dict(c=c, r=.30 + .22 * l + .08 * h, b=.00001 * h)
    return tmat(cached('cheesetex', f), coat=.5, gloss=.86, flat=1.)

# ------------------------------------------------------------------ lettuce
def lettuce_sheet(seed, th0, span, r0=.030, Re=.0675, drop=.005, amp=1.):
    """Frilly leaf: excess margin length is taken up by ruffles at three nested wavelengths (19 / 8 / 3.4 mm)."""
    n, m = dn(1150), dn(90); th = np.linspace(0, 1, n); T_ = th0 + span * (th - .5); v = np.linspace(0, 1, m) ** .7; c1 = np.c_[T_, np.full(n, seed * 5.), np.zeros(n)]; nz = lambda f, o, k: g.fbm(c1, f, o, seed=k)
    edge = (Re + .0060 * nz(1.5, 3, 90) + .0010 * nz(26, 3, 91)) * (1 - .42 * np.abs(2 * th - 1) ** 5); R_ = r0 + (edge[:, None] - r0) * v; V_ = np.broadcast_to(v, R_.shape)
    p1, p2, p3 = ((k * T_ + w * nz(f, 2, q))[:, None] + e * V_ ** 2 for k, w, f, q, e in ((15, 8.5, 1.7, 92, .9), (43, 11, 2.9, 93, -1.3), (118, 14, 6, 96, 1.0))); am = np.clip(1 + 1.1 * nz(3.1, 2, 94), .3, 1.7)[:, None]; am2 = np.clip(1 + 1.3 * nz(6, 2, 95), .25, 1.9)[:, None]
    A1 = amp * .0060 * ss(V_, .25, .95) * am; A2 = .0030 * ss(V_, .62, 1.02) * am2; A3 = .00115 * ss(V_, .84, 1) * am2; y = A1 * np.sin(p1) + A2 * np.sin(p2) + A3 * np.sin(p3); dt = -.16 * A1 * np.sin(2 * p1) + .62 * A2 * np.cos(p2 + .5) + .8 * A3 * np.cos(p3); dr = -.14 * A1 * (1 - np.cos(2 * p1)) + .30 * A2 * np.sin(p2 + 1.9) + .35 * A3 * np.sin(p3 + 2)
    y = y - drop * ss(R_, .050, .070) + .0035 * ss(V_, .8, 1) * (nz(4, 2, 99)[:, None] + .1); RR = R_ + dr; x = np.stack([RR * np.cos(T_)[:, None] - dt * np.sin(T_)[:, None], y, RR * np.sin(T_)[:, None] + dt * np.cos(T_)[:, None]], -1)
    q = np.c_[np.broadcast_to((T_ * .066)[:, None], R_.shape).ravel(), (V_ * .05).ravel(), np.full(n * m, seed * .7)]; f, _ = worley(q, .0052, 7 + seed, 2); puck = (np.clip(f[:, 1] - f[:, 0], 0, .8) ** .7).reshape(n, m); N = gridm(x).N.reshape(n, m, 3); x = x + N * ((.0008 * g.fbm(q, 130, 3, seed=88).reshape(n, m) + .0016 * puck) * ss(V_, 0, .4) * ss(V_, 1.05, .85))[..., None]
    return gridm(x, uv=np.stack(np.meshgrid(th, v, indexing='ij'), -1))
@functools.lru_cache(None)
def lettuce_mat(seed, span):
    def f():
        n, m = 1400, 320; U, V = texgrid(n, m); T_ = span * (U - .5); q = np.c_[(T_ * .066).ravel(), (V * .05).ravel(), np.full(n * m, seed * .7)]; fw, _ = worley(q, .0052, 7 + seed, 2); vein = ss(fw[:, 1] - fw[:, 0], .16, 0).reshape(n, m); fw2, _ = worley(q, .0019, 9 + seed, 2); v2 = ss(fw2[:, 1] - fw2[:, 0], .13, 0).reshape(n, m); l = g.fbm(q, 60, 4, seed=97).reshape(n, m); h = g.fbm(q, 900, 2, seed=98).reshape(n, m); k = np.clip(V + .35 * l, 0, 1.2)
        c = mixc(srgb('#EEF3C6'), srgb('#CFE584'), ss(k, .2, .55)); c = mixc(c, srgb('#A3C750'), ss(k, .5, .85)); c = mixc(c, srgb('#67992F'), ss(k + .35 * l, .82, 1.12)); c = mixc(c, srgb('#EAF2C2'), np.clip(vein * .85 + v2 * .28, 0, 1) * (1 - .35 * V)); c = c * (1.02 + 1.1 * g.fbm(q, 24, 3, seed=89).reshape(n, m) - .30 * np.clip(fw[:, 1] - fw[:, 0], 0, .6).reshape(n, m))[..., None]; return dict(c=c * (1 + .12 * h)[..., None], r=.38 + .15 * l + .05 * h, b=-.00028 * vein - .00007 * v2 + .00002 * h)
    d = cached(('lettex7', seed, span), f); a = tmat(d, coat=.2, gloss=.82); t = to_srgb(img(d['c'] * [1.05, 1.1, .55])); b = a._d(); return Mat(raw={'type': 'blendbsdf', 'weight': .5, 'a': b, 'b': {'type': 'principledthin', 'base_color': a._t(t, False), 'roughness': .6, 'diff_trans': 1.35, 'eta': 1.3}}, uv=1.)

# ------------------------------------------------------------------ tomato, onion, pickle, droplets
def slice_mesh(R=.0365, h=.0068, seed=0, wav=0.):
    n, m = dn(420), 60; th, s = np.meshgrid(np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(-1, 1, m), indexing='ij'); k = np.abs(s); r = np.where(k > .35, R - .0004 - (k - .35) / .65 * (R - .0005), R - .0004 * (k / .35) ** 2); y = np.where(k > .35, np.sign(s) * h / 2, h / 2 * np.sin(s / .35 * np.pi / 2)); r = r * (1 - .055 * (y / h + .5) * (h > .005)); lob = 1 + .022 * np.cos(5 * th + seed) + .02 * g.fbm(np.c_[np.cos(th).ravel(), np.sin(th).ravel(), np.full(th.size, seed)], 1.6, 2, seed=101).reshape(th.shape); P = np.stack([r * lob * np.cos(th), y, r * lob * np.sin(th)], -1)
    P[..., 1] += .0003 * g.fbm(P.reshape(-1, 3), 200, 3, seed=102).reshape(th.shape) * (k > .35) + wav * np.sin(r * 2 * np.pi / .0034) * (k > .35) * ss(k, .35, .45)
    return outward(gridm(P, True))
@functools.lru_cache(None)
def tomato_mat():
    def f():
        n, m = 1024, 512; U, V = texgrid(n, m); th = U * 2 * np.pi; k = np.abs(V * 2 - 1); r = np.where(k > .35, 1 - (k - .35) / .65, 1); Q = np.c_[(r * np.cos(th)).ravel(), (r * np.sin(th)).ravel(), np.sign(V - .5).ravel()]; l, h = g.fbm(Q, 3, 4, seed=103).reshape(n, m), g.fbm(Q, 26, 3, seed=104).reshape(n, m); sect = np.abs(np.sin(th * 2.5 + .4 * l)); loc = ss(r, .32, .42) * ss(r, .84, .74) * ss(sect, .3, .5)
        c = mixc(srgb('#D8341C'), srgb('#EE6A45'), np.clip(.4 + .8 * h, 0, 1)); c = mixc(c, srgb('#C2410F'), loc * .8); c = mixc(c, srgb('#F0A070'), ss(r, .3, .1) * .6); skin = ss(k, .40, .34); fl = g.fbm(Q, 90, 2, seed=105).reshape(n, m); sk = mixc(srgb('#B3170C'), srgb('#D93A14'), np.clip(.5 + 1.2 * l + .35 * h, 0, 1)); sk = mixc(sk, srgb('#E88A3C'), ss(fl, .3, .5) * .35); c = mixc(c, sk, skin); c = mixc(c, srgb('#E9A27C'), ss(k, .33, .40) * ss(k, .50, .42) * .6); return dict(c=c, r=np.where(skin > .5, .16, .24) + .06 * h, b=(.00012 * h - .0004 * loc) * (1 - skin))
    return tmat(cached('tomtex3', f), coat=.45, gloss=.9, flat=.8)
def onion_ring(R, seed):
    n, m = 300, 26; th, a = np.meshgrid(np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(0, 2 * np.pi, m), indexing='ij'); c = np.c_[np.cos(th).ravel(), np.sin(th).ravel(), np.full(th.size, seed)]; w = 1 + .05 * g.fbm(c, 1.5, 3, seed=111).reshape(th.shape); y = .0010 * g.fbm(c, 1.9, 2, seed=112).reshape(th.shape); ca, sa = np.cos(a), np.sin(a); rr = (R * w + .0011 * np.sign(ca) * np.abs(ca) ** .7) ; return outward(gridm(np.stack([rr * np.cos(th), y + .0019 * np.sign(sa) * np.abs(sa) ** .6, rr * np.sin(th)], -1), True), None) if 0 else gridm(np.stack([rr * np.cos(th), y + .0019 * np.sign(sa) * np.abs(sa) ** .6, rr * np.sin(th)], -1), True, flip=True)
@functools.lru_cache(None)
def onion_mat():
    def f(): n, m = 512, 128; U, V = texgrid(n, m); a = V * 2 * np.pi; h = g.fbm(np.c_[np.cos(U * 6.283).ravel() * 9, np.sin(U * 6.283).ravel() * 9, V.ravel() * 9], 1.4, 3, seed=113).reshape(n, m); o = ss(np.cos(a), .45, .95); st = g.fbm(np.c_[np.cos(U * 6.283).ravel() * 90, np.sin(U * 6.283).ravel() * 90, V.ravel() * 3], 1., 3, seed=114).reshape(n, m); c = mixc(srgb('#F8F1F1'), srgb('#EBD3DF'), np.clip(.5 + h, 0, 1)); c = mixc(c, mixc(srgb('#7C2358'), srgb('#C77FA8'), np.clip(.35 + 1.1 * st + .8 * h, 0, 1)), o * .9); return dict(c=c, r=.24 + .06 * h, b=.00003 * h)
    return tmat(cached('oniontex2', f), coat=.6, gloss=.92, flat=1.)
@functools.lru_cache(None)
def pickle_mat():
    def f(): n, m = 512, 256; U, V = texgrid(n, m); th = U * 6.283; k = np.abs(V * 2 - 1); r = np.where(k > .35, 1 - (k - .35) / .65, 1); h = g.fbm(np.c_[(r * np.cos(th)).ravel(), (r * np.sin(th)).ravel(), V.ravel()], 9, 4, seed=121).reshape(n, m); c = mixc(srgb('#A9B24A'), srgb('#8A9A34'), np.clip(.5 + h, 0, 1)); c = mixc(c, srgb('#C6C878'), ss(r, .55, .2)); c = mixc(c, mixc(srgb('#4A6420'), srgb('#8B9A3C'), np.clip(.4 + 1.6 * h, 0, 1)), ss(r, .86, .97) * .9); return dict(c=c, r=.26 + .08 * h, b=.00004 * h)
    return tmat(cached('pickletex2', f), coat=.7, gloss=.92, flat=.8)
def droplets(m, n, seed, pick, rmin=.00028, rmax=.00085):
    """Water beads sitting on mesh m where pick(V,N) holds."""
    r = rng(f'drop{seed}'); i = np.flatnonzero(pick(m.V, m.N)); 
    if len(i) == 0: return None
    i = r.choice(i, n); s = g.sphere(1, 14, 9).smooth(80); out = []
    for q in i: R_ = rmin + (rmax - rmin) * r.uniform() ** 2.6; F = g.frame(m.N[q], (0, 1, .01)); F[:3, 3] = m.V[q] + m.N[q] * R_ * .18; out.append(s.tf(F @ g.S(R_, R_ * r.uniform(1, 1.35), R_ * .62)))
    return g.join(out)
@functools.lru_cache(None)
def water(): return Mat(color=(.98, .99, .99), trans=1., rough=0., ior=1.33)

# ------------------------------------------------------------------ burger assembly
def layers(melt=1., detail=.6):
    """Ordered [(name, y_offset, parts)] from bottom to top."""
    DETAIL[0] = float(detail)
    try: return _layers(melt)
    finally: DETAIL[0] = 1.
def _layers(melt):
    out = [('heel', 0., [(cmesh(('bun', False), lambda: bun_mesh(False)), bun_mat(False))])]; y = .0205; sp = [(.55, 2.5), (2.45, 2.6), (4.5, 2.7), (6.1, 2.4), (1.5, 2.3)]
    L = [cmesh(('let7', i, t, s), lambda: lettuce_sheet(i, t, s, drop=(.0065, .005, .006, .005, .002)[i], amp=1. + .06 * i)).move(y=(0, .0008, .0004, .0016, .0034)[i]) for i, (t, s) in enumerate(sp)]; vis = lambda V, N: (np.hypot(V[:, 0], V[:, 2]) > .052) & (np.abs(N[:, 1]) < .95)
    let = [(m, lettuce_mat(i, s[1])) for i, (m, s) in enumerate(zip(L, sp))]; let.append((cmesh('ldrop7', lambda: g.join([droplets(m, 40, i, vis) for i, m in enumerate(L)])), water())); out.append(('lettuce', y + .0025, let)); y += .0085
    tm = [cmesh(('tom3', i), lambda: slice_mesh(seed=i)).tf(g.T(.0225 * np.cos(a), .0034 + dy, .0225 * np.sin(a)) @ g.R('z', tl) @ g.R('y', 40 * i)) for i, (a, dy, tl) in enumerate(((.95, 0, 2.5), (2.45, .0019, -4), (4.6, .0004, 2)))]; tom = [(m, tomato_mat()) for m in tm]; tom.append((cmesh('tdrop3', lambda: g.join([droplets(m, 26, 9 + i, lambda V, N: (np.abs(N[:, 1]) < .8) & (np.hypot(V[:, 0], V[:, 2]) > .05), .0003, .0010) for i, m in enumerate(tm)])), water())); out.append(('tomato', y, tom)); y += .0088
    pm = cmesh('patty', patty_mesh); out.append(('patty', y, [(pm, patty_mat())])); y += HP + .0008
    ch = cmesh(('cheese', round(float(melt), 3)), lambda: cheese_mesh(melt, .62)); out.append(('cheese', y + .0012, [(ch, cheese_mat())])); y += .0026
    r = rng('onion'); on = [cmesh(('on', i), lambda: onion_ring(R, i)).tf(g.T(x, .0024 + i * .0012, z) @ g.R('x', a) @ g.R('z', b)) for i, (R, x, z, a, b) in enumerate(((.036, .013, .010, 1.5, 2), (.031, -.021, .008, -2, 1), (.025, .012, -.018, 1, -2), (.040, -.004, .012, 1, 1)))]; pk = [cmesh(('pk', i), lambda: slice_mesh(.0175, .0034, i, .00035)).tf(g.T(x, .0020, z) @ g.R('x', a) @ g.R('z', b)) for i, (x, z, a, b) in enumerate(((.026, .031, 5, -2), (-.035, .026, 4, 3), (.044, -.010, 0, -5), (-.012, .038, 6, 0), (-.03, -.03, 0, 0)))]
    out.append(('onion', y, [(g.join(on), onion_mat()), (g.join(pk), pickle_mat())])); y += .0030; out.append(('crown', y, [(cmesh(('bun', True), lambda: bun_mesh(True)), bun_mat(True))] + seeds())); return out
def burger(melt=1., explode=0., tilt=1.5, detail=.6):
    """Complete burger. explode (0..1) separates the layers by up to 3 cm each; melt changes the cheese drips.
    detail .6 (1.2 M triangles) holds up to ~600 px of burger on screen, 1.0 (3.5 M) for full-frame 1080 px macros, .3 for hand-held distance."""
    out = []
    for i, (n, y, ps) in enumerate(layers(melt, detail)): tf = g.T(0, y + i * .03 * explode, 0) @ (g.R('x', tilt) @ g.R('z', -1.2 * tilt) if n == 'crown' else np.eye(4)); out += [(m.tf(tf), mt) for m, mt in ps]
    return [(uvf(m), mt) for m, mt in out if m is not None]

# ------------------------------------------------------------------ fries + carton
FW = .0088; NF = 10
def fry_ring(p, m):
    """Superellipse (unit width) sampled uniformly by arc length."""
    a = np.linspace(0, 2 * np.pi, 4001); c, q = np.cos(a), np.sin(a); X = np.sign(c) * np.abs(c) ** (2 / p) / 2; Y = np.sign(q) * np.abs(q) ** (2 / p) / 2; L = np.r_[0, np.cumsum(np.hypot(np.diff(X), np.diff(Y)))]; t = np.asarray(m, float) if np.ndim(m) else np.arange(m) / m; return np.interp(t * L[-1], L, X), np.interp(t * L[-1], L, Y)
def edge_xy(X, Y): return ss(np.minimum(np.abs(X), np.abs(Y)) * 2, .62, .90)
def fry_one(k):
    r = rng(f'fry{k}'); n, m = 112, 40; L = [.118, .104, .112, .092, .122, .098, .086, .108, .115, .100][k]; w, h = FW * r.uniform(.86, 1.1), FW * r.uniform(.84, 1.06); u = np.linspace(0, 1, n); p = r.uniform(5, 7.5)
    X, Y = fry_ring(p, m); ed = edge_xy(X, Y)[:, None]; X, Y = X * (1 - .13 * (1 - (2 * Y) ** 2)), Y * (1 - .13 * (1 - (2 * X) ** 2))
    e = np.minimum(u, 1 - u) * L; tp = np.sqrt(np.clip(1 - (1 - np.clip(e / .0016, 0, 1)) ** 2, 0, 1)); tp = np.maximum(tp, .02); cv = r.uniform(-.0045, .0045); cu = r.uniform(-.0055, .0055); tw = np.radians(r.uniform(-16, 16)) * (u - .5); wx = w * (1 + .07 * np.sin(u * r.uniform(3, 7) + r.uniform(0, 6))) * tp; wy = h * (1 + .07 * np.sin(u * r.uniform(3, 7) + r.uniform(0, 6))) * tp
    x, y = X[None] * wx[:, None], Y[None] * wy[:, None]; x, y = x * np.cos(tw)[:, None] - y * np.sin(tw)[:, None], x * np.sin(tw)[:, None] + y * np.cos(tw)[:, None]; sk = r.uniform(-.35, .35); z = (u[:, None] * L + (x * sk + y * r.uniform(-.3, .3)) * (np.abs(2 * u - 1) ** 6)[:, None]); bow = (1 - (2 * u - 1) ** 2)[:, None]; P = np.stack([x + cv * bow, z, y + cu * bow], -1).transpose(1, 0, 2)
    m0 = gridm(P, True); N = m0.N.reshape(m + 1, n, 3)[:-1]; Q = P.reshape(-1, 3) + k * .37; b = g.fbm(Q, 190, 3, seed=131).reshape(m, n); f = g.fbm(Q, 900, 3, seed=132).reshape(m, n); fw, _ = worley(Q, .0036, 133, 1 + 1); bl = (1 - np.clip(fw[:, 0] / .5, 0, 1) ** 2).reshape(m, n) * ss(g.fbm(Q, 90, 2, seed=134), .05, .3).reshape(m, n); d = .00085 * b + (.00010 + .00030 * ed) * f + .00060 * bl
    U, V = np.meshgrid(np.linspace(0, 1, m + 1), np.linspace(0, 1, n), indexing='ij'); return outward(gridm(P + N * d[..., None], True, np.stack([V, (k + .02 + .96 * U) / NF], -1)))
def fry_tex():
    n, m = 768, 176; C, R_, B = [], [], []
    for k in range(NF):
        U, V = np.meshgrid((np.arange(n) + .5) / n, (np.arange(m) + .5) / m, indexing='ij'); X, Y = fry_ring(6.2, np.clip((V - .02) / .96, 0, 1)); Q = np.c_[(X * FW).ravel(), (U * .11).ravel(), (Y * FW).ravel()] + k * .37; ed = edge_xy(X, Y); en = ss(np.abs(2 * U - 1), .86, .99); l, md, hi = (g.fbm(Q, f, o, seed=s).reshape(n, m) for f, o, s in ((60, 4, 135), (330, 4, 136), (1900, 3, 137)))
        t = np.clip(.40 + .75 * l + .40 * md + .42 * ed + .55 * en + [.0, .1, -.08, .14, .02, -.05, .2, .06, -.1, .1][k], 0, 1.3); c = mixc(srgb('#FBDD84'), srgb('#F2B632'), ss(t, .05, .5)); c = mixc(c, srgb('#D88A22'), ss(t, .5, .95)); c = mixc(c, srgb('#8E4E18'), ss(t + .3 * md, .98, 1.4)); sp = ss(g.fbm(Q, 700, 2, seed=138), .36, .5).reshape(n, m); c = mixc(c, srgb('#FBE9B4'), sp * .5 * ed); C.append(c * (1 + .10 * hi)[..., None]); R_.append(.46 - .18 * ss(md, 0, .4) + .1 * hi - .1 * sp); B.append(.00005 * hi * (1 + 2 * ed) + .00006 * md)
    return dict(c=np.concatenate(C, 1), r=np.concatenate(R_, 1), b=np.concatenate(B, 1))
@functools.lru_cache(None)
def fry_mat(): return tmat(cached('frytex5', fry_tex), coat=.5, gloss=.8, flat=.6)
@functools.lru_cache(None)
def salt_mat(): return Mat(color=(.93, .93, .92), rough=.16, coat=1., coat_gloss=.95, flat=1.)
def carton_ring(u, y, inset=0.):
    """Outline point of the carton at perimeter u (0..1, 0 = +X crease, .25 front, .5 = -X crease, .75 back) and height y."""
    k = y / .16; W = lerp(.034, .0545, k) - inset; f = lerp(.0170, .0275, k) - inset; b = lerp(.0170, .0275, k) - inset; a = u * 2 * np.pi; c, s_ = np.cos(a), np.sin(a); z = np.where(s_ > 0, f, b) * np.sign(s_) * np.abs(s_) ** .86; return W * np.sign(c) * np.abs(c) ** .92, z
def carton_top(u): s_ = np.sin(u * 2 * np.pi); return np.where(s_ > 0, .098 - .022 * np.clip(s_, 0, 1) ** 1.4, .098 + .044 * np.clip(-s_, 0, 1) ** .8)
@functools.lru_cache(None)
def carton_mats():
    def f():
        n, m = 1536, 768; U, V = texgrid(n, m); Q = np.c_[(U * .26).ravel(), (V * .16).ravel(), np.zeros(n * m)]; fib = g.fbm(Q * [1, .35, 1], 2600, 3, seed=141).reshape(n, m); l = g.fbm(Q, 30, 4, seed=142).reshape(n, m); x = np.abs(U - .25); c = np.broadcast_to(YEL, (n, m, 3)).copy(); st = (np.sin((V * 9 + np.abs(U * 2 % 1 - .5) * 6) * np.pi * 2) > .1) * ss(x, .105, .112); c = mixc(c, srgb('#F0A800'), st * .75); top = carton_top(U) / .16; band = ss(np.abs(V - top + .035), .0085, .0068); c = mixc(c, (.86, .85, .82), band); wear = ss(np.minimum(np.abs(U % .5), np.abs(U % .5 - .5)), .004, .0012); c = mixc(c, (.82, .74, .5), wear * ss(l, -.1, .4) * .8); return dict(c=c * (1 + .05 * fib + .06 * l)[..., None], r=.42 + .1 * l + .05 * fib, b=.00002 * fib)
    return tmat(cached('cartontex', f), coat=.25, gloss=.8), Mat(color=(.78, .74, .66), rough=.8, uv=.05)
def carton():
    """Yellow paperboard fry carton (.5 mm board, creased sides, dipped front lip)."""
    def wall(inset):
        n, m = 420, 40; u = np.linspace(0, 1, n, endpoint=False); U, V = np.meshgrid(u, np.linspace(0, 1, m), indexing='ij'); y = V * carton_top(U); x, z = carton_ring(U, y, inset); b = 1 + .05 * np.sin(V * np.pi) ; uv = np.stack([np.concatenate([U, U[:1] * 0 + 1]), np.concatenate([y, y[:1]]) / .16], -1); return np.stack([x, y, z * b], -1), uv
    A_, uv = wall(0.); B_, _ = wall(.0006); mo = outward(gridm(A_, True, uv), (0, .06, 0)); mi_ = outward(gridm(B_, True), (0, .06, 0)); mi_ = g.Mesh(mi_.V, mi_.F[:, ::-1], -mi_.N, mi_.UV); lip = np.stack([A_[:, -1], (A_[:, -1] + B_[:, -1]) / 2 + [0, .0002, 0], B_[:, -1]], 1); lm = gridm(lip, True); lm = lm if lm.N[:, 1].mean() > 0 else g.Mesh(lm.V, lm.F[:, ::-1], -lm.N, lm.UV)
    ring = B_[:, 1] * [1, 0, 1] + [0, .004, 0]; F = g.triangulate(ring[:, [0, 2]]); fl = g.Mesh(ring, F[:, ::-1]).smooth(1); a, b = carton_mats(); return [(uvf(mo), a), (g.join([mi_, lm]), b), (g.Mesh(fl.V, fl.F, np.abs(fl.N) * [0, 1, 0]), b)]
def fries_tf(n=46, t=None):
    """List of (variation, 4x4). t (seconds) optional: tiny jostle for a moving carton (amplitude < 1.5 mm)."""
    r = rng('fries3'); B = []; Tp = []
    q = 0
    while len(B) < n and q < 9000:
        q += 1; a = r.uniform(0, 2 * np.pi); k = np.sqrt(r.uniform()); bx, bz = .026 * k * np.cos(a), .0105 * k * np.sin(a)
        if B and np.min(np.hypot(*(np.array(B) - [bx, bz]).T)) < .0052 * (1 - q / 12000): continue
        B.append((bx, bz)); Tp.append((bx * 1.60 + r.normal() * .0075, bz * 1.6 + r.normal() * .0035))
    B, Tp = np.array(B), np.array(Tp); n = len(B)
    for _ in range(160):           # relax the visible part so sticks touch instead of intersecting
        for y in (.55, .8, 1.05):
            X = B + (Tp - B) * y; d = X[:, None] - X[None]; D = np.hypot(d[..., 0], d[..., 1]) + np.eye(n); w = np.clip(.0094 - D, 0, 1) * (1 - np.eye(n)); Tp = Tp + .30 * (d / D[..., None] * w[..., None]).sum(1) / y; B = B + .06 * (d / D[..., None] * w[..., None]).sum(1)
            lim = np.array([.034, .0170]) * (1 + .50 * y) - [.0052, .0088]; X = B + (Tp - B) * y; e = np.sqrt(((X / lim) ** 2).sum(1)); o = e > 1; Tp[o] -= (X[o] - X[o] / e[o, None]) * .7
        lb = np.array([.0275, .0095]); e = np.sqrt(((B / lb) ** 2).sum(1)); o = e > 1; B[o] /= e[o, None]
    out = []
    for i in range(n):
        b, tp = np.array([B[i, 0], .008 + r.uniform(0, .034) + .022 * (B[i, 1] < 0), B[i, 1]]), np.array([Tp[i, 0], .118, Tp[i, 1]])
        if t is not None: tp = tp + np.array([np.sin(7.3 * t + i), 0, np.sin(9.1 * t + 2 * i)]) * .0007
        F_ = g.frame(tp - b, (0, 0, 1)) @ g.R('x', 90) @ g.R('y', r.choice([0, 90, 180, 270]) + r.uniform(-22, 22)); F_[:3, 3] = b; out.append((int(r.integers(NF)), F_))
    return out
def fries(n=46, t=None, salt=16):
    ms = [cmesh(('fry7', k), lambda: fry_one(k)) for k in range(NF)]; r = rng('salt'); cube = g.box(1, 1, 1, .16, 1).smooth(30); out, sa = [], []
    for k, F_ in fries_tf(n, t):
        m = ms[k].tf(F_); out.append(m); ok = np.flatnonzero(m.V[:, 1] > .085)
        if len(ok):
            for q in r.choice(ok, min(salt, 1 + len(ok) // 260)): z = r.uniform(.00026, .00062); G = g.frame(m.N[q] + r.normal(size=3) * .35); G[:3, 3] = m.V[q] + m.N[q] * z * .25; sa.append(cube.tf(G @ g.S(z, z * r.uniform(.7, 1.1), z * r.uniform(.6, 1))))
    return [(uvf(g.join(out)), fry_mat()), (g.join(sa), salt_mat())]
def loose_fries(places):
    """Single sticks lying around. places: [(x, z, yaw_deg, variation)] on y=0."""
    out = [cmesh(('fry7', k), lambda: fry_one(k)).tf(g.T(x, FW * .5, z) @ g.R('y', yaw) @ g.R('x', 90) @ g.T(0, -.05, 0)) for x, z, yaw, k in places]; return [(uvf(g.join(out)), fry_mat())]

# ------------------------------------------------------------------ delivery bag
BW, BD, BH = .27, .15, .33
def bag_section(v, open_, npts=(200, 60)):
    """Perimeter polyline at height fraction v -> (k,2) xz. Panels: front, right gusset, back, left gusset. Paper length is preserved."""
    cl = (1 - open_) * ss(v, .42, 1.) ** .9; z = lerp(BD / 2, .0042, cl); fold = np.sqrt(max((BD / 2) ** 2 - z ** 2, 0)); W = BW / 2; nf, ns = npts; a = np.linspace(-1, 1, nf, endpoint=False); s_ = np.linspace(0, 1, ns, endpoint=False); mouth = open_ * ss(v, .5, 1) * .010
    front = np.c_[a * W, z + mouth * (1 - a ** 2)]; gz = z * (1 - 2 * s_) * (1 - .30 * cl * (4 * s_ * (1 - s_)) ** .25); gx = W - fold * (1 - np.abs(1 - 2 * s_)); right = np.c_[gx, gz]; back = -front; left = np.c_[-gx, -gz]; return np.r_[front, right, back, left]
def bag_uv(npts): nf, ns = npts; e = np.r_[np.full(nf, BW / nf), np.full(ns, BD / ns), np.full(nf, BW / nf), np.full(ns, BD / ns)]; return np.r_[0, np.cumsum(e)] / (2 * (BW + BD))
def crumple(U, V):
    """Paper relief (metres) and crease mask from arc-length coordinates: folds are zero crossings of warped noise, faded in and out."""
    Q = np.c_[U.ravel(), V.ravel(), np.zeros(U.size)]; W = Q + .012 * np.stack([g.fbm(Q, 11, 2, seed=s) for s in (151, 152)] + [np.zeros(U.size)], 1); lo = g.fbm(Q, 7, 3, seed=156); n1, n2, n3 = (np.abs(g.fbm(W * k, f, 2, seed=q)) for k, f, q in (([1, .7, 1], 10, 157), ([.6, 1, 1], 21, 158), ([1, 1, 1], 48, 159)))
    a1, a2 = np.clip(.55 + 1.6 * g.fbm(Q, 6, 2, seed=155), 0, 1.3), np.clip(.35 + 1.9 * g.fbm(Q, 9, 2, seed=160), 0, 1.3); h = .0050 * lo + a1 * .0115 * np.minimum(n1, .22) + a2 * .0060 * np.minimum(n2, .2) + a2 * .0016 * np.minimum(n3, .25); cr = np.maximum(ss(n1, .016, 0) * a1, .6 * ss(n2, .02, 0) * a2); return h.reshape(U.shape), cr.reshape(U.shape)
def bag_mesh(open_):
    npts = (180, 60); m = 250; vs = np.linspace(0, 1, m); P = np.stack([np.insert(bag_section(v, open_, npts), 1, v * BH, axis=1) for v in vs], 1); u = bag_uv(npts); per = 2 * (BW + BD); U, V = np.meshgrid(u[:-1] * per, vs * BH, indexing='ij'); h, _ = crumple(U, V); m0 = gridm(P, True); N = m0.N.reshape(P.shape[0] + 1, m, 3)[:-1]; c = np.array([0, BH / 2, 0]); s_ = np.sign(((P - c) * N).sum(-1)[:npts[0]].mean()); N = N * s_; k = ss(V, 0, .03) * (.35 + .65 * ss(BH - V, 0, .03)); e = np.zeros(U.shape)
    for q in (0, BW, BW + BD, 2 * BW + BD, per): e = np.maximum(e, 1 - ss(np.abs(U - q), 0, .012))
    tight = np.clip(np.array([np.interp(v, [0, .42, 1], [1, 1, .10 + .9 * open_]) for v in vs]), 0, 1); P2 = P + N * ((h - .002) * k * (1 - .75 * e) * tight)[..., None]; uv = np.stack(np.meshgrid(u, vs, indexing='ij'), -1); mo = gridm(P2, True, uv); mo = mo if s_ > 0 else g.Mesh(mo.V, mo.F[:, ::-1], -mo.N, mo.UV); return mo
@functools.lru_cache(None)
def bag_mats():
    def f():
        n, m = 2304, 900; U, V = texgrid(n, m); per = 2 * (BW + BD); x, y = U * per, V * BH; Q = np.c_[x.ravel(), y.ravel(), np.zeros(n * m)]; _, cr = crumple(x, y); fib = g.fbm(Q * [1, .22, 1], 1500, 3, seed=161).reshape(n, m); fl = ss(g.fbm(Q * [1, .5, 1], 900, 2, seed=164), .36, .52).reshape(n, m); l = g.fbm(Q, 10, 5, seed=162).reshape(n, m); rib = np.sin(x * 2 * np.pi / .0016) * .5
        ed = np.zeros((n, m))
        for q in (0, BW, BW + BD / 2, BW + BD, 2 * BW + BD, 2 * BW + 1.5 * BD, per): ed = np.maximum(ed, ss(np.abs(x - q), .0016, .0002))
        ed = np.maximum(ed, .7 * ss(np.abs(y - .075), .0010, .0002)); hem = ss(np.abs(y - (BH - .040)), .0009, .0002); worn = np.clip(cr * .5 + ed * .7, 0, 1) * (.35 + 1.1 * np.clip(l + .3, 0, 1)); c = np.broadcast_to(srgb('#F6BE10'), (n, m, 3)) * (1 + .13 * l + .10 * fib + .03 * rib)[..., None]; c = mixc(c, srgb('#E0A92A'), .25 * fl); c = mixc(c, srgb('#EBCF8C'), np.clip(worn, 0, 1) * .62); c = c * (1 - .35 * hem)[..., None]; return dict(c=c, r=.72 + .08 * fib - .1 * worn, b=.00006 * fib + .000045 * rib - .0002 * hem)
    d = cached('bagtex5', f); inn = dict(c=np.broadcast_to(srgb('#B98A56'), d['c'].shape) * (.7 + .3 * d['c'][..., :1] / d['c'][..., :1].mean()), r=d['r'], b=d['b']); return tmat(d, flat=.2, sheen=.1), tmat(inn, sheen=.1)
def handle(open_, side):
    """Twisted paper cord arch, glued behind the hem."""
    z = side * lerp(.0040, BD / 2 - .004 + .008, open_); lean = side * lerp(.006, .030, open_); x0, y0 = .052, BH - .045; key = np.array([[-x0, y0, z], [-x0, BH - .004, z + side * .0008], [-x0 * 1.02, BH + .045, z + lean * .45], [-x0 * .62, BH + .092, z + lean * .95], [0, BH + .104, z + lean], [x0 * .62, BH + .092, z + lean * .95], [x0 * 1.02, BH + .045, z + lean * .45], [x0, BH - .004, z + side * .0008], [x0, y0, z]]); P = g.catmull(key, 260); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; a = np.linspace(0, 2 * np.pi, 20, endpoint=False); T_ = g.norm(np.gradient(P, axis=0)); u = np.array([0, 0, 1.]) - T_ * T_[:, 2:3]; u = g.norm(u); w = np.cross(T_, u); ph = d[:, None] / .0125 * 2 * np.pi; r_ = .00235 * (1 - .20 * np.abs(np.sin((a[None] - ph) * 1.0)) ** 3); X = P[:, None] + r_[..., None] * (np.cos(a)[None, :, None] * w[:, None] + np.sin(a)[None, :, None] * u[:, None]); return outward_tube(gridm(X.transpose(1, 0, 2), True), P)
def outward_tube(m, path): _, i = cKDTree(path).query(m.V); return m if ((m.V - path[i]) * m.N).sum(1).mean() > 0 else g.Mesh(m.V, m.F[:, ::-1], -m.N, m.UV)
def bag(open=0.):
    """Yellow kraft delivery bag. open 0..1 may be animated. Contents (burger/carton) fit inside for open > .6."""
    o = float(np.clip(open, 0, 1)); mo = cmesh(('bag5', round(o, 3)), lambda: bag_mesh(o)); mi_ = g.Mesh(mo.V - mo.N * .0004, mo.F[:, ::-1], -mo.N, mo.UV); a, b = bag_mats(); base = g.box(BW - .006, .0016, BD - .006, .0006).move(y=.0012); h = g.join([handle(o, 1), handle(o, -1)]); patch = g.join([g.box(.15, .034, .0006, .0002).move(0, BH - .030, s_ * (lerp(.0035, BD / 2, o) - .0022)) for s_ in (1, -1)]) if o > .3 else None
    k = Mat(color=srgb('#D9A93A'), rough=.75, uv=.03, bump=M.micro('brushed') * .0002) if not hasattr(bag, 'k') else bag.k; bag.k = k; out = [(uvf(mo), a), (uvf(mi_), b), (base, k), (h, k)]; return out + ([(patch, k)] if patch is not None else [])

# ------------------------------------------------------------------ steam hook
# ------------------------------------------------------------------ the last thing in the astronaut's refrigerator
def _strands(r, n, L, box_, rad, H, res, seed, wild=.55):
    """n dried noodle strands: each meanders (curl of the cutter), drifts, turns back at the edge of the block and is laid over what is already there (height map H, updated in place). -> list of polylines"""
    o = []; w, d = box_; hw, hd = np.array(H.shape) * res / 2; ds = .0006
    for i in range(n):
        ln = r.uniform(*L); k = int(ln / ds); u = np.arange(k) * ds; lam = r.uniform(.0100, .0150); amp = r.uniform(.85, 1.35); f = g.fbm(np.c_[u * 40, np.full(k, i * 2.3 + seed), np.zeros(k)], 1., 3, seed=71); f2 = g.fbm(np.c_[u * 40, np.full(k, i * 2.3 + seed), np.ones(k) * 5], 1., 2, seed=72); ph = 2 * np.pi * u / (lam * (1 + .25 * f2)) + r.uniform(0, 6.28); base = r.choice([0., np.pi]) + r.normal() * wild
        p = np.array([r.uniform(-w / 2, w / 2) * .9, r.uniform(-d / 2, d / 2) * .95]); P = np.empty((k, 2)); turn = 0.
        for j in range(k):
            h_ = base + turn + 1.3 * f[j] + amp * np.sin(ph[j]); q = p + ds * np.array([np.cos(h_), np.sin(h_)])
            if abs(q[0]) > w / 2 or abs(q[1]) > d / 2: tgt = np.arctan2(-p[1], -p[0]); dl = (tgt - (base + turn + 1.3 * f[j]) + np.pi) % (2 * np.pi) - np.pi; turn += np.clip(dl, -.16, .16); q = np.clip(q, [-w / 2 - .002, -d / 2 - .002], [w / 2 + .002, d / 2 + .002])
            p = q; P[j] = p
        ix = np.clip(((P + [hw, hd]) / res).astype(int), 1, np.array(H.shape) - 2); y = np.max([H[ix[:, 0] + a, ix[:, 1] + b] for a in (-1, 0, 1) for b in (-1, 0, 1)], 0); m = 7; yy = np.pad(y, m, 'edge'); y = np.max([yy[m + c:m + c + k] for c in range(-m + 1, m)], 0); y = np.convolve(np.pad(y, 9, 'edge'), np.hanning(21)[1:-1] / np.hanning(21).sum(), 'valid'); y = y + rad * .92
        for a in (-1, 0, 1):
            for b in (-1, 0, 1): np.maximum.at(H, (ix[:, 0] + a, ix[:, 1] + b), y + rad * (.86 if a or b else .95))
        o.append(np.c_[P[:, 0], y, P[:, 1]])
    return o
def _noodle_tube(P, rad, tone):
    """Slightly flattened strand with rounded, broken ends; tone 0..1 goes into the texture."""
    k = len(P); t = np.minimum(np.arange(k), np.arange(k)[::-1]); a = rad * np.clip(.55 + .45 * t / 1.6, 0, 1) * (1 + .07 * g.fbm(P, 260, 2, seed=74)); m = g.tube(P, a, 7); m = m.smooth(80); m.UV = np.tile([tone, .5], (len(m.V), 1)); return m
def noodle_brick(w=.098, d=.088, h=.024):
    """Dry instant-noodle block, w along x, base y=0: tangled, wavy, crossing strands."""
    def f():
        r = rng('noodle2'); res = .0006; H = np.zeros((int(w / res) + 24, int(d / res) + 24)); o = []; i = 0
        while i < 150 and np.percentile(H, 60) < h - .002:
            for P in _strands(r, 1, (.055, .150), (w, d), .00092, H, res, i): o.append(_noodle_tube(P, .00092 * r.uniform(.92, 1.08), r.uniform(.1, .9)))
            i += 1
        return g.join(o)
    return cmesh(('noodle2', w, d, h, 3), f)
def noodle_crumbs(n=26, at=(.092, 0.), spread=(.030, .040)):
    """Broken pieces lying flat on y=0, wavy like the block."""
    def f():
        r = rng('crumb2'); o = []
        for i in range(n): L = r.choice([.006, .010, .016, .026, .040], p=[.30, .27, .22, .14, .07]) * r.uniform(.8, 1.2); H = np.zeros((100, 100)); P = _strands(r, 1, (L, L * 1.01), (.05, .05), .0009, H, .0006, 500 + i)[0]; P = P - [P[:, 0].mean(), 0, P[:, 2].mean()]; o.append(_noodle_tube(P, .0009 * r.uniform(.9, 1.05), r.uniform(.1, .9)).rot('y', r.uniform(0, 360)).move(at[0] + r.normal() * spread[0], 0, at[1] + r.normal() * spread[1]))
        s_ = [g.box(*(r.uniform(.0006, .0019, 3)), .0002, 1).rot('y', r.uniform(0, 90)).move(at[0] + r.normal() * spread[0], .0006, at[1] + r.normal() * spread[1]) for _ in range(60)]
        for q in s_: q.UV = np.tile([.5, .5], (len(q.V), 1))
        return g.join(o + s_)
    return cmesh(('crumb2', n, 2), f)
@functools.lru_cache(None)
def noodle_mat():
    """Fried wheat: pale straw to toasted, faint blisters, oily sheen."""
    n = 256; u = np.linspace(0, 1, n)[None, :, None]; a, b, c = (np.array(srgb(q)) for q in ('#FBDDA6', '#F3BD78', '#DD9A55')); col = np.where(u < .5, a + (b - a) * u * 2, b + (c - b) * (u * 2 - 1)); return Mat(color=to_srgb(np.broadcast_to(col, (4, n, 3)).copy()), rough=.38, flat=.45, coat=.18, coat_gloss=.7, uv=1., clamp=True)
@functools.lru_cache(None)
def noodle_packet(tear=.46):
    """Torn, unbranded instant-noodle packet with the brick sliding out towards +x, crumbs beside it. ~.17 m long, lies on y=0."""
    def film(inner):
        nu, nv = dn(300), dn(220); u = np.linspace(0, 1, nu); a = np.linspace(0, 2 * np.pi, nv, endpoint=False); U, A_ = np.meshgrid(u, a, indexing='ij'); x = -.098 + .118 * U; op = ss(U, 0, .30); c, s_ = np.cos(A_), np.sin(A_); wz = .0520 + .0035 * (1 - op) + .004 * ss(U, .75, 1); hy = .0009 + op * (.0135 + .0050 * ss(U, .6, 1) * (s_ > 0)); z = wz * np.sign(c) * np.abs(c) ** .62; y = hy * np.sign(s_) * np.abs(s_) ** .72
        Q = np.stack([x, y, z], -1).reshape(-1, 3); cr = g.fbm(Q * [1, .6, 1], 34, 4, seed=75, ridged=True).reshape(U.shape); c2 = g.fbm(Q, 120, 3, seed=76, ridged=True).reshape(U.shape); fan = np.sin(z * 520 + 3 * g.fbm(Q, 25, 2, seed=77).reshape(U.shape)) * ss(U, .10, .20) * ss(U, .62, .25); d_ = op * (.0050 * cr + .0014 * c2) + .0016 * fan; jag = .020 * g.fbm(np.c_[np.cos(a) * 2.2, np.sin(a) * 2.2, 0 * a], 1.6, 4, seed=78) - .030 * ss(np.sin(a), .1, .9) * ss(np.cos(a * 1. - 1.0), -.2, .9)
        x = x + jag[None] * ss(U, .55, 1.); seal = ss(U, .085, .075); y = y * (1 - .75 * seal) + seal * .0007 * np.sin(x * 2 * np.pi / .0021); n_ = np.stack([0 * c, s_ * 1.6, c * .5], -1); n_ = g.norm(n_); P = np.stack([x, y, z], -1) + n_ * (d_ - (.00035 if inner else 0))[..., None]; P[..., 1] = np.maximum(P[..., 1] + .0135 * op + .0012, .0004 + (.0003 if inner else 0)); m = gridm(P, False, None); m.UV = np.stack([U, A_ / (2 * np.pi)], -1).reshape(-1, 2); F = m.F; k = np.arange(nu) * nv; ex = np.concatenate([np.stack([k[:-1] + nv - 1, k[1:] + nv - 1, k[1:]], 1), np.stack([k[:-1] + nv - 1, k[1:], k[:-1]], 1)]); m = g.Mesh(m.V, np.r_[F, ex], None, m.UV).smooth(180); up = (m.N[:, 1] * (m.V[:, 1] - .013)).mean() > 0; m = m if up != inner else g.Mesh(m.V, m.F[:, ::-1], -m.N, m.UV); return m
    n = 512; v, u = np.mgrid[:n, :n] / n; band = ss(np.abs(u - .30), .115, .110); lin = ss(np.abs(np.abs(u - .30) - .135), .008, .005); col = mixc(np.broadcast_to(srgb('#B3301F'), (n, n, 3)), srgb('#E9D7A8'), band); col = mixc(col, srgb('#E9A92C'), lin); wear = ss(cv2.resize(M.micro('scratch', seed=9), (n, n)), .35, .8); col = mixc(col, np.array([.62, .62, .62]), wear * .6); col = mixc(col, np.array([.55, .55, .56]), ss(u, .115, .10) * .75)
    outm, inm = Mat(color=to_srgb(col), rough=np.clip(.26 + .2 * M.micro('smudge'), 0, 1), uv=1., coat=.4, coat_gloss=.9, sheen=.1), Mat(color=(.62, .62, .63), metal=1., rough=.24); nood = noodle_mat()
    b = noodle_brick().rot('z', -3.2).rot('y', 5).move(.030, .0052, -.001); return [(cmesh(('npack', 'o', 5), lambda: film(False)), outm), (cmesh(('npack', 'i', 5), lambda: film(True)), inm), (b, nood), (noodle_crumbs(), nood)]
def steam(cam, W, H, t=0., origin=(0, .1, 0), height=.16, width=.05, seed=0):
    """(H,W) optical density 0..~1 of vapour rising from origin; pure function of t. Evaluated on the camera-facing plane through origin."""
    o = np.asarray(origin, float); d = cam.rays(W, H); k = ((o - cam.pos) @ cam.f) / (d @ cam.f); X = cam.pos + d * k[..., None] - o; x = (X @ cam.r) / width; y = X[..., 1] / height; q = np.stack([x * .9, y * 1.6 - t * .42, np.full(x.shape, t * .16 + seed)], -1).reshape(-1, 3); w = np.stack([g.fbm(q, 1.1, 3, seed=s) for s in (171, 172)], -1).reshape(H, W, 2); xs = x + w[..., 0] * (.35 + 1.3 * np.clip(y, 0, 2)); n = g.fbm(np.stack([xs * 1.5, y * 1.1 - t * .55 + w[..., 1], np.full(x.shape, t * .2 + seed)], -1).reshape(-1, 3), 1.5, 4, seed=173, ridged=True).reshape(H, W); n = .55 * cv2.GaussianBlur(n.astype(np.float32), (0, 0), max(1., H * .010)) + .45 * cv2.GaussianBlur(n.astype(np.float32), (0, 0), max(.6, H * .0035)) - .02
    env = np.exp(-(xs / (.55 + .9 * np.clip(y, 0, 2))) ** 2) * ss(y, 0, .12) * (1 - ss(y, .45, 1.1)); return np.clip(env * ss(n, .22, .92), 0, 1).astype(np.float32)
def comp_steam(rgb, dens, light=(1.1, 1.05, 1.), amount=.35): a = (dens * amount)[..., None]; return rgb * (1 - a) + np.asarray(light) * a
