"""Delivery rider: tailored black/yellow technical riding suit with conforming armour, gloves, boots, full-face helmet and a mechanical space-suit morph.

  from src.characters import rider
  scene.add_parts(rider.parts(pose='ride', visor=0., suit_morph=0., t=t))
See parts() for every argument. World frame: Y up, rider faces +Z, his left hand is at +X. Pass root=4x4 to place him.
"""
import copy, functools, numpy as np, cv2
from ..core import geo as g
from ..core.timeline import smooth, smoother, mech, lerp, ramp
from ..rendering import materials as M
from . import human as H
from ..vehicles.hero import paint, YL
VER = 9
SEAT, GRIPS, PEGS = (0, .82, -.25), ((.36, 1.03, .42), (-.36, 1.03, .42)), ((.2, .34, -.12), (-.2, .34, -.12))
YEL = YL * .96          # same signal yellow as the vehicle
sst = H.smoothstep

# ------------------------------------------------------------------ garment
def _keep(V):
    """1 where the original garment must not be tightened (hands, boots, collar)."""
    d = lambda n: np.linalg.norm(V - H.restp(n), axis=1); h = np.minimum.reduce([d('L Hand'), d('R Hand'), d('L Finger2'), d('R Finger2')])
    return np.maximum.reduce([1 - sst(.03, .15, h), 1 - sst(.095, .13, V[:, 1]), sst(1.47, 1.53, V[:, 1]) * (np.abs(V[:, 0]) < .14)])
@functools.lru_cache(None)
def body():
    ana = H.load_skin('Sports_Male_01', 'body', 2); b = H.shrinkwrap(H.load_skin('Fire_Male_01', 'body', 2), ana, lambda V: 1 - (.6 + .22 * sst(.55, .30, V[:, 1])) * (1 - _keep(V)), f'rider_{VER}'); V = b.V.copy(); c = (V[:, 1] > 1.475) & (np.abs(V[:, 0]) < .16); d = V[:, 1] - 1.475
    V[c, 1] = 1.475 + d[c] * .62; V[c, 0] *= 1 - .8 * d[c]; V[c, 2] = V[c, 2] * (1 - 1.0 * d[c]) + .10 * d[c]
    u = np.zeros((len(V), 2)); u[b.gm] = b.UV; boot = (u[:, 1] < .275) & (np.abs(np.abs(u[:, 0] - .5) - .2) < .096)      # trouser legs taper into the boots
    for q, sg in (('L', 1), ('R', -1)): k = ~boot & (V[:, 1] < .44) & (V[:, 0] * sg > 0); K, F_ = H.restp(f'{q} Calf'), H.restp(f'{q} Foot'); y = V[k, 1]; ax = K + (F_ - K) * np.clip((K[1] - y) / (K[1] - F_[1]), 0, 1)[:, None]; f = np.interp(y, [.08, .10, .125, .15, .18, .24, .30, .36, .44], [.76, .80, .92, .86, .83, .88, .93, .98, 1.]); V[k, 0] = ax[:, 0] + (V[k, 0] - ax[:, 0]) * f; V[k, 2] = ax[:, 2] + (V[k, 2] - ax[:, 2]) * f
    return b.with_(V=V)   # lower, tighter stand-up collar that clears the helmet
@functools.lru_cache(None)
def shell():
    """The garment without its original floppy collar (replaced by fitted collars / neck rings)."""
    B = body(); u = B.UV[B.Fu].mean(1); zc = B.V[B.F][..., 2].mean(1); c = ((u[:, 1] > .066) & (u[:, 1] < .152) & (np.abs(u[:, 0] - .5) < .125)) | ((u[:, 1] > .575) & (u[:, 1] < .68) & (np.abs(u[:, 0] - .495) < .045) & (zc > .01)); return B.subset(~(c & (B.V[B.F][..., 1].min(1) > 1.30)))
NECK = g.T(0, 1.484, .003) @ g.R('x', 17) @ g.S(1., 1, .95)          # plane of the garment's neck opening
@functools.lru_cache(None)
def collar():
    """Fitted knit stand-up collar with bound edge and base piping: [(mesh, material)], rigid on Spine2."""
    n = 48; y = np.linspace(-.012, .064, n); r = np.interp(y, [-.012, .004, .020, .064], [.1115, .1045, .0985, .0905]); rb = .0008 * np.abs(np.sin(np.arange(n) * np.pi / 2)); k = g.lathe(np.r_[np.c_[r + rb, y], [(.0905, .0665), (.0885, .0675), (.0863, .0665)], np.c_[r - .0045, y][::-1]], 144, closed=True).smooth(60)
    sk = g.lathe([(.106, -.006), (.112, -.0075), (.119, -.016), (.127, -.026), (.136, -.036), (.1375, -.039), (.135, -.0415), (.116, -.034), (.104, -.020)], 144, closed=True).smooth(60); return [(k.tf(NECK), 'knit'), (sk.tf(NECK), 'armor_tpu'), (g.box(.036, .052, .009, .003, 4).tf(NECK @ g.R('y', -37) @ g.T(0, -.034, .1285) @ g.R('x', -24)), 'armor_tpu'), (g.torus(.1125, .0022, 144, 12, 'y').move(0, -.0062, 0).tf(NECK), 'armor_yel'), (g.torus(.0887, .0024, 144, 12, 'y').move(0, .066, 0).tf(NECK), 'strap')]
ARM = {q: (H.restp(f'{q} UpperArm'), H.restp(f'{q} Forearm'), H.restp(f'{q} Hand')) for q in 'LR'}
LEG = {q: (H.restp(f'{q} Thigh'), H.restp(f'{q} Calf'), H.restp(f'{q} Foot')) for q in 'LR'}
def arm_uv(P, q):
    """(u metres from the shoulder along the arm, s arc metres from the outside line, + towards the front). Continuous over the elbow."""
    a, b, c = ARM[q]; o = np.array([0, 1., 0]); l = np.linalg.norm(b - a); u1, s1, _ = H.limb_uv(P, a, b, o, .055); u2, s2, _ = H.limb_uv(P, b, c, o, .045); w = sst(-.04, .04, u2); sg = -1 if q == 'L' else 1; return np.where(u2 > 0, l + u2, u1), sg * (s1 * (1 - w) + s2 * w)
def leg_uv(P, q):
    """(u metres from the hip down the leg, s arc metres from the front line, + towards the outside)."""
    a, b, c = LEG[q]; l = np.linalg.norm(b - a); u1, s1, _ = H.limb_uv(P, a, b, (0, 0, 1), .08); u2, s2, _ = H.limb_uv(P, b, c, (0, 0, 1), .06); w = sst(-.05, .05, u2); sg = 1 if q == 'L' else -1; return np.where(u2 > 0, l + u2, u1), -sg * (s1 * (1 - w) + s2 * w)

def clean_normals():
    """Garment normal map without fire-service graphics (tape edges, badge, name lettering)."""
    def make():
        n = H.tex('Fire_Male_01', 'body_normal'); c = H.tex('Fire_Male_01', 'body_color'); mx, mn = c.max(-1), c.min(-1); yel = ((mx - c[..., 2]) > .22) & (c[..., 1] > .3); red = (c[..., 0] > .35) & (c[..., 1] < .2); lum = cv2.GaussianBlur(mx, (0, 0), 1.5); v, u = np.mgrid[:2048, :2048] / 2048.
        m = cv2.dilate(yel.astype(np.uint8), np.ones((15, 15))); badge = cv2.dilate(cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((45, 45))), np.ones((21, 21))); m |= badge; name = (lum > .4) & (((abs(u - .5) < .08) & (abs(v - .77) < .03)) | ((u > .37) & (u < .47) & (abs(v - .505) < .02))); m |= cv2.dilate(name.astype(np.uint8), np.ones((17, 17))); m[v < .13] = 0
        q = n.copy(); w = 1. - m.astype(np.float32)
        for s_ in (4, 9, 20, 45): b = cv2.GaussianBlur(w, (0, 0), s_)[..., None]; f = cv2.GaussianBlur(n * w[..., None], (0, 0), s_) / np.maximum(b, 1e-4); ok = (b[..., 0] > .12) & (m > 0); q[ok] = f[ok]; m = m & ~ok
        e = cv2.GaussianBlur((w < .5).astype(np.float32), (0, 0), 3)[..., None]; q = q * (1 - e) + cv2.GaussianBlur(q, (0, 0), 3) * e; return dict(n=H.u8(q))
    return H.cached(f'rider_nrm_{VER}', make)['n'].astype(np.float32) / 255

def _dash(P, p=.0042): return (np.sin((P[..., 0] * 1. + P[..., 1] * 1.3 + P[..., 2] * .9) * 2 * np.pi / p) > -.25).astype(np.float32)
class Paint:
    """Layered fabric painter over an Atlas: colour, roughness, metal, height."""
    def __init__(s, A, base, rough): s.A = A; n = len(A.P); s.c = np.ones((n, 3), np.float32) * np.asarray(base, np.float32); s.r = np.full(n, rough, np.float32); s.mt = np.zeros(n, np.float32); s.h = np.zeros(n, np.float32)
    def over(s, m, color=None, rough=None, metal=None, height=None):
        m = np.clip(m, 0, 1).astype(np.float32)
        if color is not None: s.c = s.c * (1 - m[..., None]) + np.asarray(color, np.float32) * m[..., None]
        for k, v in (('r', rough), ('mt', metal)):
            if v is not None: setattr(s, k, getattr(s, k) * (1 - m) + v * m)
        if height is not None: s.h = s.h + m * height
    def panel(s, d, mask=None, color=None, rough=None, height=0., piping=None, seam=True, w=.0042):
        """d signed distance (m, negative inside) on the atlas. Adds groove, twin-needle stitching and optional reflective piping at the border."""
        g_ = 1. if mask is None else mask; s.over((1 - sst(-.0006, .0006, d)) * g_, color, rough, 0., height)
        if seam: s.h -= (H.line(d, .003, .001) * g_ * .0011).astype(np.float32); st = H.line(np.abs(d) - .0065, .0022, .0007) * g_ * _dash(s.A.P); s.h += (st * .0007).astype(np.float32); s.over(st * .55, np.clip(np.asarray(s.c) * 1.9 + .02, 0, 1), .6)
        if piping is not None: m = H.line(d, w, .0005) * g_; s.over(m, piping, .32, .35); s.h += (m * .0016).astype(np.float32)
    def ribs(s, d, coord, mask, pitch=.011, amp=.0022, color=(.03, .03, .033)):
        """Accordion stretch panel."""
        m = (1 - sst(-.0012, .0012, d)) * mask; w = np.abs(np.sin(coord * np.pi / pitch)) ** .7; s.over(m, np.asarray(color, np.float32), .82); s.c *= (1 - .55 * m * (1 - w))[..., None].astype(np.float32); s.h += (m * (w - 1) * amp).astype(np.float32)
SILVER = (.5, .51, .52)
def regions(A):
    """Texel masks of the garment atlas: arm, leg, torso, collar, boots, gloves, front-facing."""
    v, u = np.mgrid[:2048, :2048] / 2048.; N = A.N
    gl = ((v < .131) & ((u < .222) | (u > .778))).astype(np.float32); boot = ((v < .275) & (((u > .205) & (u < .395)) | ((u > .605) & (u < .795)))); collar = ((v > .066) & (v < .152) & (u > .375) & (u < .625)) | ((v > .575) & (v < .68) & (u > .45) & (u < .54) & (A.img(A.P[:, 2]) > .01)); arm = ((v > .128) & (v < .47) & ((u < .30) | (u > .70)) & ~boot); leg = (v > .55) & ((u < .28) | (u > .72)); tor = ~(arm | leg | boot | collar) & (gl < .5)
    arm, leg, tor, collar, bt, gl = (A.at(cv2.GaussianBlur(k.astype(np.float32), (0, 0), .6)) for k in (arm, leg, tor, collar, boot, gl)); front = (N[..., 2] > 0)
    return arm, leg, tor, collar, bt, gl, front
def suit_maps():
    def make():
        A = H.Atlas(body()); P = A.P; x, y, z = np.moveaxis(P, -1, 0); v, u = np.mgrid[:2048, :2048] / 2048.; N = A.N
        arm, leg, tor, collar, bt, gl, front = regions(A)
        p = Paint(A, (.030, .0305, .033), .74); fab = A.noise(420, 2, 3); p.c *= (1 + .5 * fab + .35 * A.noise(9, 3, 5))[..., None].astype(np.float32); p.h += (fab * .00034).astype(np.float32)   # cordura grain
        
        ax = np.abs(x); ch = (.062, .063, .068); p.panel(np.where(front, H.sd_poly(np.stack([ax, y], -1), [(.0, 1.02), (.12, 1.10), (.14, 1.30), (.0, 1.24)]), .05), tor, ch, .66, 0.)          # charcoal ripstop chest insert
        # --- torso: yoke, chest blades, side stretch, back
        ax = np.abs(x); yoke = np.where(front, 1.335 + .42 * ax - y, 1.372 - .15 * ax - y); yoke = np.maximum(np.maximum(yoke * .92, -(1.60 - y)), (ax - .158 + .10 * (1.50 - y)) * .95); p.panel(yoke, tor, YEL, .6, 0., piping=SILVER)
        low = H.sd_poly(np.stack([ax, y], -1), [(.045, 1.02), (.235, 1.17), (.235, 1.235), (.045, 1.085)]); p.panel(np.where(front, low, .05), tor, (.05, .051, .054), .6, .0008, piping=None)
        blade = H.sd_poly(np.stack([ax, y], -1), [(.105, .95), (.135, .95), (.215, 1.13), (.205, 1.155)]); p.panel(np.where(front, blade, .05), tor, YEL, .6, .0006, piping=SILVER, w=.003)
        side = np.abs(z - .012) - .042 - .02 * sst(1.2, .9, y); side = np.maximum(side, y - 1.25); p.panel(side, tor, seam=True); p.ribs(side, y, tor, .012, .0026)
        lum = np.maximum(np.abs(x) - .085, np.maximum(y - 1.10, .955 - y)); p.panel(np.where(front, .05, lum), tor); p.ribs(np.where(front, .05, lum), y, tor, .013, .003)
        zipd = np.where(front & (y < 1.52), np.abs(x + .069), .1); p.over(H.line(zipd, .012, .001) * tor, (.02, .02, .021), .5); teeth = H.line(zipd, .0065, .0008) * tor; p.over(teeth, (.35, .34, .32), .35, .9); p.h += (teeth * (.0006 + .0012 * (np.sin(y * 2 * np.pi / .0032) > 0))).astype(np.float32); p.panel(np.where(front, np.abs(x + .069) - .013, .1), tor, None, None, 0.)
        # --- arms
        for q in 'LR':
            au, as_ = arm_uv(P, q); k = arm * ((x > 0) == (q == 'L')); w0 = .034 - .05 * au
            sl = H.sd_poly(np.stack([au, as_], -1), [(.03, -.030), (.03, .030), (.20, .024), (.20, -.024)], .004); p.panel(sl, k, (.050, .051, .055), .64, .0004)      # charcoal insert between shoulder and elbow armour, otherwise a plain black sleeve
            el = np.maximum(np.abs(au - .285) - .062, .052 - np.abs(as_)); p.panel(el, k); p.ribs(el, au, k, .0115, .0028)
            cuff = np.maximum(.452 - au, au - .60); p.panel(cuff, k, (.235, .24, .25), .60, .0010, piping=SILVER, w=.003); band = np.abs(au - .478) - .0045; p.over((1 - sst(-.0005, .0005, band)) * k, (.030, .030, .033), .5)      # grey cuff
        # --- legs
        for q in 'LR':
            lu, ls = leg_uv(P, q); k = leg * ((x > 0) == (q == 'L'))
            th = H.sd_poly(np.stack([lu, ls], -1), [(-.03, .075), (-.03, .165), (.18, .15), (.335, .088), (.30, .070), (.13, .072)]); p.panel(th, k, YEL, .6, 0., piping=SILVER); p.panel(H.sd_poly(np.stack([lu, ls], -1), [(.02, -.055), (.02, .055), (.235, .062), (.235, -.062)], .01), k, (.055, .056, .06), .68)
            kn = np.maximum(np.abs(lu - .285) - .036, np.abs(ls) - .075); p.panel(kn, k); p.ribs(kn, lu, k, .0118, .0032)
            back = np.maximum(np.abs(lu - .42) - .07, .118 - np.abs(ls)); p.panel(back, k); p.ribs(back, lu, k, .012, .003)
            sh = H.sd_poly(np.stack([lu, ls], -1), [(.53, .07), (.53, .115), (.72, .085), (.72, .062)]); p.panel(np.maximum(np.abs(ls - .118) - .0015, .1 - lu), k)
            ck = k * (lu > .69); p.over(ck, (.02, .0195, .019), .55); p.h += (ck * .0022 * (np.abs(np.sin(lu * np.pi / .0125)) ** .7 - 1)).astype(np.float32)   # flexible boot ankle
        # --- collar, gloves, boots
        p.over(collar, (.02, .02, .021), .78); p.h += (collar * .0009 * np.abs(np.sin(y * np.pi / .010))).astype(np.float32)
        p.over(gl, (.017, .017, .018), .62); wr = np.minimum(np.linalg.norm(P - H.restp('L Hand'), axis=-1), np.linalg.norm(P - H.restp('R Hand'), axis=-1))
        palm = np.zeros_like(gl)
        for q in 'LR':
            F = H.Rig().hand_frame(q); hs = gl * ((x > 0) == (q == 'L')); palm += hs * sst(.15, -.25, N @ F[:, 2]); L = (P - H.restp(f'{q} Hand')) @ F; lat = (np.abs(L[..., 1]) - .012); p.panel(np.maximum(np.abs(L[..., 0] - .072) - .002, -L[..., 2]), hs); p.panel(np.maximum(np.abs(L[..., 0] - .012) - .014, -9), hs, YEL * .95, .6, .0008)
        p.over(palm, (.028, .026, .024), .55); p.h += (palm * .0005 * np.maximum(0, np.sin(x * 900) * np.sin((y + z) * 900))).astype(np.float32)
        src = H.tex('Fire_Male_01', 'body_color').max(-1); p.over(bt, (.02, .0195, .019), .48); p.over(bt * sst(.034, .028, y), (.03, .029, .028), .8)
        # --- wear: dust in crevices and on lower legs, folds slightly polished
        nb = clean_normals(); d = nb * 2 - 1; cav = cv2.GaussianBlur(cv2.Sobel(d[..., 0], -1, 1, 0) + cv2.Sobel(d[..., 1], -1, 0, 1), (0, 0), 2.5); cav = A.at(np.clip(cav * 1.2, -1, 1)); src = cv2.GaussianBlur(src, (0, 0), 1.); del src, d
        p.c *= np.clip(1 + .35 * cav, .45, 1.35)[..., None].astype(np.float32); dust = sst(.5, .02, y) * .10 + .035; dust = dust * (.4 + .9 * sst(-.1, .5, A.noise(14, 4, 9))) * (1 + .8 * np.clip(-cav, 0, 1)); p.over(dust * (1 - .3 * gl), (.26, .22, .17), .86); p.r = np.clip(p.r + .10 * A.noise(30, 3, 11) - .05 * cav, .22, .95).astype(np.float32)
        return dict(c=H.u8(H.senc(A.img(p.c))), r=H.u8(A.img(p.r)), m=H.u8(A.img(p.mt)), n=H.u8(A.normal(p.h, nb, 1., 1.25)))
    return H.cached(f'rider_maps_{VER}i', make)
@functools.lru_cache(None)
def mat_suit(): d = suit_maps(); return H.tmat(d['c'], d['r'], d['m'], d['n'], sheen=.25, spec=.45)

# ------------------------------------------------------------------ armour
ARM_KEYS = []   # plate names, same order as armour()
@functools.lru_cache(None)
def armour():
    """[(Skin plate, material name)] built once in rest pose."""
    B = body(); o = []; sp_ = lambda *a: np.stack(a, -1)
    ARM_KEYS.clear()
    def add(field, mat, key, **k): ARM_KEYS.append(key); o.append((H.plate(B, field, key=f'rider_{VER}_{key}', **k), mat))
    wt = lambda q, *n: B.bweight(*[f'{q} {x}' for x in n])
    for q in 'LR':
        sg = 1 if q == 'L' else -1; side = lambda V: (V[:, 0] * sg > 0.02)
        def arm(V, N, poly, r=.006, q=q, side=side): u, s = arm_uv(V, q); return np.where(side(V) & (V[:, 1] > .98), -H.sd_poly(sp_(u, s), poly, r), -1.)
        def legf(V, N, poly, r=.006, q=q, side=lambda V, sg=sg: V[:, 0] * sg > 0): u, s = leg_uv(V, q); return np.where(side(V) & (V[:, 1] < .95), -H.sd_poly(sp_(u, s), poly, r), -1.)
        am = wt(q, 'UpperArm', 'Forearm', 'ForeTwist', 'Hand', 'Clavicle') > .4; lm = wt(q, 'Thigh', 'Calf', 'Foot') > .4
        add(lambda V, N, A: arm(V, N, [(-.030, -.030), (-.030, .036), (.018, .054), (.088, .036), (.104, 0), (.088, -.036), (.018, -.052)]), 'armor', f'sh6{q}', h=.0085, bevel=.0055, lift=.0008, sub=3, smooth=60, mask=am, relief=lambda P, f, A, q=q: -.0022 * sst(.0035, .001, np.abs(f - .014)) + .0012 * sst(.015, .020, f))
        add(lambda V, N, A: arm(V, N, [(-.006, -.011), (-.006, .015), (.062, .010), (.073, 0), (.062, -.009)], .003), 'armor_yel', f'shi6{q}', h=.0112, bevel=.002, lift=.0008, sub=3, smooth=60, mask=am)
        add(lambda V, N, A: arm(V, N, [(.225, -.020), (.225, .020), (.262, .040), (.325, .036), (.405, .013), (.405, -.013), (.325, -.036), (.262, -.040)]), 'armor', f'el6{q}', h=.0115, bevel=.006, lift=.002, sub=3, smooth=40, mask=am, bones=f'{q} Elbow', relief=lambda P, f, A, q=q: -.003 * sst(.003, .001, np.abs(f - .013)) - .0025 * sst(.0025, .0008, np.abs(((arm_uv(P, q)[0] - .285 + .009) % .018) - .009)) * sst(.016, .019, f))
        add(lambda V, N, A: legf(V, N, [(.315, -.044), (.315, .044), (.355, .062), (.44, .058), (.475, .040), (.475, -.040), (.44, -.058), (.355, -.062)], .008), 'armor', f'kn3{q}', h=.013, bevel=.008, lift=.002, sub=3, smooth=16, mask=lm, bones=f'{q} Knee', relief=lambda P, f, A, q=q: -.0035 * sst(.0035, .001, np.abs(f - .017)) + .003 * sst(.018, .026, f))
        add(lambda V, N, A: legf(V, N, [(.352, -.020), (.352, .020), (.385, .030), (.425, .024), (.44, 0), (.425, -.024), (.385, -.030)], .003), 'armor_yel', f'kni3{q}', h=.0180, bevel=.003, lift=.002, sub=3, smooth=16, mask=lm, bones=f'{q} Knee', relief=lambda P, f, A, q=q: -.0025 * sst(.002, .0006, np.abs(((leg_uv(P, q)[0] - .39 + .008) % .016) - .008)) * sst(.004, .007, f))
        add(lambda V, N, A: legf(V, N, [(.495, -.034), (.495, .034), (.53, .046), (.655, .036), (.685, .014), (.685, -.014), (.655, -.036), (.53, -.046)], .006), 'armor', f'shin{q}', h=.0155, bevel=.0055, lift=.002, sub=2, smooth=12, mask=lm, bones=f'{q} Calf', relief=lambda P, f, A, q=q: -.0028 * sst(.0028, .0008, np.abs(leg_uv(P, q)[1])) * sst(.01, .016, f) - .0025 * sst(.0025, .0008, np.abs(f - .012)))
        shaft = lambda V, N, A, q=q: (lambda u, s: np.minimum(u - (.548 + .016 * np.cos(s / .06)), .806 - u))(*leg_uv(V, q))
        add(shaft, 'boot', f'shaft{q}', h=.0085, bevel=.004, lift=.002, sub=2, smooth=18, mask=lm, relief=lambda P, f, A, q=q: (lambda u, s: -.002 * sst(.002, .0006, np.abs(f - .010)) - .0018 * sst(.0018, .0005, np.abs(np.abs(s) - .085)) - .0030 * sst(.0040, .0012, np.abs((u % .0135) - .00675)) * sst(.695, .705, u) * sst(.795, .785, u))(*leg_uv(P, q)))
        for k_, uc in enumerate((.598, .652)):
            add(lambda V, N, A, q=q, uc=uc: (lambda u, s: np.where(s > -.06, .0105 - np.abs(u - uc - .10 * s), -1.))(*leg_uv(V, q)), 'strap', f'bs{q}{k_}', h=.0125, bevel=.0014, lift=.0015, sub=2, smooth=14, mask=lm)
            add(lambda V, N, A, q=q, uc=uc: (lambda u, s: -H.sd_poly(sp_(u - uc - .10 * s, s), [(-.013, .045), (.013, .045), (.013, .082), (-.013, .082)], .003))(*leg_uv(V, q)), 'armor_tpu', f'bb{q}{k_}', h=.017, bevel=.002, lift=.0015, sub=3, smooth=14, mask=lm, relief=lambda P, f, A, q=q: -.0014 * sst(.0014, .0005, np.abs(leg_uv(P, q)[1] % .009 - .0045)) * sst(.003, .005, f))
        # gloves: knuckle bar + finger plates + wrist strap
        Fr = H.Rig().hand_frame(q); wp = H.restp(f'{q} Hand')
        hm = wt(q, 'Hand', *[f'Finger{i}{j}' for i in range(5) for j in ('', '1', '2')]) > .5
        def hand(V, N, poly, r=.002, Fr=Fr, wp=wp, side=side): L = (V - wp) @ Fr; return np.where(side(V) & (N @ Fr[:, 2] > .15) & (np.abs(L[:, 0]) < .2), -H.sd_poly(L[:, :2], poly, r), -1.)
        add(lambda V, N, A: hand(V, N, [(.078, -.036), (.070, .034), (.094, .036), (.100, -.032)], .004), 'armor', f'kb{q}', h=.0055, bevel=.0035, lift=.0008, sub=3, smooth=3, mask=hm, relief=lambda P, f, A, Fr=Fr, wp=wp: -.003 * sst(.0025, .0008, np.abs((((P - wp) @ Fr)[:, 1] + .0085) % .0175 - .00875)) * sst(.002, .004, f))
        add(lambda V, N, A: hand(V, N, [(.032, -.024), (.030, .024), (.062, .030), (.064, -.028)], .004), 'armor_tpu', f'mc{q}', h=.0035, bevel=.0022, lift=.0006, sub=3, smooth=3, mask=hm, relief=lambda P, f, A, Fr=Fr, wp=wp: -.0018 * sst(.0018, .0006, np.abs(((P - wp) @ Fr)[:, 0] % .009 - .0045)) * sst(.0025, .004, f))
        for i in range(1, 5):
            a, b, c = (H.restp(f'{q} Finger{i}{j}') for j in ('', '1', '2')); d1 = np.linalg.norm(b - a)
            for j, (p0, p1, bn) in enumerate(((a, b, ''), (b, c, '1'))):
                L_ = np.linalg.norm(p1 - p0); fw = B.bweight(*[f'{q} Finger{i}{k}' for k in ('', '1', '2')])
                def fin(V, N, A, p0=p0, p1=p1, L_=L_, Fr=Fr, j=j): u, s, _ = H.limb_uv(V, p0, p1, Fr[:, 2], .009); r = -H.sd_poly(sp_(u, s), [(L_ * (.34 if j == 0 else .16), -.0068), (L_ * (.34 if j == 0 else .16), .0068), (L_ * .84, .0058), (L_ * .84, -.0058)], .0012); return r
                add(fin, 'armor_tpu', f'f{q}{i}{j}', h=.0026, bevel=.0016, lift=.0005, sub=3, smooth=3, mask=fw > .5, bones=f'{q} Finger{i}{bn}')
        # boots: toe cap, ankle cup, instep straps
        ft = H.restp(f'{q} Foot'); yaw = np.array([sg * .246, 0, .969]); lat = np.array([.969, 0, -sg * .246]) * sg   # lat>0 = outside
        def foot(V): d = V - ft; return d @ yaw, d @ lat, V[:, 1]
        bootv = (B.UV[:, 1] < .275) & (np.abs(np.abs(B.UV[:, 0] - .5) - .2) < .096); isb = np.zeros(len(B.V), bool); isb[B.gm[bootv]] = True
        def btf(fn, side=lambda V, sg=sg: V[:, 0] * sg > 0): return lambda V, N, A: np.where(side(V), fn(*foot(V), N), -1.)
        add(btf(lambda a, l, y, N: np.minimum(np.minimum(a - .118, y - .022), .075 - y + .15 * (.2 - a))), 'armor_tpu', f'toe{q}', h=.0045, bevel=.0028, lift=.0008, sub=2, smooth=3, mask=isb, relief=lambda P, f, A: -.0016 * sst(.0018, .0006, np.abs(f - .009)))
        for k_, (c0, sl) in enumerate(((.052, .35), (.088, .55))): add(btf(lambda a, l, y, N, c0=c0, sl=sl: np.minimum(.0105 - np.abs((a - c0) - sl * (y - .07)) * .85, np.minimum(y - .046, N[:, 1] + .75))), 'strap', f'st{q}{k_}', h=.003, bevel=.0012, lift=.0008, sub=2, smooth=3, mask=isb)
        add(btf(lambda a, l, y, N: np.where(l > 0, .021 - np.hypot(a - .002, y - .088), -1.)), 'armor', f'ank{q}', h=.008, bevel=.005, lift=.001, sub=2, smooth=3, mask=isb, relief=lambda P, f, A: -.002 * sst(.002, .0006, np.abs(f - .009)))
    # chest and back
    tor = B.bweight('Spine', 'Spine1', 'Spine2', 'Pelvis', 'Neck', 'L Clavicle', 'R Clavicle') > .55
    add(lambda V, N, A: np.where((N[:, 2] < -.15), -H.sd_poly(sp_(np.abs(V[:, 0]), V[:, 1]), [(-.09, 1.455), (.045, 1.455), (.082, 1.40), (.075, 1.22), (.045, 1.10), (-.09, 1.10)], .008), -1.), 'armor', 'spine3', h=.013, bevel=.009, lift=.0015, sub=3, smooth=25, mask=tor, relief=lambda P, f, A: -.004 * sst(.004, .0012, np.abs(f - .021)) - .005 * sst(.004, .0012, np.abs((P[:, 1] - 1.12 + .022) % .044 - .022)) * sst(.023, .027, f))
    return o
LOGOS = dict(chest=((.084, 1.286), (.158, .061), 1), back=((0, 1.045), (.17, .062), -1))
@functools.lru_cache(None)
def patch(cx, cy, w, h, fr=1, r=.005, key='p', thick=.0022, B=None):
    """Thin rounded patch following the torso fabric, centred at (cx, cy); fr=1 front, -1 back. UV 0..1, v up, reads correctly from outside."""
    B = body() if B is None else B; tor = B.bweight('Spine', 'Spine1', 'Spine2', 'Pelvis', 'L Clavicle', 'R Clavicle', 'L UpperArm') > .6; a_, b_ = w / 2 - r, h / 2 - r; p = H.plate(B, lambda V, N, A: np.where(N[:, 2] * fr > .1, -H.sd_poly(np.stack([V[:, 0] - cx, V[:, 1] - cy], -1), [(-a_, -b_), (a_, -b_), (a_, b_), (-a_, b_)], r), -1.), h=thick, bevel=.0010, lift=.0008, sub=3, smooth=2, mask=tor, key=f'rider_{VER}_logo_{key}'); H.pose_plate(p); a = list(p._s); V = p.V[a[0]]; a[2] = np.stack([.5 + fr * (V[:, 0] - cx) / w, .5 + (V[:, 1] - cy) / h], 1); p._s = tuple(a); return p
@functools.lru_cache(None)
def name_mat(name):
    """Brand mark woven into the name plate; plain dark plate when the logo file is missing."""
    from ..core import brandlogo as BL
    if not BL.available(): return mats()['logo']
    (_, _), (w, h), _ = LOGOS[name]; k = np.where(np.array([.024, .024, .026]) <= .0031308, 0, 1.055 * np.array([.024, .024, .026]) ** (1 / 2.4) - .055); return M.Mat(color=BL.panel(w / h, 768, k, .94)[::-1].astype(np.float32), rough=.62, uv=1.)
def logo_plate(name):
    """Blank name panel (chest | back): put the official logo texture on it."""
    (cx, cy), (w, h), fr = LOGOS[name]; return patch(cx, cy, w, h, fr, .007, f'{name}{int(w * 1e3)}')
@functools.lru_cache(None)
def mats():
    f = M.micro('orange'); return dict(armor=M.Mat(color=(.021, .021, .023), rough=.40, coat=.5, bump=f * .0004, uv=.16), armor_yel=paint(YEL, .06), armor_tpu=M.Mat(color=(.028, .028, .030), rough=M.worn(.55, .2), bump=f * .0005, uv=.1), boot=M.Mat(color=(.022, .0215, .021), rough=M.worn(.5, .25), bump=f * .0004, uv=.12), logo=M.Mat(color=(.024, .024, .026), rough=.42, uv=1.), knit=M.Mat(color=(.024, .024, .026), rough=.88, bump=M.micro('grip') * .0005, uv=.04), strap=M.Mat(color=(.03, .03, .032), rough=.8, bump=M.micro('grip') * .0006, uv=.05))

# ------------------------------------------------------------------ helmet (rest-pose coordinates, rigid on the head bone)
HC = np.array([0, 1.690, .002])            # centre of the shell
PIVOT = HC + [0, .012, .004]               # visor hinge axis (x)
_T = np.array([0, .12, .25, .36, .44, .52, .60, .68, .78, .88, 1.])
_FR = np.array([(0, .150), (.047, .1435), (.088, .121), (.119, .088), (.1375, .056), (.1505, .022), (.159, -.012), (.1655, -.045), (.170, -.082), (.164, -.112), (.144, -.134)])
_SD = np.array([(0, .150), (.045, .1445), (.080, .1235), (.103, .093), (.115, .060), (.1225, .026), (.1255, -.008), (.1245, -.042), (.119, -.080), (.111, -.107), (.098, -.126)])
_BK = np.array([(0, .150), (.055, .1455), (.102, .126), (.133, .094), (.148, .060), (.1555, .025), (.1565, -.010), (.151, -.042), (.139, -.075), (.127, -.097), (.115, -.112)])
def _shell(a, t, infl=0.):
    """Smooth shell surface. a = 0 front, +pi/2 = left; t = 0 crown .. 1 lower rim."""
    from scipy.interpolate import CubicSpline
    f, d, b = (CubicSpline(_T, q)(t) for q in (_FR, _SD, _BK)); ca, sa = np.cos(a), np.sin(a); wf, wb, ws = np.clip(ca, 0, 1) ** 2, np.clip(-ca, 0, 1) ** 2, sa ** 2; e = 2 / 2.25; r = np.where(ca > 0, f[..., 0], b[..., 0])
    y = wf * f[..., 1] + wb * b[..., 1] + ws * d[..., 1]; return np.stack([(d[..., 0] + infl) * np.sign(sa) * np.abs(sa) ** e, y, (r + infl) * np.sign(ca) * np.abs(ca) ** e], -1) + HC
def _port(a, t, g_=0.):
    """Signed distance (m, + inside) of the eye port, grown by g_."""
    return -H.sd_poly(np.stack([np.abs(a) * .135, (t - .56) * .42], -1), [(-.3, -.047), (.110, -.044), (.168, -.012), (.168, .012), (.122, .058), (.05, .064), (-.3, .064)], .012) + g_
@functools.lru_cache(None)
def helmet_base():
    """Dense shell grid as a Skin bound to the head, attributes (a, t)."""
    na, nt = 480, 250; a = np.linspace(-np.pi, np.pi, na, endpoint=False); t = np.r_[0, .012 + .988 * np.linspace(0, 1, nt)]; Aa, Tt = np.meshgrid(a, t[1:], indexing='ij'); P = _shell(Aa, Tt).reshape(-1, 3); top = _shell(np.zeros(1), np.zeros(1)).reshape(1, 3)
    F = g.grid_faces(na, nt, True, False)[:, ::-1] + 1; k = np.arange(na); cap = np.stack([np.zeros(na, int), 1 + k * nt, 1 + ((k + 1) % na) * nt], 1); V = np.r_[top, P]; m = g.Mesh(V, np.r_[cap, F]); 
    if (m.fn() * (V[m.F].mean(1) - HC)).sum() < 0: m.F = m.F[:, ::-1]
    at = np.r_[[[0., 0.]], np.stack([Aa.ravel(), Tt.ravel()], 1)]; n = len(V); return H.Skin(V=V, F=m.F, W=np.ones((n, 1)), J=np.full((n, 1), H.bone('Head')), UV=np.zeros((n, 2)), Fu=m.F, gm=np.arange(n), sh={}, at=at)
def _relief(a, t, P):
    """Sculpted height (m) of the outer shell."""
    x = np.abs(P[:, 0]); fwd = np.cos(a) > 0; b = np.pi - np.abs(a)
    h = .0032 * sst(.040, .028, x - .012 * sst(0, .3, t)) * sst(.46, .36, t + .25 * (~fwd)) * sst(0., .06, t + .1)          # centre crest
    h = h + .0022 * sst(.004, -.004, np.abs(np.abs(a) - 1.75 - .9 * (t - .5)) * .13 - .030) * sst(.30, .42, t) * sst(.97, .85, t)                                                     # side scallop behind the visor hinge
    lip = (t - .50 - .05 * np.cos(b * 1.6)); h = h + .015 * np.exp(-(b / .75) ** 4) * sst(-.20, .0, lip) * sst(.012, -.002, lip)                                                # integrated rear spoiler with a sharp trailing lip
    h = h - .0036 * sst(-.0012, .0012, _port(a, t, .0135))                                                                                                                    # rebate so that the visor sits flush
    h = h + .0025 * sst(.95, .985, t) - .0016 * sst(.0022, .0008, np.abs(t - .945) * .34)                                                                                       # lower rolled rim + groove
    ch = np.maximum(x - .040, np.abs(P[:, 1] - HC[1] + .094) - .013); h = h - .0075 * sst(.002, -.0015, ch) * fwd                                                              # chin intake
    for k in (-1, 0, 1): h = h + .0052 * sst(.0022, .0010, np.abs(P[:, 1] - HC[1] + .094 - k * .0078)) * sst(.002, -.002, ch) * fwd                                               # louvres
    sl = H.sd_poly(np.stack([np.abs(a) * .11, (t - .265) * .42], -1), [(.036, -.020), (.058, -.014), (.050, .022), (.040, .024)], .002) if True else 0; h = h - .0065 * sst(.0015, -.0015, sl) * fwd        # brow intakes
    ex = H.sd_poly(np.stack([b * .13, (t - .30) * .42], -1), [(.020, -.022), (.034, -.022), (.044, .022), (.022, .022)], .002); h = h - .006 * sst(.0015, -.0015, ex) * (~fwd)   # rear exhausts
    ck = np.abs(P[:, 2] * .35 + (P[:, 1] - HC[1]) + .083) ; h = h - .0010 * sst(.0014, .0005, ck) * sst(.045, .055, x) * sst(-.03, 0, P[:, 2] - HC[2]) * (t > .72)                 # chin-bar panel gap
    return h
def helmet_uv(a, t): return np.stack([a / (2 * np.pi) + .5, t], -1)
@functools.lru_cache(None)
def helmet_mesh():
    """dict name -> [(Mesh in rest pose, material key)]: shell, inner, gasket, fittings, visor."""
    B = helmet_base()
    def make():
        a, t = B.at.T; h = _relief(a, t, B.V); V = B.V + B.N * h[:, None]; A = H._adj(B.F, len(V))
        for _ in range(2): V = V + .45 * (A @ V - V)
        f = -_port(a, t); f = np.where(np.cos(a) > -.2, f, 1.); at = np.c_[np.cos(a), np.sin(a), t]; V2, F2, _, A2 = H._clip(V, B.F, f, at); u, inv = np.unique(F2, return_inverse=True); V2, A2 = V2[u], A2[u]; F2 = inv.reshape(-1, 3); a2 = np.arctan2(A2[:, 1], A2[:, 0]); uv = helmet_uv(a2, A2[:, 2]); N2 = H.vnormals(V2, F2)
        w = uv[F2][..., 0]; bad = (w.max(1) - w.min(1)) > .5; Fb = F2[bad]; fix = Fb.ravel(); ex = uv[fix].copy(); ex[ex[:, 0] < .5, 0] += 1; k = len(V2); F3 = F2.copy(); F3[bad] = k + np.arange(len(fix)).reshape(-1, 3)
        return dict(V=np.r_[V2, V2[fix]], F=F3, N=np.r_[N2, N2[fix]], UV=np.r_[uv, ex])
    d = H.cached(f'helmet_shell_{VER}', make); out = [(g.Mesh(d['V'], d['F'], d['N'], d['UV']), 'hshell')]
    # port contour -> rubber gasket and rolled lower edge trim
    th = np.linspace(0, 2 * np.pi, 720, endpoint=False); r = np.linspace(.05, 1.7, 420); aa, tt = np.cos(th)[:, None] * r, .56 + np.sin(th)[:, None] * .32 * r; fv = _port(aa, tt); k = np.argmax(fv < 0, 1); q = np.arange(720); w = fv[q, k - 1] / (fv[q, k - 1] - fv[q, k]); rr = r[k - 1] + w * (r[k] - r[k - 1]); c = np.stack([np.cos(th) * rr, .56 + np.sin(th) * .32 * rr], 1)   # port contour
    P = _shell(c[:, 0], c[:, 1], -.0045); P = g.catmull(P[::3], 420, closed=True); nn = g.norm(P - HC); prof = g.rrect(.0052, .0085, .002, 5); out.append((g.tube(P, 1., closed=True, profile=prof, up=nn[0]).smooth(50), 'rubber'))
    aa = np.linspace(-np.pi, np.pi, 240, endpoint=False); rim = _shell(aa, np.full(240, .995), .0005); out.append((g.tube(rim, 1., closed=True, profile=g.superellipse(.0095, .013, 3, 20), up=(1, 0, 0)).smooth(60), 'rubber'))
    roll = _shell(aa, np.full(240, .985), -.018); roll[:, 1] -= .002 + .003 * np.cos(aa * 2); out.append((g.tube(roll, .0165 + .002 * np.cos(aa * 24) ** 8 * 0, 20, closed=True).smooth(80), 'lining'))
    ii = B.F[(B.at[B.F][..., 1] < .985).all(1) & ((_port(B.at[:, 0], B.at[:, 1], .004)[B.F] < 0) | (np.cos(B.at[B.F][..., 0]) < -.2)).all(1)]; inn = B.V - B.N * .024; u, inv = np.unique(ii, return_inverse=True); m = g.Mesh(inn[u], inv.reshape(-1, 3)[:, ::-1]); out.append((m.smooth(180), 'lining'))
    ring = _shell(c[:, 0], c[:, 1], -.005); rin = _shell(c[:, 0], c[:, 1], -.026); out.append((g.Mesh(np.r_[ring, rin], np.r_[g.grid_faces(2, 720, False, True), g.grid_faces(2, 720, False, True)[:, ::-1]]).smooth(60), 'lining'))
    ap = lambda field, mat, key, **k: out.append((H.pose_plate(H.plate(B, field, smooth=0, key=f'helm_{VER}_{key}', attr=B.at, **k)), mat))
    aP = lambda A: A[:, 0]; tP = lambda A: A[:, 1]
    # hinge covers, comms unit, vent sliders, spoiler blade, chin spoiler
    hz = lambda V: np.hypot(V[:, 1] - PIVOT[1], (V[:, 2] - PIVOT[2]))
    ap(lambda V, N, A: np.where(np.abs(N[:, 0]) > .5, .0235 - hz(V), -1.), 'hblack', 'hinge', h=.0078, bevel=.003, lift=.0005, sub=0, relief=lambda P, f, A: -.0014 * sst(.0014, .0005, np.abs(f - .0085)) - .0022 * sst(.0024, .0010, np.abs(P[:, 1] - PIVOT[1] - (P[:, 2] - PIVOT[2]) * .4)) * sst(.010, .0115, f))
    ap(lambda V, N, A: np.where(aP(A) > 0, -H.sd_poly(np.stack([V[:, 2] - HC[2], V[:, 1] - HC[1]], -1), [(-.052, -.088), (.018, -.096), (.024, -.076), (-.046, -.062)], .004), -1.), 'hblack', 'comm', h=.0125, bevel=.004, lift=-.001, sub=0, relief=lambda P, f, A: -.001 * sst(.0012, .0004, np.abs(f - .005)))
    ap(lambda V, N, A: np.where(np.cos(aP(A)) > 0, -H.sd_poly(np.stack([np.abs(aP(A)) * .11, (tP(A) - .20) * .42], -1), [(.030, -.020), (.056, -.014), (.058, .008), (.036, .004)], .002), -1.), 'hblack', 'vent', h=.0085, bevel=.0035, lift=.001, sub=0, relief=lambda P, f, A: -.0012 * sst(.0013, .0004, np.abs(A[:, 1] * .42 % .006 - .003)) * sst(.003, .005, f))
    ap(lambda V, N, A: np.where(np.cos(aP(A)) > 0, np.minimum(.052 - np.abs(V[:, 0]) - .35 * np.abs(V[:, 1] - HC[1] + .119), .0045 - np.abs(V[:, 1] - HC[1] + .1185 - .12 * np.abs(V[:, 0]))), -1.), 'hyel', 'chinlip', h=.007, bevel=.002, lift=.0005, sub=0)
    ap(lambda V, N, A: np.where(np.cos(aP(A)) < 0, .0042 - np.abs((tP(A) - .488 - .05 * np.cos((np.pi - np.abs(aP(A))) * 1.6)) * .40), -1.) - .02 * sst(.62, .78, np.pi - np.abs(aP(A))), 'hblack', 'spoil', h=.0165, bevel=.002, lift=.0, sub=0)
    for sg in (1, -1):
        for ang in (0, 120, 240): q = g.R('x', ang)[:3, :3] @ np.array([0, .0168, 0]); out.append((g.bolt(.0021, .0014).tf(g.R('z', -90 * sg)).move(sg * .1322, PIVOT[1] + q[1], PIVOT[2] + q[2]), 'steel'))
    return out
@functools.lru_cache(None)
def visor_mesh():
    B = helmet_base(); f = lambda V, N, A: np.where(np.cos(A[:, 0]) > -.35, _port(A[:, 0], A[:, 1], .0118), -1.); v = H.pose_plate(H.plate(B, f, h=.0020, bevel=.0010, lift=-.0016, sub=0, smooth=0, inset=.0012, attr=B.at, key=f'helm_{VER}_visor'), angle=60)
    k = H.pose_plate(H.plate(B, lambda V, N, A: np.minimum(f(V, N, A) - .001, -H.sd_poly(np.stack([A[:, 0] * .135, (A[:, 1] - .712) * .42], -1), [(-.016, -.006), (.016, -.006), (.012, .010), (-.012, .010)], .002)), h=.0065, bevel=.0018, lift=-.0016, sub=0, smooth=0, attr=B.at, key=f'helm_{VER}_tab')); return v, k
def helmet_paint():
    def make():
        w, h = 2880, 1440; u = (np.arange(w) + .5) / w; t = (np.arange(h) + .5) / h; U, T_ = np.meshgrid(u, t); a = (U - .5) * 2 * np.pi; P = _shell(a, T_); x, y, z = np.moveaxis(P - HC, -1, 0); ax = np.abs(x); s_ = lambda d, e=.0005: 1 - sst(-e, e, d); c = np.ones((h, w, 3)) * (.0085, .0085, .0095); r = np.full((h, w), .24); r += .10 * (cv2.resize(M.micro('smudge'), (w, h)) - .45) + .05 * cv2.resize(M.micro('scratch'), (w, h))
        def ov(m, col, ro=None): nonlocal c, r; c = c * (1 - m[..., None]) + np.asarray(col) * m[..., None]; r = r if ro is None else r * (1 - m) + ro * m
        zy = np.stack([z, y], -1)
        blade = H.sd_poly(zy, [(.150, -.105), (.060, -.070), (-.040, -.040), (-.165, .052), (-.165, .015), (-.06, -.072), (.04, -.100), (.150, -.128)]); g_ = (ax > .03)
        ov(s_(blade) * g_, YEL * 1.02, .22); ov(s_(np.abs(blade - .0045) - .0011) * g_, (.55, .55, .56), .25)
        b2 = H.sd_poly(zy, [(-.02, -.030), (-.150, .080), (-.150, .066), (-.03, -.044)]); ov(s_(b2) * g_, YEL * .95, .22); b3 = H.sd_poly(zy, [(-.045, .000), (-.140, .098), (-.140, .092), (-.050, -.008)]); ov(s_(b3) * g_, (.10, .10, .105), .3)
        fr = z > -.02; top = H.sd_poly(np.stack([ax, T_ * .42], -1), [(.013, .05), (.030, .172), (.040, .172), (.018, .05)]); ov(s_(top) * fr, YEL, .22); ov(s_(np.abs(top - .0035) - .0009) * fr, (.5, .5, .51), .25)
        ov(s_(np.maximum(ax - .0105, -(T_ - .02))) * (T_ < .36), (.035, .035, .037), .45); chin = np.maximum(ax - .042 + .2 * (y + .094), np.abs(y + .094) - .015); ov(s_(chin) * (z > 0), (.014, .014, .015), .55); ov(s_(np.maximum(.94 - T_, -1) * .34), (.012, .012, .013), .5)
        dust = np.clip(g.fbm(P.reshape(-1, 3)[::4], 26, 4).reshape(h, -1) if False else 0, 0, 1); r = r + dust; e = lambda q: np.where(q <= .0031308, q * 12.92, 1.055 * np.maximum(q, 1e-9) ** (1 / 2.4) - .055); return dict(c=H.u8(np.clip(e(c), 0, 1)), r=H.u8(np.clip(r, .08, .9)))
    return H.cached(f'helmet_paint_{VER}e', make)
@functools.lru_cache(None)
def helmet_mats():
    d = helmet_paint(); return dict(hshell=H.tmat(d['c'], d['r'], coat=1., coat_gloss=.985), rubber=M.get('rubber'), steel=M.get('steel'), hblack=M.Mat(color=(.016, .016, .017), rough=M.worn(.38, .2), coat=.3, uv=.12), hyel=M.Mat(color=tuple(YEL), rough=M.worn(.28, .15), coat=1., uv=.2), lining=M.Mat(color=(.022, .022, .024), rough=.95, sheen=.6, bump=M.micro('orange') * .0012, uv=.04),
        visor=M.Mat(color=(.36, .315, .27), metal=1., rough=.035 + .05 * np.clip(M.micro('smudge') - .55, 0, 1) + .05 * M.micro('scratch') ** 3, uv=.3), tab=M.Mat(color=(.02, .02, .021), rough=.4))
@functools.lru_cache(None)
def neck_roll():
    """Padded neck roll and chin curtain closing the helmet towards the collar: [(mesh, material)], rigid on Head."""
    a = np.linspace(0, 2 * np.pi, 96, endpoint=False); q = [(1.590, .094, .118), (1.572, .101, .127), (1.558, .1035, .1295), (1.546, .102, .127), (1.537, .096, .119), (1.533, .087, .107), (1.537, .078, .094), (1.552, .074, .088)]
    P = np.stack([np.c_[rx * np.cos(a), np.full(96, y) + .010 * np.sin(a) * (y < 1.57), rz * np.sin(a) - .004] for y, rx, rz in g.catmull(q, 40)]); m = g.loft(P, caps=False); m = m if (m.fn() * (m.V[m.F].mean(1) * [1, 0, 1])).sum() > 0 else g.Mesh(m.V, m.F[:, ::-1]); l = np.stack([(.1040) * np.cos(a), 1.5585 + .010 * np.sin(a), .130 * np.sin(a) - .004], -1); return [(m.smooth(60), 'lining'), (g.tube(l, .0017, 10, closed=True).smooth(), 'hblack')]
HELMET_DROP = g.T(0, -.026, .003)
def helmet_parts(r, visor=0.):
    X = r.bone_tf('Head') @ HELMET_DROP; m = helmet_mats(); o = [(a, m[k]) for a, k in helmet_mesh() + neck_roll()]; v, k = visor_mesh(); V = g.T(*PIVOT) @ g.R('x', -58 * float(visor)) @ g.T(*-PIVOT) if visor else np.eye(4)
    if visor: V = V @ g.T(*PIVOT) @ g.S(1 + .035 * min(1, visor * 4)) @ g.T(*-PIVOT)
    return [(a.tf(X), b) for a, b in o] + [(v.tf(X @ V), m['visor']), (k.tf(X @ V), m['tab'])]
@functools.lru_cache(None)
def neck_skin():
    """Neck gaiter: thick balaclava tube from inside the collar up into the helmet, and a pleated knit seal that closes the collar opening around it. Weighted Spine2 -> Neck -> Head, so it fills the gap in every posture."""
    n = 72; a = np.linspace(0, 2 * np.pi, n, endpoint=False); ca, sa = np.cos(a), np.sin(a); rows = []; w = []; el = lambda y, rx, rz, dz=0.: np.stack([rx * ca, y + 0 * a, rz * sa + dz], -1)
    for y in np.linspace(1.42, 1.615, 34): t = np.clip((y - 1.47) / .125, 0, 1); f = .0014 * np.sin(y * 420); rows.append(el(y, .0835 - .004 * t + f, .0915 - .002 * t + f, .004 + (y - 1.45) * .10)); w.append((max(0., 1 - 2 * t), 1 - abs(2 * t - 1), max(0., 2 * t - 1)))
    tube = np.stack(rows); q = (NECK @ np.c_[np.stack([.0885 * ca, 0 * a + .058, .0885 * sa], -1), np.ones(n)].T).T[:, :3]; q0 = (NECK @ np.c_[np.stack([.0925 * ca, 0 * a + .030, .0925 * sa], -1), np.ones(n)].T).T[:, :3]; e = el(1.5450, .078, .087, .0135); seal = []; ws = []
    for t in np.r_[-.35, np.linspace(0, 1, 12)]: b = max(t, 0.); seal.append((q0 if t < 0 else q * (1 - b) + e * b) + [0, .010 * np.sin(np.pi * b) + .0014 * np.cos(b * np.pi * 9) * (t >= 0), 0]); ws.append((1 - b, .75 * b, .25 * b))
    def m_(P, W): m = g.loft(P, caps=False); m = m if (m.fn() * ((m.V[m.F].mean(1) - [0, 1.5, 0]) * [1, 0, 1] + [0, .03, 0])).sum() > 0 else g.Mesh(m.V, m.F[:, ::-1]); return m, np.repeat(np.array(W), n, 0)
    (m1, w1), (m2, w2) = m_(tube, w), m_(np.stack(seal), ws); V = np.r_[m1.V, m2.V]; F = np.r_[m1.F, m2.F + len(m1.V)]; W = np.r_[w1, w2]; k = len(V)
    return H.Skin(V=V, F=F, W=W, J=np.tile([H.bone('Spine2'), H.bone('Neck'), H.bone('Head')], (k, 1)), UV=np.zeros((k, 2)), Fu=F, gm=np.arange(k), sh={})

# ------------------------------------------------------------------ poses
def rig(pose='ride', grips=GRIPS, pegs=PEGS, seat=SEAT, head_yaw=0., head_pitch=0., lean=None, t=0., root=None, grip_r=.0175, bar=(1, 0, 0), hip_pitch=14., tuck=0.):
    """Rig for a named pose. ride: hands on grips (L,R), boots on pegs. stand/walk/hold: origin between the feet on the ground."""
    r = H.Rig(root); br = np.sin(t * 2 * np.pi / 3.6)   # breathing
    if pose == 'ride':
        s = np.asarray(seat, float); r.root_to(s + [0, .150, .005], pitch=hip_pitch); r.spine(lean=(25 if lean is None else lean) + .5 * br)
        for q, i, sg in (('L', 0, 1), ('R', 1, -1)):
            p = np.asarray(pegs[i], float); r.leg(q, p + [-sg * .012, .112, -.052], pole=p + [sg * .20, .55, .75]); r.foot(q, (sg * .10, -.10, 1)); r.grip(q, grips[i], bar, grip_r, d=(0, -.45, 1), pole=np.asarray(grips[i], float) + [sg * (.42 - .52 * tuck), -.10 - .55 * tuck, -.50 + .1 * tuck], clav=(2 + .4 * br, 8 + 2 * tuck))
        r.head(yaw=head_yaw, pitch=head_pitch + 2)
    else:
        w = pose == 'walk'; ph = t * 2 * np.pi / 1.05; r.root_to((0.012 * np.sin(t * .9) if not w else .018 * np.sin(ph), .885 - (.012 * np.cos(2 * ph) + .015 if w else 0), 0), yaw=(4 * np.sin(ph) if w else 0), roll=0); r.spine(lean=4 + .5 * br, twist=(-9 * np.sin(ph) if w else 0))
        for q, sg, k in (('L', 1, 0.), ('R', -1, np.pi)):
            if w: c = np.sin(ph + k); up = max(0., np.cos(ph + k)); r.plant(q, (sg * .095, .07 * up, .27 * c), yaw=sg * 6, lift=max(0., -c) * 28 + up * 12)
            else: r.plant(q, (sg * .125, 0, .02 * sg), yaw=sg * 11)
            if pose == 'hold': r.arm(q, r.chest_frame()[:3, 3] + [sg * .17, -.18, .36], clav=(1, 6)); r.hand(q, (-sg * .25, .05, 1), (sg * 1., .1, 0.)); r.fingers(q, (8, 6, 7, 8, 10))
            else: sw = (-22 * np.sin(ph + k) if w else 0); S = r.p(f'{q} UpperArm'); a = np.radians(sw); r.arm(q, S + [sg * .078, -.50 + .06 * abs(np.sin(a)), .06 + .42 * np.sin(a)], pole=S + [sg * .35, -.4, -.6]); r.hand(q, (-sg * .04, -1, .18), (sg * 1, .0, .55)); r.fingers(q, (18, 24, 28, 32, 36), adduct=28)
        r.head(yaw=head_yaw, pitch=head_pitch + 2)
    return r
@functools.lru_cache(None)
def face_skin(): h = H.load_skin('Fire_Male_01', 'head', 2); u = h.UV[h.Fu].mean(1); return h.subset(~((u[:, 1] < .13) & (u[:, 0] > .2) & (u[:, 0] < .33)) & (h.V[h.F][..., 1].max(1) > 1.55))
@functools.lru_cache(None)
def balaclava():
    """Thin black hood under the helmet with an eye port."""
    f = lambda V, N, A: np.where(V[:, 2] > .03, (np.sqrt((V[:, 0] / .066) ** 2 + ((V[:, 1] - 1.6835) / (.0275 - .004 * (np.abs(V[:, 0]) / .06) ** 2)) ** 2) - 1) * .0275, .05); return H.plate(face_skin(), f, h=.0024, bevel=.0012, lift=.0006, sub=1, smooth=3, key=f'rider_{VER}_hood')
def _ease(m, a, b): return float(mech(m, a, b, .05)) if m > a else 0.
@functools.lru_cache(None)
def morph_kit():
    """Space-suit hardware in rest-pose coordinates: list of dict(mesh parts, bone, stage (a,b), mode)."""
    k = []; B = body(); z1 = lambda x, y, fr=1: _surf(x, y, fr)
    # 1 neck ring: bearing + locking dogs, grows out of the collar
    c = np.array([0, 1.4925, .004]); prof = [(.098, -.014), (.112, -.014), (.121, -.010), (.121, -.002), (.1165, .000), (.1165, .004), (.121, .006), (.121, .013), (.115, .018), (.104, .018), (.098, .012)]; ring = g.lathe(prof, 128, closed=True).smooth(40); dog = g.box(.016, .012, .010, .002).move(0, .002, .124); dogs = g.array_ring(dog, 10); bl = g.array_ring(g.bolt(.0026, .0018).move(.110, .0175, 0), 20); tf = g.T(*c) @ g.R('x', 17) @ g.S(1.0, 1, .95)
    k.append(dict(parts=[(ring.tf(tf), 'alu'), (dogs.tf(tf), 'white'), (bl.tf(tf), 'steel')], bone='Spine2', c=c, st=(.02, .26), mode='ring'))
    # 2 chest unit: hard box with display, dials, connectors - slides out and unfolds
    zc = z1(0, 1.255) ; u = lambda m: m.move(0, 1.225, zc + .012); base = g.box(.205, .150, .040, .010, 4); lid = g.box(.176, .066, .012, .004).move(0, .032, .024); scr = g.extrude(g.rrect(.092, .042, .004), .004, .001).smooth(35); scr.UV = scr.V[:, :2] / [.092, .042] + .5; scr = scr.move(-.030, .034, .0315); knobs = g.join([g.cyl(.0125, .012, .002, 36, 'z').move(x, .034, .034) for x in (.040, .070)]); tick = g.join([g.box(.002, .012, .003, .0005).move(x, .034, .0412) for x in (.040, .070)])
    sw = g.join([g.join([g.cyl(.0048, .004, .001, 20, 'z').move(x, -.022, .0225), g.cyl(.002, .012, .0008, 12, 'z').rot('x', 24).move(x, -.022, .029)]) for x in np.linspace(-.078, -.012, 5)]); con = g.join([g.join([g.cyl(.0165, .016, .002, 40, 'z').move(x, -.044, .026), g.torus(.0145, .0025, 40, 10, 'z').move(x, -.044, .034), g.array_ring(g.box(.004, .003, .009, .0008).move(0, .0165, 0), 12, 'z').move(x, -.044, .028)]) for x in (.030, .072)]); led = g.join([g.box(.006, .003, .002, .0006).move(x, .066, .0212) for x in np.linspace(-.08, -.05, 4)]); gr = g.join([g.box(.050, .0016, .002, .0004).move(-.052, -.040 - i * .0045, .0205) for i in range(6)]); hx = g.join([g.bolt(.0032, .0022).rot('x', 90).move(x, y, .020) for x in (-.094, .094) for y in (-.066, .066)]); brk = g.join([g.box(.022, .11, .016, .004).move(x, 0, -.006) for x in (-.112, .112)])
    k.append(dict(parts=[(u(base), 'white'), (u(lid), 'white'), (u(scr), 'screen'), (u(g.join([knobs, sw])), 'alu'), (u(tick), 'yel'), (u(con), 'alu'), (u(led), 'ledy'), (u(g.join([gr, brk])), 'dark'), (u(hx), 'steel')], bone='Spine2', c=np.array([0, 1.225, zc]), st=(.16, .50), mode='pop', dir=(0, 0, 1)))
    # 3 life-support pack: spine frame slides down/up, tanks and radiator extend
    zb = z1(0, 1.27, -1); b_ = lambda m: m.move(0, 1.195, zb - .050); tx = (-.074, .074); core = g.loft([np.c_[g.rrect(w, h, r, 8), np.full(32, z)] for w, h, r, z in ((.19, .27, .03, .056), (.245, .335, .035, .042), (.262, .352, .04, -.010), (.250, .338, .045, -.042), (.21, .29, .045, -.056))]).smooth(45)
    tank = g.join([g.lathe(np.r_[[(0, -.118)], [(.030 * np.sin(q), -.088 - .030 * np.cos(q)) for q in np.linspace(.1, np.pi / 2, 10)], [(.030 * np.sin(q), .088 - .030 * np.cos(q)) for q in np.linspace(np.pi / 2, np.pi - .1, 10)], [(0, .121)]], 48).move(x, -.012, -.058) for x in tx]).smooth(40); val = g.join([g.join([g.cyl(.010, .024, .002, 28).move(x, .120, -.058), g.tube(g.catmull([(x, .130, -.058), (x * .8, .150, -.050), (x * .35, .146, -.036)], 24), .005, 12)]) for x in tx])
    fins = g.join([g.box(.050, .003, .036, .0008).move(0, y, -.062) for y in np.linspace(-.10, .10, 18)]); band = g.join([g.torus(.0312, .0030, 48, 10).move(x, y, -.058) for x in tx for y in (-.068, .044)]); top = g.box(.15, .020, .055, .006).move(0, .180, -.004); lit = g.join([g.box(.040, .005, .003, .001).move(x, .181, -.032) for x in (-.042, .042)]); thr = g.join([g.lathe([(.009, 0), (.017, -.022), (.015, -.022), (.007, 0)], 28, closed=True).move(x, -.175, -.022) for x in (-.09, .09)])
    k.append(dict(parts=[(b_(core), 'pack'), (b_(tank), 'yel'), (b_(g.join([val, band])), 'alu'), (b_(g.join([fins, top])), 'dark'), (b_(lit), 'ledr'), (b_(thr), 'titan')], bone='Spine2', c=np.array([0, 1.195, zb]), st=(.28, .70), mode='pop', dir=(0, 0, -1)))
    # 4 harness straps are plates; 5 sealed wrist cuffs; 6 thigh/ankle seals
    for q in 'LR':
        a, e, w = ARM[q]; d = g.norm(w - e); R_ = g.frame(d); pc = w - d * .045; cuff = g.join([g.lathe([(.040, -.016), (.0485, -.016), (.0505, -.013), (.0505, -.004), (.048, -.002), (.048, .002), (.0505, .004), (.0505, .012), (.047, .016), (.040, .016)], 72, 'z', closed=True)]).smooth(40); lug = g.array_ring(g.box(.012, .006, .014, .0015).move(0, .0515, 0), 6, 'z'); M4 = g.T(*pc) @ R_; sleeve = g.lathe([(.044, -.088), (.0525, -.088), (.0540, -.085), (.0535, -.079), (.0515, -.077), (.0500, -.030), (.0490, -.018), (.044, -.018)], 96, 'z', closed=True).smooth(40); k.append(dict(parts=[(sleeve.tf(M4), 'cuff'), (cuff.tf(M4), 'alu'), (lug.tf(M4), 'yel')], bone=f'{q} ForeTwist', c=pc, st=(.40, .62), mode='ring'))
    return k
def _surf(x, y, fr=1):
    """Garment surface z at (x,y) in the rest pose, front (1) or back (-1)."""
    V = body().V; i = (np.hypot(V[:, 0] - x, V[:, 1] - y) < .03) & (np.abs(V[:, 2]) < .3) & (V[:, 2] * fr > -.02); return float(np.percentile(V[i, 2], 85 if fr > 0 else 15))
@functools.lru_cache(None)
def morph_mats(): return dict(pack=M.Mat(color=(.060, .061, .065), rough=.42, coat=.35), cuff=M.Mat(color=(.225, .23, .24), rough=.42, coat=.4), white=M.Mat(color=(.68, .68, .66), rough=M.worn(.42, .22), uv=.3), alu=M.get('cast_alu'), steel=M.get('steel'), dark=M.get('gunmetal'), yel=paint(YEL, .06), titan=M.get('titanium'), screen=M.Mat(color=_screen(), rough=.12, emit=dict(type='bitmap', bitmap=__import__('mitsuba').Bitmap((_screen() ** 2.2 * 2.2).astype(np.float32)), raw=True), uv=1.), ledy=M.get('led_amber'), ledr=M.get('led_amber'), hose=M.Mat(color=(.035, .035, .037), rough=.6, uv=.1), seal=M.Mat(color=(.055, .055, .058), rough=.62, bump=M.micro('orange') * .0008, uv=.05))
@functools.lru_cache(None)
def _screen():
    """Tiny life-support read-out (numbers and bars, no branding), v-up."""
    im = np.zeros((128, 280, 3), np.uint8); im[:] = (3, 8, 9); a = (90, 242, 216); y_ = (255, 204, 25); f = cv2.FONT_HERSHEY_SIMPLEX
    for i, (n, v) in enumerate((('O2', .92), ('PSI', .6), ('TMP', .45))): cv2.putText(im, n, (10, 32 + i * 36), f, .6, a, 2, cv2.LINE_AA); cv2.rectangle(im, (78, 18 + i * 36), (78 + int(120 * v), 32 + i * 36), a if i else y_, -1)
    cv2.circle(im, (238, 64), 30, a, 3, cv2.LINE_AA); cv2.line(im, (238, 64), (256, 44), y_, 3, cv2.LINE_AA); return im[::-1].astype(np.float32) / 255
@functools.lru_cache(None)
def morph_plates():
    """Pressure layer: white hard panels growing over the garment (plate, material, stage)."""
    B = body(); tor = B.bweight('Spine', 'Spine1', 'Spine2', 'Pelvis', 'Neck', 'L Clavicle', 'R Clavicle') > .5; o = []; sp_ = lambda *a: np.stack(a, -1); K = lambda n: f'rider_{VER}_m_{n}'
    fr = lambda V, N, poly, r=.008: np.where(N[:, 2] > .05, -H.sd_poly(sp_(np.abs(V[:, 0]), V[:, 1]), poly, r), -1.)
    o.append((H.plate(B, lambda V, N, A: fr(V, N, [(.118, 1.13), (.16, 1.14), (.172, 1.33), (.10, 1.425), (.085, 1.40), (.118, 1.32)]), h=.012, bevel=.005, lift=.002, smooth=70, sub=3, mask=tor, key=K('pec6'), relief=lambda P, f, A: -.003 * sst(.003, .001, np.abs(f - .010))), 'white', (.10, .34)))
    o.append((H.plate(B, lambda V, N, A: fr(V, N, [(-.05, .955), (.085, .955), (.105, 1.10), (-.05, 1.10)]), h=.009, bevel=.004, lift=.002, smooth=60, sub=3, mask=tor, key=K('abd6'), relief=lambda P, f, A: -.0045 * sst(.0035, .001, np.abs((P[:, 1] - .96) % .028 - .014)) * sst(.003, .006, f)), 'dark', (.22, .46)))
    for q in 'LR':
        am = B.bweight(f'{q} UpperArm', f'{q} Forearm', f'{q} ForeTwist') > .4; lm = B.bweight(f'{q} Thigh', f'{q} Calf') > .4
        o.append((H.plate(B, lambda V, N, A, q=q: (lambda u, s: np.minimum(u - .115, .200 - u))(*arm_uv(V, q)), h=.010, bevel=.004, lift=.002, smooth=60, mask=am, key=K('ua6' + q), relief=lambda P, f, A, q=q: -.004 * sst(.003, .001, np.abs((arm_uv(P, q)[0] - .115) % .0215 - .01075)) * sst(.002, .005, f)), 'seal', (.34, .60)))
        o.append((H.plate(B, lambda V, N, A, q=q: -H.sd_poly(sp_(*leg_uv(V, q)), [(.06, .0), (.045, .075), (.075, .13), (.20, .118), (.245, .06), (.235, -.035), (.12, -.04)], .008), h=.012, bevel=.005, lift=.002, smooth=18, mask=lm, key=K('th' + q), relief=lambda P, f, A, q=q: -.0035 * sst(.003, .001, np.abs(f - .013)) - .003 * sst(.002, .0008, np.abs(leg_uv(P, q)[1] - .075))), 'cuff', (.50, .78)))
        o.append((H.plate(B, lambda V, N, A, q=q: (lambda u, s: np.minimum(u - .262, .312 - u))(*leg_uv(V, q)), h=.010, bevel=.004, lift=.002, smooth=18, mask=lm, key=K('kr' + q), relief=lambda P, f, A, q=q: -.005 * sst(.003, .001, np.abs((leg_uv(P, q)[0] - .262) % .0167 - .00835)) * sst(.002, .005, f)), 'seal', (.58, .84)))
    return o
@functools.lru_cache(None)
def _cores():
    """For every pressure plate: the nearest points on the limb axis (or the spine) - where the plate waits while it is not needed."""
    def seg(V, a, b): d = b - a; t = np.clip(((V - a) @ d) / (d @ d), 0, 1); return a + t[:, None] * d
    def near(V, pts): c = [seg(V, a, b) for a, b in zip(pts, pts[1:])]; k = np.argmin([((V - x) ** 2).sum(1) for x in c], 0); return np.stack(c)[k, np.arange(len(V))]
    return [V * [0, 1, 0] + [0, 0, .012] if i < 2 else near(V, (LEG if V[:, 1].mean() < .95 else ARM)['L' if V[:, 0].mean() > 0 else 'R']) for i, V in enumerate(p.V for p, _, _ in morph_plates())]
def _grow(p, core, e):
    """Plate at growth e: inside the limb at 0, just under the fabric at .10, full height at 1."""
    q = copy.copy(p); q.V = core + (p.V - core) * (.50 + .50 * float(smooth(e, 0., .10))); return q
def morph_parts(r, m):
    """Space-suit elements at morph m (0-1): plates swell out of the fabric, rings iris open, chest unit and pack extend, hoses grow last."""
    mt = morph_mats(); o = []
    for (p, k, (a, b)), c in zip(morph_plates(), _cores()): e = _ease(m, a, b); hasattr(p, '_s') or H.pose_plate(p); o.append((H.pose_plate(_grow(p, c, e), r, offset=np.full(len(p.V), -.017 * (1 - e))), mt[k]))
    for d in morph_kit():
        e = _ease(m, *d['st']); c = d['c']
        if d['mode'] == 'ring': L = g.T(*c) @ g.S(.78 + .22 * e, .25 + .75 * e, .78 + .22 * e) @ g.R('y', 40 * (1 - e)) @ g.T(*-c) if d['bone'] == 'Spine2' else g.T(*c) @ g.S(.55 + .45 * e) @ g.T(*-c)
        else: q = 1 - np.clip(m - d['st'][0], 0, d['st'][1] - d['st'][0]) / (d['st'][1] - d['st'][0]); w = .30 + .70 * smooth(1 - q, 0, .6); L = g.T(*(c - np.asarray(d['dir'], float) * .085 * (1 - e))) @ g.S(w, .45 + .55 * e, .25 + .75 * e) @ g.T(*-c)
        X = r.bone_tf(d['bone']) @ L; o += [(a.tf(X), mt[k]) for a, k in d['parts']]
    h = max(.034, float(smooth(m, .62, .95))); X = r.bone_tf('Spine2') @ g.T(0, 0, -.10 * (1 - float(smooth(m, .52, .62)))); zc, zb = _surf(0, 1.255), _surf(0, 1.27, -1)      # the hoses wait inside the chest unit
    for x, sg in ((.030, -1), (.072, 1)):
        P = g.catmull([(x, 1.181, zc + .045), (x + sg * .02, 1.172, zc + .085), (sg * .125, 1.155, zc + .070), (sg * .205, 1.165, .055), (sg * .214, 1.17, -.03), (sg * .170, 1.170, zb - .015), (sg * .112, 1.180, zb - .030)], 150); u = np.linspace(0, 149 * h, 150); P = np.stack([np.interp(u, np.arange(150), P[:, i]) for i in range(3)], 1); rr = .0098 + .0011 * np.sign(np.sin(u * 1.9)); o.append((g.tube(P, rr, 16).smooth(180).tf(X), mt['hose']))
        o.append((g.cyl(.0135, .022, .002, 28, 'z').tf(g.T(*P[2]) @ g.frame(P[8] - P[0])).tf(X), mt['alu'])); o.append((g.cyl(.0135, .022, .002, 28, 'z').tf(g.T(*P[-3]) @ g.frame(P[-1] - P[-9])).tf(X), mt['alu']))
    return o
def suit_parts(r, logos=None, morph=0.):
    m = mats(); lg = logos or {}; o = [(shell().pose(r), mat_suit())] + [(a.tf(r.bone_tf('Spine2')), m[k]) for a, k in collar()] + [(H.pose_plate(p, r), m[k]) for p, k in armour()]
    for n, a, b in (('chest', .06, .15), ('back', .18, .30)): q = logo_plate(n); o.append((H.pose_plate(q, r, offset=np.full(len(q.V), -.012 * float(smooth(morph, a, b)))), lg.get(n) or name_mat(n)))      # name panels sink into the fabric before the suit hardware covers them
    return o + morph_parts(r, morph)
def parts(pose='ride', grips=GRIPS, pegs=PEGS, seat=SEAT, head_yaw=0., head_pitch=0., visor=0., suit_morph=0., t=0., root=None, logos=None, helmet=True, **k):
    """-> [(Mesh, Mat)] ready for Scene.add_parts().
    pose 'ride' | 'stand' | 'walk' | 'hold' (both hands forward, palms facing, 0.32 m apart: carrying a box). grips/pegs = (left, right) world points, bar=(1,0,0) cylinder axis, grip_r radius.
    seat = point on top of the saddle. head_yaw>0 looks to his left, head_pitch>0 down (absolute, relative to the pelvis heading). visor 0 closed..1 open. suit_morph 0..1.
    ride only: lean (spine, degrees, default 25), hip_pitch (pelvis forward tilt, 14), tuck 0..1 (racing crouch: elbows in, chest down); hero.rider_kw(p) returns the whole set for the vehicle.
    logos {'chest'|'back': Mat with a logo texture} (blank otherwise). root = 4x4 world transform."""
    r = rig(pose, grips, pegs, seat, head_yaw, head_pitch, t=t, root=root, **k); o = suit_parts(r, logos, suit_morph) + [(neck_skin().pose(r), helmet_mats()['lining'])]
    if helmet: o += helmet_parts(r, visor)
    if visor > .03 or not helmet: o += [(face_skin().pose(r), H.skin_mat('Fire_Male_01')), (H.pose_plate(balaclava(), r), mats()['knit'])] + [(H.eye_mesh().tf(r.bone_tf(f'{q}Eye') @ g.T(*H.EYES[q])), H.eye_mat((.07, .035, .018), .3)) for q in 'LR']
    return o
