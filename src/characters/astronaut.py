"""Colony astronaut: tired, hungry man in his thirties. Indoor pressure suit (bare head and hands) or the EVA suit with a gold-visor helmet.

  from src.characters import astronaut, human
  ps = astronaut.parts(pose='fridge', t=t); scene.add_parts(ps); out = render(...); human.sss(out, ps, cam)   # sss() = skin diffusion pass, before post.finish
World frame: Y up, he faces +Z, origin on the floor between his feet, his left hand is at +X. root=4x4 places him.
"""
import functools, numpy as np, cv2
from ..core import geo as g
from ..core.timeline import smooth, lerp
from ..rendering import materials as M
from . import human as H, rider as R
from .hand import Hand, mat as hand_mat
VER = 13
sst, AV = H.smoothstep, 'Sports_Male_01'
ORANGE, SLATE, SHELL, NAVY = (.62, .155, .022), (.085, .108, .138), (.46, .465, .46), (.020, .027, .040)
HANDLE, PHONE = (-.40, 1.18, .44), (.03, 1.245, .335)

# ------------------------------------------------------------------ garments
WR = .537                                   # sleeve end, metres from the shoulder
def _arm_u(V): return np.where(V[:, 0] > 0, R.arm_uv(V, 'L')[0], R.arm_uv(V, 'R')[0])
def _isarm(B): return B.bweight(*[f'{q} {n}' for q in 'LR' for n in ('Forearm', 'ForeTwist', 'Hand', *[f'Finger{i}{j}' for i in range(5) for j in ('', '1', '2')])]) > .5
@functools.lru_cache(None)
def suit_body():
    """Tailored garment without gloves and stand-up collar."""
    B = R.shell(); au = _arm_u(B.V); arm = _isarm(B); V = B.V.copy()
    for q in 'LR':                                     # the sleeve is gathered onto the glove ring
        a, e, w = R.ARM[q]; d = g.norm(w - e); k = arm & ((V[:, 0] > 0) == (q == 'L')) & (au > .48); P = V[k] - e; t = P @ d; r_ = P - t[:, None] * d; n_ = np.linalg.norm(r_, axis=1); s_ = sst(.490, .528, au[k]); V[k] = e + t[:, None] * d + r_ * ((1 - s_) + s_ * np.minimum(1, .0405 / np.maximum(n_, 1e-4)))[:, None]
    cut = arm & (au > WR + .004); return B.with_(V=V).subset(~cut[B.F].any(1))
@functools.lru_cache(None)
def suit_maps():
    def make():
        A = H.Atlas(R.body()); P = A.P; x, y, z = np.moveaxis(P, -1, 0); arm, leg, tor, collar, bt, gl, front = R.regions(A); ax = np.abs(x); sp_ = lambda *a: np.stack(a, -1); S2 = H.sd_poly; pip = dict(piping=ORANGE, w=.0036)
        p = R.Paint(A, SHELL, .80); fab = A.noise(380, 2, 3); rip = np.maximum(np.cos((x + y * .5) * 2 * np.pi / .0055), np.cos((y - x * .5) * 2 * np.pi / .0055)); slub = A.noise(150, 3, 23); p.c *= (1 + .13 * fab + .07 * slub + .10 * A.noise(7, 3, 5) + .055 * sst(.80, .97, rip) - .035 * sst(.2, -.6, rip))[..., None].astype(np.float32); p.h += (fab * .00042 + slub * .00022 + .00048 * sst(.80, .97, rip)).astype(np.float32)       # rip-stop canvas with slubs
        side = np.maximum(np.abs(z - .012) - .046 - .02 * sst(1.2, .9, y), y - 1.29); p.panel(side, tor, SLATE, .84, 0.); lo = np.maximum(side + .012, np.maximum(y - 1.12, .96 - y)); p.panel(lo, tor); p.ribs(lo, y, tor, .0125, .0024, NAVY)
        yoke = np.where(front, 1.372 + .30 * ax - y, 1.385 - .10 * ax - y); p.panel(np.maximum(yoke, y - 1.60), tor, SLATE, .82, 0., **pip)
        for c in (.062,): z_ = np.where(front & (y < 1.52), np.abs(x + .069), .1); p.panel(z_ - .015, tor, SLATE, .8, .0006); p.over(H.line(z_, .012, .001) * tor, (.03, .03, .032), .5); tz = H.line(z_, .0065, .0008) * tor * sst(.45, .75, A.N[:, 2]); p.over(tz, (.42, .41, .39), .32, .9); p.h += (tz * (.0006 + .0012 * (np.sin(y * 2 * np.pi / .0032) > 0))).astype(np.float32)
        p.over((tor > 0) * (A.N[:, 2] < .35) * (z > .09) * (np.abs(x + .072) < .019), SLATE, .84)     # underside of the zip flap
        for sg in (1, -1):                                     # slanted chest pockets with zips, hip pockets
            o_ = .036 if sg < 0 else 0.; d = np.where(front, S2(sp_(x * sg - o_, y), [(.052, 1.175), (.150 - .5 * o_, 1.200), (.150 - .5 * o_, 1.325), (.052, 1.310)], .004), .1); p.panel(d, tor, None, None, .0012); f = np.where(front, S2(sp_(x * sg - o_, y), [(.050, 1.278), (.152 - .5 * o_, 1.293), (.152 - .5 * o_, 1.327), (.050, 1.312)], .003), .1); p.panel(f, tor, SLATE, .8, .0016)
            d = np.where(front, np.abs(.6 * (x * sg - .10) - (y - 1.045)) - .0022 + .05 * sst(.030, .034, np.abs(x * sg - (.118 if sg > 0 else .134))), .1); p.panel(d, tor, (.03, .03, .032), .5, -.0004)
        lum = np.maximum(ax - .10, np.maximum(y - 1.12, .975 - y)); lum = np.where(front, .05, lum); p.panel(lum, tor); p.ribs(lum, y, tor, .0125, .0026, NAVY); hem = y - .985; p.panel(hem, tor, SLATE, .84, .0012); p.h += (tor * sst(.985, .980, y) * .0011 * (np.abs(np.sin(np.arctan2(x, z) * 95)) - 1)).astype(np.float32)
        for q in 'LR':
            au, a_ = R.arm_uv(P, q); k = arm * ((x > 0) == (q == 'L'))
            p.panel(S2(sp_(au, a_), [(-.12, -.08), (-.12, .08), (.03, .072), (.115, .045), (.115, -.045), (.03, -.072)]), k, SLATE, .82, 0., **pip); el = np.maximum(np.abs(au - .285) - .058, .046 - np.abs(a_)); p.panel(el, k); p.ribs(el, au, k, .0115, .0026, NAVY); ep = S2(sp_(au, a_), [(.235, -.030), (.235, .030), (.34, .034), (.34, -.034)], .008); p.panel(ep, k, SLATE, .74, .0018)
            p.panel(np.abs(au - .435) - .0045, k, ORANGE, .7, .0004); p.panel(S2(sp_(au, a_), [(.13, -.024), (.13, .024), (.20, .024), (.20, -.024)], .003), k, (.15, .16, .17), .93, .0012); p.panel(np.abs(au - .512) - .020, k, SLATE, .8, .0012)
            lu, l_ = R.leg_uv(P, q); k = leg * ((x > 0) == (q == 'L')); kn = np.maximum(np.abs(lu - .285) - .032, np.abs(l_) - .078); p.panel(kn, k); p.ribs(kn, lu, k, .0118, .0030, NAVY); back = np.maximum(np.abs(lu - .42) - .066, .115 - np.abs(l_)); p.panel(back, k); p.ribs(back, lu, k, .012, .0028, NAVY)
            p.panel(S2(sp_(lu, l_), [(.33, -.052), (.33, .052), (.40, .066), (.47, .052), (.47, -.052), (.40, -.066)], .008), k, SLATE, .72, .0022); po = S2(sp_(lu, l_), [(.115, .040), (.115, .150), (.245, .142), (.245, .036)], .004); p.panel(po, k, None, None, .0026); p.panel(S2(sp_(lu, l_), [(.108, .038), (.108, .152), (.150, .150), (.150, .038)], .003), k, SLATE, .8, .0036); p.panel(S2(sp_(lu, l_), [(.146, .080), (.146, .108), (.164, .108), (.164, .080)], .002), k, ORANGE, .8, .0040)
            p.panel(np.abs(l_ - .165) - .0016, k * (lu > .02) * (lu < .56), ORANGE, .7, .0006, seam=False); p.over(k * (lu > .69), (.035, .036, .038), .6)
        p.over(collar, NAVY, .8); p.over(bt, (.060, .061, .064), .55); p.over(bt * sst(.034, .028, y), (.18, .175, .165), .8); p.over(gl, NAVY, .8)
        nb = R.clean_normals(); d = nb * 2 - 1; cav = cv2.GaussianBlur(cv2.Sobel(d[..., 0], -1, 1, 0) + cv2.Sobel(d[..., 1], -1, 0, 1), (0, 0), 2.5); cav = A.at(np.clip(cav * 1.2, -1, 1)); del d
        p.c *= np.clip(1 + .16 * cav, .62, 1.12)[..., None].astype(np.float32); gr = sst(.10, .55, A.noise(9, 4, 9)); rub = np.zeros_like(x)
        for q in 'LR': au, a_ = R.arm_uv(P, q); lu, l_ = R.leg_uv(P, q); hs = (x > 0) == (q == 'L'); rub += hs * (arm * (sst(.09, .0, np.abs(au - .30)) * sst(.07, .02, np.abs(a_)) + .7 * sst(.45, .53, au)) + leg * (sst(.12, .02, np.abs(lu - .40)) * sst(.09, .02, np.abs(l_)) + .6 * sst(.5, .75, lu)))
        edge = np.clip(np.abs(p.h - A.at(cv2.GaussianBlur(A.img(p.h), (0, 0), 4))) / .0007, 0, 1); dust = np.clip(.06 + .17 * gr + .36 * rub * (.35 + .9 * gr) + .12 * np.clip(-cav, 0, 1) + .20 * edge * (.4 + gr), 0, .60); p.over(dust, (.21, .165, .125), .88); fr = edge * sst(.05, .5, A.noise(38, 3, 27)); p.c *= (1 + .16 * fr)[..., None].astype(np.float32);          # soil settles along seams, raised edges are rubbed pale
        p.r = np.clip(p.r + .08 * A.noise(30, 3, 11) - .05 * cav, .25, .96).astype(np.float32)
        return dict(c=H.u8(H.senc(A.img(p.c))), r=H.u8(A.img(p.r)), m=H.u8(A.img(p.mt)), n=H.u8(A.normal(p.h, nb, 1., 1.15)), h=cv2.GaussianBlur(A.img(p.h), (0, 0), 1.1).astype(np.float16))
    return H.cached(f'astro_maps_{VER}', make)
@functools.lru_cache(None)
def eva_maps():
    def make():
        A = H.Atlas(R.body()); P = A.P; x, y, z = np.moveaxis(P, -1, 0); arm, leg, tor, collar, bt, gl, front = R.regions(A); ax = np.abs(x); sp_ = lambda *a: np.stack(a, -1); S2 = H.sd_poly; W, G = (.60, .59, .565), (.16, .165, .17)
        p = R.Paint(A, W, .84); fab = A.noise(300, 2, 3); p.c *= (1 + .06 * fab + .08 * A.noise(6, 3, 5))[..., None].astype(np.float32); p.h += (fab * .00025 + .0011 * A.noise(26, 4, 8, ridged=True)).astype(np.float32)
        p.panel(np.abs(y - 1.05) - .055, tor); p.ribs(np.abs(y - 1.05) - .055, y, tor, .021, .0060, (.40, .395, .38)); p.panel(np.where(front, np.abs(ax - .10) - .0016, .1), tor * (y > 1.11), seam=True); p.panel(np.abs(y - 1.36) - .0015, tor)
        for q in 'LR':
            au, a_ = R.arm_uv(P, q); lu, l_ = R.leg_uv(P, q); ka, kl = arm * ((x > 0) == (q == 'L')), leg * ((x > 0) == (q == 'L')); e = np.abs(au - .285) - .060; p.panel(e, ka); p.ribs(e, au, ka, .020, .0060, (.42, .415, .40)); p.panel(np.abs(au - .10) - .007, ka, ORANGE, .75, .0005); p.panel(np.abs(au - .425) - .0045, ka, ORANGE, .75, .0005)
            kn = np.maximum(np.abs(lu - .415) - .072, -1.); p.panel(kn, kl); p.ribs(np.maximum(kn, .055 - np.abs(l_)), lu, kl, .0215, .0062, (.42, .415, .40)); p.panel(S2(sp_(lu, l_), [(.345, -.048), (.345, .048), (.485, .044), (.485, -.044)], .010), kl, G, .8, .003); p.panel(np.abs(lu - .16) - .0085, kl, ORANGE, .75, .0005); p.panel(np.abs(lu - .055) - .0015, kl); p.panel(S2(sp_(lu, l_), [(.20, .05), (.20, .15), (.31, .14), (.31, .05)], .004), kl, None, None, .003)
        p.over(collar, W, .8); p.over(gl, (.22, .22, .215), .78); p.over(bt, (.34, .335, .32), .7); p.over(bt * sst(.036, .028, y), (.05, .05, .05), .8)
        nb = R.clean_normals(); d = nb * 2 - 1; cav = cv2.GaussianBlur(cv2.Sobel(d[..., 0], -1, 1, 0) + cv2.Sobel(d[..., 1], -1, 0, 1), (0, 0), 2.5); cav = A.at(np.clip(cav * 1.2, -1, 1)); del d; p.c *= np.clip(1 + .14 * cav, .7, 1.1)[..., None].astype(np.float32)
        gr = sst(-.15, .5, A.noise(8, 5, 9)); du = np.clip(sst(.85, .05, y) * .62 * (.45 + .8 * gr) + .07 + .13 * gr + .45 * gl * gr + .14 * np.clip(-cav, 0, 1), 0, .85); p.over(du, (.36, .165, .082), .92); p.r = np.clip(p.r + .06 * A.noise(30, 3, 11), .3, .96).astype(np.float32)
        return dict(c=H.u8(H.senc(A.img(p.c))), r=H.u8(A.img(p.r)), n=H.u8(A.normal(p.h, nb, 1., .8)))
    return H.cached(f'eva_maps_{VER}', make)
@functools.lru_cache(None)
def mats(eva=False):
    f = M.micro('orange'); d = eva_maps() if eva else suit_maps(); m = dict(R.morph_mats()); m.update(suit=H.tmat(d['c'], d['r'], d.get('m', 0.), d['n'], sheen=.2, spec=.4), pad=M.Mat(color=SLATE, rough=M.worn(.62, .2), bump=f * .0004, uv=.12), boot=M.Mat(color=(.075, .076, .08), rough=M.worn(.55, .25), bump=f * .0004, uv=.12), strap=M.Mat(color=(.055, .058, .064), rough=.82, bump=M.micro('grip') * .0006, uv=.05), knit=M.Mat(color=NAVY, rough=.92, uv=.05), cuff=M.Mat(color=(.045, .055, .075), rough=.9, sheen=.5, bump=M.micro('grip') * .0002, uv=.02), org=M.Mat(color=ORANGE, rough=M.worn(.5, .2), uv=.1), port=M.Mat(color=(.30, .305, .315), rough=M.worn(.36, .3), metal=1., bump=M.micro('brushed') * .0001, uv=.06), patch=H.tmat(H.u8(_patch_img()), .85), tape=M.Mat(color=(.12, .125, .13), rough=.9), glass=M.Mat(color=_wrist_img(), rough=.10, emit=_emit(_wrist_img(), 1.3), uv=1.))
    if eva: m.update(pad=m['white'], boot=M.Mat(color=(.20, .165, .14), rough=M.worn(.75, .2), uv=.12), visor=M.Mat(color=(.86, .54, .20), rough=.035, metal=1.), lamp=M.Mat(color=(.8, .8, .8), rough=.3, emit=(3.2, 3.4, 3.7)))
    return m
def _emit(im, k): import mitsuba as mi; return dict(type='bitmap', bitmap=mi.Bitmap((np.asarray(im) ** 2.2 * k).astype(np.float32)), raw=True)
@functools.lru_cache(None)
def _patch_img():
    """Invented colony patch: red planet, orbit, seven stars. No agency or brand marks. v-up."""
    n = 512; im = np.zeros((n, n, 3), np.uint8); im[:] = (16, 24, 40); A_ = cv2.LINE_AA; cv2.circle(im, (256, 256), 236, (196, 92, 28), 16, A_); cv2.circle(im, (256, 330), 118, (164, 62, 30), -1, A_); cv2.circle(im, (232, 306), 86, (190, 84, 44), -1, A_); cv2.ellipse(im, (256, 316), (186, 58), -18, 0, 360, (214, 210, 198), 9, A_)
    for i, a in enumerate(np.linspace(-62, 62, 7)): c = (int(256 + 178 * np.sin(np.radians(a))), int(256 - 168 * np.cos(np.radians(a)))); cv2.circle(im, c, 9, (226, 222, 210), -1, A_)
    y, x = np.mgrid[:n, :n]; th = .86 + .14 * np.sin((x + y) * .9) * np.sin((x - y) * .25); return (im[::-1] / 255. * th[..., None]).astype(np.float32)
@functools.lru_cache(None)
def _wrist_img():
    """Upright for whoever looks at the raised forearm: portrait page, its top towards the hand. Same clock as the phone."""
    from PIL import Image, ImageDraw, ImageFont; W_, H_ = 320, 448; im = Image.new('RGB', (W_, H_), (3, 6, 9)); d = ImageDraw.Draw(im); fo = lambda px, w: ImageFont.truetype(f'{H.ROOT}/assets/fonts/IBMPlexSansArabic-{w}.ttf', px); cy = (120, 214, 230)
    d.text((W_ / 2, 150), '12:04', font=fo(124, 'SemiBold'), fill=(236, 240, 242), anchor='mm'); d.text((W_ / 2, 250), 'SOL 214', font=fo(50, 'Medium'), fill=cy, anchor='mm')
    for i, v in enumerate((.9, .55, .12)): y = 318 + 36 * i; d.rounded_rectangle((36, y, 284, y + 14), 7, fill=(24, 38, 44)); d.rounded_rectangle((36, y, 36 + 248 * v, y + 14), 7, fill=cy if v > .3 else (240, 110, 40))
    return np.ascontiguousarray(np.asarray(im).transpose(1, 0, 2)).astype(np.float32) / 255          # u runs to the elbow, v to the viewer's right

# ------------------------------------------------------------------ hardware (rest-pose coordinates)
RING = g.T(0, 1.4925, .004) @ g.R('x', 17) @ g.S(1.0, 1, .95)
@functools.lru_cache(None)
def hardware():
    """[(mesh, material, bone)] of the indoor suit."""
    o = []; prof = [(.094, -.016), (.108, -.016), (.115, -.012), (.115, -.004), (.1115, -.002), (.1115, .002), (.115, .004), (.115, .010), (.110, .014), (.100, .014), (.094, .009)]; ring = g.lathe(prof, 144, closed=True).smooth(40)
    dam = g.lathe([(.100, -.006), (.099, .006), (.094, .013), (.086, .016), (.080, .012), (.0775, .000), (.0775, -.030), (.085, -.040), (.100, -.030)], 128, closed=True).smooth(60); lk = g.join([g.box(.020, .013, .012, .002).tf(g.R('y', a) @ g.T(0, .003, .117)) for a in (38, -38, 142, -142)]); sc = g.array_ring(g.bolt(.0022, .0014).move(.105, .0138, 0), 24)
    sk = g.lathe([(.106, -.010), (.112, -.013), (.116, -.020), (.121, -.027), (.127, -.031), (.122, -.034), (.108, -.030), (.102, -.018)], 128, closed=True).smooth(60); o += [(sk.tf(RING), 'pad', 'Spine2'), (g.torus(.1185, .0016, 128, 10, 'y').move(0, -.0215, 0).tf(RING), 'org', 'Spine2')]
    tb = RING @ g.R('y', -37) @ g.T(0, -.034, .1225) @ g.R('x', -24); o += [(g.box(.036, .050, .008, .003, 4).tf(tb), 'strap', 'Spine2'), (g.lathe([(0, 0), (.0075, 0), (.0085, .0012), (.0075, .0028), (.003, .0024), (0, .0024)], 40, 'z').move(0, -.006, .004).tf(tb), 'steel', 'Spine2')]
    o += [(ring.tf(RING), 'alu', 'Spine2'), (dam.tf(RING), 'knit', 'Spine2'), (lk.tf(RING), 'org', 'Spine2'), (sc.tf(RING), 'steel', 'Spine2')]
    for sg in (1,):                                                    # suit umbilical port on the left flank: machined, worn, one thin colour ring
        x, y = sg * .118, 1.128; z = R._surf(x, y); n = g.norm(np.array([sg * .42, -.05, 1.])); T = g.T(x, y, z - .006) @ g.frame(n); fl = g.lathe([(0, -.004), (.030, -.004), (.031, .000), (.030, .004), (.024, .005), (0, .005)], 72, 'z').smooth(35); bd = g.lathe([(.0135, .004), (.0215, .004), (.0215, .013), (.0195, .015), (.0195, .019), (.0215, .021), (.0205, .024), (.0150, .024), (.0135, .021)], 72, 'z', closed=True).smooth(35); inn = g.cyl(.0140, .010, .001, 40, 'z').move(0, 0, .011); lug = g.array_ring(g.box(.005, .003, .007, .0008).move(0, .0218, .0085), 9, 'z'); bo = g.array_ring(g.bolt(.0021, .0015).rot('x', 90).move(0, .0268, .0048), 8, 'z'); o += [(fl.tf(T), 'alu', 'Spine1'), (g.join([bd, lug]).tf(T), 'port', 'Spine1'), (g.torus(.0212, .0009, 72, 8, 'z').move(0, 0, .0170).tf(T), 'org', 'Spine1'), (inn.tf(T), 'dark', 'Spine1'), (bo.tf(T), 'steel', 'Spine1')]
    for q in 'LR':                                                     # glove disconnect rings
        a, e, w = R.ARM[q]; d = g.norm(w - e); c = e + d * (WR - np.linalg.norm(e - a)); M4 = g.T(*c) @ g.frame(d); cf = g.lathe([(.0335, -.011), (.0405, -.012), (.0425, -.009), (.0425, -.002), (.0405, .000), (.0405, .003), (.0425, .005), (.0425, .010), (.040, .013), (.0345, .012), (.0325, .006)], 96, 'z', closed=True).smooth(40); lg = g.join([g.box(.012, .005, .010, .0012).tf(g.R('z', b) @ g.T(0, .0435, .0065)) for b in (0, 120, 240)]); kn = g.lathe([(.0345, .008), (.0335, .014), (.0310, .018), (.0290, .014), (.0290, -.010), (.0340, -.012)], 96, 'z', closed=True).smooth(60); el = g.S(1.0, .90, 1); o += [(cf.tf(M4 @ el), 'alu', f'{q} ForeTwist'), (lg.tf(M4 @ el), 'org', f'{q} ForeTwist'), (kn.tf(M4 @ el), 'knit', f'{q} ForeTwist')]
    return o
def _section(V, c, d, up, w=.034, n=96):
    """Sleeve radius around the axis (c, d) for n angles measured from `up`."""
    y = np.cross(d, up); L = V - c; k = (np.abs(L @ d) < w * .6) & (np.linalg.norm(L, axis=1) < .075); Q = L[k]; a = np.arctan2(Q @ y, Q @ up); r = np.hypot(Q @ up, Q @ y); th = np.linspace(-np.pi, np.pi, n + 1)[:-1]; rr = np.array([np.percentile(r[k_], 88) if (k_ := np.abs((a - t + np.pi) % (2 * np.pi) - np.pi) < .22).sum() > 3 else np.nan for t in th]); ok = np.isfinite(rr); rr = np.interp(th, th[ok], rr[ok], period=2 * np.pi); return th, np.convolve(np.r_[rr[-4:], rr, rr[:4]], np.ones(9) / 9, 'valid')
@functools.lru_cache(None)
def _watch():
    """Wrist computer in its own frame: x along the arm towards the elbow, z off the sleeve."""
    bx = g.box(.074, .054, .015, .006, 4).move(0, 0, .004); sc = g.extrude(g.rrect(.056, .040, .004), .002, .0006).smooth(35); sc.UV = sc.V[:, :2] / [.056, .040] + .5; bt = g.join([g.cyl(.0032, .003, .0006, 20, 'z').move(.0325, y_, .0125) for y_ in (-.014, 0, .014)]); return [(bx, 'dark'), (sc.move(-.004, 0, .0115), 'glass'), (bt, 'org')]
def watch(r, V, w=.034):
    """Computer and strap fitted to the posed sleeve V (world vertices of the garment)."""
    a, e, h = R.ARM['L']; d0 = g.norm(h - e); u0 = np.array([.35, .75, .35]); u0 = g.norm(u0 - d0 * (u0 @ d0)); X = r.bone_tf('L ForeTwist'); c = (X @ np.r_[e + d0 * .165, 1])[:3]; d, up = X[:3, :3] @ d0, X[:3, :3] @ u0; d, up = d / np.linalg.norm(d), up / np.linalg.norm(up); y = np.cross(d, up); th, rr = _section(V, c, d, up); T = np.eye(4); T[:3, 0] = -d; T[:3, 2] = up; T[:3, 1] = np.cross(up, -d); T[:3, 3] = c + up * rr[len(rr) // 2]
    P = np.stack([(np.cos(th)[:, None] * up + np.sin(th)[:, None] * y) * (rr + o_)[:, None] + d * z_ for o_, z_ in ((-.002, -w / 2), (.0018, -w / 2), (.0026, -w / 2 + .001), (.0026, w / 2 - .001), (.0018, w / 2), (-.002, w / 2))], 1); m = g.Mesh(P.reshape(-1, 3), g.grid_faces(len(th), 6, True)); f = m.fn(); q = m.V[m.F].mean(1); m = m if (f * (q - (q @ d)[:, None] * d)).sum() > 0 else g.Mesh(m.V, m.F[:, ::-1]); return [(x.tf(T), i) for x, i in _watch()] + [(m.move(*c).smooth(40), 'strap')]
BOOT = ('toe', 'st', 'ank', 'shaft', 'bs', 'bb')
@functools.lru_cache(None)
def plates(eva=False):
    R.armour(); o = []
    for (p, m), k in zip(R.armour(), R.ARM_KEYS):
        n = k.rstrip('0123456789').rstrip('LR'); n = 'bs' if k.startswith('bs') else 'bb' if k.startswith('bb') else 'st' if k.startswith('st') else n
        if n in (('toe', 'st', 'shaft') if eva else BOOT) and n != 'ank': o.append((p, 'strap' if n in ('bs', 'st') else 'boot' if n in ('shaft', 'toe') or eva else 'pad'))
        elif eva and n in ('kb', 'mc'): o.append((p, 'dark'))
    return o

# ------------------------------------------------------------------ EVA
HB = np.array([0, 1.692, .020])
@functools.lru_cache(None)
def eva_body():
    B = R.body(); V = B.V; b = lambda *n: B.bweight(*[f'{q} {x}' for q in 'LR' for x in n]); au = _arm_u(V); arm = b('UpperArm', 'Forearm', 'ForeTwist'); leg = b('Thigh', 'Calf'); hand = b('Hand', *[f'Finger{i}{j}' for i in range(5) for j in ('', '1', '2')]); foot = b('Foot', 'Toe0'); off = .022 * (1 - np.clip(arm + leg + hand + foot, 0, 1)) + arm * .017 * (1 - .75 * sst(.47, .56, au)) + leg * .021 + hand * .0025 + foot * .007
    off = off * (1 - .8 * sst(1.44, 1.50, V[:, 1]) * (np.abs(V[:, 0]) < .13)); L = H._adj(B.F, len(V))
    for _ in range(12): off = .5 * off + .5 * (L @ off)
    return B.with_(V=V + B.N * off[:, None]), off
@functools.lru_cache(None)
def eva_helmet():
    """[(mesh, material)] around HB in rest coordinates; rigid on the chest (he turns inside the bubble)."""
    S = g.S(.158, .172, .172); a = lambda d0, d1, n, r: np.stack([r * np.sin(np.radians(np.linspace(d0, d1, n))), r * np.cos(np.radians(np.linspace(d0, d1, n)))], 1); tilt = g.T(*HB) @ g.R('x', 4); shell = g.lathe(np.r_[a(63, 180, 60, 1.0), a(180, 63, 60, .955)], 160, 'z', closed=False).smooth(50); vis = g.lathe(a(0, 68, 60, .975), 160, 'z').smooth(60); rim = g.lathe(np.r_[a(59.5, 66, 5, 1.030), a(66, 59.5, 5, .97)], 160, 'z', closed=True).smooth(35); rim2 = g.lathe(np.r_[a(67.5, 71, 4, 1.018), a(71, 67.5, 4, .98)], 160, 'z', closed=True).smooth(35)
    hood = g.lathe(np.r_[a(48, 104, 40, 1.075), a(104, 48, 40, 1.040)], 200, 'z', closed=True); az = np.degrees(np.arctan2(hood.V[:, 1], hood.V[:, 0])); keep = ((az > 22) & (az < 158))[hood.F].all(1); hood = g.Mesh(hood.V, hood.F[keep]).smooth(45)
    o = [(shell.tf(tilt @ S), 'white'), (vis.tf(tilt @ S), 'visor'), (rim.tf(tilt @ S), 'dark'), (rim2.tf(tilt @ S), 'org'), (hood.tf(tilt @ S), 'white')]
    for sg in (1, -1):
        T = g.T(*(HB + [sg * .166, .045, .035])) @ g.R('y', sg * 6); o += [(g.box(.030, .046, .085, .008, 4).tf(T), 'white'), (g.box(.022, .034, .004, .003).move(0, 0, .044).tf(T), 'lamp'), (g.join([g.box(.028, .003, .010, .0008).move(0, y, .040) for y in (-.021, .021)]).tf(T), 'dark'), (g.cyl(.022, .016, .003, 48, 'x').tf(g.T(*(HB + [sg * .164, -.02, .02]))), 'alu'), (g.array_ring(g.bolt(.002, .0015).move(.015, 0, 0), 6).rot('z', -90 * sg).tf(g.T(*(HB + [sg * .1725, -.02, .02]))), 'steel')]
    col = g.lathe([(.112, 1.494), (.126, 1.494), (.146, 1.516), (.153, 1.545), (.153, 1.566), (.146, 1.578), (.128, 1.584), (.118, 1.575), (.122, 1.54)], 160, closed=True).smooth(40).tf(g.T(0, 0, .014)); rg = g.lathe([(.150, 1.546), (.1575, 1.548), (.1575, 1.562), (.150, 1.564)], 160, closed=True).smooth(30).tf(g.T(0, 0, .014)); lug = g.array_ring(g.box(.016, .012, .008, .0016).move(0, 1.555, .158), 12).tf(g.T(0, 0, .014)); o += [(col, 'white'), (rg, 'alu'), (lug, 'org')]; return o

# ------------------------------------------------------------------ performance
EXPR = dict(                                # weights may exceed 1: the scan's mouth shapes are subtle (a full smile lifts the corner by 1.6 mm) and its right frown is weaker than the left
    neutral=dict(EyeBlinkLeft=.06, EyeBlinkRight=.07, MouthPressLeft=.05, MouthPressRight=.04),
    tired=dict(BrowInnerUp=.52, BrowDownLeft=.14, BrowDownRight=.10, EyeBlinkLeft=.27, EyeBlinkRight=.31, EyeSquintLeft=.10, EyeSquintRight=.08, CheekSquintLeft=.04, MouthFrownLeft=.55, MouthFrownRight=1.05, MouthShrugLower=.24, MouthPressLeft=.10, MouthPressRight=.05),
    sigh=dict(BrowInnerUp=.70, EyeBlinkLeft=.52, EyeBlinkRight=.55, MouthFrownLeft=.70, MouthFrownRight=1.30, MouthShrugLower=.32, MouthRollUpper=.20, CheekPuff=.12),
    crushed=dict(BrowInnerUp=1.45, BrowDownLeft=.10, EyeBlinkLeft=.24, EyeBlinkRight=.29, EyeSquintLeft=.18, EyeSquintRight=.10, MouthFrownLeft=1.55, MouthFrownRight=2.35, MouthShrugLower=.95, MouthShrugUpper=.10, MouthPressLeft=.20, NoseSneerLeft=.10),
    letdown=dict(BrowInnerUp=1.05, BrowDownLeft=.12, BrowDownRight=.04, EyeBlinkLeft=.36, EyeBlinkRight=.38, EyeSquintLeft=.08, EyeSquintRight=.04, CheekSquintLeft=.05, MouthFrownLeft=.62, MouthFrownRight=1.15, MouthShrugLower=.55, MouthRollLower=.30, MouthPressLeft=.40, MouthPressRight=.26, MouthLeft=.08),
    hope=dict(BrowInnerUp=.38, BrowOuterUpLeft=.40, BrowOuterUpRight=.34, EyeWideLeft=.35, EyeWideRight=.35, MouthSmileLeft=.75, MouthSmileRight=.85, CheekSquintLeft=.10, CheekSquintRight=.12),
    smile=dict(BrowInnerUp=.10, BrowOuterUpLeft=.22, BrowOuterUpRight=.22, CheekSquintLeft=.60, CheekSquintRight=.64, EyeSquintLeft=.45, EyeSquintRight=.45, MouthSmileLeft=1.65, MouthSmileRight=1.80, MouthStretchLeft=.25, MouthStretchRight=.25))
def blink(t):
    """0..1 lid closure; irregular but deterministic (about every 3-5 s, 0.28 s long)."""
    v = 0.
    for i in range(int(t // 3.9) - 1, int(t // 3.9) + 2): t0 = i * 3.9 + 1.55 + 1.2 * np.sin(i * 12.9898 + .7); u = t - t0; v = max(v, float(smooth(u, 0, .09) * (1 - smooth(u, .13, .30)))) if 0 < u < .3 else v
    return v
def expression(mood='tired', t=0.):
    """mood: name in EXPR, dict of shapes, or {'tired': .7, 'hope': .3} blend. Adds blinks, slow lid drift and a breathing nostril/brow micro-motion. The jaw never opens."""
    if isinstance(mood, str): e = dict(EXPR[mood])
    elif set(mood) <= set(EXPR): e = {}; [e.__setitem__(k, e.get(k, 0) + w * v) for m, w in mood.items() for k, v in EXPR[m].items()]
    else: e = dict(mood)
    b = blink(t); mi_ = .02 * np.sin(t * 1.7) + .015 * np.sin(t * .63 + 1)
    for q in ('Left', 'Right'): k = 'EyeBlink' + q; e[k] = min(1., e.get(k, 0) * (1 - b) + b * .98 + mi_ * (1 - b)); e['MouthFrown' + q] = max(0., e.get('MouthFrown' + q, 0) + .6 * mi_)
    e['BrowInnerUp'] = max(0., e.get('BrowInnerUp', 0) + 1.2 * mi_); return e
def rail_sdf(D, y, hz=.0065, hy=.010, z=-.128):
    """Signed distance to the front rail (+ the low clear lip under it) of a refrigerator door bin, see interior.BINS/RAIL. D: 4x4 placing the closed-position door coordinates; y = top of the rail."""
    I = np.linalg.inv(D); c, h = np.array([0, y - hy, z]), np.array([.312, hy, hz]) - .0045; c2, h2 = np.array([0, y - .083, z]), np.array([.309, .012, .001])
    def f(P):
        Q = np.asarray(P) @ I[:3, :3].T + I[:3, 3]; b = lambda c, h: (lambda q: np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0))(np.abs(Q - c) - h); return np.minimum(b(c, h) - .0045, b(c2, h2) - .0008)
    return f
def _belly(r, x, y): return (np.linalg.inv(r.root) @ r.bone_tf('Spine') @ np.array([x, y, R._surf(x, y), 1.]))[:3]
def phone_frame(center=PHONE, tilt=48., yaw=0.):
    """4x4 of the held phone in astronaut space: x = to the right on the screen, y = up on the screen, z = out of the screen (towards his face). Origin = centre of the phone body."""
    n = (g.R('y', yaw) @ np.r_[0, np.sin(np.radians(tilt)), -np.cos(np.radians(tilt)), 0])[:3]; x = g.norm(np.cross([0, 1, 0], n)); M4 = np.eye(4); M4[:3, 0] = x; M4[:3, 1] = np.cross(n, x); M4[:3, 2] = n; M4[:3, 3] = center; return M4
@functools.lru_cache(None)
def _phone_grip():
    """Left-hand joint angles around a 74 x 155 x 8.5 mm slab, solved once in the phone frame (they do not depend on where the phone is)."""
    r = H.Rig(); F = phone_frame((.03, 1.25, .33), 48.); I = np.linalg.inv(F); _phone_hand(r, F); ax = r.flex_axis('L'); HF = r['L Hand'][:3, :3] @ r.R[r.idx['L Hand']][:3, :3].T @ r.hand_frame('L'); hb = np.array([.037, .0775, .0043]) - .002; loc = lambda P: (np.asarray(P) - F[:3, 3]) @ F[:3, :3]
    def sdf(P): q = np.abs(loc(P)) - hb; return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - .002
    def solve(names, axes, ranges, tip_len, tgt, pad, w):
        base = [r[n].copy() for n in names]; o0 = base[0][:3, 3]; offs = [np.linalg.inv(base[i])[:3] @ base[i + 1][:, 3] for i in range(2)]; e2 = g.norm(base[2][:3, 3] - base[1][:3, 3]) * tip_len; e2 = base[2][:3, :3].T @ e2; best = (1e9, None); import itertools
        for a in itertools.product(*ranges):
            R0 = np.eye(3)
            for ax_, v in zip(axes[0], a[:len(axes[0])]): R0 = g.R(ax_, v)[:3, :3] @ R0
            c1, c2 = a[-2:]; A0 = R0 @ base[0][:3, :3]; p1 = o0 + A0 @ offs[0]; fa = R0 @ axes[1]; A1 = g.R(fa, c1)[:3, :3] @ R0 @ base[1][:3, :3]; p2 = p1 + A1 @ offs[1]; A2 = g.R(fa, c1 + c2)[:3, :3] @ R0 @ base[2][:3, :3]; tp = p2 + A2 @ e2; u = np.linspace(0, 1, 5)[:, None]; P = np.r_[o0 + (p1 - o0) * u[1:], p1 + (p2 - p1) * u[1:], p2 + (tp - p2) * u[1:]]; d = sdf(P); e = 60 * np.maximum(0, pad - d).sum() + 6 * abs(d[-1] - pad) + 3 * abs(d[7] - pad) + np.linalg.norm((loc(tp) - tgt) * w) + .00002 * np.abs(a).sum()
            if e < best[0]: best = (e, a)
        return best[1]
    o = {}
    for i, y in ((1, .034), (2, .012), (3, -.010), (4, -.030)): o[i] = solve([f'L Finger{i}{j}' for j in ('', '1', '2')], ([ax], ax), (range(-15, 45, 6), range(10, 100, 8), range(0, 64, 8)), .0225, np.array([.028, y, .0125]), .0085 if i < 4 else .0075, np.array([1, .3, 1]))
    q = r.flex_axis('L'); o[0] = solve(['L Finger0', 'L Finger01', 'L Finger02'], ([HF[:, 2], HF[:, 0]], g.norm(-HF[:, 2] * .75 + ax * .65)), (range(-40, 48, 8), range(-60, 68, 8), range(0, 40, 10), range(0, 50, 10)), .027, np.array([-.027, .030, .0145]), .0098, np.array([1, 1, 1])); return o
def _phone_hand(r, F, **k):
    x, y, n = F[:3, 0], F[:3, 1], F[:3, 2]; d = g.norm(y * .50 + x * .866); r.arm('L', F[:3, 3] - n * .0310 - d * .092 - y * .004, pole=r.p('L UpperArm') + [.35, -.7, .05], **k); r.hand('L', d, -n); return r
def rig(pose='stand', t=0., root=None, head_yaw=0., head_pitch=None, head_roll=0., look=None, handle=HANDLE, phone=PHONE, phone_tilt=48., tap=None, lean=None, **k):
    """pose 'stand' | 'door' (left hand on a refrigerator door bin, see _door_rig) | 'fridge' (right hand on a vertical handle at `handle`, left on his empty stomach) | 'phone' (left hand holds it at `phone`, right index taps) | 'slump' | 'walk' | 'hold' | 'ride'. look = world point for the eyes (astronaut space)."""
    if pose in ('walk', 'hold', 'ride'): r = R.rig(pose, t=t, root=root, head_yaw=head_yaw, head_pitch=head_pitch or 0., **k); return r.look_at(look) if look is not None else r
    if pose == 'door': return _door_rig(t, root, head_yaw, head_pitch, head_roll, look, lean, **k)
    br = np.sin(t * 2 * np.pi / 4.2); sw = np.sin(t * .8 + .5); r = H.Rig(root); wt = 1. if pose != 'fridge' else -1.; L0 = dict(stand=5, fridge=11, phone=8, slump=16)[pose] if lean is None else lean
    r.root_to((.022 * wt + .004 * sw, .878, -.012), yaw=2 * wt, pitch=1, roll=-2.4 * wt); r.spine(lean=L0 - .8 * br, side=2.0 * wt, twist=-2 * wt)
    r.plant('L', (.118, 0, .035 if wt < 0 else -.01), yaw=13); r.plant('R', (-.122, 0, -.02 if wt < 0 else .045), yaw=-17)
    def hang(q, fw=0., out=.062):
        sg = 1 if q == 'L' else -1; r.turn(f'{q} Clavicle', (0, 0, 1), -sg * (3 - .8 * br)); S = r.p(f'{q} UpperArm'); r.arm(q, S + [sg * out, -.492, .075 + fw + .004 * br], pole=S + [sg * .32, -.4, -.7]); r.hand(q, (-sg * .06, -1, .16), (sg * 1, -.02, .62)); r.fingers(q, (16, 20, 25, 30, 34), spread=1.0, adduct=30)
    hp = head_pitch
    if pose == 'fridge':
        r.grip('R', handle, (0, 1, 0), .0135, d=(.10, 0, 1), pole=np.asarray(handle, float) + [-.25, -.55, -.35], clav=(4, 6)); b = _belly(r, .015, 1.115); r.arm('L', b + [.125, .012, .030], pole=r.p('L UpperArm') + [.6, -.30, -.10], clav=(-2, 4)); r.hand('L', (-1, -.12, .10), (.22, .10, 1)); r.fingers('L', (16, 9, 11, 13, 16), spread=3); hp = 13 if hp is None else hp
    elif pose == 'phone':
        F = phone_frame(phone, phone_tilt); x, y, n = F[:3, 0], F[:3, 1], F[:3, 2]; c = F[:3, 3]; _phone_hand(r, F, clav=(0, 5)); ax = r.flex_axis('L'); HF = r['L Hand'][:3, :3] @ r.R[r.idx['L Hand']][:3, :3].T @ r.hand_frame('L'); G_ = _phone_grip()
        for i in range(1, 5): [r.turn(f'L Finger{i}{j}', ax, v) for j, v in zip(('', '1', '2'), G_[i])]
        a_ = G_[0]; R0 = g.R(HF[:, 0], a_[1])[:3, :3] @ g.R(HF[:, 2], a_[0])[:3, :3]; r.set_rot('L Finger0', R0 @ r['L Finger0'][:3, :3]); fa = R0 @ g.norm(-HF[:, 2] * .75 + ax * .65); r.turn('L Finger01', fa, a_[2]); r.turn('L Finger02', fa, a_[3])
        tp = (np.sin(t * 2 * np.pi / .9) * .5 + .5) ** 3 if tap is None else tap; tgt = c + n * (.0058 + .016 * (1 - tp)) + y * (-.018 + .010 * np.sin(t * .7)) + np.array([-.010, 0, 0]); wr = tgt + np.array([-.09, -.07, -.08])
        for _ in range(3):
            Rr = r; Rr.arm('R', wr, pole=r.p('R UpperArm') + [-.45, -.75, .05]); Rr.hand('R', g.norm(np.array([.55, .10, .62]) - n * .42), g.norm(np.array([-.35, .75, -.10]) + n * .35))
            if _ == 0: Rr.fingers('R', (30, (16, 14, 8), (70, 88, 50), (76, 92, 54), (80, 94, 56)), spread=0)
            tip = r.p('R Finger12') + g.norm(r.p('R Finger12') - r.p('R Finger11')) * .0225; wr = wr + (tgt + n * .0075 - tip)
        hp = 30 if hp is None else hp; look = c if look is None else look
    else: hang('L', .02 if pose == 'slump' else 0); hang('R', -.01); hp = dict(stand=6, slump=24)[pose] if hp is None else hp
    r.head(yaw=head_yaw + .5 * sw, pitch=hp - .5 * br, roll=head_roll + (3.0 if pose == 'fridge' else 1.2)); dr = (.8 * np.sin(np.floor(t * 1.1) * 2.4), .6 * np.sin(np.floor(t * .8 + .3) * 3.1))
    if look is None: return r.look(3 + dr[0], (13 if pose == 'fridge' else 3) + dr[1])
    r.look_at(look); return r
GRIP = dict(at=.335, y=1.515, d=(-.30, .90, -.32), back=(.78, .22, -.58), up=.108, off=.0235)       # rail hand in ROOM axes relative to the door: distance from the hinge, rail top, wrist->knuckles, out of the back of the hand
def _door_rig(t, root, head_yaw, head_pitch, head_roll, look, lean, door=None, hip=(-.045, .862, -.03), yaw=0., breath=1.):
    """'door': tired weight on the right leg, LEFT hand hanging on the front rail of a refrigerator door bin (4x4 `door` = root^-1 @ interior.door_tf(a)): palm on the outer face, fingers over the top, forearm upright in line with the hand; RIGHT hand flat on the empty stomach. The fingers themselves are solved in door_hands()."""
    br = np.sin(t * 2 * np.pi / 4.2) * breath; sw = np.sin(t * .8 + .5); r = H.Rig(root); L0 = 15 if lean is None else lean
    r.root_to((hip[0] - .004 * sw, hip[1], hip[2]), yaw=yaw, pitch=1, roll=4.0); r.spine(lean=L0 - .9 * br, side=-4.5, twist=3); r.plant('L', (.150, 0, .060), yaw=20); r.plant('R', (-.105, 0, -.03), yaw=-14)
    wr, d, back = rail_frame(np.asarray(door, float)); r.arm('L', wr, pole=r.p('L UpperArm') + [.10, -.60, .10], clav=(7, 8)); r.hand('L', d, back, roll0=-90)
    x, y = -.030, 1.116; b = _belly(r, x, y); tx = _belly(r, x + .045, y) - _belly(r, x - .055, y); ty = _belly(r, x, y + .04) - _belly(r, x, y - .04); back = g.norm(np.cross(tx, ty)); d = g.norm(tx / np.linalg.norm(tx) - .12 * ty / np.linalg.norm(ty)); r.arm('R', b - d * .072 + back * .0245, pole=r.p('R UpperArm') + [-.62, -.42, -.16], clav=(-4, 5)); r.hand('R', d, back)
    hp = 12 if head_pitch is None else head_pitch; r.head(yaw=head_yaw + .5 * sw, pitch=hp - .5 * br, roll=head_roll); dr = (.8 * np.sin(np.floor(t * 1.1) * 2.4), .6 * np.sin(np.floor(t * .8 + .3) * 3.1))
    if look is None: return r.look(dr[0], 12 + dr[1])
    return r.look_at(np.asarray(look, float) + np.array([dr[0], dr[1], 0]) * .012)
def rail_frame(D, G=GRIP):
    """Wrist position, hand direction and back direction (astronaut space) of the hand on the door rail. Bound to the door, so it travels with the swing."""
    R0 = D[:3, :3] @ g.R('y', -96.3)[:3, :3].T; d = g.norm(np.array(G['d'])); b = np.array(G['back']); b = g.norm(b - d * (b @ d)); d, b = R0 @ d, R0 @ b; c = D[:3, :3] @ [G['at'] - .40, G['y'], -.128] + D[:3, 3]; return c - d * G['up'] + b * G['off'], d, b
@functools.lru_cache(None)
def _grip_angles():
    """Finger joints of the rail hand and the stomach hand, solved once against the real surfaces (relative to door and belly they never change) and cached."""
    def make(): L, R_, _ = _solve_grip(); return dict(zip(('la', 'ls', 'lt', 'ra', 'rs', 'rt'), (*L, *R_)))
    d = H.cached(f'astro_grip_{VER}_{H.ver(tuple(map(str, GRIP.items())))}', make); return (d['la'], d['ls'], d['lt']), (d['ra'], d['rs'], d['rt'])
def _solve_grip():
    from ..environments.interior import door_tf
    root = g.T(-.01, 0, .66) @ g.R('y', 180); door = np.linalg.inv(root) @ door_tf(.80); r = _door_rig(2.9, root, 0., None, 0., None, None, door=door); D = root @ door; L = Hand(r, 'L').set([[4, 8, 10], [30, 20, 10], [30, 20, 10], [30, 20, 10], [30, 20, 10]], (0, 4, 1, -2, -5)); f = rail_sdf(D, GRIP['y'])
    L.wrap(f, .0006, step=3.); L.wrap(f, .0006, start=np.maximum(L.a - 3.5, 0), step=.7); L.a[0], L.sp[0], L.tw[0], L.best = (-6, 22, 34), -13, 2, None          # thumb round the rail from below, nail behind the forefinger
    S_ = garment(r); from scipy.spatial import cKDTree; tr = cKDTree(S_.V)
    def cloth(P): q, i = tr.query(P); return ((P - S_.V[i]) * S_.N[i]).sum(1)
    R_ = Hand(r, 'R').set([[0, 0, 0], [-8, 9, 7], [-8, 10, 8], [-7, 12, 9], [-6, 14, 11]], (26, 5, 1., -2.5, -6)); R_.rest(cloth, .0026); w = R_.points()[_thumb_root()].mean(0); up = (root[:3, :3] @ np.array([.50, .86, .02])) * .085; R_.press_thumb(cloth, w + up, press=.003, tw=(-15, 0, 15)); return (L.a, L.sp, L.tw), (R_.a, R_.sp, R_.tw), (L.best, R_.best)
@functools.lru_cache(None)
def _thumb_root(): from .hand import data; D = data(); return np.argsort(np.linalg.norm(D['V'] - D['J'][0, 0], axis=1))[:40]
def door_hands(r): return [Hand(r, q).set(*a) for q, a in zip('LR', _grip_angles())]
@functools.lru_cache(None)
def _fine_suit(): return H.refine(suit_body(), 2)
def garment(r, seed=0, gain=1.):
    """Garment with folds that belong to the pose (see human.cloth_folds) -> Mesh on geometry vertices. Hardware, patch and cuffs stay flat."""
    B = suit_body(); fine, O = _fine_suit(); V = B.V; x, y, z = V.T; arm = B.bweight(*[f'{q} {n}' for q in 'LR' for n in ('UpperArm', 'Forearm', 'ForeTwist')]); leg = B.bweight(*[f'{q} {n}' for q in 'LR' for n in ('Thigh', 'Calf', 'Foot')]); au = _arm_u(V); lu = np.where(x > 0, R.leg_uv(V, 'L')[0], R.leg_uv(V, 'R')[0]); ax = np.zeros_like(V); ax[:, 1] = -1.
    for q, sg in (('L', 1), ('R', -1)): a, e, w = R.ARM[q]; k = (x * sg > 0) & (arm > .35); ax[k] = np.where((au[k] > np.linalg.norm(e - a))[:, None], g.norm(w - e), g.norm(e - a))
    lam = .047 - .017 * arm + .010 * leg; slack = .012 + .035 * arm * (1 - sst(.47, .53, au)) + .055 * sst(1.17, 1.06, y) * sst(.99, 1.03, y) * (1 - arm) * (1 - leg) + .05 * sst(.5, .9, leg) * sst(.05, .0, np.abs(lu - .42) - .05); keep = 1 - .75 * np.exp(-((x + .072) / .020) ** 2) * (z > .06) * (1 - arm); near = lambda c, r0, r1: sst(r0, r1, np.linalg.norm(V[:, :2] - c, axis=1) + 9 * (z < 0))
    for c, r0, r1 in (((.101, 1.360), .034, .060), ((-.130, 1.347), .040, .070), ((.118, 1.128), .036, .060)): keep *= near(np.array(c), r0, r1)
    keep *= sst(1.475, 1.43, y + 9 * 0) * (1 - arm * sst(.485, .515, au)) * (1 - .85 * sst(1.005, .985, y) * (1 - arm) * (1 - leg)); keep *= 1 - arm * (x > 0) * sst(.055, .035, np.abs(au - .445)); amp, ph = H.cloth_folds(B, r, ax, lam, slack, seed=seed); amp = amp * keep * gain
    for _ in range(2): amp = .5 * amp + .5 * (H._adj(B.F, len(V)) @ amp)
    P = H.skin_points(fine.V, fine.W, fine.J, r.X()); N = H.vnormals(P, fine.F); ph_f = O @ ph + .35 * g.fbm(fine.V, 60, 2, seed=5); am = O @ amp; kp = O @ keep; h = am * (.80 * H.fold_profile(ph_f) + .34 * H.fold_profile(2.6 * ph_f + 2.2 * g.fbm(fine.V, 22, 3, seed=8)) * sst(-.1, .4, g.fbm(fine.V, 11, 2, seed=9))) + (.0007 + .12 * am) * g.fbm(fine.V, 48, 3, seed=6, ridged=True) * kp; P = P + N * h[:, None]
    return g.Mesh(P + H.vnormals(P, fine.F) * _relief()[:, None] * 1.5, fine.F, H.vnormals(P, fine.F))
@functools.lru_cache(None)
def _relief():
    """Painted height (pockets, flaps, piping) at the fine vertices: real edges that throw a small shadow."""
    fine, _ = _fine_suit(); h = suit_maps()['h'].astype(np.float32); n = h.shape[0]; q = np.zeros(len(fine.V)); q[fine.gm] = h[np.clip((fine.UV[:, 1] * n).astype(int), 0, n - 1), np.clip((fine.UV[:, 0] * n).astype(int), 0, n - 1)]; return q
def draped(S_, touch=()):
    """garment() + meshes that press into it (hands): the cloth gives way under them, swells at their edge and is dragged into short radial folds. -> Mesh with UV"""
    from scipy.spatial import cKDTree; fine, _ = _fine_suit(); P, N0 = S_.V.copy(), S_.N; body = _not_arm()
    for m in touch:
        T_ = cKDTree(m.V); d, i = T_.query(P, distance_upper_bound=.050); k = np.flatnonzero(np.isfinite(d) & body); v = P[k] - m.V[i[k]]; n = N0[k]; hgt = ((m.V[i[k]] - P[k]) * n).sum(1); lat = np.linalg.norm(v + hgt[:, None] * n, axis=1)            # hgt > 0: the hand lies above the cloth here
        under = np.where(lat < .004, np.clip(.0006 - hgt, 0, .020), 0); near = H.smoothstep(.028, .0, hgt); rim = np.exp(-((lat - .0075) / .0052) ** 2) * near; sag = np.exp(-(lat / .012) ** 2) * near; ph = g.fbm(P[k], 95, 2, seed=77); P[k] += n * (-under - .0022 * sag + (.0026 + .0016 * ph) * rim)[:, None]
    return g.Mesh(P[fine.gm], fine.Fu, H.vnormals(P, fine.F)[fine.gm], fine.UV)
@functools.lru_cache(None)
def _not_arm(): fine, _ = _fine_suit(); return np.abs(fine.V[:, 0]) < .215
@functools.lru_cache(2)
def face(): return H.Face(AV, style='tousled')
@functools.lru_cache(None)
def _tags(): return [(R.patch(.101, 1.298 + .062, .058, .058, 1, .028, 'mp', .0026), 'patch'), (R.patch(-.130, 1.347, .072, .020, 1, .003, 'nt2', .0020), 'tape')]
def parts(pose='stand', t=0., suit='indoor', mood='tired', root=None, hair=True, folds=None, glint=None, **k):
    """-> [(Mesh, Mat)]. suit 'indoor' (face + bare hands) | 'eva' (helmet, pack, chest unit). mood see expression(); folds=True: geometric cloth folds computed from the pose (default for 'door', ~2 s per frame); glint=(light, camera[, gain]) world points: catchlight on both corneas; other arguments go to rig()."""
    r = rig(pose, t, root, **k)
    if suit == 'eva':
        m = mats(True); B, off = eva_body(); o = [(B.pose(r), m['suit'])]; o += [(H.pose_plate(p, r, offset=np.full(len(p.V), .0165 if (i == 'boot' and p.V[:, 1].max() > .2) else .0072 if i != 'dark' else .0025)), m[i]) for p, i in plates(True)]; o += [(H.pose_plate(p, r, offset=np.full(len(p.V), .019)), m['white' if i == 'white' else 'pad' if i == 'dark' else i]) for (p, i, _), n in zip(R.morph_plates(), range(99)) if n < 2]
        for d in R.morph_kit():
            if d['mode'] == 'ring' and d['bone'] == 'Spine2': continue
            dz = g.T(0, 0, .020) if d.get('dir', (0, 0, 0))[2] > 0 else g.T(0, .03, -.018) @ g.T(0, 1.27, 0) @ g.S(1.12, 1.18, 1.10) @ g.T(0, -1.27, 0) if d.get('dir', (0, 0, 0))[2] < 0 else np.eye(4); X = r.bone_tf(d['bone']) @ dz; o += [(a.tf(X), m['white' if (i == 'yel' and d.get('dir', (0, 0, 0))[2] < 0) else 'org' if i == 'yel' else i]) for a, i in d['parts']]
        X = r.bone_tf('Spine2'); return o + [(a.tf(X), m[i]) for a, i in eva_helmet()]
    m = mats(); folds = pose == 'door' if folds is None else folds; hs = door_hands(r) if pose == 'door' else [Hand(r, q).like(r) for q in 'LR']; hm = [h.mesh() for h in hs]; cloth = draped(garment(r), hm[1:] if pose == 'door' else hm) if folds else suit_body().pose(r); o = [(cloth, m['suit'])] + [(H.pose_plate(p, r), m[i]) for p, i in plates() + _tags()] + [(a.tf(r.bone_tf(b)), m[i]) for a, i, b in hardware()] + [(a, m[i]) for a, i in watch(r, cloth.V)]
    o += [(x, hand_mat()) for x in hm] + [(g.join([h.cuff() for h in hs]), m['cuff'])]; e = expression(mood, t); return o + face().parts(r, e, iris=(.075, .036, .016), hair=hair, glint=glint, crease=float(np.clip((e.get('BrowInnerUp', 0) - .60) / .75, 0, 1)))
