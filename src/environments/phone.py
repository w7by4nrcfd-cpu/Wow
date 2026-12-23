"""Generic modern smartphone (no brand) + original Arabic food-delivery UI.
  phone(screen_rgb=None, brightness=.9, on=True) -> parts. Body .0715 x .1465 x .0079 m, centred on the origin, screen faces +Z, top = +Y.
  screen_order(progress) -> (H,W,3) sRGB 0-1 array SCREEN=(1080,2276). progress: 0-.45 product page, .45-.55 thumb presses the button, .55-.70 sending, .70-1 confirmation sheet + tracker.
  LOGO_RECT  = (x0,y0,x1,y1) px kept EMPTY for the official logo: pass  logo=RGBA float array  to have it pasted there, or paste it yourself.
  CTA_RECT   = the order button (aim the finger here):  screen_point(px,py) -> metres on the glass."""
import os, functools, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import arabic_reshaper; from bidi.algorithm import get_display
from ..core import geo as g
from ..core.timeline import smooth, smoother, ramp, lerp
from ..rendering import materials as M
from ..rendering.materials import Mat, srgb
from .food import uvf, cached, cmesh, to_srgb
from ..core import brandlogo as BL
FONT = os.path.join(os.path.dirname(__file__), '../../assets/fonts/IBMPlexSansArabic-%s.ttf')
SCREEN = (1080, 2276); BODY = (.0715, .1465, .0079); BEZEL = .0019; DISP = (BODY[0] - 2 * BEZEL, BODY[1] - 2 * BEZEL)
LOGO_RECT = (606, 142, 1020, 246); CTA_RECT = (60, 2030, 700, 2172); PHOTO = (60, 416, 1020, 1106)
Y, INK, GREY, LINE, BG, SOFT = (255, 215, 0), (23, 23, 26), (122, 124, 130), (232, 232, 235), (255, 255, 255), (246, 246, 247)

# ------------------------------------------------------------------ UI
@functools.lru_cache(None)
def font(px, w='Medium'): return ImageFont.truetype(FONT % w, px, layout_engine=ImageFont.Layout.BASIC)
@functools.lru_cache(None)
def ar(s): return get_display(arabic_reshaper.reshape(s))
def text(d, xy, s, px, fill=INK, w='Medium', anchor='rm'): d.text(xy, ar(s), font=font(px, w), fill=fill, anchor=anchor)
def burger_photo(W=960, H=690, spp=40):
    """Menu photograph rendered from food.py on a yellow sweep (cached)."""
    def f():
        from ..rendering.render import Scene, Camera, render; from ..postprocessing import post; from . import food as F
        s = Scene(); s.add_parts(F.burger(detail=.5)); s.add_parts(F.carton() + F.fries(), g.T(.128, 0, -.075) @ g.R('y', -14)); s.add_parts(F.loose_fries([(-.085, .055, 35, 3), (.075, .068, 160, 7)]))
        a = np.linspace(0, np.pi / 2, 24); pr = np.r_[[[1.2, 0]], np.c_[-.45 - .25 * np.sin(a), .25 - .25 * np.cos(a)], [[-.7, 1.4]]]; P = np.stack([np.c_[np.full(len(pr), x), pr[:, 1], pr[:, 0]] for x in (-1.6, 1.6)]); sw = g.Mesh(P.reshape(-1, 3), g.grid_faces(2, len(pr))).smooth(60); s.add(sw, Mat(color=srgb('#F7BE0A') * .95, rough=.75))
        s.hdri('assets/hdri/studio_small_09_4k.hdr', .5, 60); s.softbox((-.5, .55, -.25), (0, .05, 0), .45, .45, (26, 24, 21)); s.softbox((.4, .5, .75), (0, .05, 0), .6, .5, (9, 8.7, 8.2))
        r = render([(s.build(), Camera((-.035, .125, .66), (.028, .062, 0), 72, fstop=7, focus=.61))] * 8, None, W, H, spp, 7); return dict(im=post.finish(r['rgb'], exposure=.25, grain=0, vignette=.08, bloom_s=.05).astype(np.float32))
    return cached(('uiphoto4', W, H, spp), f)['im']
@functools.lru_cache(None)
def _photo(): return Image.fromarray((np.clip(burger_photo(), 0, 1) * 255).astype(np.uint8)).resize((PHOTO[2] - PHOTO[0], PHOTO[3] - PHOTO[1]), Image.LANCZOS)
@functools.lru_cache(None)
def _mask(w, h, r): k = 4; m = Image.new('L', (w * k // 2, h * k // 2)); ImageDraw.Draw(m).rounded_rectangle((0, 0, w * k // 2 - 1, h * k // 2 - 1), r * k // 2, 255); return m.resize((w, h), Image.LANCZOS)
def rr(im, box, r, fill): x0, y0, x1, y1 = (int(round(v)) for v in box); im.paste(Image.new('RGB', (x1 - x0, y1 - y0), fill), (x0, y0), _mask(x1 - x0, y1 - y0, int(r)))
def shadow(im, box, r, blur=26, dy=10, a=.13):
    x0, y0, x1, y1 = (int(v) for v in box); p = blur * 3; m = Image.new('L', (x1 - x0 + 2 * p, y1 - y0 + 2 * p)); m.paste(_mask(x1 - x0, y1 - y0, int(r)), (p, p)); m = m.filter(ImageFilter.GaussianBlur(blur)).point(lambda v: int(v * a)); im.paste(Image.new('RGB', m.size, (20, 20, 24)), (x0 - p, y0 - p + dy), m)
def icon(size, fn, color):
    """Anti-aliased icon: fn(draw, k) paints white on a 4x mask."""
    k = 4; m = Image.new('L', (size * k, size * k)); fn(ImageDraw.Draw(m), size * k); return m.resize((size, size), Image.LANCZOS), color
def put(im, ic, xy): m, c = ic; im.paste(Image.new('RGB', m.size, c), (int(xy[0] - m.width / 2), int(xy[1] - m.height / 2)), m)
def _pin(d, s): d.ellipse((.18 * s, .06 * s, .82 * s, .70 * s), fill=255); d.polygon([(.25 * s, .55 * s), (.75 * s, .55 * s), (.5 * s, .97 * s)], fill=255); d.ellipse((.37 * s, .25 * s, .63 * s, .51 * s), fill=0)
def _star(d, s): d.polygon([(s / 2 + s * (.48 if i % 2 == 0 else .2) * np.sin(i * np.pi / 5), s / 2 - s * (.48 if i % 2 == 0 else .2) * np.cos(i * np.pi / 5)) for i in range(10)], fill=255)
def _check(d, s): d.line([(.24 * s, .52 * s), (.43 * s, .70 * s), (.77 * s, .32 * s)], fill=255, width=int(.10 * s), joint='curve'); [d.ellipse((x * s - .05 * s, y * s - .05 * s, x * s + .05 * s, y * s + .05 * s), fill=255) for x, y in ((.24, .52), (.77, .32), (.43, .70))]
def _cart(d, s): d.line([(.10 * s, .20 * s), (.24 * s, .20 * s), (.36 * s, .62 * s), (.78 * s, .62 * s), (.88 * s, .32 * s), (.28 * s, .32 * s)], fill=255, width=int(.075 * s), joint='curve'); [d.ellipse((x * s - .07 * s, .72 * s, x * s + .07 * s, .86 * s), fill=255) for x in (.42, .72)]
def _clock(d, s): d.ellipse((.08 * s, .08 * s, .92 * s, .92 * s), outline=255, width=int(.09 * s)); d.line([(.5 * s, .26 * s), (.5 * s, .52 * s), (.68 * s, .62 * s)], fill=255, width=int(.08 * s), joint='curve')
@functools.lru_cache(None)
def _base():
    W, H = SCREEN; im = Image.new('RGB', SCREEN, BG); d = ImageDraw.Draw(im); text(d, (W - 78, 66), '١٢:٠٤', 42, w='SemiBold'); x = 78                 # status bar (RTL: clock right)
    d.rounded_rectangle((x, 50, x + 62, 82), 9, outline=INK, width=4); d.rounded_rectangle((x + 7, 57, x + 46, 75), 4, fill=INK); d.rounded_rectangle((x + 65, 60, x + 70, 72), 2, fill=INK)
    for i in range(4): d.rounded_rectangle((x + 92 + i * 14, 78 - 8 * i - 2, x + 101 + i * 14, 82), 3, fill=INK)
    for i, y in enumerate((192,)): rr(im, (60, y - 50, 160, y + 50), 34, SOFT); put(im, icon(56, _cart, INK), (110, y)); rr(im, (128, y - 58, 166, y - 20), 19, Y); text(d, (147, y - 40), '١', 26, w='Bold', anchor='mm')
    put(im, icon(56, _pin, Y), (W - 88, 330)); text(d, (W - 132, 306), 'التوصيل إلى', 30, GREY); text(d, (W - 132, 350), 'القاعدة الأولى، سهل أكيداليا، المريخ', 38, w='SemiBold'); d.line([(84, 322), (102, 340), (120, 322)], fill=INK, width=5, joint='curve')
    shadow(im, PHOTO, 48, 30, 16, .16); im.paste(_photo(), PHOTO[:2], _mask(PHOTO[2] - PHOTO[0], PHOTO[3] - PHOTO[1], 48)); rr(im, (90, 446, 386, 520), 37, BG); put(im, icon(40, _clock, INK), (348, 483)); text(d, (318, 482), 'توصيل سريع', 32, w='SemiBold')
    text(d, (W - 60, 1184), 'برجر الجبن المشوي', 66, w='Bold'); put(im, icon(48, _star, Y), (84, 1186)); text(d, (116, 1186), '٤٫٩', 40, w='SemiBold', anchor='lm'); text(d, (W - 60, 1264), 'لحم بقري مشوي على اللهب، جبن شيدر ذائب،', 36, GREY, 'Regular'); text(d, (W - 60, 1316), 'خس مقرمش وطماطم طازجة في خبز البريوش', 36, GREY, 'Regular')
    text(d, (W - 60, 1410), 'اختر الحجم', 42, w='Bold'); w = 304
    for i, (t, p) in enumerate((('وجبة كاملة', '٣٩ ر.س'), ('كبير', '٣٢ ر.س'), ('عادي', '٢٦ ر.س'))):
        x1 = W - 60 - i * (w + 24); b = (x1 - w, 1456, x1, 1606)
        if i == 0: rr(im, b, 34, Y); rr(im, (b[0] + 5, b[1] + 5, b[2] - 5, b[3] - 5), 30, (255, 248, 214))
        else: rr(im, b, 34, LINE); rr(im, (b[0] + 3, b[1] + 3, b[2] - 3, b[3] - 3), 32, BG)
        text(d, ((b[0] + b[2]) / 2, 1508), t, 38, w='Bold' if i == 0 else 'Medium', anchor='mm'); text(d, ((b[0] + b[2]) / 2, 1562), p, 32, GREY if i else INK, anchor='mm')
    text(d, (W - 60, 1684), 'إضافات', 42, w='Bold')
    for i, (t, p, on) in enumerate((('بطاطس ذهبية مقرمشة', '+ ٩ ر.س', True), ('مشروب بارد', '+ ٥ ر.س', False))):
        y = 1764 + i * 104; b = (W - 112, y - 26, W - 60, y + 26); rr(im, b, 16, Y if on else (205, 206, 210))
        if on: put(im, icon(46, _check, INK), (W - 86, y))
        else: rr(im, (b[0] + 4, b[1] + 4, b[2] - 4, b[3] - 4), 13, BG)
        text(d, (W - 140, y), t, 40); text(d, (60, y), p, 36, GREY, anchor='lm'); d.line([(60, y + 52), (W - 60, y + 52)], fill=LINE, width=2) if i == 0 else None
    return im
def _bar(im, press=0., spin=None, n=0.):
    W, H = SCREEN; d = ImageDraw.Draw(im); shadow(im, (0, 1984, W, H), 0, 24, -8, .10); d.rectangle((0, 1984, W, H), fill=BG); x0, y0, x1, y1 = CTA_RECT; q = press * 9; col = tuple(int(v * (1 - .10 * press)) for v in Y); rr(im, (x0 + q, y0 + q * .5, x1 - q, y1 - q * .5), 44, col); d = ImageDraw.Draw(im); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if spin is None: text(d, (x1 - 50, cy), 'اطلب الآن', 52, w='Bold'); text(d, (x0 + 48, cy), '٤٨ ر.س', 44, w='SemiBold', anchor='lm')
    else: text(d, (x1 - 60, cy), 'جارٍ إرسال الطلب', 46, w='Bold'); a = spin * 360; d.arc((x0 + 52, cy - 32, x0 + 116, cy + 32), a, a + 270, fill=INK, width=9)
    rr(im, (740, 2030, 1020, 2172), 44, SOFT); d = ImageDraw.Draw(im); text(d, (880, cy), '١', 50, w='Bold', anchor='mm')
    for s_, x in ((1, 966), (0, 794)): d.line([(x - 18, cy), (x + 18, cy)], fill=INK, width=6); d.line([(x, cy - 18), (x, cy + 18)], fill=INK, width=6) if s_ else None
    d.rounded_rectangle((W / 2 - 170, 2240, W / 2 + 170, 2250), 5, fill=INK)
def _sheet(im, k, p):
    """Confirmation sheet, k 0..1 slide-in, p 0..1 tracker."""
    W, H = SCREEN; dim = Image.new('RGB', SCREEN, (10, 10, 12)); im = Image.blend(im, dim, .55 * k); top = int(H - (H - 860) * smoother(k)); sh = Image.new('RGB', (W, H - 860 + 60), BG); d = ImageDraw.Draw(sh); d.rounded_rectangle((W / 2 - 60, 26, W / 2 + 60, 36), 5, fill=(214, 214, 218)); s = 200 * min(1, 1.15 * smooth(k, .35, .8)) 
    if s > 8: rr(sh, (W / 2 - s / 2, 190 - s / 2, W / 2 + s / 2, 190 + s / 2), s / 2, Y); put(sh, icon(int(s * .72), _check, INK), (W / 2, 190))
    text(d, (W / 2, 364), 'تم استلام طلبك', 74, w='Bold', anchor='mm'); text(d, (W / 2, 446), 'مندوبنا انطلق إليك… مهما كانت المسافة', 40, GREY, anchor='mm'); rr(sh, (60, 520, W - 60, 690), 40, SOFT); put(sh, icon(60, _clock, INK), (W - 130, 605)); d = ImageDraw.Draw(sh); text(d, (W - 190, 576), 'الوصول المتوقع', 34, GREY); text(d, (W - 190, 632), 'أسرع مما تتخيل', 44, w='Bold'); text(d, (100, 605), '٤٨ ر.س', 46, w='Bold', anchor='lm')
    X1, X0, y = W - 130, 130, 800; d.rounded_rectangle((X0, y - 6, X1, y + 6), 6, fill=LINE); xp = X1 - (X1 - X0) * p; d.rounded_rectangle((xp, y - 6, X1, y + 6), 6, fill=Y)
    for i, t in enumerate(('قيد التحضير', 'في الطريق', 'وصل طلبك')):
        x = X1 - (X1 - X0) * i / 2; on = p >= i / 2 - .02; r = 30 if on else 22; rr(sh, (x - r, y - r, x + r, y + r), r, Y if on else (214, 214, 218)); put(sh, icon(44, _check, INK), (x, y)) if on else None; d = ImageDraw.Draw(sh); text(d, (min(max(x, 150), W - 150), y + 78), t, 38, INK if on else GREY, 'Bold' if on else 'Medium', 'mm')
    ph = _photo().crop((150, 60, 700, 640)).resize((210, 221), Image.LANCZOS); sh.paste(ph, (W - 270, 960), _mask(210, 221, 36)); text(d, (W - 306, 1024), 'برجر الجبن المشوي', 44, w='Bold'); text(d, (W - 306, 1086), 'وجبة كاملة  ×  ١', 36, GREY); text(d, (W - 306, 1144), 'بطاطس ذهبية مقرمشة', 36, GREY); d.rounded_rectangle((W / 2 - 170, H - 860 - 36, W / 2 + 170, H - 860 - 26), 5, fill=INK); im.paste(sh, (0, top), _mask(W, H - 860 + 60, 64)); return im
@functools.lru_cache(None)
def _mark(): return BL.raster('badge', 640)
def screen_order(progress=0., logo=None):
    p = float(np.clip(progress, 0, 1)); im = _base().copy(); press = smooth(p, .45, .485) * (1 - smooth(p, .515, .55)); _bar(im, press, (p - .55) * 9 if p > .55 else None)
    if logo is None and BL.available(): logo = _mark()
    if logo is not None and p < .72:
        x0, y0, x1, y1 = LOGO_RECT; L = Image.fromarray((np.clip(logo, 0, 1) * 255).astype(np.uint8), 'RGBA'); k = min((x1 - x0) / L.width, (y1 - y0) / L.height); L = L.resize((int(L.width * k), int(L.height * k)), Image.LANCZOS); im.paste(L, (x1 - L.width, (y0 + y1 - L.height) // 2), L)
    if p > .70: im = _sheet(im, float(ramp(p, .70, .80)), float(smooth(p, .82, 1.) * .5))
    return np.asarray(im, np.float32) / 255
def screen_point(px, py, lift=0.): return np.array([(px / SCREEN[0] - .5) * DISP[0], (.5 - py / SCREEN[1]) * DISP[1], BODY[2] / 2 + lift])

# ------------------------------------------------------------------ hardware
def squircle(w, h, r, n=14):
    """Rounded rect whose corners ease in (continuous curvature look)."""
    a = np.linspace(0, np.pi / 2, n); p = 2.35; c, s = np.cos(a) ** (2 / p), np.sin(a) ** (2 / p); q = np.c_[c, s] * r * 1.18; o = []; r = r * 1.18
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))): u = q if k % 2 == 0 else q[::-1]; o.append(np.c_[sx * (w / 2 - r + u[:, 0]), sy * (h / 2 - r + u[:, 1])])
    return np.concatenate(o)
@functools.lru_cache(None)
def mats():
    m = {}; m['frame'] = Mat(color=(.40, .385, .365), metal=1., rough=np.clip(.30 + .10 * M.micro('brushed'), 0, 1), uv=.05); m['back'] = Mat(color=(.030, .031, .034), rough=M.worn(.42, .06), coat=.35, coat_gloss=.7, uv=.1); m['glass'] = Mat(color=(.006, .006, .007), rough=np.clip(.04 + .05 * M.micro('smudge') ** 2, .03, 1), spec=.55, coat=1., coat_gloss=.99, uv=.09); m['dark'] = Mat(color=(.006, .006, .006), rough=.6); m['plastic'] = Mat(color=(.22, .215, .21), rough=.45); m['lens'] = Mat(color=(.008, .010, .022), rough=.05, coat=1., coat_gloss=1.); m['ring'] = Mat(color=(.30, .29, .28), metal=1., rough=.22); m['flash'] = Mat(color=(.85, .80, .62), rough=.25, coat=1.); return m
@functools.lru_cache(None)
def hardware():
    W, H, D = BODY; m = mats(); fr = g.extrude(squircle(W, H, .0108), D, .0019, 6); cut = [g.extrude(squircle(W - .0022, H - .0022, .0098), .001).move(z=D / 2 + .0002), g.extrude(squircle(W - .0022, H - .0022, .0098), .001).move(z=-D / 2 - .0002)]
    usb = g.extrude(g.rrect(.0088, .0031, .00154, 10), .006).rot('x', 90).move(y=-H / 2); holes = [g.cyl(.00068, .005, n=20).move(s * (.0098 + .0023 * i), -H / 2, 0) for s in (-1, 1) for i in range(5)]
    slots = [g.box(.0016, h + .0007, .0030, .0006, 2).move(sx * W / 2, y, 0) for sx, y, h in ((1, .020, .0165), (-1, .029, .0115), (-1, .0145, .0115))]; fr = g.diff(fr, *cut, usb, *holes, *slots).smooth(28); btn = g.join([g.box(.0014, h, .0024, .0006, 3).move(sx * (W / 2 - .00022), y, 0) for sx, y, h in ((1, .020, .0165), (-1, .029, .0115), (-1, .0145, .0115))])
    ant = g.join([g.inter(g.extrude(squircle(W + .00004, H + .00004, .0108), D + .00004, .0019, 6), g.box(.02, .0011, .02).move(sx * W / 2, sy * .0592, 0)) for sx in (-1, 1) for sy in (-1, 1)] + [g.inter(g.extrude(squircle(W + .00004, H + .00004, .0108), D + .00004, .0019, 6), g.box(.0011, .02, .02).move(sx * .0225, sy * H / 2, 0)) for sx, sy in ((-1, 1), (1, -1))]); ant = g.diff(ant, *cut)
    gl = g.extrude(squircle(W - .0024, H - .0024, .0097), .0007, .00022, 3); front = gl.move(z=D / 2 - .00033); back = gl.move(z=-D / 2 + .00033); isl = g.extrude(g.rrect(.0170, .0400, .0085, 16), .0017, .0006, 4).move(.0225, H / 2 - .0265, -D / 2 - .0004)
    ring, lens, inner = [], [], []
    for x, y in ((0, .0112), (0, -.0040)): c = (.0225 + x, H / 2 - .0265 + y); ring.append(g.cyl(.0064, .0020, .0004, 64, 'z', bore=.0053).move(*c, -D / 2 - .0016)); lens.append(g.lathe([(0, .00035), (.0028, .00026), (.0049, .00002), (.0053, -.0003), (.0053, -.0010), (0, -.0010)], 64, 'z').rot('y', 180).move(*c, -D / 2 - .0017)); inner.append(g.torus(.0026, .00025, 48, 10, 'z').move(*c, -D / 2 - .00200))
    fl = g.cyl(.0024, .0008, .0002, 32, 'z').move(.0225, H / 2 - .0265 - .0142, -D / 2 - .0012); mic = g.cyl(.0004, .0006, n=16, axis='z').move(.0225 + .0050, H / 2 - .0265 - .0142, -D / 2 - .0011); slit = g.extrude(g.rrect(.011, .00055, .00027), .0001).move(0, H / 2 - .00155, D / 2 + .00002); tongue = g.box(.0062, .003, .0007, .0002).move(0, -H / 2 + .0030, 0); core = g.box(W - .006, H - .006, D - .003).move()
    return [(fr, m['frame']), (btn, m['frame']), (ant, m['plastic']), (front, m['glass']), (back, m['back']), (isl, m['back']), (g.join(ring), m['ring']), (g.join(lens), m['lens']), (g.join(inner), m['dark']), (fl, m['flash']), (g.join([mic, slit, core]), m['dark']), (tongue, m['plastic'])]
def screen_mesh():
    P = squircle(*DISP, .0086, 20); F = g.triangulate(P); return g.Mesh(np.c_[P, np.full(len(P), BODY[2] / 2 + .00003)], F, np.tile([0, 0, 1.], (len(P), 1)), P / np.array(DISP) + .5)
def sharpen_screen(r):
    """After render(): put back the noise-free raw pixels of the display (the denoiser has no guide for emissive text). r = render() dict -> rgb."""
    k = np.abs(r['alb'] - SCREEN_ALB).max(-1) < 1.5e-3; return np.where(k[..., None], .6 * r['raw'] + .4 * r['rgb'], r['rgb'])
SCREEN_ALB = np.array([.0040, .0080, .0160])
def phone(screen_rgb=None, brightness=.9, on=True):
    """screen_rgb: (H,W,3) sRGB 0-1 (default screen_order(0)). brightness = radiance of pure white; keep it so that brightness*2^exposure ~ .8-1, otherwise the white UI clips.
    The glass mirrors the environment: check the direction the screen reflects and keep HDRI/softbox hot spots out of it, or the UI washes out.
    Close-ups: rgb = sharpen_screen(render(...)) keeps the text crisp."""
    import mitsuba as mi
    out = list(hardware()); s = uvf(screen_mesh()); im = screen_order(0.) if screen_rgb is None else np.asarray(screen_rgb, np.float32); lin = (srgb(im) * brightness * float(on)).astype(np.float32)
    out.append((s, Mat(color=tuple(SCREEN_ALB), rough=.05, spec=.5, coat=1., coat_gloss=.99, uv=1., emit={'type': 'bitmap', 'bitmap': mi.Bitmap(np.ascontiguousarray(lin)), 'raw': True, 'wrap_mode': 'clamp'})))
    cam = g.cyl(.00195, .00002, n=48, axis='z').move(0, DISP[1] / 2 - .0052, BODY[2] / 2 + .00006); eye = g.cyl(.0009, .00002, n=32, axis='z').move(0, DISP[1] / 2 - .0052, BODY[2] / 2 + .00009); return out + [(cam, mats()['glass']), (eye, mats()['lens'])]
