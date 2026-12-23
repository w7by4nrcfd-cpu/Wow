"""S08 brand reveal, film time 37.0 - 40.0. Shot 'brand': engine trail fills the frame with brand yellow -> clean yellow field -> the framed mark lands on the beat -> tagline. No other text.
card(t, W, H) is the graphic part (exact vector outlines, brand colours untouched by any grade, temporal supersampling). brand(t, ...) puts the trail of the ship in front of it for the first 0.6 s."""
import functools
import numpy as np, cv2
from ..core import brandlogo as BL
from ..core.timeline import FPS, smooth, smoother
YEL = BL.rgb(BL.COL['yellow']).astype(np.float32); INK = BL.rgb(BL.COL['brown']).astype(np.float32)
LOGO, TAG, WIPE = .75, 1.45, .60      # seconds after 37.0, same moments as EVENTS in animation/edit.py
TAGLINE = 'أسرع من جوعك'
@functools.lru_cache(4)
def _tag(px):
    """Coverage of the tagline, trimmed (top row first)."""
    import os; from PIL import Image, ImageDraw, ImageFont, features; f = os.path.join(BL.ROOT, 'assets/fonts/IBMPlexSansArabic-Bold.ttf')
    if features.check('raqm'): font = ImageFont.truetype(f, px, layout_engine=ImageFont.Layout.RAQM); s = TAGLINE; kw = dict(direction='rtl', language='ar')
    else: import arabic_reshaper; from bidi.algorithm import get_display; font = ImageFont.truetype(f, px, layout_engine=ImageFont.Layout.BASIC); s = get_display(arabic_reshaper.reshape(TAGLINE)); kw = {}
    im = Image.new('L', (px * 9, px * 3)); ImageDraw.Draw(im).text((px * 4.5, px * 1.5), s, font=font, fill=255, anchor='mm', **kw); a = np.asarray(im, np.float32) / 255; y, x = np.where(a > .02); return a[y.min() - 2:y.max() + 3, x.min() - 2:x.max() + 3]
@functools.lru_cache(2)
def _mark(): L = BL.polys('badge'); h = 1 / BL.aspect('badge'); return [(BL.rgb(BL.COL.get(n, n)).astype(np.float32), [p - (.5, h / 2) for p in P]) for n, P in L]
def _cover(P, s, c, W, H, ss=4):
    """Anti-aliased coverage of polygons (unit width, centred) at width s, centre c, in the band of rows it touches."""
    q = [p * s + c for p in P]; y0 = max(0, int(min(p[:, 1].min() for p in q)) - 2); y1 = min(H, int(max(p[:, 1].max() for p in q)) + 3)
    if y1 <= y0: return None, None
    m = np.zeros(((y1 - y0) * ss, W * ss), np.uint8); cv2.fillPoly(m, [np.round(((p - (0, y0)) * ss - .5) * 256).astype(np.int32) for p in q], 255, cv2.LINE_AA, 8); return slice(y0, y1), cv2.resize(m, (W, y1 - y0), interpolation=cv2.INTER_AREA)[..., None].astype(np.float32) / 255
def _logo_state(t):
    """(scale, opacity, height above the wall): flies in towards the wall, hits on the beat, gives 1.4 % and settles, then breathes forward very slowly."""
    u = t - LOGO
    if u < 0: k = np.clip(1 + u / .20, 0, 1); return 1 + .55 * (1 - k ** 2.2), float(smooth(k, 0, .45)), 1 - k ** 2.2
    return (1 - .014 * np.exp(-u * 16) * np.sin(u * 42) / .55) * (1 + .012 * smoother(u, 0, 2.4)), 1., 0.
def _still(t, W, H):
    im = np.empty((H, W, 3), np.float32); im[:] = YEL; w0 = .74 * W; c = np.array([W / 2, .435 * H]); s, a, z = _logo_state(t)
    if a > 0:
        L = _mark(); sh, m = _cover(L[0][1], w0 * s, c + (0, w0 * (.012 + .10 * z)), W, H, 1)       # soft contact shadow, wide while the plate is still in the air
        if sh is not None:
            pad = int(w0 * .16); b = np.zeros((H, W), np.float32); b[sh] = m[..., 0]; r = w0 * (.012 + .05 * z); y0, y1 = max(0, sh.start - pad), min(H, sh.stop + pad); im[y0:y1] *= 1 - (cv2.GaussianBlur(b[y0:y1], (0, 0), r) * a * (.16 - .08 * z))[..., None] * np.array([.55, .75, 1.], np.float32)
        for col, P in L:
            sl, m = _cover(P, w0 * s, c, W, H)
            if sl is not None: im[sl] += (col - im[sl]) * m * a
    u = t - TAG + .22
    if u > 0:
        k = 1 - np.exp(-u * 13); T = _tag(int(.17 * W)); sc = .60 * W / T.shape[1] * (1 + .012 * smoother(u, 0, 2.)); x = W / 2 + (1 - k) * .62 * W; y = .435 * H + w0 / BL.aspect() * .5 + .105 * W; lean = -.30 * (1 - k)      # rushes in from the right (reading direction) leaning into its speed, brakes and stands
        h, w = T.shape; M = np.array([[sc, sc * lean, x - sc * w / 2 - sc * lean * h / 2], [0, sc, y - sc * h / 2]]); y0, y1 = max(0, int(y - sc * h)), min(H, int(y + sc * h)); M[1, 2] -= y0; m = cv2.warpAffine(T, M, (W, y1 - y0), flags=cv2.INTER_AREA)[..., None]; im[y0:y1] += (INK - im[y0:y1]) * m
    return im
def card(t, W, H, sub=None):
    """Graphic frame at shot time t: average over a 180 degree shutter while something moves, a single sample when all is at rest."""
    moving = t < LOGO + .35 or TAG - .3 < t < TAG + .4; n = sub or (8 if moving else 1); return np.mean([_still(t + (i + .5) / n * .5 / FPS, W, H) for i in range(n)], 0) if n > 1 else _still(t, W, H)
def brand(t, W=1080, H=1920, spp=None): return card(t, W, H)
SHOTS = {'brand': brand}
