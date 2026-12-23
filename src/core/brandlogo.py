"""The brand mark, redrawn as clean lines and cubic curves from the reference images the client supplied (measured, not invented).
Data: assets/logos/logo.json (not in the public repository; without it every logo panel stays blank).
  raster(kind, W, pad=0., bg=None) -> float RGBA (H, W, 4), straight alpha, sRGB values. kind: 'badge' (framed mark, the one used on bag, bike, ship and end card), 'sticker' (letters with a white outline), 'icon' (app icon H)
  panel(aspect, W, fill) -> float RGB: the badge centred on a painted panel (for 'logo' panels on vehicles and suit)
  polys(kind) -> [(layer, [outline, holes...])] in unit width, y down; svg(kind) -> str"""
import json, os
import numpy as np, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); FILE = os.path.join(ROOT, 'assets/logos/logo.json')
DATA = json.load(open(FILE)) if os.path.exists(FILE) else None
COL = dict(yellow='#FFD700', brown='#5E2D20', cream='#FEFFF8', cyan='#00C4FF', icon_yellow='#FFEF00', icon_brown='#6B2919')
rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255.
available = lambda: DATA is not None
def _flat(con, n=48):
    t = np.linspace(0, 1, n)[1:, None]; o = []
    for i, (p, ho, _) in enumerate(con):
        q, _, hi = con[(i + 1) % len(con)]; p, q = np.array(p), np.array(q)
        if ho is None and hi is None: o.append(q[None]); continue
        a = p + (ho if ho is not None else 0.); b = q + (hi if hi is not None else 0.); o.append((1 - t) ** 3 * p + 3 * (1 - t) ** 2 * t * a + 3 * (1 - t) * t * t * b + t ** 3 * q)
    return np.vstack(o)
def _outline(letters, d):
    from shapely.geometry import Polygon; from shapely.ops import unary_union
    p = unary_union([Polygon(_flat(c[0])).buffer(0) for c in letters]).buffer(d, quad_segs=64); p = p if p.geom_type == 'Polygon' else max(p.geoms, key=lambda q: q.area); return np.array(p.exterior.coords)[:-1]
def layers(kind='badge'):
    """[(colour name or hex, [outline, holes...] in source units)] back to front, and the box (x0, y0, x1, y1)."""
    D = DATA[kind]; b, c, i = ('brown', 'cream', None) if kind != 'icon' else ('icon_brown', 'icon_yellow', None); o = []
    if kind == 'sticker': o.append(('#FFFFFF', [_outline(D['letters'], D['outline'])]))
    else: o += [(b, [_flat(D['frame'])]), (c, [_flat(D['field'])])]
    o += [(b, [_flat(q) for q in L]) for L in D['letters']]; a = o[0][1][0]; return o, (*a.min(0), *a.max(0))
def polys(kind='badge'):
    L, (x0, y0, x1, y1) = layers(kind); return [(n, [(p - (x0, y0)) / (x1 - x0) for p in P]) for n, P in L]
aspect = lambda kind='badge': (lambda b: (b[2] - b[0]) / (b[3] - b[1]))(layers(kind)[1])
def raster(kind='badge', W=1024, pad=0., bg=None, ss=4):
    """pad = clear margin on every side as a fraction of the mark's width"""
    L = polys(kind); s = W / (1 + 2 * pad); H = int(round(s / aspect(kind) + 2 * pad * s)); C = np.zeros((H, W, 3)); A = np.zeros((H, W, 1))
    if bg is not None: C += np.asarray(bg, float); A += 1.
    for n, P in L:
        m = np.zeros((H * ss, W * ss), np.uint8); cv2.fillPoly(m, [np.round(((p + pad) * s * ss - .5) * 256).astype(np.int32) for p in P], 255, cv2.LINE_AA, 8)
        a = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)[..., None] / 255.; col = rgb(COL.get(n, n)); A2 = a + A * (1 - a); C = np.where(A2 > 0, (col * a + C * A * (1 - a)) / np.maximum(A2, 1e-6), col); A = A2
    return np.concatenate([C, A], 2).astype(np.float32)
def panel(asp, W=1024, fill=None, cover=.90):
    """Badge centred on a panel of aspect `asp` (w/h) painted `fill` (sRGB, default brand yellow); cover = share of the limiting side it takes."""
    H = int(round(W / asp)); o = np.zeros((H, W, 3), np.float32) + (rgb(COL['yellow']) if fill is None else np.asarray(fill, float)); k = aspect(); w = int(min(W, H * k) * cover); m = raster('badge', w); h = m.shape[0]; y, x = (H - h) // 2, (W - w) // 2
    o[y:y + h, x:x + w] = o[y:y + h, x:x + w] * (1 - m[..., 3:]) + m[..., :3] * m[..., 3:]; return o
def svg(kind='badge'):
    L, (x0, y0, x1, y1) = layers(kind); D = DATA[kind]; f = lambda v: ('%.3f' % v).rstrip('0').rstrip('.')
    def path(con):
        s = 'M%s %s' % (f(con[0][0][0] - x0), f(con[0][0][1] - y0))
        for i, (p, ho, _) in enumerate(con):
            q, _, hi = con[(i + 1) % len(con)]
            if ho is None and hi is None: s += 'L%s %s' % (f(q[0] - x0), f(q[1] - y0)); continue
            a = np.array(p) + (ho if ho is not None else 0.); b = np.array(q) + (hi if hi is not None else 0.); s += 'C' + ' '.join(f(v) for v in (a[0] - x0, a[1] - y0, b[0] - x0, b[1] - y0, q[0] - x0, q[1] - y0))
        return s + 'Z'
    o = [(L[0][0], 'M' + 'L'.join('%s %s' % (f(x - x0), f(y - y0)) for x, y in L[0][1][0]) + 'Z')] if kind == 'sticker' else [(L[0][0], path(D['frame'])), (L[1][0], path(D['field']))]
    o.append((L[-1][0], ''.join(path(c) for G in D['letters'] for c in G)))
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {f(x1 - x0)} {f(y1 - y0)}">' + ''.join(f'<path fill="{COL.get(n, n)}" fill-rule="evenodd" d="{d}"/>' for n, d in o) + '</svg>\n'
if __name__ == '__main__':
    for k in ('badge', 'sticker', 'icon'):
        open(os.path.join(ROOT, f'assets/logos/{k}.svg'), 'w').write(svg(k)); m = raster(k, 2048, .04); cv2.imwrite(os.path.join(ROOT, f'assets/logos/{k}.png'), (m[..., [2, 1, 0, 3]] * 255 + .5).astype(np.uint8)); print(k, m.shape, 'aspect %.3f' % aspect(k))
