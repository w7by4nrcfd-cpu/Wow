"""Contact sheet of GLB files: preview_models.py out.jpg a.glb b.glb ..."""
import sys, os; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.rendering.render import *; from src.core import gltf; from src.postprocessing import post
def one(p, yaw=35, size=(360, 480), spp=16, focal=50):
    ps = gltf.load(p).parts(); V = np.concatenate([m.V[np.unique(m.F)] for m, _ in ps]); lo, hi = np.percentile(V, .2, 0), np.percentile(V, 99.8, 0); c = (lo + hi) / 2; k = 2 / np.linalg.norm(hi - lo); s = Scene(); s.add_parts(ps, g.S(k) @ g.T(*-c)); d = g.R('y', yaw)[:3, :3] @ np.array([0, .3, 1.]); y0 = (lo - c)[1] * k
    s.add(g.box(12, .02, 12).move(y=y0 - .01), M.Mat(color=(.25, .25, .26), rough=.6)); s.hdri('assets/hdri/studio_small_09_4k.hdr', 1.); s.softbox(d * 3 + [2.5, 3, 0], (0, 0, 0), 2, 2, (6, 6, 6))
    r = render(s, Camera(d * 4.1, (0, 0, 0), focal), *size, spp, 5, verbose=False); return post.finish(r['rgb'], grain=0), sum(len(m.F) for m, _ in ps), (hi - lo).round(2)
if __name__ == '__main__':
    out = []; lab = []
    for p in sys.argv[2:]:
        try: im, f, b = one(p); out.append(im); lab.append(f'{os.path.basename(p)[:-4][:22]} {f // 1000}k'); print(p, f, b, flush=True)
        except Exception as e: print('FAIL', p, repr(e)[:160], flush=True)
    post.save(sys.argv[1], post.sheet(out, 4, 480, lab))
