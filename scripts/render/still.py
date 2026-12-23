"""Render one frame of a shot: still.py <scene module> <shot> <out.jpg> [W H spp t]
Every src/scenes/*.py exposes SHOTS = {name: fn}; fn(t, W, H, spp) -> display-referred float image (H,W,3) in 0..1. t = seconds inside the shot."""
import sys, os, time, importlib, resource; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
if __name__ == '__main__':
    a = sys.argv; W, H, spp = [int(x) for x in (a[4:7] or (270, 480, 8))]; t = float(a[7]) if len(a) > 7 else 0.; t0 = time.time(); m = importlib.import_module('src.scenes.' + a[1]); im = m.SHOTS[a[2]](t, W, H, spp)
    from src.postprocessing import post; post.save(a[3], im, 97); print(f'{a[1]}.{a[2]} t={t} {W}x{H} {spp}spp wall {time.time() - t0:.0f}s peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB -> {a[3]}', flush=True)
