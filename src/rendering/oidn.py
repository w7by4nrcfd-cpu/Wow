"""Minimal ctypes binding for Intel Open Image Denoise (CPU)."""
import ctypes as C, numpy as np, os
_L = None
def _lib():
    global _L
    if _L is None:
        L = C.CDLL(os.path.join(os.environ.get('OIDN_ROOT', '/opt/oidn'), 'lib/libOpenImageDenoise.so.2')); P = C.c_void_p; Z = C.c_size_t
        L.oidnNewDevice.restype = P; L.oidnNewDevice.argtypes = [C.c_int]; L.oidnCommitDevice.argtypes = [P]; L.oidnNewFilter.restype = P; L.oidnNewFilter.argtypes = [P, C.c_char_p]
        L.oidnNewBuffer.restype = P; L.oidnNewBuffer.argtypes = [P, Z]; L.oidnWriteBuffer.argtypes = [P, Z, Z, P]; L.oidnReadBuffer.argtypes = [P, Z, Z, P]; L.oidnReleaseBuffer.argtypes = [P]; L.oidnReleaseFilter.argtypes = [P]
        L.oidnSetFilterImage.argtypes = [P, C.c_char_p, P, C.c_int, Z, Z, Z, Z, Z]; L.oidnSetFilterBool.argtypes = [P, C.c_char_p, C.c_bool]; L.oidnCommitFilter.argtypes = [P]; L.oidnExecuteFilter.argtypes = [P]
        L.oidnGetDeviceError.argtypes = [P, C.POINTER(C.c_char_p)]; L.oidnGetDeviceError.restype = C.c_int; d = L.oidnNewDevice(1); L.oidnCommitDevice(d); _L = (L, d)
    return _L
def _run(imgs, out, flags):
    L, d = _lib(); h, w = imgs[out[0]].shape[:2]; f = L.oidnNewFilter(d, b'RT'); bs = []
    for k, a in {**imgs, 'output': np.zeros((h, w, 3), np.float32)}.items():
        a = np.ascontiguousarray(a, np.float32); b = L.oidnNewBuffer(d, a.nbytes); L.oidnWriteBuffer(b, 0, a.nbytes, a.ctypes.data); L.oidnSetFilterImage(f, k.encode(), b, 3, w, h, 0, 0, 0); bs.append(b)
    for k, v in flags.items(): L.oidnSetFilterBool(f, k.encode(), v)
    L.oidnCommitFilter(f); L.oidnExecuteFilter(f); e = C.c_char_p(); c = L.oidnGetDeviceError(d, C.byref(e))
    if c: raise RuntimeError(e.value)
    o = np.empty((h, w, 3), np.float32); L.oidnReadBuffer(bs[-1], 0, o.nbytes, o.ctypes.data); [L.oidnReleaseBuffer(b) for b in bs]; L.oidnReleaseFilter(f); return o
def denoise(color, albedo, normal, clean_aux=True):
    albedo = np.clip(np.nan_to_num(albedo), 0, 1); normal = np.nan_to_num(normal); color = np.nan_to_num(color, posinf=1e4).clip(0, 1e5)
    if clean_aux: albedo = _run({'albedo': albedo}, ('albedo',), {}); normal = _run({'normal': normal}, ('normal',), {})
    return _run({'color': color, 'albedo': albedo, 'normal': normal}, ('color',), {'hdr': True, 'cleanAux': clean_aux})
