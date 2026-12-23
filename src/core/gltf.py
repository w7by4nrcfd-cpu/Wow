"""glTF/GLB loader with PBR materials and skinning. load(path) -> Model; Model.parts(pose) -> [(Mesh, Mat)]."""
import os, io, json, struct, base64, numpy as np, cv2
from . import geo as g
from ..rendering.materials import Mat
CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}; NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
def quat(q): x, y, z, w = q; return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
class Model:
    def __init__(s, path):
        s.dir = os.path.dirname(path); b = open(path, 'rb').read(); s.bin = None
        if b[:4] == b'glTF':
            o = 12; 
            while o < len(b):
                n, t = struct.unpack('<II', b[o:o + 8]); c = b[o + 8:o + 8 + n]; o += 8 + n
                if t == 0x4E4F534A: s.j = json.loads(c)
                elif t == 0x004E4942: s.bin = c
        else: s.j = json.loads(b)
        s.bufs = [s._uri(x['uri']) if 'uri' in x else s.bin for x in s.j.get('buffers', [])]; s.nodes = s.j['nodes']; s.par = {c: i for i, n in enumerate(s.nodes) for c in n.get('children', [])}; s._m = {}; s._img = {}; s._geo = {}
        s.byname = {n.get('name', f'n{i}'): i for i, n in enumerate(s.nodes)}; ext = s.j.get('extensionsRequired', [])
        if 'KHR_draco_mesh_compression' in ext: raise ValueError('draco-compressed')
    def _uri(s, u): 
        import urllib.parse
        return base64.b64decode(u.split(',', 1)[1]) if u.startswith('data:') else open(os.path.join(s.dir, urllib.parse.unquote(u)), 'rb').read()
    def acc(s, i):
        a = s.j['accessors'][i]; n = NC[a['type']]; dt = CT[a['componentType']]
        if 'bufferView' not in a: r = np.zeros((a['count'], n), dt)
        else:
            v = s.j['bufferViews'][a['bufferView']]; B = s.bufs[v['buffer']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); sz = np.dtype(dt).itemsize * n; st = v.get('byteStride', sz)
            r = np.frombuffer(B, dt, a['count'] * n, o).reshape(-1, n) if st == sz else np.lib.stride_tricks.as_strided(np.frombuffer(B, np.uint8, st * (a['count'] - 1) + sz, o), (a['count'], sz), (st, 1)).copy().view(dt).reshape(-1, n)
        if a.get('normalized'): r = r.astype(np.float32) / np.iinfo(dt).max
        return r
    def local(s, i, pose=None):
        n = s.nodes[i]
        if pose and i in pose: return pose[i]
        if 'matrix' in n: return np.array(n['matrix'], float).reshape(4, 4).T
        M = np.eye(4); M[:3, :3] = quat(n.get('rotation', [0, 0, 0, 1])) * np.array(n.get('scale', [1, 1, 1]), float); M[:3, 3] = n.get('translation', [0, 0, 0]); return M
    def world(s, i, pose=None, cache=None):
        cache = {} if cache is None else cache
        if i not in cache: L = s.local(i, pose); cache[i] = s.world(s.par[i], pose, cache) @ L if i in s.par else L
        return cache[i]
    def img(s, ti):
        i = s.j['textures'][ti]; i = i.get('source', next((e.get('source') for e in i.get('extensions', {}).values()), None))
        if i not in s._img:
            m = s.j['images'][i]; b = s._uri(m['uri']) if 'uri' in m else (lambda v: s.bufs[v['buffer']][v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']])(s.j['bufferViews'][m['bufferView']])
            x = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED); x = x.astype(np.float32) / (65535 if x.dtype == np.uint16 else 255); x = np.repeat(x[..., None], 3, 2) if x.ndim == 2 else x
            if max(x.shape[:2]) > 2048: x = cv2.resize(x, None, fx=2048 / max(x.shape[:2]), fy=2048 / max(x.shape[:2]), interpolation=cv2.INTER_AREA)
            s._img[i] = np.concatenate([x[..., 2::-1], x[..., 3:]], 2)
        return s._img[i]
    def mat(s, i):
        if i not in s._m:
            m = s.j['materials'][i] if i is not None else {}; e = m.get('extensions', {}); p = m.get('pbrMetallicRoughness', {}); bc = p.get('baseColorFactor', [1, 1, 1, 1]); k = dict(color=tuple(bc[:3]), rough=p.get('roughnessFactor', 1.), metal=p.get('metallicFactor', 1.)); sg = e.get('KHR_materials_pbrSpecularGlossiness')
            t = p.get('baseColorTexture')
            if sg: k = dict(color=tuple(sg.get('diffuseFactor', [1, 1, 1, 1])[:3]), rough=1 - sg.get('glossinessFactor', 1.), metal=0.); t = sg.get('diffuseTexture')
            if t: x = s.img(t['index']); k['color'] = x[..., :3]; k['tint'] = None if np.allclose(k.get('tint', bc[:3]), 1) or sg else bc[:3]; 
            if t and x.shape[2] == 4 and m.get('alphaMode', 'OPAQUE') != 'OPAQUE': k['alpha'] = x[..., 3] * bc[3]
            elif m.get('alphaMode') == 'BLEND' and bc[3] < .99: k['alpha'] = max(bc[3], .08)
            t = p.get('metallicRoughnessTexture')
            if t: x = s.img(t['index']); k['rough'] = np.clip(x[..., 1] * k['rough'], .03, 1); k['metal'] = x[..., 2] * k['metal']
            if 'normalTexture' in m:
                x = s.img(m['normalTexture']['index'])[..., :3]; q = m['normalTexture'].get('scale', 1.)
                if q != 1: x = x.copy(); x[..., :2] = (x[..., :2] - .5) * q + .5
                k['normal'] = x
            if e.get('KHR_materials_transmission', {}).get('transmissionFactor', 0) > .5: k['alpha'] = .15; k['rough'] = .05
            if 'KHR_materials_clearcoat' in e: k['coat'] = e['KHR_materials_clearcoat'].get('clearcoatFactor', 0.)
            ef = np.array(m.get('emissiveFactor', [0, 0, 0]), float) * e.get('KHR_materials_emissive_strength', {}).get('emissiveStrength', 1.)
            if ef.max() > 0 and 'emissiveTexture' not in m: k['emit'] = tuple(ef * 4)
            if isinstance(k['rough'], float): k['rough'] = max(k['rough'], .04)
            s._m[i] = Mat(**k); s._m[i].name = m.get('name', '')
        return s._m[i]
    def prims(s):
        """yield (node_index, node_name, material_name, primitive)"""
        for i, n in enumerate(s.nodes):
            if 'mesh' in n:
                for p in s.j['meshes'][n['mesh']]['primitives']:
                    if p.get('mode', 4) == 4: yield i, n.get('name', ''), (s.j['materials'][p['material']].get('name', '') if 'material' in p else ''), p
    def parts(s, pose=None, keep=lambda node, mat: True, morph=None, mats=None):
        """pose {node_index: 4x4 local}. mats {material name: Mat override}. morph {target name: w}."""
        out = []; C = {}
        for i, nn, mn, p in s.prims():
            if not keep(nn, mn): continue
            at = p['attributes']; V = s.acc(at['POSITION']).astype(float); N = s.acc(at['NORMAL']).astype(float) if 'NORMAL' in at else None; UV = s.acc(at['TEXCOORD_0']).astype(float) if 'TEXCOORD_0' in at else None   # glTF v is down, same as the renderer (image row 0 at v=0)
            if morph and 'targets' in p:
                nm = s.j['meshes'][s.nodes[i]['mesh']].get('extras', {}).get('targetNames', [])
                for k, w in morph.items():
                    if k in nm: V = V + w * s.acc(p['targets'][nm.index(k)]['POSITION'])
            F = s.acc(p['indices']).reshape(-1, 3).astype(np.int64) if 'indices' in p else np.arange(len(V)).reshape(-1, 3)
            if 'skin' in s.nodes[i] and 'JOINTS_0' in at:
                sk = s.j['skins'][s.nodes[i]['skin']]; J = np.stack([s.world(q, pose, C) for q in sk['joints']]) @ s.acc(sk['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1); W = s.acc(at['WEIGHTS_0']).astype(float); W = W / np.maximum(W.sum(1, keepdims=True), 1e-9); j = s.acc(at['JOINTS_0']).astype(int); X = np.einsum('ni,nijk->njk', W, J[j]); V = np.einsum('nij,nj->ni', X[:, :3, :3], V) + X[:, :3, 3]
                if N is not None: N = g.norm(np.einsum('nij,nj->ni', X[:, :3, :3], N))
                m = g.Mesh(V, F, N, UV)
            else: m = g.Mesh(V, F, N, UV).tf(s.world(i, pose, C))
            mt = mats[mn] if mats and mn in mats else s.mat(p.get('material')); out.append((m if m.N is not None else m.smooth(40), mt))
        return out
load = Model
