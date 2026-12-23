"""Downloads every external asset and writes assets/licenses.json (source + licence per file)."""
import json, os, sys, urllib.request, urllib.parse, zipfile, io, concurrent.futures as cf
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')); A = os.path.join(ROOT, 'assets'); UA = {'User-Agent': 'asset-fetch/1.0'}
def get(u): return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=50).read()
def rec(): 
    p = os.path.join(A, 'licenses.json'); return json.load(open(p)) if os.path.exists(p) else {}
def ph_hdri(name, res='4k'):
    p = f'{A}/hdri/{name}_{res}.hdr'
    if not os.path.exists(p): j = json.loads(get(f'https://api.polyhaven.com/files/{name}')); open(p, 'wb').write(get(j['hdri'][res]['hdr']['url']))
    return {os.path.relpath(p, ROOT): dict(source=f'https://polyhaven.com/a/{name}', license='CC0 1.0', author='Poly Haven')}
def ph_model(name, res='2k'):
    d = f'{A}/models/{name}'; j = json.loads(get(f'https://api.polyhaven.com/files/{name}')); g = j['gltf'][res]['gltf']; files = {os.path.basename(g['url']): g['url'], **{k: v['url'] for k, v in g['include'].items()}}
    for k, u in files.items():
        p = os.path.join(d, k); os.makedirs(os.path.dirname(p), exist_ok=True)
        if not os.path.exists(p): open(p, 'wb').write(get(u))
    return {os.path.relpath(d, ROOT): dict(source=f'https://polyhaven.com/a/{name}', license='CC0 1.0', author='Poly Haven')}
def acg(name, res='2K'):
    d = f'{A}/textures/{name}'
    if not os.path.isdir(d): z = zipfile.ZipFile(io.BytesIO(get(f'https://ambientcg.com/get?file={name}_{res}-JPG.zip'))); os.makedirs(d); [z.extract(n, d) for n in z.namelist() if n.endswith('.jpg') and 'NormalDX' not in n and '/' not in n and '..' not in n]
    return {os.path.relpath(d, ROOT): dict(source=f'https://ambientcg.com/view?id={name}', license='CC0 1.0', author='ambientCG (Lennart Demes)')}
def gh(repo, branch, path, out, lic, author):
    p = f'{A}/{out}'
    if not os.path.exists(p): os.makedirs(os.path.dirname(p), exist_ok=True); open(p, 'wb').write(get(f'https://raw.githubusercontent.com/{repo}/{branch}/' + urllib.parse.quote(path)))
    return {os.path.relpath(p, ROOT): dict(source=f'https://github.com/{repo}/blob/{branch}/' + urllib.parse.quote(path), license=lic, author=author)}
NASA = 'NASA media usage guidelines (US Gov. work, no endorsement implied)'
def nasa(n, sub='3D Models', ext='glb'): return lambda: gh('nasa/NASA-3D-Resources', 'master', f'{sub}/{n}/{n}.{ext}', f'models/nasa/{n.replace(" ", "_")}.{ext}', NASA, 'NASA')
def run(jobs):
    L = rec(); bad = []
    with cf.ThreadPoolExecutor(8) as ex:
        fs = {ex.submit(j): i for i, j in enumerate(jobs)}
        for f in cf.as_completed(fs):
            try: L.update(f.result())
            except Exception as e: bad.append((fs[f], repr(e)[:140]))
    L = {**rec(), **L}; json.dump(L, open(os.path.join(A, 'licenses.json'), 'w'), indent=1, ensure_ascii=False, sort_keys=True); print('ok', len(L), 'failed', bad)
