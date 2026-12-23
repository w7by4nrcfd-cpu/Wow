"""Search / download Sketchfab models (CC0, CC-BY only). Auth header is injected by the environment, or set SKETCHFAB_TOKEN."""
from sources import *
OK = ('CC Attribution', 'CC0 Public Domain')
def api(u):
    h = dict(UA); t = os.environ.get('SKETCHFAB_TOKEN'); h.update({'Authorization': f'Token {t}'} if t else {}); return json.loads(urllib.request.urlopen(urllib.request.Request('https://api.sketchfab.com/v3/' + u, headers=h), timeout=50).read())
def search(q, n=24, minf=8000, sort='-likeCount'):
    r = api('search?' + urllib.parse.urlencode(dict(type='models', downloadable='true', count=n, q=q, sort_by=sort, min_face_count=minf))); return [x for x in r['results'] if (x.get('license') or {}).get('label') in OK]
def fetch(uid, name):
    i = api(f'models/{uid}'); lic = i['license']['label']; assert lic in OK, lic; p = f'{A}/models/sketchfab/{name}.glb'; os.makedirs(os.path.dirname(p), exist_ok=True)
    if not os.path.exists(p): b = get(api(f'models/{uid}/download')['glb']['url']); open(p, 'wb').write(b)
    return {os.path.relpath(p, ROOT): dict(source=i['viewerUrl'], title=i['name'], license='CC BY 4.0' if lic == 'CC Attribution' else 'CC0 1.0', author=i['user']['displayName'], author_url=i['user']['profileUrl'])}
if __name__ == '__main__':
    if sys.argv[1] == 'search':
        with cf.ThreadPoolExecutor(8) as ex:
            for q, r in zip(sys.argv[2:], ex.map(search, sys.argv[2:])): print('##', q); [print('  ', x['uid'], x['name'][:46], '| f', x['faceCount'], '| anim', x['animationCount'], '| likes', x['likeCount'], '|', x['license']['label'][:6]) for x in r[:12]]
    else: run([lambda a=a: fetch(*a.split('=')[::-1]) for a in sys.argv[2:]])   # get name=uid ...
