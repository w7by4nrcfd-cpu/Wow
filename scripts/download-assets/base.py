from sources import *
W = sys.argv[1]

if W == 'hdri': run([lambda n=n: ph_hdri(n) for n in ('kloppenheim_06', 'qwantani_sunset', 'studio_small_09', 'industrial_sunset_02')])
if W == 'rocks': run([lambda n=n: ph_model(n) for n in ('namaqualand_boulder_02', 'namaqualand_boulder_04', 'namaqualand_boulder_06', 'namaqualand_cliff_02', 'moon_rock_01', 'moon_rock_03', 'moon_rock_05', 'moon_rock_07', 'rock_07', 'sand_rocks_small_01', 'hamburger_buns')])
if W == 'nasa': run([nasa(n) for n in ('Astronaut', 'Advanced Crew Escape Suit', 'Extravehicular Mobility Unit', 'Z2 Spacesuit', 'Mark III Spacesuit', 'Helmet', 'Space Exploration Vehicle', 'Astronaut Glove')])
if W == 'nasatex': run([lambda k=k, d=d: gh('mrdoob/three.js', 'dev', f'examples/textures/planets/{k}', f'textures/planets/{k}', 'MIT repository; imagery derived from NASA Blue Marble / Solar System Scope CC-BY 4.0', 'three.js authors / NASA') for k, d in (('earth_day_4096.jpg', 0), ('earth_night_4096.jpg', 0), ('earth_bump_roughness_clouds_4096.jpg', 0))])
def ph_tex(name, res='2k'):
    d = f'{A}/textures/{name}'; j = json.loads(get(f'https://api.polyhaven.com/files/{name}')); os.makedirs(d, exist_ok=True)
    for k in ('Diffuse', 'Rough', 'nor_gl', 'Metal', 'AO', 'Displacement'):
        if k in j and res in j[k]:
            f = j[k][res]; f = f.get('jpg') or f.get('png'); p = os.path.join(d, os.path.basename(f['url']))
            if not os.path.exists(p): open(p, 'wb').write(get(f['url']))
    return {os.path.relpath(d, ROOT): dict(source=f'https://polyhaven.com/a/{name}', license='CC0 1.0', author='Poly Haven')}
if W == 'phtex': run([lambda n=n: ph_tex(n) for n in sys.argv[2:]])
