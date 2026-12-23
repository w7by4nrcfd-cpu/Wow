# MISSION MARS — أسرع من جوعك
إعلان تجريبي **مستقل وغير رسمي**، ولا علاقة له بشركة HungerStation ولا بأي جهة مذكورة.

**الحالة: مرحلة Look Development.** لا يوجد فيديو نهائي بعد.

## التشغيل
```bash
python3 -m venv /opt/hs && /opt/hs/bin/pip install mitsuba numpy scipy numba pillow opencv-python-headless trimesh pygltflib manifold3d shapely mapbox_earcut arabic-reshaper python-bidi
# Intel OIDN 2.4.1 (Linux x86_64) في /opt/oidn أو عبر OIDN_ROOT
/opt/hs/bin/python scripts/render/hero_test.py out.jpg 0.0 f34      # 0 = دراجة، 1 = مركبة
```
## البنية
- `src/core` نمذجة هندسية، محمّل glTF، والخط الزمني الرئيسي
- `src/rendering` تتبع المسارات والخامات وإزالة الضجيج
- `src/vehicles/hero.py` الدراجة والمركبة، قطع واحدة بمعامل تحول `p` من 0 إلى 1
- `docs/` دليل الإنتاج وتقرير البيئة
