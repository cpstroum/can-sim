"""Regenerate the convex jaw pieces in assets/ (*_col??.stl). Needs: pip install coacd trimesh

If the number of pieces changes, update the matching mesh and geom lines in arm.xml.
"""
from pathlib import Path

import coacd
import trimesh

ASSETS = Path(__file__).with_name('assets')
for name in ('wrist_roll_follower_so101_v1', 'moving_jaw_so101_v1'):
    mesh = trimesh.load(ASSETS / f'{name}.stl')
    parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces),
                            threshold=0.04, max_convex_hull=24, seed=0)
    for i, (v, f) in enumerate(parts):
        trimesh.Trimesh(v, f).convex_hull.export(ASSETS / f'{name}_col{i:02d}.stl')
    print(name, len(parts), 'pieces')
