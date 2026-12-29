"""One-time tool: cut each gripper jaw into convex pieces (assets/*_col??.stl).

MuJoCo shrink-wraps every mesh, which fills in the open gripper. So I wrap lots of
small pieces instead, and the opening stays open. arm.xml loads the pieces. Only
rerun this if the jaw parts change. If the number of pieces changes, update the
mesh and geom lines in arm.xml to match.

The full story: failed-runs/001-convex-hull-jaws

Needs: pip install coacd trimesh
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
