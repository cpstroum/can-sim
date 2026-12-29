"""My safety net. Run it after every change. It checks four things:

  1. The can stands still on its own.
  2. The expert in demo.py still succeeds.
  3. A grip that's too weak still gets called a failure.
  4. The wrist camera never bumps into anything.
"""
import unittest
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent


class SceneTests(unittest.TestCase):
    def test_can_settles_upright_on_table(self):
        path = ROOT / 'scene.xml'
        self.assertTrue(path.is_file(), 'Missing SO-101 can scene')
        m = mujoco.MjModel.from_xml_path(str(path))
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, m.key('home').id)
        size = m.geom('can_collision').size
        self.assertAlmostEqual(size[0] * 2, 0.058)
        self.assertAlmostEqual(size[1] * 2, 0.155)
        self.assertAlmostEqual(float(m.body('can').mass[0]), 0.015)
        self.assertEqual(m.nu, 6)
        for _ in range(500):
            mujoco.mj_step(m, d)
        self.assertLess(abs(d.body('can').xpos[2] - size[1]), 0.001)
        self.assertGreater(d.body('can').xmat[8], 0.999)
        self.assertLess(np.linalg.norm(d.joint('can_free').qvel), 0.002)

    def test_default_grasp_lifts_and_places_the_can(self):
        from demo import run
        result = run()
        self.assertEqual(result['outcome'], 'success', result)

    def test_benchmark_detects_a_failed_lift(self):
        from demo import run
        result = run(force=0.05)
        self.assertTrue(result['table_contact_during_hold'], result)
        self.assertLess(result['min_hold_lift_m'], 0.035, result)
        self.assertEqual(result['outcome'], 'no_sustained_lift', result)

    def test_wrist_camera_never_touches_anything(self):
        from demo import run
        touched = set()

        def watch(m, d):
            for contact in d.contact:
                names = [m.geom(int(g)).name for g in contact.geom]
                touched.update(n for n in names if n.startswith('camera_'))

        run(watch, from_home=True)
        self.assertEqual(touched, set())
