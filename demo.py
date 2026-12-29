"""SO-101 slim-can scripted benchmark. MuJoCo only; no hardware interface."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

SCENE = Path(__file__).with_name('scene.xml')


def run(snapshot=None, debug=False, *, lateral=0.022, depth=0.065, grip=0.40,
        pitch=0.12, z_offset=0.015, force=0.32):
    m = mj.MjModel.from_xml_path(str(SCENE))
    d, plan = mj.MjData(m), mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key('home').id)
    mj.mj_forward(m, d)
    can = d.body('can')
    start = can.xpos.copy()
    goal = d.site('goal').xpos.copy()
    goal[2] = start[2]
    lo, hi = m.actuator_ctrlrange[:5].T
    offset = np.array([lateral, 0., -depth])
    m.actuator_forcerange[m.actuator('gripper').id] = [-force, force]
    q = np.array([0., -0.5, 0.8, -0.3, -1.52])

    def solve(target):
        nonlocal q
        def error(angles):
            plan.qpos[:5] = angles
            mj.mj_kinematics(m, plan)
            b = plan.body('gripper')
            r = b.xmat.reshape(3, 3)
            return np.r_[b.xpos + r @ offset - target, 0.12 * (r[2, [0, 2]] - [0., pitch])]

        fit = least_squares(error, q, bounds=(lo, hi), ftol=1e-10, gtol=1e-10)
        if np.linalg.norm(fit.fun) > 0.003:
            raise RuntimeError(f'Unreachable IK target {target}: {fit.fun}')
        q = fit.x
        return q.copy()

    held_height = []
    both_jaws = []
    table_contact = []
    can_geom = m.geom('can_collision').id
    # Each jaw collides as several convex pieces (fixed_jaw_00, ...); see README.
    fixed, moving = ({i for i in range(m.ngeom) if m.geom(i).name.startswith(prefix)}
                     for prefix in ('fixed_jaw_', 'moving_jaw_'))
    table = m.geom('table').id


    def step(phase):
        mj.mj_step(m, d)
        if phase == 'hold':
            held_height.append(can.xpos[2] - start[2])
            contacts = set()
            for i in range(d.ncon):
                g1, g2 = d.contact[i].geom
                if g1 == can_geom:
                    contacts.add(g2)
                elif g2 == can_geom:
                    contacts.add(g1)
            both_jaws.append(bool(fixed & contacts) and bool(moving & contacts))
            table_contact.append(table in contacts)
        if snapshot is not None and round(d.time / m.opt.timestep) % 20 == 0:
            snapshot(m, d)

    def motion(phase, initial, final, seconds):
        for i in range(round(seconds / m.opt.timestep)):
            t = (i + 1) * m.opt.timestep / seconds
            s = t * t * (3 - 2 * t)
            d.ctrl[:] = (1 - s) * initial + s * final
            step(phase)
        if debug:
            print(phase, 'can', np.round(can.xpos, 4), 'upright', round(can.xmat[8], 4),
                  'arm', np.round(d.qpos[:6], 3), 'contacts',
                  [tuple(d.contact[i].geom) for i in range(d.ncon) if can_geom in d.contact[i].geom])

    height = np.array([0., 0., z_offset])
    lift = np.array([0., 0., 0.068])
    back = np.array([-0.032, 0., 0.01])
    open_jaw = 1.72
    carry_start = start + height + lift
    carry_goal = goal + height + lift
    previous = np.r_[solve(start + height + back), open_jaw]

    def advance(phase, target, jaw, seconds, subdivisions=1):
        nonlocal previous
        points = np.atleast_2d(target)
        for point in points:
            cmd = np.r_[solve(point), jaw]
            motion(phase, previous, cmd, seconds / subdivisions)
            previous = cmd

    def line(phase, a, b, jaw, seconds, n=8):
        advance(phase, [a + (b - a) * i / n for i in range(1, n + 1)], jaw, seconds, n)

    d.qpos[:6] = previous
    d.ctrl[:] = previous
    mj.mj_forward(m, d)
    motion('pregrasp', previous, previous, 0.4)
    line('approach', start + height + back, start + height, open_jaw, 1.2)
    advance('close', start + height, grip, 2.4)
    line('lift', start + height, carry_start, grip, 1.25)
    advance('hold', carry_start, grip, 2.0)
    line('carry', carry_start, carry_goal, grip, 2.0)
    line('lower', carry_goal, goal + height + np.array([0., 0., 0.002]), grip, 1.25)
    advance('release', goal + height + np.array([0., 0., 0.002]), open_jaw, 0.6)
    toward_base = -goal.copy()
    toward_base[2] = 0.
    toward_base *= 0.030 / np.linalg.norm(toward_base)
    line('retreat', goal + height, goal + height + toward_base, open_jaw, 0.8)
    motion('settle', previous, previous, 0.6)
    result = {
        'min_hold_lift_m': float(min(held_height)),
        'held_with_both_jaws': sum(both_jaws) >= 0.95 * len(both_jaws),
        'table_contact_during_hold': any(table_contact),
        'final_goal_error_m': float(np.linalg.norm((can.xpos - goal)[:2])),
        'final_upright_cos': float(can.xmat[8]),
        'final_height_error_m': float(can.xpos[2] - start[2]),
        'final_can_speed_m_s': float(np.linalg.norm(d.joint('can_free').qvel[:3])),
    }
    if (result['min_hold_lift_m'] < 0.035 or not result['held_with_both_jaws']
            or result['table_contact_during_hold']):
        result['outcome'] = 'no_sustained_lift'
    elif (result['final_goal_error_m'] >= 0.02 or result['final_upright_cos'] <= 0.99
          or abs(result['final_height_error_m']) >= 0.002 or result['final_can_speed_m_s'] >= 0.01):
        result['outcome'] = 'placement_failed'
    else:
        result['outcome'] = 'success'
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--debug', action='store_true')
    p.add_argument('--gif', type=Path, help='render a replay GIF; use MUJOCO_GL=egl in headless WSL')
    p.add_argument('--require-pass', action='store_true', help='exit nonzero unless the task succeeds')
    args = p.parse_args()
    if args.gif:
        from PIL import Image

        frames = []
        renderer = None

        def capture(model, data):
            nonlocal renderer
            if renderer is None:
                renderer = mj.Renderer(model, width=540, height=360)
            renderer.update_scene(data, camera='bench_cam')
            frames.append(Image.fromarray(renderer.render()).convert('P', palette=Image.Palette.ADAPTIVE))

        try:
            result = run(snapshot=capture, debug=args.debug)
        finally:
            if renderer is not None:
                renderer.close()
        frames[0].save(args.gif, save_all=True, append_images=frames[1:], duration=40, loop=0)
    else:
        result = run(debug=args.debug)
    print(json.dumps(result, indent=2))
    if args.require_pass and result['outcome'] != 'success':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
