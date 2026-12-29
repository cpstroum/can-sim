"""The randomizer: run the expert in many different worlds and save the good runs. Simulation only.

demo.py knows how to do the task. This file decides what world it happens in:

  sample_scene()   picks the random values. Start here to change the variety.
  apply_scene()    puts them into the simulator
  attempt()        runs the expert (demo.run) and films it if it succeeded
  record()         saves the successes as a LeRobot dataset and logs every attempt
  replay()         proves the saved commands really do move the can

Why randomize? The real world will never match the sim exactly. A policy that has
seen many slightly different worlds is less likely to be thrown by yours.

  python record.py --episodes 50 --out datasets/can-sim     record successful runs
  python record.py --replay datasets/can-sim                re-run the saved commands in the sim

Needs requirements-record.txt. In a headless session set MUJOCO_GL=egl.
"""
import argparse
import json
import os
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault('LP_NUM_THREADS', '1')  # software rendering: one thread per worker

import mujoco as mj
import numpy as np

import demo

FPS = 25  # demo.run takes a snapshot every 20 steps of 2 ms
JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
CAMERAS = {'front': 'bench_cam', 'wrist': 'wrist_cam'}
TASK = 'Pick up the can and place it upright on the green circle.'
SCENES = 'sim_scenes.jsonl'  # one line per attempt, failures included


def to_lerobot(q, m):
    """Radians to the units LeRobot uses for a real SO-101: degrees, and 0-100 for the gripper."""
    lo, hi = m.actuator_ctrlrange[5]
    out = np.rad2deg(q)
    out[..., 5] = 100 * (np.asarray(q)[..., 5] - lo) / (hi - lo)
    return out.astype(np.float32)


def from_lerobot(x, m):
    lo, hi = m.actuator_ctrlrange[5]
    out = np.deg2rad(np.asarray(x, float))
    out[..., 5] = lo + np.asarray(x, float)[..., 5] / 100 * (hi - lo)
    return out


def sample_scene(seed):
    """Everything that varies between episodes. Edit these ranges to match your bench.

    The same seed always gives the same scene, so any episode can be recreated.
    """
    rng = np.random.default_rng(seed)

    def spot(near):  # a point in front of the arm: meters from the base, radians left or right
        r, bearing = rng.uniform(near, 0.33), rng.uniform(-0.6, 0.6)
        return np.array([r * np.cos(bearing), r * np.sin(bearing)])

    can, goal = spot(0.27), spot(0.26)
    while np.linalg.norm(can - goal) < 0.09:  # keep the can off the goal circle
        goal = spot(0.26)
    tucked = np.r_[0., demo.TUCKED, -1.52, 0.3]
    return {
        'seed': seed,
        # Positions: force the policy to look for the can and goal, not memorize them.
        'can_xy': can.tolist(),
        'goal_xy': goal.tolist(),
        'arm_start': (tucked + rng.uniform(-1, 1, 6) * [0.5, 0.05, 0.05, 0.1, 0.1, 0.2]).tolist(),
        # Physics: we don't know the real values exactly, so cover a range (kg, N*m).
        'can_mass': rng.uniform(0.012, 0.020),
        'friction': rng.uniform(0.45, 0.80),
        'grip_force': rng.uniform(0.30, 0.45),
        # Visuals: a real camera is never mounted exactly where the sim says (m, rad).
        'front_cam_shift': rng.uniform(-0.03, 0.03, 3).tolist(),
        'wrist_cam_shift': rng.uniform(-0.004, 0.004, 3).tolist(),
        'cam_tilt': rng.uniform(-0.04, 0.04, (2, 3)).tolist(),
        'light': rng.uniform(0.5, 1.0),
    }


def apply_scene(scene, m, d):
    d.qpos[:6] = scene['arm_start']
    d.qpos[6:8] = scene['can_xy']
    m.site('goal').pos[:2] = scene['goal_xy']
    m.site('start').rgba[3] = 0  # no marker under the can: a real bench will not have one
    can = m.body('can').id
    m.body_inertia[can] *= scene['can_mass'] / m.body_mass[can]
    m.body_mass[can] = scene['can_mass']
    m.geom('can_collision').friction[0] = scene['friction']
    m.actuator_forcerange[m.actuator('gripper').id] = [-scene['grip_force'], scene['grip_force']]
    for name, shift, tilt in zip(('bench_cam', 'wrist_cam'),
                                 (scene['front_cam_shift'], scene['wrist_cam_shift']), scene['cam_tilt']):
        cam = m.cam(name).id
        m.cam_pos[cam] += shift
        mj.mju_quatIntegrate(m.cam_quat[cam], np.array(tilt), 1.0)
    m.light_diffuse[:] = scene['light']


def attempt(job):
    """Simulate one scene. Render it only if it succeeded."""
    seed, width, height = job
    scene = sample_scene(seed)
    states, commands = [], []
    model = None

    def snapshot(m, d):
        nonlocal model
        model = m
        states.append(d.qpos.copy())
        commands.append(d.ctrl.copy())

    try:
        # The two-second hold is a benchmark check. Demos use a short one, because long
        # pauses teach a policy to stand still.
        result = demo.run(snapshot, setup=lambda m, d: apply_scene(scene, m, d), from_home=True,
                          force=scene['grip_force'], hold=0.5)
    except RuntimeError as error:
        return {**scene, 'outcome': 'unreachable', 'error': str(error)[:80]}, None
    info = {**scene, 'outcome': result['outcome'], 'goal_error_m': result['final_goal_error_m']}
    if result['outcome'] != 'success':
        return info, None

    # Cheaper shadows and no edge smoothing: half the render time without a GPU, same look at this size.
    model.vis.quality.shadowsize, model.vis.quality.offsamples = 1024, 0
    d = mj.MjData(model)
    images = {key: [] for key in CAMERAS}
    with mj.Renderer(model, height, width) as renderer:
        for q in states[:-1]:
            d.qpos[:] = q
            mj.mj_forward(model, d)
            for key, camera in CAMERAS.items():
                renderer.update_scene(d, camera=camera)
                images[key].append(renderer.render().copy())
    return info, {
        'state': to_lerobot(np.array(states[:-1])[:, :6], model),
        # The action for a frame is where the arm is told to be by the next frame.
        'action': to_lerobot(np.array(commands[1:]), model),
        **{key: np.array(frames) for key, frames in images.items()},
    }


def record(args):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    names = [f'{j}.pos' for j in JOINTS]
    joints = {'dtype': 'float32', 'shape': (6,), 'names': names}
    image = {'dtype': 'video', 'shape': (args.height, args.width, 3), 'names': ['height', 'width', 'channels']}
    dataset = LeRobotDataset.create(
        repo_id=f'local/{args.out.name}', root=args.out, fps=FPS, robot_type='so101_follower',
        features={'observation.state': joints, 'action': joints,
                  **{f'observation.images.{key}': image for key in CAMERAS}},
        image_writer_threads=4)
    saved = tried = 0
    jobs = ((args.seed + i, args.width, args.height) for i in range(args.episodes * 4))
    # spawn: the video library and OpenGL do not survive a fork
    with get_context('spawn').Pool(args.workers) as pool, open(args.out / SCENES, 'w') as log:
        # Batches keep finished episodes from piling up in memory.
        while saved < args.episodes and tried < args.episodes * 4:
            batch = [next(jobs) for _ in range(min(args.workers, args.episodes * 4 - tried))]
            for info, episode in pool.map(attempt, batch, chunksize=1):
                if saved == args.episodes:
                    break
                tried += 1
                info['episode_index'] = None
                if episode is not None:
                    for i in range(len(episode['state'])):
                        dataset.add_frame({
                            'observation.state': episode['state'][i], 'action': episode['action'][i],
                            **{f'observation.images.{k}': episode[k][i] for k in CAMERAS}, 'task': TASK})
                    dataset.save_episode()
                    info['episode_index'] = saved
                    saved += 1
                log.write(json.dumps(info) + '\n')
                log.flush()
                print(f"seed {info['seed']}: {info['outcome']} ({saved} saved / {tried} tried)", flush=True)
    dataset.finalize()
    if saved < args.episodes:
        raise SystemExit(f'Only {saved} of {args.episodes} episodes succeeded in {tried} attempts.')


def replay(root):
    """Send each saved episode's actions to a fresh sim at the recorded rate and check the result."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    data = LeRobotDataset(f'local/{root.name}', root=root).hf_dataset.with_format('numpy')
    episode_of, actions = np.asarray(data['episode_index']), np.stack(data['action'])
    scenes = [s for s in map(json.loads, open(root / SCENES)) if s['episode_index'] is not None]
    passed = 0
    for scene in scenes:
        m = mj.MjModel.from_xml_path(str(demo.SCENE))
        d = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, d, m.key('home').id)
        apply_scene(scene, m, d)
        mj.mj_forward(m, d)
        z = d.body('can').xpos[2]
        peak = 0.
        for command in from_lerobot(actions[episode_of == scene['episode_index']], m):
            d.ctrl[:] = command
            mj.mj_step(m, d, round(1 / FPS / m.opt.timestep))
            peak = max(peak, d.body('can').xpos[2] - z)
        miss = np.linalg.norm(d.body('can').xpos[:2] - scene['goal_xy'])
        ok = peak > 0.035 and miss < 0.02 and d.body('can').xmat[8] > 0.99
        passed += ok
        print(f"episode {scene['episode_index']}: {'pass' if ok else 'FAIL'}, "
              f'lift {1000 * peak:.0f} mm, {1000 * miss:.1f} mm from goal')
    print(f'{passed}/{len(scenes)} replays passed')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--episodes', type=int, default=50, help='successful episodes to save')
    p.add_argument('--out', type=Path, default=Path('datasets/can-sim'), help='new folder for the dataset')
    p.add_argument('--seed', type=int, default=0, help='first scene seed; change it to get different scenes')
    p.add_argument('--width', type=int, default=320)
    p.add_argument('--height', type=int, default=240)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--replay', type=Path, metavar='DATASET', help='check a saved dataset instead of recording')
    args = p.parse_args()
    if args.replay:
        replay(args.replay)
    elif args.out.exists():
        raise SystemExit(f'{args.out} already exists. Pick a new --out folder.')
    else:
        record(args)


if __name__ == '__main__':
    main()
