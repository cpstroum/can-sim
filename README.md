# can-sim: teach an SO-101 arm to move a can

Simulation only. Nothing here finds, opens or sends commands to real hardware.

A scripted "expert" picks up a slim can and puts it on a green circle. The
recorder runs that expert in many randomized scenes and saves the good runs as a
[LeRobot](https://github.com/huggingface/lerobot) dataset you can train on.

![The scripted expert](baseline.gif)

## How the files fit together

```mermaid
flowchart TD
    stl["assets/*.stl<br/>arm shapes"] --> split["split_jaws.py<br/>cuts jaws into convex pieces"]
    split --> pieces["assets/*_col??.stl"]
    pieces --> arm["arm.xml<br/>the robot"]
    stl --> arm
    arm --> scene["scene.xml<br/>robot + table + can + goal"]
    scene --> demo["demo.py<br/>THE EXPERT<br/>one pick and place, graded"]
    demo --> record["record.py<br/>THE RANDOMIZER<br/>new scene each time, keeps successes"]
    record --> data["datasets/<br/>training data"]
    data --> policy["policy training<br/>(LeRobot, not in this repo)"]
    demo --> test["test_scene.py<br/>checks the expert still works"]
    demo -. "runs worth learning from" .-> failed["failed-runs/"]
```

| File | Its job | Change it when |
|---|---|---|
| `scene.xml` | The world: table, can, goal, camera, physics settings | Your can or bench is different |
| `arm.xml` | The robot: joints, motors, shapes, wrist camera | Your arm or camera mount is different |
| `demo.py` | The expert: how to do the task, and what counts as success | You want a different technique |
| `record.py` | The randomizer and recorder: what varies between episodes | You want more variety or more data |
| `split_jaws.py` | One-time tool that fixes the jaw collision shapes | The jaw parts change |
| `test_scene.py` | Safety net | You change what success means |

The key split: **`demo.py` knows how to do the task. `record.py` decides what world it happens in.**

## Two ways to get training data

| | Teleop on the real arm | Sim, then real (this repo) |
|---|---|---|
| Who does the task | You, driving the arm by hand | The script in `demo.py` |
| What varies | Whatever you move between tries | Whatever `sample_scene()` randomizes |
| Cost per demo | Your time | Computer time |
| Main risk | Too few demos | The sim doesn't match reality |

They combine well: lots of sim demos, plus a smaller set of real ones.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python demo.py
```

```bash
.venv/bin/python -m unittest -v
```

In a headless session or WSL, put `MUJOCO_GL=egl` in front of anything that renders:

```bash
MUJOCO_GL=egl .venv/bin/python demo.py --gif baseline.gif
```

## Record training data

```bash
.venv/bin/pip install -r requirements-record.txt
```

```bash
MUJOCO_GL=egl .venv/bin/python record.py --episodes 50 --out datasets/can-sim
```

```bash
.venv/bin/python record.py --replay datasets/can-sim
```

The replay sends the saved commands to a fresh sim and checks that the can still
lands on the goal. If the data can't redo the task, a policy can't learn it.

**What's in each frame (25 per second)**

- `observation.state`: where the six joints are
- `action`: where the arm is told to be by the next frame
- `observation.images.front` and `observation.images.wrist`: 320x240 video

Joints are in degrees and the gripper is 0 (closed) to 100 (open), the units
LeRobot uses for a real SO-101. The joint zeros assume a standard LeRobot
calibration, so check a few poses against your arm before mixing sim and real data.

**What varies between episodes** (set in `sample_scene()` in `record.py`)

| | Range |
|---|---|
| Can start | 27 to 33 cm from the base, up to 34° either side |
| Goal | 26 to 33 cm from the base, up to 34° either side |
| Arm start | tucked in, with small random offsets (up to 29° of base rotation) |
| Can mass | 12 to 20 g |
| Friction | 0.45 to 0.80 |
| Grip force limit | 0.30 to 0.45 N·m |
| Cameras | front moves up to 3 cm per axis, wrist up to 4 mm, both tilt slightly |
| Light | half to full brightness |

`sim_scenes.jsonl` in the dataset folder logs every attempt, failures included.

**Not varied:** can size and color, background, table, motor delay, camera
noise. Expect to add some of these before a policy survives the real world.

## What counts as success

The can lifts at least 35 mm and stays off the table with both jaws touching it
through the hold (two seconds in `demo.py`, half a second when recording), then
ends upright and still within 20 mm of the goal center. The can is never attached
to the hand, teleported or constrained.

The default run lifts about 69 mm and lands about 3 mm from the goal center.

## Match it to your bench

The can is assumed to be empty: 58 mm across, 155 mm tall, 15 g. Those are
starting values, not measurements. Measure yours at the height you grip it, then
update `scene.xml` (cylinder radius, half-height, mass, and the can's center
height in both the body and the home keyframe), the cosmetic lid, tab and label,
and the test. Friction and grip force are assumptions too, so don't read
real grasp ability from the sim alone. It doesn't model denting, recessed rims or
liquid.

## Notes

- **Jaw collision:** MuJoCo wraps each mesh in its convex hull, which fills in an
  open gripper. Each jaw is therefore 24 convex pieces. The run that exposed this is in
  [failed-runs/001-convex-hull-jaws](failed-runs/001-convex-hull-jaws/README.md).
- **Arm files:** from MarcelloMorettoni/sim2real commit
  `43a2ae5caae9da681cc24d6429742b03fede8a10`, `assets/so101`, which credits
  TheRobotStudio/SO-ARM100. Local changes to `arm.xml`: jaw collision pieces and a wrist camera.
- **Live window:** the GLFW viewer couldn't open an X11 display in the original
  session. Offscreen EGL rendering works.
