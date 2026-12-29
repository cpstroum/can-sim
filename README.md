# can-sim: teach an SO-101 arm to move a can

I want my SO-101 to pick up a slim can and put it on a green circle. I'm starting
in simulation. Nothing here touches real hardware.

The plan: script an expert that does the task, run it in lots of randomized
scenes, and save the good runs as a [LeRobot](https://github.com/huggingface/lerobot)
dataset I can train on.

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

**`demo.py` knows how to do the task. `record.py` decides what world it happens in.** If you remember one thing, make it that.

## Two ways to get training data

I can drive the real arm by hand, or let the sim do the reps. This repo does the reps.

| | Teleop on the real arm | Sim, then real (this repo) |
|---|---|---|
| Who does the task | You, driving the arm by hand | The script in `demo.py` |
| What varies | Whatever you move between tries | Whatever `sample_scene()` randomizes |
| Cost per demo | Your time | Computer time |
| Main risk | Too few demos | The sim doesn't match reality |

I plan to use both: lots of sim demos, plus a smaller set of real ones.

## Run it

I run this on Windows, not WSL. MuJoCo draws straight on the GPU there, and the arm
and camera plug in over USB without extra setup. WSL often falls back to drawing on
the CPU, which is much slower.

You need Python 3.12, 3.13 or 3.14.

### Windows (Command Prompt)

Set it up once:

```bash
python -m venv .venv
```

```bash
.venv\Scripts\python -m pip install -r requirements.txt
```

Run the expert. You want to see `"outcome": "success"`:

```bash
.venv\Scripts\python demo.py
```

Run the tests:

```bash
.venv\Scripts\python -m unittest -v
```

Film it:

```bash
.venv\Scripts\python demo.py --gif baseline.gif
```

Check that the GPU does the drawing. This should print the name of your graphics card:

```bash
.venv\Scripts\python -c "import mujoco; from OpenGL import GL; c = mujoco.GLContext(64, 64); c.make_current(); print(GL.glGetString(GL.GL_RENDERER).decode())"
```

### Linux or WSL

Same steps, two differences:

- Use `.venv/bin/python` instead of `.venv\Scripts\python`.
- No screen, or on WSL? Put `MUJOCO_GL=egl` in front of anything that draws.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
MUJOCO_GL=egl .venv/bin/python demo.py --gif baseline.gif
```

If the GPU check prints `llvmpipe`, the CPU is doing the drawing.

## Record training data

### Windows (Command Prompt)

```bash
.venv\Scripts\python -m pip install -r requirements-record.txt
```

```bash
.venv\Scripts\python record.py --episodes 50 --out datasets\can-sim
```

```bash
.venv\Scripts\python record.py --replay datasets\can-sim
```

Recording doesn't need PyTorch on the GPU. Training does, and the default Windows
install of PyTorch is CPU only. Before training, get the CUDA install command from
[pytorch.org](https://pytorch.org/get-started/locally/).

### Linux or WSL

```bash
.venv/bin/pip install -r requirements-record.txt
```

```bash
MUJOCO_GL=egl .venv/bin/python record.py --episodes 50 --out datasets/can-sim
```

```bash
.venv/bin/python record.py --replay datasets/can-sim
```

Always run the replay. It sends the saved commands to a fresh sim and checks that
the can still lands on the goal. If the data can't redo the task, a policy can't
learn it.

**What's in each frame (25 per second)**

- `observation.state`: where the six joints are
- `action`: where the arm is told to be by the next frame
- `observation.images.front` and `observation.images.wrist`: 320x240 video

I use LeRobot's units for a real SO-101: joints in degrees, gripper from 0 (closed)
to 100 (open). The joint zeros assume a standard LeRobot calibration. Check a few
poses on the real arm before mixing sim and real data.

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

Every attempt gets logged in `sim_scenes.jsonl` in the dataset folder. Failures too.

**What I'm not varying yet:** can size and color, background, table, motor delay,
camera noise. I expect to need some of these before a policy survives the real world.

## The wrist camera

I use an InnoMaker U20CAM-1080P on the
[one-piece SO-101 mount](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Optional/Wrist_Cam_Mount_32x32_UVC_Module),
a reprinted gripper part with the camera holder built in. The sim has the same part.

![The mount in the sim, and what the camera sees](wrist-camera.png)

A camera in MuJoCo is just a viewpoint. It has no body, so I add three things in `arm.xml`:

- **What you see:** the printed mount and the camera.
- **What bumps into things:** four simple shapes around the strap, plate, board and lens.
- **The viewpoint:** `wrist_cam`, at the front of the lens.

**The camera goes on top.** I roll the wrist (`ROLL` in `demo.py`) so the camera rides
above the gripper. Roll it the other way and the camera hangs about 11 mm off the table.

| | Where the number comes from | Trust it? |
|---|---|---|
| Position and 24.8° tilt | The mount's STL | Yes, for a clean print |
| Field of view: 104° across | [Datasheet](https://github.com/INNO-MAKER/U20CAM-1080P-S1) says 106°, the [Amazon listing](https://www.amazon.de/innomaker-Computer-Raspberry-Support-Windows/dp/B0CNCSFQC1) says both 103° and 106° | Not until I check a photo |
| Weight: 39 g for the mount and camera | My guess | No. Weigh it |
| Lens distortion | Not simulated. The real lens bends straight lines, up to 17% | No |

**To do before I record a big dataset.** Change the camera later and you re-record everything.

1. Take a 640x480 photo of something with known dimensions, from a known distance.
2. Compare it to the sim. That mode may crop the image, so trust the photo over the
   datasheet. Change `fovy` on `wrist_cam` to match.
3. Check which way is up. The camera board can screw on in four directions.
4. Decide on distortion: bend the sim images, or straighten the real ones.

## What counts as success

No partial credit. The can has to:

- lift at least 35 mm
- stay off the table through the hold, with both jaws touching it (two seconds in
  `demo.py`, half a second when recording)
- end upright, still, and within 20 mm of the goal center

And no cheating: I never attach the can to the hand, teleport it or constrain it.

The default run lifts about 69 mm and lands about 6 mm from the goal center.

## Match it to your bench

Measure your can first. I assumed an empty one: 58 mm across, 155 mm tall, 15 g.
Those are guesses, not measurements.

1. Measure the width where the arm grips it, the total height and the empty weight.
2. Update `scene.xml`: radius, half-height, mass, and the can's center height in
   both the body and the home keyframe.
3. Update the lid, tab and label sizes, and the test.

Friction and grip force are guesses too, so a win in the sim doesn't prove the real
arm can do it. I also don't model denting, recessed rims or liquid.

## Notes

- **Jaw collision:** MuJoCo shrink-wraps every mesh, which fills in an open gripper.
  I split each jaw into 24 convex pieces to keep it open. The run that taught me this:
  [failed-runs/001-convex-hull-jaws](failed-runs/001-convex-hull-jaws/README.md).
- **Arm files:** I didn't model the arm. It comes from MarcelloMorettoni/sim2real commit
  `43a2ae5caae9da681cc24d6429742b03fede8a10`, `assets/so101`, which credits
  TheRobotStudio/SO-ARM100. I changed two things in `arm.xml`: the jaw collision
  pieces and the wrist camera. The camera and its mount come from TheRobotStudio/SO-ARM100
  commit `141aea7bcac2744d92998e30268c413202a56f96` (Apache 2.0).
- **Live window:** the GLFW viewer couldn't open an X11 display when I tried it.
  Offscreen EGL rendering works.
