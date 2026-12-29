SO-101 slim-can bench — simulation only

Run from this directory:
  .venv/bin/python demo.py
  .venv/bin/python -m unittest -v
  MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 .venv/bin/python demo.py --gif baseline.gif

Open baseline.gif in an image viewer for the recorded attempt. The live GLFW
window could not open the X11 display from this session; offscreen EGL worked.
The demo does not find, open, or send commands to any hardware.

scene.xml: full bench MJCF, arm include, dynamic rigid slim can, and visual-only
start and goal markers. The collision shape assumes an empty can, 58 mm outer
diameter, 155 mm tall, 15 g. These are editable starting values, not measurements
of your can. It does not model a deformable shell, recessed rims, or liquid.
To match your can, measure the outer diameter at the intended grasp height,
total height, and empty mass. Update cylinder size (radius and half-height),
mass, and the can center height in both the body pose and the home keyframe.
Update the cosmetic lid/tab/label dimensions and tests to match any new size.

The scripted attempt uses inverse kinematics and the simulated joint actuators,
starting from a collision-free pregrasp reset. The can is never attached to the
hand, teleported, or constrained during the attempt. A pass requires 35 mm of
lift for two seconds, no table contact during that hold, both-jaw contact for at
least 95% of the hold, and an upright stationary placement within 20 mm of the
goal center. Use --require-pass to get a nonzero exit status on task failure.

Verified baseline: the can lifts about 69 mm, holds, carries, and lands upright
about 3 mm from the goal center (outcome: success). The three unit tests cover
settling, that success, and that a too-weak grip is still reported as a failure.
Friction, can mass, and grip force are assumptions, so do not infer real grasp
capability from this result alone.

Jaw collision: MuJoCo collides a mesh as its convex hull, which fills in the open
gripper. Each jaw therefore collides as 24 convex pieces (assets/*_col??.stl,
made by split_jaws.py). See failed-runs/ for the run that exposed this.

Arm MJCF and STL assets: sourced from MarcelloMorettoni/sim2real commit
43a2ae5caae9da681cc24d6429742b03fede8a10, assets/so101, which credits
TheRobotStudio/SO-ARM100. Local changes to arm.xml split the two jaw
collision geoms into named convex pieces.
Dependencies are pinned in requirements.txt; the isolated environment was built
with the project-local .tools/uv using /usr/bin/python3 (3.14.4).
