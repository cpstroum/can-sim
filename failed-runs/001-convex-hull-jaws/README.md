# 001: The can tips because the gripper has no throat

**Status:** fixed in sim. The can now lifts, carries and lands upright. Not tested on real hardware.

The can tips because the sim gets the gripper's shape wrong. This is a modeling
flaw, so don't read it as evidence about the real SO-101.

## What happened

I ran `demo.py` with its defaults at commit `d5352f6`. Outcome: `no_sustained_lift`.

- **Close:** the can gets shoved about 15 mm and starts to lean. We haven't lifted anything yet.
- **Lift and hold:** both jaws touch the can, but it never leaves the table. Its center rises 4.5 mm at the lowest point of the hold, and that's just the lean.
- **Carry:** the arm swings toward the goal and the can goes over.

The recording is `run.gif` in this folder.

## Why

MuJoCo collides a mesh as its convex hull. Think shrink-wrap. The open space
between the fixed finger and the palm becomes solid.

![Real jaw shapes vs. what MuJoCo collides](geo.png)

Top-down slice through the gripper as it closes, axes in meters. Solid lines are the real jaws.
Dashed lines are what the can actually hits. In the last frame the can is
resting on the dashed lines, not on the real fixed finger.

The fixed jaw's hull has about 2.6x the volume of the real part. The two hulls
form a wedge, and squeezing a round can in a wedge pushes it out.

## What I changed

1. **Jaw shapes (`arm.xml`).** Each jaw now collides as 24 small convex pieces. The throat is open.
2. **Friction stiffness (`scene.xml`).** `impratio` goes from 1 to 10.
3. **Grasp position (`demo.py`).** The can sits deeper: lateral 36 to 22 mm, depth 78 to 65 mm.

![After: the pieces follow the real jaws](geo_after.png)

Same slice, after. The dashed lines now hug the real parts, and the can touches the real finger.

You need 1 and 2. Drop either one and the run fails. Number 3 buys margin: I
nudged the grasp up to 6 mm each way at three grip forces, and the new position
succeeded in 61 of 75 runs. The old one got 31.

## The concepts

**Collide.** Every part has two shapes: the one you see, and the one physics
uses. "Collide" means the engine checks whether two physics shapes touch, then
pushes them apart. They don't have to match, which is how you get an invisible wall.

**Convex hull.** The shape you'd get by shrink-wrapping a part. Convex shapes are
fast and stable to check for contact, so MuJoCo wraps every mesh by default.
Fine for a block. Bad for anything with a gap that matters, like a gripper. The
workaround is to cut the part into pieces and wrap each one (`split_jaws.py`).

**impratio.** MuJoCo's contacts are slightly soft, so a gripped object can creep
even when friction should hold it. With the jaws fixed but `impratio` at 1, one
test grasp lifted the can, let it slide 13 mm during the hold, then dropped it
mid-carry. `impratio` sets how stiffly friction is enforced relative to the
squeeze. Higher means less creep. It does not make the surfaces grippier. That's
the friction coefficient, still 0.55, and still a guess until we measure it.

## The lesson

Check the collision geometry before tuning the grasp. Both jaws touching the can
looked like a grip. It wasn't.
