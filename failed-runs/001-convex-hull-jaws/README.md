# 001: The can tips because the gripper has no throat

**Status:** baseline failure. Cause found. Fix not yet tested.

The can tips because the sim gets the gripper's shape wrong. This is a modeling
flaw, so don't read it as evidence about the real SO-101.

## What happened

I ran `demo.py` with its defaults at commit `d5352f6`. Outcome: `no_sustained_lift`.

- **Close:** the can gets shoved about 15 mm and starts to lean. We haven't lifted anything yet.
- **Lift and hold:** both jaws touch the can, but it never leaves the table. Its center rises 4.5 mm at the lowest point of the hold, and that's just the lean.
- **Carry:** the arm swings toward the goal and the can goes over.

## Why

MuJoCo collides a mesh as its convex hull. Think shrink-wrap. The open space
between the fixed finger and the palm becomes solid.

![Real jaw shapes vs. what MuJoCo collides](geo.png)

Top-down slice through the gripper as it closes, axes in meters. Solid lines are the real jaws.
Dashed lines are what the can actually hits. In the last frame the can is
resting on the dashed lines, not on the real fixed finger.

The fixed jaw's hull has about 2.6x the volume of the real part. The two hulls
form a wedge, and squeezing a round can in a wedge pushes it out.

## What's next

Split each jaw into smaller convex pieces so the throat stays open, then rerun.
The grasp position may need to change too: the current one was only ever run
against the wrong shape.

## The lesson

Check the collision geometry before tuning the grasp. Both jaws touching the can
looked like a grip. It wasn't.
