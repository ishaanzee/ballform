# Free-throw player match

Form-match mode measures your free throws from a side-on clip, finds the NBA players whose free-throw form is closest, and says what to change to look more like one of them. It describes resemblance, not quality: shooting like a player is not evidence of shooting better.

## filming

- One shooter, free throws only, five or more in one clip.
- Side-on, level with the free-throw line, from the side opposite your shooting hand (from the left of a right-hander). Whole body in frame from before the ball comes up until the follow-through drops.
- 60 fps if the phone has it. Keep the camera still and level, with a wall, post or door frame somewhere behind you: their upright edges are how a tilted phone is noticed.

## what is measured

`app/form_signature.py` finds each free throw from the shooting arm alone: the wrist rises above the nose while the elbow opens from its most folded angle with the wrist above the shoulder (the set point) to its straightest (the release). No ball or rim is needed, so the same code measures a phone clip and a broadcast crop. A shooter who holds the ball in front of the face for more than 0.6 s before the push is found from the first time in that raise the elbow, folded within the last 0.7 s, opens to a release.

| measurement | meaning |
|---|---|
| elbow bend at the set point | elbow angle where the push starts |
| set point height / distance in front | wrist position relative to the nose, in torso lengths |
| elbow extension, release height, arm angle at release | the arm at its straightest |
| set point to release, waist to release | tempo |
| deepest knee bend, knee bend before release | legs and their timing |
| forward lean at release, follow-through hold | trunk and finish |

Angles are in the image plane. Lengths are in torso lengths (mid-shoulder to mid-hip), so a shooter's size and the zoom do not matter.

## camera tilt

Forward lean and arm angle are measured against the vertical, so a phone tilted 3° shifts both by 3°. The shooter cannot be the reference, because how upright the shooter stands is one of the measurements. `app/camera_tilt.py` reads the tilt from the scene instead: long straight edges within 20° of the image's vertical, in eight frames spread over the clip, leaving out the shooter and everything below the hips (floor lines running away from the camera look upright without being so). A camera pointing up or down makes upright edges lean together or apart across the frame, so their lean is fitted as a line across the frame and read at the centre. The poses are turned by that angle before anything is measured.

No tilt is reported, and nothing is corrected, unless the edges settle it: at least half of them must agree within 1.5°, from three or more places across the frame, on both sides of the centre or near it. The results then say that tilt could not be checked.

Checked on ten fixed-camera clips and one phone clip by rotating whole frames 3° and 6° each way: the reading moved by the applied angle to within 0.5° on all nine clips that gave a reading, and two clips of the same camera agreed within 0.2°. Steep overhead views and broadcast game footage gave no reading. The true tilt of those cameras is not known, so this shows that a change in tilt is measured, not that the zero is exact. The templates are not corrected: broadcast cameras are assumed level.

## the player templates

`app/form_db.json` holds, for each player, the median of each measurement over his free throws, his shot-to-shot spread, and a median skeleton through the release. It contains numbers only; no footage is stored.

The templates come from broadcast free throws filmed by the main sideline camera, which sees the shooter in profile. `scripts/formdb/build.py scan` finds them in a video of one player's free throws: a pose model looks three times a second for a standing person with a raised arm who stood still for the second before, then MediaPipe follows that person on an upscaled crop. Views from behind or at an angle (shoulder width over 0.35 torso lengths) are dropped, and every kept rep is checked by eye on a contact sheet (`build.py sheet`).

There are two sets of templates, one per camera side. The sideline camera sees a shooter from his right at one basket and from his left at the other, and the same free throw measures differently from the two. Your clip is compared only with templates from the same side.

Almost all templates have the shooting arm on the far side of the body from the camera: 27 players, against 4 on the near side. At the basket where the camera is on a right-hander's shooting-hand side, it sees him partly from behind (shoulder width 0.37 to 0.51 torso lengths), and those free throws are dropped as not side-on. That is why you film from the side opposite your shooting hand.

A player needs three checked free throws on a side to get a template. Many players have none: their home broadcasts show free throws from behind or from too far away, and highlight videos often cut in after the release.

## matching

The model is that one free throw is a player's own form plus shot-to-shot variation, and that the variation has the same covariance for every player. It is pooled over all players, since nobody has enough free throws to estimate his own, and its correlations are shrunk halfway toward zero. The distance to a player is the difference from his template in units of that variation (a Mahalanobis distance, as a root mean square over the measurements). A measurement that wanders from shot to shot counts little, and two that move together, such as set point height and the time from set point to release (correlation −0.6 before shrinking), are not counted twice.

Two allowances are made for templates built from few free throws:

- Each template value is pulled toward the average player by the share of it that is sampling noise. With three free throws, Austin Reaves' knee bend of 110.8° becomes 111.4°; with fourteen, Cade Cunningham's moves by 0.04°.
- The distance to a template is widened by the noise left in it, a factor of √(1 + 1/n) per measurement for a template of n free throws.

Similarity is `100 · exp(−(distance / typical)²)`, where typical is the median distance between two players' templates. 100 is identical, and two typical players score 37 against each other. A player's own free throw scores about 68 against his template, so the scale is narrow: players differ by only about 1.6 times their own shot-to-shot variation.

How settled the closest player is: the shooter's measurements are redrawn 400 times within the shot-to-shot variation of the number of free throws in the clip, and each player's share of first places is reported. When no player is first in half the redraws, the results say so.

As a check, each template free throw is matched against templates built without it. Leaving out one free throw at a time, the right player comes first for 127 of 156 on the far-arm side and is in the first three for 141, where chance is 6. That flatters the method, because a player's other free throws from the same video, and so the same arena and camera, stay in his template. Leaving out the whole video, for the players who have more than one, the right player comes first for 93 of 133 and is in the first three for 113, where chance is 5. On the near-arm side, with four players, both checks give 14 of 15.

The earlier matcher weighted each measurement on its own by the share of its variance that lies between players, with templates taken as exact. On the same checks it scored 112 of 156 and 81 of 133.

The share of a measurement's variance that lies between players is still shown as its weight in the results table. On the far-arm side knee bend (0.88), forward lean (0.81), set point distance in front of the face (0.76) and knee timing (0.73) separate players best; follow-through hold (0.43) and elbow extension at release (0.44) least.

Feedback lists the largest differences from the chosen player in units of shot-to-shot variation, leaving out any difference inside that player's own shot-to-shot spread or below 5°, 0.1 torso lengths or 0.08 s. It quotes the player's measured median, not the template pulled toward the average.

## comparing poses

The results panel plays your median skeleton and the chosen player's through the release, side by side or overlaid on the same feet. Skeletons are drawn relative to the feet in each frame, so a panning or shaking camera does not slide the body; the match adds a note when the feet moved more than 0.3 torso lengths in the frame before a release. Above the review video, "Draw the player's pose over my video" draws that player's skeleton on your footage at each free throw: following your feet frame by frame, scaled to your torso length, facing your way, turned by your camera's tilt. The player's limbs are in his proportions, not yours, so joints line up only where the two forms and builds agree.

## camera angle: what was tried

The same free throw measures differently from different camera positions, and three ways of removing that were tested on the template data. None helped, so none is in the app.

- **A virtual side view from 3D pose.** MediaPipe also gives each joint in three dimensions. Every template free throw was re-read with those, turned so the shooter's hips (or shoulders) face square to a virtual side camera, and measured again. For the players filmed from both sides, the two sides should then agree. They agree worse: their measurements are 1.7 between-player standard deviations apart (1.6 using the shoulders) against 1.25 in the plain image. The 3D pose puts the body's direction 30 to 50° apart between the two sides for the same stance.
- **A fixed offset between the two sides.** For the six players with at least two free throws on each side, the near-side minus far-side difference varies from player to player by more than players differ from each other: the elbow bend at the set point reads 9 to 42° more folded from the near side. The far arm is hidden behind the head and body at the set point, so part of what is measured there is the pose model's guess.
- **Adjusting for how the body sits to the camera.** Each measurement was regressed, within players, on how far apart and how offset the shoulders, hips and ankles appear before the lift, and the fitted part removed. Leaving out whole videos, identification went from 91 of 133 to between 86 and 89.

So the two sides stay separate, a clip is compared only with templates from its own side, and the difference between a broadcast camera and a phone remains unmeasured.

## limits

- The templates are broadcast footage: an elevated camera 20 to 30 degrees off a true side view. A phone at chest height directly side-on sees slightly different angles. This offset has not been measured.
- Camera tilt is corrected only when the scene has upright edges to read it from, and to about half a degree. A lens that bends straight lines (an action camera) is not allowed for.
- 2D only. Elbow flare, hand placement and wrist action are not seen from the side.
- Broadcast video is 25 to 60 fps, so timing is known to a few hundredths of a second.
- A player with few reps, or reps from one game, has a less certain template. Templates have 3 to 14 free throws.
- A free throw the pose model reads badly is dropped when the elbow opens faster than an arm can (under 0.08 s); other misreadings can remain in a template.
