# player identities in game mode

The frame-by-frame tracker (`app/tracking.py`) follows motion. It loses a player who is hidden or leaves the picture, and when two players cross it can carry on with the wrong one: on one ten-second broadcast clip checked by eye, four of the ten long tracks changed player part-way. `app/reid.py` repairs both once a whole camera segment is known. It runs after the short-gap stitching and before anything reads identities. Identities still reset at camera cuts.

## what a player looks like

For every pose, `body_look` reads the median colour of twelve strips along the upper arms, forearms, shorts, thighs, shins and feet, and of the head, beside the jersey colour the tracker already had. Skin, sleeves, tights, socks and shoes are what differ between teammates.

Two looks are compared region by region, in units of how much the same player's reading varies between two sightings a second apart. Lightness varies three to five times as much as hue (it moves with the light and the body's angle), so it counts for less.

Measured on 120 labelled broadcast clips, by cutting each long track in two with a gap and matching the later halves to the earlier ones (about nine candidates):

| colour used | right player first |
|---|---|
| jersey | 32% |
| arms | 52% |
| legs | 58% |
| feet | 44% |
| head | 26% |
| everything | 70% |

Jersey colour cannot separate teammates. With everything, a teammate is still mistaken for the player about a third of the time at a threshold that accepts three quarters of true pairs, so colour cannot name a player on its own. It can choose between the few players who were out of sight: when two teammates are lost together it pairs them correctly 95% of the time, three 89%, four 86%.

## splitting a track that changed player

- **Uniform.** The uniform worn is read from the jersey and both shorts legs, which must all agree. A track that goes from one team's uniform to the other's for 0.4 s or more (0.25 s at the start or end of the track) is cut there. A shorter change in the middle is another player passing in front.
- **Floor position.** With a calibrated court, a track whose floor position jumps 8 ft further than 25 ft/s allows is cut.

On the 120 clips this cuts 162 tracks by uniform and 106 by floor jump, of 1,971. Of eight uniform cuts looked at, six were real changes of player. A wrong cut is usually undone by the join below, since the two parts are in the same place at the same time.

A change between teammates who cross is not found unless the floor position jumps.

## finding a lost player again

A later fragment takes an earlier fragment's number when all of these hold:

- they never share a frame;
- they wear the same uniform, where the uniform is known;
- with a calibrated court, the player could have run from where the first ended to where the second starts;
- the cost, which combines how alike they look and how far the player moved against the usual 4 ft plus 8 ft/s, is under a limit;
- no other candidate is within a margin of that cost. If two lost teammates fit about equally well, the fragment keeps its own number: a duplicate label is a smaller error than a wrong name.

Tested by hiding one or three tracks for a while on each clip, giving the later part a new number, and running the repair:

| hidden for | given the old number back | given someone else's | left as a new number |
|---|---|---|---|
| 1 s | 44–52% | 2–5% | 47–51% |
| 2 s | 40–47% | 3–5% | 51–55% |
| 4 s | 24–36% | 4–7% | 60–72% |

The ranges cover one or three players hidden, with and without court calibration. The truth in this test is the tracker's own tracks, which are not all one player: of six "someone else's" cases looked at, three were correct joins to the right player after the original track had switched. The true rate of wrong joins is nearer half the figure shown.

Over the 120 clips the repair cuts 208 tracks and joins 202 fragments, so the number of labels on screen stays about the same; what changes is that fewer labels cover two players.

The report records the counts as `diagnostics.tracks_split` and `diagnostics.tracks_rejoined`. `BALLFORM_REID=0` turns the repair off for comparison.

## what was tried and does not work

- **Jersey numbers.** They are readable by eye at 1080p in many frames, but Tesseract reads them as noise (a clear 25 came back as 4, 5, 1 and 7). Reading them needs a scene-text model, which the app does not have. Numbers would settle both the teammate switches and the ambiguous joins.
- **A sudden change of look inside a track.** The largest changes within one uniform are mostly the same player turning, passing through shadow or being covered by someone else.
- **Lightness of the jersey alone.** A white jersey reads anywhere from white to mid-grey, so one reading cannot tell a white uniform from a dark one. Requiring jersey and shorts to agree is what made uniform cuts usable.

## limits

- Checked on NBA broadcasts at 1080p only, on clips of 5 to 15 s. A loss longer than about four seconds, pickup games without uniforms and low-resolution footage are untested.
- Fewer than half of lost players are found again. The rest keep a new number.
- A player found again after a camera cut is not matched: identities reset there.
