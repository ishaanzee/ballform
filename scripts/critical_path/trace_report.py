"""What the frame loop waits on, from a trace_job.py trace.

    python scripts/critical_path/trace_report.py trace.json [...]
"""
import json, sys, statistics
from collections import defaultdict


def report(path):
    data = json.load(open(path))
    at = defaultdict(dict)                       # frame -> name -> time
    for t, name, frame, _thread in data["events"]:
        if frame is not None:
            at[frame][name] = t
    frames = sorted(f for f in at if "collect.leave" in at[f])
    steady = frames[5:-3]
    nxt = dict(zip(frames, frames[1:]))
    ms = lambda values: round(1e3 * sum(values) / max(1, len(steady)), 2)       # per analyzed frame
    med = lambda values: round(1e3 * statistics.median(values), 1) if values else None

    def span(a, b, when=lambda f: True, other=False):
        out = []
        for f in steady:
            g = nxt.get(f) if other else f
            if g is not None and a in at[f] and b in at[g] and when(f):
                out.append(at[g][b] - at[f][a])
        return out

    period = span("collect.leave", "collect.leave", other=True)
    print(path)
    print(f"  frames {len(frames)}  frame_processing {data['frame_processing']} s  period/frame mean {ms(period)} median {med(period)} ms")
    print("  frame-loop thread, ms per frame (mean over all frames):")
    rows = [("wait for pose (collect.enter -> pose_ready)", span("collect.enter", "finish.pose_ready")),
            ("wait for side crop (pose_ready -> side_ready)", span("finish.pose_ready", "finish.side_ready")),
            ("rest of collect, no side crop", [at[f]["collect.leave"] - at[f]["finish.pose_ready"] for f in steady if "finish.side_ready" not in at[f]]),
            ("rest of collect, after side crop", span("finish.side_ready", "collect.leave")),
            ("wait for next frame (collect.leave -> frame.got)", span("collect.leave", "frame.got", other=True)),
            ("start (frame.got -> start.done)", span("frame.got", "start.done")),
            ("record: appearance", span("record.enter", "record.appearance_done")),
            ("record: tracking + net flow", span("record.appearance_done", "record.leave"))]
    for label, values in rows:
        print(f"    {label:52s} {ms(values):6.2f}   (n {len(values)}, median {med(values)})")
    print("  workers:")
    for label, values in [("detector run", span("detect.start", "detect.done")),
                          ("pose queued (submit -> start)", span("pose.submit", "pose.start")),
                          ("pose run", span("pose.start", "pose.done")),
                          ("side crop queued (submit -> start)", span("side.submit", "side.start")),
                          ("side crop run", span("side.start", "side.done")),
                          ("pose done before collect.enter by", [at[f]["collect.enter"] - at[f]["pose.done"] for f in steady if "pose.done" in at[f]])]:
        print(f"    {label:52s} median {med(values)} ms  mean/frame {ms(values)}  n {len(values)}")
    posed = [f for f in steady if "pose.start" in at[f]]
    idle = [at[b]["pose.start"] - at[a]["pose.done"] for a, b in zip(posed, posed[1:])]
    starved = [at[b]["pose.start"] - at[a]["pose.done"] for a, b in zip(posed, posed[1:]) if at[b]["pose.submit"] > at[a]["pose.done"]]
    print(f"    pose engine idle between frames: mean/frame {ms(idle)} ms; idle while the next frame was not yet detected in {len(starved)} of {len(idle)} gaps")
    detected = [f for f in steady if "detect.start" in at[f]]
    gaps = [at[b]["detect.start"] - at[a]["detect.done"] for a, b in zip(detected, detected[1:])]
    print(f"    detector idle between frames: mean/frame {ms(gaps)} ms, median {med(gaps)}")
    early = [f for f in steady if nxt.get(f) in at and "pose.start" in at[nxt[f]] and "record.leave" in at[f]]
    before = sum(at[nxt[f]]["pose.start"] < at[f]["record.leave"] for f in early)
    before_collect = sum(at[nxt[f]]["pose.start"] < at[f]["collect.leave"] for f in early)
    done_before = sum("pose.done" in at[nxt[f]] and at[nxt[f]]["pose.done"] < at[f]["record.leave"] for f in early)
    print(f"  next frame's pose started before this frame's record() ended: {before} of {len(early)}; before its collect() ended: {before_collect}; finished before record() ended: {done_before}")
    depth = [sum(1 for g in frames if g > f and at[g].get("detect.done", 9e9) < at[f]["collect.enter"]) for f in steady]
    posed_ahead = [sum(1 for g in frames if g > f and at[g].get("pose.done", 9e9) < at[f]["collect.enter"]) for f in steady]
    print(f"  at collect.enter: later frames already detected mean {statistics.mean(depth):.2f}, already posed mean {statistics.mean(posed_ahead):.2f}")
    side = [f for f in steady if "finish.side_ready" in at[f]]
    plain = [f for f in steady if "finish.side_ready" not in at[f]]
    for label, group in (("side-crop frames", side), ("other frames", plain)):
        values = [at[f]["collect.leave"] - at[p]["collect.leave"] for p, f in zip(frames, frames[1:]) if f in group and p in at]
        print(f"  period of {label}: n {len(values)} median {med(values)} mean {round(1e3 * statistics.mean(values), 1) if values else None} ms")


def main():
    for path in sys.argv[1:]:
        report(path)


if __name__ == "__main__":
    main()
