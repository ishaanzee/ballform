"""Summarize job_pairs.py output: per job and arm, ms per frame each round, speedup over base
(geometric mean of the paired rounds), and whether shots and observations.json match base's."""
import sys, json, math, collections


def main():
    rows = []
    for path in sys.argv[1:]:
        rows += [json.loads(l) for l in open(path) if l.startswith("{")]
    by = collections.defaultdict(dict)
    for r in rows:
        by[(r["job"], r["round"])][r["arm"]] = r
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    for job in dict.fromkeys(r["job"] for r in rows):
        mine = [r for r in rows if r["job"] == job]
        print(job, "frames", mine[0]["frames"], "side-crop frames", mine[0].get("side_frames"), "train procs", sorted({r["train_procs"] for r in mine}))
        for arm in arms:
            pairs = [(by[key]["base"], by[key][arm]) for key in by if key[0] == job and arm in by[key] and "base" in by[key]]
            if not pairs:
                continue
            gain = math.exp(sum(math.log(b["frame_loop_s"] / m["frame_loop_s"]) for b, m in pairs) / len(pairs))
            per = [m["ms_per_frame"] for _, m in pairs]
            shots = all(m["shots"] == b["shots"] for b, m in pairs)
            same = all(m["observations"] == b["observations"] for b, m in pairs)
            last = pairs[-1][1]
            print(f"  {arm:16s} ms/frame {per} mean {sum(per) / len(per):5.1f}  {gain:.2f}x  side wait {last['side_wait_s']:.1f} s"
                  f"  ne calls {(last['engines'] or {}).get('neural_engine_calls')}  shots {'same' if shots else 'DIFFER ' + json.dumps(last['shots'])}"
                  f"  observations {'identical' if same else 'differ'}")


if __name__ == "__main__":
    main()
