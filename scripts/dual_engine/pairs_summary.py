"""Summarize job_pairs.py output: per job and arm, times per round, ratio to base (geometric mean), shots."""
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
        print(job, "frames", next(r["frames"] for r in rows if r["job"] == job), "train procs", sorted({r["train_procs"] for r in rows if r["job"] == job}))
        for arm in arms:
            mine = [by[(job, rnd)][arm] for (j, rnd) in by if j == job and arm in by[(j, rnd)]]
            base = [by[(job, rnd)]["base"] for (j, rnd) in by if j == job and arm in by[(j, rnd)]]
            g = lambda key: math.exp(sum(math.log(b[key] / m[key]) for b, m in zip(base, mine)) / len(mine))
            loop = [m["frame_loop_s"] for m in mine]
            print(f"  {arm:13s} frame loop s {loop}  wall s {[m['wall_s'] for m in mine]}  speedup loop {g('frame_loop_s'):.2f}x wall {g('wall_s'):.2f}x"
                  f"  ms/frame {1e3 * sum(loop) / len(loop) / mine[0]['frames']:.1f}  waits prefetch {mine[-1]['prefetch_wait_s']:.1f} side {mine[-1]['side_wait_s']:.1f} appearance {mine[-1]['loop_thread']['appearance']:.1f}")
            shots = {json.dumps(m["shots"]) for m in mine}
            same = shots == {json.dumps(b["shots"]) for b in base}
            print(f"                shots {'same as base' if same else 'DIFFER'}: {sorted(shots)}")

if __name__ == "__main__":
    main()
