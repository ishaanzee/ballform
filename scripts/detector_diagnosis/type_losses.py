import sys, collections
sys.path.insert(0, "scripts/detector_diagnosis")
import score_swaps as S
if __name__ == "__main__":
    variants = sorted(p.stem for p in (S.OUT / "replays").glob("*.json"))
    t = {v: S.states(v)[0] for v in variants}
    B, N = t["B"], t["N"]
    lost = [k for k in B if B[k]["found"] and N[k]["found"] and B[k]["typed"] and B[k]["type_right"] and not N[k]["type_right"]]
    gain = [k for k in B if B[k]["found"] and N[k]["found"] and B[k]["typed"] and not B[k]["type_right"] and N[k]["type_right"]]
    print("type losses among found-in-both", len(lost), "gains", len(gain))
    print(collections.Counter((B[k]["pred_type"], N[k]["pred_type"]) for k in lost).most_common())
    for v in variants:
        if v.startswith("N+"):
            print(f"  {v:36} restores {sum(t[v][k]['type_right'] for k in lost):3}   (breaks {sum(not t[v][k]['type_right'] for k in gain)} of the gains)")
    singles = ["roles", "players", "balls", "bibev", "rims"]
    c = collections.Counter(tuple(s for s in singles if t["N+" + s][k]["type_right"]) for k in lost)
    print(c.most_common())
    ex = collections.defaultdict(list)
    for k in lost:
        ex[tuple(s for s in singles if t["N+" + s][k]["type_right"])].append("%s@%s %s->%s" % (k[0], k[1], B[k]["pred_type"], N[k]["pred_type"]))
    for s, v in ex.items():
        print(s, v[:4])
