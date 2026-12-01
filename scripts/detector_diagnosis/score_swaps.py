"""Score the counterfactual replays against the dev labels and attribute each lost shot and
lost make/miss call to the swap that restores it.

    PYTHONPATH=. python scripts/detector_diagnosis/score_swaps.py
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

MAIN = Path("/Users/ishaanmehta/Documents/ballform")
OUT = MAIN / "eval" / "staging" / "detector-diagnosis"


def states(variant: str) -> tuple[dict, int]:
    from app import evaluation as EV
    shots = json.loads((OUT / "replays" / f"{variant}.json").read_text())
    by_job = collections.defaultdict(list)
    for label in EV.read_labels(MAIN / "eval" / "labels.csv"):
        by_job[label.job_id].append(label)
    clips = [EV.ClipResult(job, EV.match_shots(labels, shots[job], .75)) for job, labels in by_job.items() if job in shots]
    rows = EV.shot_rows(clips)
    labeled, false_shots, _ = EV._index({"shots": rows})
    return ({key: {**EV._shot_state(row), "pred": row["outcome"].split(" / ")[1],
                   "pred_type": row["shot_type"].split(" / ")[1]} for key, row in labeled.items()},
            sum(len(v) for v in false_shots.values()))


def main() -> None:
    variants = sorted(p.stem for p in (OUT / "replays").glob("*.json"))
    table = {v: states(v) for v in variants}
    base, new = table["B"][0], table["N"][0]
    print(f"{'variant':34} found  right  type  false | vs B: found +/-  right(found in both) +/-")
    summary = {}
    for v in variants:
        s, false = table[v]
        pairs = [(base[k], s[k]) for k in base if k in s]
        both = [(a, b) for a, b in pairs if a["found"] and b["found"] and a["judged"]]
        row = {"found": sum(x["found"] for x in s.values()), "right": sum(x["right"] for x in s.values()),
               "type_right": sum(x["type_right"] for x in s.values()), "false_shots": false,
               "found_gain": sum(not a["found"] and b["found"] for a, b in pairs),
               "found_loss": sum(a["found"] and not b["found"] for a, b in pairs),
               "right_gain": sum(not a["right"] and b["right"] for a, b in both),
               "right_loss": sum(a["right"] and not b["right"] for a, b in both),
               "made_called_missed": sum(x["found"] and x["pred"] == "missed" for k, x in s.items()
                                         if k in base and False) }
        summary[v] = row
        print(f"{v:34} {row['found']:5} {row['right']:6} {row['type_right']:5} {row['false_shots']:6} |"
              f"  +{row['found_gain']} -{row['found_loss']}   +{row['right_gain']} -{row['right_loss']}")
    lost = [k for k in base if base[k]["found"] and not new[k]["found"]]
    wrong = [k for k in base if base[k]["found"] and new[k]["found"] and base[k]["judged"]
             and base[k]["right"] and not new[k]["right"]]
    detail = {"lost": {}, "outcome": {}}
    for name, keys, field in (("lost", lost, "found"), ("outcome", wrong, "right")):
        for k in keys:
            detail[name]["%s@%s" % k[:2]] = {v: bool(table[v][0][k][field]) for v in variants if v[0] == "N" and v != "N"}
    (OUT / "swap_scores.json").write_text(json.dumps({"summary": summary, "detail": detail}, indent=1))
    for name in ("lost", "outcome"):
        print("\n", name, len(detail[name]))
        for v in variants:
            if v[0] == "N" and v != "N":
                print(f"  restored by {v:32} {sum(d[v] for d in detail[name].values())}")


if __name__ == "__main__":
    main()
