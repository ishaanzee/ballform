"""Attribute what a retrained detector changed on the dev set to the piece of the observations that
changed it, from the counterfactual replays of replay_swaps.py (no inference).

    DIAGNOSIS_OUT=<folder> PYTHONPATH=. python scripts/detector_diagnosis/attribute_arm.py

For each lost shot, new false shot, lost make/miss call and lost type call, the single pieces of the
shipped run that undo it when swapped into the retrained run (N+piece); for each gained shot and each
removed false shot, the single pieces of the retrained run that produce it in the shipped run (B+piece).
Writes <folder>/attribution.json and prints the tables.
"""
from __future__ import annotations

import collections
import json
import os
from pathlib import Path

MAIN = Path("/Users/ishaanmehta/Documents/ballform")
OUT = Path(os.environ.get("DIAGNOSIS_OUT", MAIN / "eval" / "staging" / "detector-diagnosis"))
SINGLES = ["balls", "bibev", "roles", "players", "rims"]
TOLERANCE = .75


def load(variant: str):
    from app import evaluation as EV
    shots = json.loads((OUT / "replays" / f"{variant}.json").read_text())
    by_job = collections.defaultdict(list)
    for label in EV.read_labels(MAIN / "eval" / "labels.csv"):
        by_job[label.job_id].append(label)
    clips = [EV.ClipResult(job, EV.match_shots(labels, shots[job], TOLERANCE)) for job, labels in by_job.items()
             if job in shots and not isinstance(shots[job], str)]
    rows = EV.shot_rows(clips)
    labeled, false_shots, _ = EV._index({"shots": rows})
    states = {key: {**EV._shot_state(row), "pred": row["outcome"].split(" / ")[1], "label": row["outcome"].split(" / ")[0],
                    "pred_type": row["shot_type"].split(" / ")[1], "label_type": row["shot_type"].split(" / ")[0],
                    "release": row["predicted_release_s"]} for key, row in labeled.items()}
    return states, false_shots, shots


def unpaired(mine: list[float], other: list[float]) -> list[float]:
    """My false shots with no partner among the other arm's (one to one, closest first)."""
    pairs = sorted((abs(a - b), i, j) for i, a in enumerate(mine) for j, b in enumerate(other) if abs(a - b) <= TOLERANCE)
    used_i, used_j = set(), set()
    for _, i, j in pairs:
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
    return [a for i, a in enumerate(mine) if i not in used_i]


def shot_at(shots: dict, job: str, release: float) -> dict:
    return min(shots[job], key=lambda s: abs(s["release_s"] - release))


def describe(shot: dict) -> dict:
    return {"release_s": shot["release_s"], "outcome": shot.get("outcome"), "type": shot.get("shot_type"),
            "path": (shot.get("attempt") or {}).get("path", "arc"), "evidence": shot.get("evidence", [])[:6]}


def table(name: str, items: dict[str, dict], extra: list[str]) -> None:
    print(f"\n== {name}: {len(items)}")
    combos = collections.Counter(tuple(k for k in SINGLES if d["by"].get(k)) for d in items.values())
    examples = collections.defaultdict(list)
    for key, d in items.items():
        examples[tuple(k for k in SINGLES if d["by"].get(k))].append(key)
    for combo, count in combos.most_common():
        print(f"  {count:3}  {' or '.join(combo) if combo else 'no single piece'}   e.g. {', '.join(examples[combo][:4])}")
    for k in SINGLES + extra:
        print(f"     undone by {k:28} {sum(bool(d['by'].get(k)) for d in items.values())}")


def main() -> None:
    have = {p.stem for p in (OUT / "replays").glob("*.json")}
    data = {v: load(v) for v in sorted(have)}
    B, Bfalse, Bshots = data["B"]
    N, Nfalse, Nshots = data["N"]
    n_variants = [v for v in have if v.startswith("N+")]
    b_variants = [v for v in have if v.startswith("B+")]
    print(f"{'variant':40} found right(all) type false")
    for v in sorted(have):
        s, f, _ = data[v]
        print(f"{v:40} {sum(x['found'] for x in s.values()):5} {sum(x['right'] for x in s.values()):6} "
              f"{sum(x['type_right'] for x in s.values()):5} {sum(len(x) for x in f.values()):5}")
    name = lambda k: f"{k[0]}@{k[1]}"
    out = {}

    def by(variants, base, test):
        return {v[2:]: test(data[v]) for v in variants}

    lost = {name(k): {"label": B[k]["label"], "label_type": B[k]["label_type"],
                      "by": by(n_variants, "N", lambda d, k=k: d[0][k]["found"])}
            for k in B if B[k]["found"] and not N[k]["found"]}
    gained = {name(k): {"label": B[k]["label"], "label_type": B[k]["label_type"],
                        "shot": describe(shot_at(Nshots, k[0], N[k]["release"])),
                        "by": by(b_variants, "B", lambda d, k=k: d[0][k]["found"])}
              for k in B if not B[k]["found"] and N[k]["found"]}
    both = [k for k in B if B[k]["found"] and N[k]["found"]]
    outcome = {name(k): {"label": B[k]["label"], "N": N[k]["pred"], "B": B[k]["pred"],
                         "shot": describe(shot_at(Nshots, k[0], N[k]["release"])),
                         "by": by(n_variants, "N", lambda d, k=k: d[0][k]["right"])}
               for k in both if B[k]["judged"] and B[k]["right"] and not N[k]["right"]}
    outcome_gain = {name(k): {"label": B[k]["label"], "by": by(b_variants, "B", lambda d, k=k: d[0][k]["right"])}
                    for k in both if B[k]["judged"] and not B[k]["right"] and N[k]["right"]}
    types = {name(k): {"label": B[k]["label_type"], "N": N[k]["pred_type"], "B": B[k]["pred_type"],
                       "by": by(n_variants, "N", lambda d, k=k: d[0][k]["type_right"])}
             for k in both if B[k]["typed"] and B[k]["type_right"] and not N[k]["type_right"]}
    type_gain = {name(k): {"label": B[k]["label_type"], "N": N[k]["pred_type"], "B": B[k]["pred_type"],
                           "by": by(b_variants, "B", lambda d, k=k: d[0][k]["type_right"])}
                 for k in both if B[k]["typed"] and not B[k]["type_right"] and N[k]["type_right"]}
    new_false, gone_false = {}, {}
    for job in sorted(set(Bfalse) | set(Nfalse)):
        for t in unpaired(Nfalse.get(job, []), Bfalse.get(job, [])):
            # undone by a swap when the swapped run has no false shot within the tolerance of it
            new_false[f"{job}@{t}"] = {"shot": describe(shot_at(Nshots, job, t)), "by": by(
                n_variants, "N", lambda d, job=job, t=t: not any(abs(t - u) <= TOLERANCE for u in d[1].get(job, [])))}
        for t in unpaired(Bfalse.get(job, []), Nfalse.get(job, [])):
            gone_false[f"{job}@{t}"] = {"shot": describe(shot_at(Bshots, job, t)), "by": by(
                b_variants, "B", lambda d, job=job, t=t: not any(abs(t - u) <= TOLERANCE for u in d[1].get(job, [])))}
    n_extra = sorted(v[2:] for v in n_variants if v[2:] not in SINGLES)
    b_extra = sorted(v[2:] for v in b_variants if v[2:] not in SINGLES)
    for title, items, extra in (("shots lost (found by shipped, not by retrained)", lost, n_extra),
                                ("new false shots", new_false, n_extra),
                                ("make/miss calls lost, found in both", outcome, n_extra),
                                ("type calls lost, found in both", types, n_extra),
                                ("shots gained (pieces of the retrained run that find them in the shipped run)", gained, b_extra),
                                ("false shots gone (pieces of the retrained run that remove them)", gone_false, b_extra),
                                ("make/miss calls gained", outcome_gain, b_extra),
                                ("type calls gained", type_gain, b_extra)):
        table(title, items, extra)
        out[title] = items
    print("\nnew false shots by path:", collections.Counter(d["shot"]["path"] for d in new_false.values()).most_common())
    print("false shots gone by path:", collections.Counter(d["shot"]["path"] for d in gone_false.values()).most_common())
    print("lost type calls (label, shipped -> retrained):",
          collections.Counter((d["label"], d["B"], d["N"]) for d in types.values()).most_common())
    print("lost outcome calls (label, retrained):", collections.Counter((d["label"], d["N"]) for d in outcome.values()).most_common())
    (OUT / "attribution.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
