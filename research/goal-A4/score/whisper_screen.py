"""Apply the two-seed whispered-delivery stop and advancement rules to published measurements."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from qualification import collect


def decision(receipts, primary):
    source = primary.read_bytes()
    sleepy = json.loads(source)
    assert sleepy["concept"] == "Sleepy" and sleepy["screen"]["training_seeds"] == [1, 2, 3]
    assert set(sleepy["effect_vs_off_noise"]) == {"1", "2", "3"}
    assert all({"early", "half", "constant"} <= set(sleepy["effect_vs_off_noise"][str(i)]) for i in (1, 2))
    assert "early" in sleepy["effect_vs_off_noise"]["3"]
    primary_inside = all(row["inside_observed_variation"] is True and row["common_inside_observed_variation"] is True
                         for cohort in sleepy["effect_vs_off_noise"].values() for row in cohort.values())
    runs = [collect(receipts, "whispered", seed) for seed in (1, 2)]
    checks = {}
    for run in runs:
        noise = run["off_variation"]["metrics"]["whisper"]["mean_absolute"]
        checks[run["training_seed"]] = {}
        for arm in ("early", "half", "constant"):
            common = run["common_case_noise_comparisons"][arm]
            effect = run["arms"][arm]["effect"]
            inside = (abs(common["effect_mean"]) <= common["mean_absolute_off_variation"]
                      if common["common_cases"] else None)
            checks[run["training_seed"]][arm] = {
                **common, "same_case_inside": inside, "all_eligible_effect": effect,
                "all_eligible_off_variation": noise,
                "all_eligible_inside": abs(effect) <= noise if effect is not None and noise is not None else None,
            }
    whispered_inside = all(row["same_case_inside"] is True and row["all_eligible_inside"] is True
                           for seed in checks.values() for row in seed.values())
    candidates = []
    bounds = {}
    for arm in ("half", "constant"):
        rows = [run["arms"][arm] for run in runs]
        gains = [row["gain_vs_default"] for row in rows]
        complete = all(g is not None for g in gains)
        minimum = max(0.01, -min(gains)) if complete else None
        maximum = 2 * mean(gains) if complete else None
        intact = all(row["intact_on_default_passes"] and not row["speaker_line_misses"] for row in rows)
        if complete and minimum <= maximum and intact:
            candidates.append(arm)
        bounds[arm] = {"paired_gains": gains, "smallest_compatible_margin": minimum,
                       "largest_compatible_margin": maximum, "passes_fixed_clip_gates": intact}
    no_effect = primary_inside and whispered_inside
    return {"concept":"Whispered", "training_seeds":[1, 2], "sd_base":None, "minimum_margin":0.01,
            "source_receipt_sha256":{k:v for run in runs for k,v in run["sources"].items()},
            "primary_screen_sha256":hashlib.sha256(source).hexdigest(), "sleepy_all_inside_own_noise":primary_inside,
            "whispered_all_inside_own_noise":whispered_inside, "per_seed_effect_vs_off_noise":checks,
            "factor_margin_bounds":bounds, "candidate_could_reach_half_margin":candidates,
            "global_no_effect_stop":no_effect, "needs_third_seed":bool(candidates) and not no_effect,
            "policy":"Each concept uses its own OFF variation. Stop for no effect when each measured ON arm and shifted baseline lies inside that variation across the completed screens. Candidate gains against shifted are separate. The first two gains can pass the effect screen only if a margin exists between max(0.01, -minimum gain) and twice their mean. A third whispered baseline supplies the actual whispered sample SD when advancement is undecided."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", required=True, type=Path)
    parser.add_argument("--primary", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(decision(args.receipts, args.primary), indent=2, sort_keys=True, allow_nan=False))
