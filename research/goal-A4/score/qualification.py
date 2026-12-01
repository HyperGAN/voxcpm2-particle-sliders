"""Reconstruct the development strength screen using only the published per-arm native receipts."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from development import ARMS, aggregate
from off_variation import variation


def collect(receipts, concept, seed):
    metric = {"sleepy": "pacing", "whispered": "whisper"}[concept]
    records = {}
    sources = {}
    for arm in ARMS:
        path = receipts / f"native-s2-vox-{concept}-{arm}-s{seed}.json"
        if seed == 3 and arm in ("half", "constant") and not path.exists():
            continue
        content = path.read_bytes()
        record = json.loads(content)
        assert record["kind"] == "native" and record["training_seeds"] == [seed]
        assert record["arm"] == path.stem.removeprefix("native-") and record["exit_code"] == 0
        records[arm] = record
        sources[path.name] = hashlib.sha256(content).hexdigest()
    default = records["early"]
    pairs = {arm: record["metrics"]["case_comparisons"] for arm, record in records.items()}
    cases = sorted(pairs["early"])
    assert len(cases) == 16 and all(sorted(values) == cases for values in pairs.values())
    controls = records["second-off"]
    noise = variation(receipts / ("native-" + controls["arm"] + ".json"))
    measurements = {}
    noise_comparisons = {}
    for arm, record in records.items():
        for field in ("raw_sha256", "full_sha256", "teacher_cache_sha256", "initialization_sha256", "calibration_source_sha256"):
            assert record[field] == default[field]
        assert record["metrics"]["off_integrity_exclusions"] == noise["off_excluded"]
        measures = record["metrics"]["summary"]
        effect_cases = [c for c in cases if pairs[arm][c][metric] is not None]
        assert effect_cases == record["score_cases"]
        observed = [pairs[arm][c][metric] for c in effect_cases]
        assert observed == [y - x for x, y in zip(record["score"]["off"], record["score"]["on"])]
        assert measures["effect"] == (mean(observed) if observed else None)
        comparable = [c for c in effect_cases if pairs["early"][c][metric] is not None]
        assert comparable == measures["paired_cases_vs_default"]
        gains = [pairs[arm][c][metric] - pairs["early"][c][metric] for c in comparable]
        assert measures["gain_vs_default"] == (mean(gains) if gains else None)
        measurements[arm] = measures
        if arm in ("early", "half", "constant"):
            same = [c for c in effect_cases if pairs["second-off"][c][metric] is not None]
            noise_comparisons[arm] = {
                "common_cases": same,
                "effect_mean": mean(pairs[arm][c][metric] for c in same) if same else None,
                "mean_absolute_off_variation": mean(abs(pairs["second-off"][c][metric]) for c in same) if same else None,
            }
    strengths = ("zero", "half", "early")
    same = ([c for c in cases if all(pairs[arm][c][metric] is not None for arm in strengths)]
            if "half" in records else [])
    means = [mean(pairs[arm][c][metric] for c in same) for arm in strengths] if same else []
    return {
        "training_seed": seed, "raw_sha256": default["raw_sha256"], "effect_metric": metric,
        "strength_common_cases": same, "strength_means": means,
        "shifted_monotone": means[0] <= means[1] <= means[2] if means else None,
        "arms": measurements, "off_variation": noise, "common_case_noise_comparisons": noise_comparisons,
        "sources": sources, "full_sha256": default["full_sha256"], "teacher_cache_sha256": default["teacher_cache_sha256"],
        "initialization_sha256": default["initialization_sha256"], "speaker_line": default["calibration"]["threshold"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--concept", choices=("sleepy", "whispered"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if args.seeds not in ([1], [1, 2], [1, 2, 3]):
        parser.error("supply the consecutive training seeds beginning at 1")
    cohorts = [collect(args.receipts, args.concept, seed) for seed in args.seeds]
    assert len({r["teacher_cache_sha256"] for r in cohorts}) == 1
    assert len({r["initialization_sha256"] for r in cohorts}) == len(cohorts)
    print(json.dumps({"combined": aggregate(cohorts), "cohorts": cohorts}, sort_keys=True, indent=2, allow_nan=False))
