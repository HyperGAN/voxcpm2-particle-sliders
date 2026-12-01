"""Measure between-render-seed variation directly from published current OFF receipts."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean


def summarize(changes):
    values = [change for change in changes if change is not None]
    return {
        "pairs": len(values),
        "signed_mean": mean(values) if values else None,
        "mean_absolute": mean(map(abs, values)) if values else None,
    }


def variation(path):
    content = path.read_bytes()
    record = json.loads(content)
    seed, = record["training_seeds"]
    assert record["kind"] == "native" and record["arm"].endswith(f"-second-off-s{seed}")
    metrics = record["metrics"]
    pairs = metrics["case_comparisons"]
    rows = metrics["observations"]
    assert len(pairs) == 16 and len(rows) == 32
    eligible = [case for case in sorted(pairs) if rows[case + "-off"]["integrity"] == "pass"]
    assert sorted(set(pairs) - set(eligible)) == metrics["off_integrity_exclusions"]
    changes = {key: [] for key in ("pacing", "whisper", "wer", "speaker_cosine", "ordered_coverage")}
    for case in eligible:
        first = rows[case + "-off"]
        second = rows[case + "-second-off"]
        pair = pairs[case]
        for key in ("pacing", "whisper"):
            qualified = second["integrity"] == "pass" and first["word_count"] == second["word_count"]
            expected = second[key] - first[key] if qualified and first[key] is not None and second[key] is not None else None
            assert expected == pair[key]
            changes[key].append(expected)
        changes["wer"].append(pair["wer_delta"])
        cosine = pair["speaker_cosine"]
        changes["speaker_cosine"].append(cosine - 1 if cosine is not None else None)
        coverage = [row["coverage"] for row in (first, second)]
        changes["ordered_coverage"].append(coverage[1] - coverage[0] if None not in coverage else None)
    return {
        "training_seed": seed, "arm": record["arm"], "raw_sha256": record["raw_sha256"],
        "source": path.name, "source_sha256": hashlib.sha256(content).hexdigest(),
        "off_excluded": metrics["off_integrity_exclusions"], "eligible": len(eligible),
        "second_off_integrity_misses": [case for case in eligible if rows[case + "-second-off"]["integrity"] != "pass"],
        "metrics": {key: summarize(values) for key, values in changes.items()},
        "reference": "OFF at render seed 1431 minus OFF at 431. Speaker change is paired WavLM cosine minus self-similarity 1. Both effect metrics require matching word counts and two passing integrity scores. Other metrics use all available observations with passing reference OFF.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([variation(path) for path in args.receipt], indent=2, sort_keys=True, allow_nan=False))
