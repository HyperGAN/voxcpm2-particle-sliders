"""Summarize paired current speech development arms from immutable native and observer results."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from analyze import CALIBRATION_SHA, read


ARMS = ("second-off", "zero", "half", "early", "constant")


def average(values):
    return mean(values) if values else None


def cohort(render, scored):
    controls = read(render / "controls.json")
    assert controls["phase"] == "development" and controls["quarter"] == 64
    name = controls["cohort"]
    if "-Sleepy-seed" in name:
        effect = "pacing"
    elif "-Whispered-seed" in name:
        effect = "whisper"
    else:
        raise ValueError("unknown registered speech concept")
    closure = read(render / "guard-terminal.json")
    assert closure["reaped"] and closure["returncode"] == 0 and not closure["resource_failure"]
    data = read(scored)
    assert data["calibration_source_sha256"] == CALIBRATION_SHA
    speaker_line = data["calibration"]["threshold"]
    cases = {row["case_id"] for row in controls["outputs"]}
    assert len(cases) == 16
    seen = {row["arm"] for row in controls["outputs"]}
    required = {"off","second-off","zero","early"} if controls["training_seed"]==3 else {"off",*ARMS}
    assert required <= seen <= {"off",*ARMS}
    arms = [arm for arm in ARMS if arm in seen]
    wanted = {(case, arm) for case in cases for arm in seen}
    assert len(controls["outputs"]) == len(wanted) and {(r["case_id"],r["arm"]) for r in controls["outputs"]} == wanted
    rows = data["rows"]
    compare = data["comparisons"]
    for actual in controls["outputs"]:
        key = actual["case_id"] + "-" + actual["arm"]
        assert rows[key]["sha256"] == actual["output"]["sha256"] and actual["source_RAW"] == controls["raw"]
        assert rows[key]["render_seed"] == actual["seed"] == (1431 if actual["arm"] == "second-off" else 431)
    baseline = compare["development-early"]
    eligible = sorted(case for case in cases if rows[case+"-off"]["integrity"] == "pass")
    effect_set = [case for case in eligible if all(compare["development-"+arm][case][effect] is not None
                                                   for arm in arms if arm!="second-off")]
    stats = {}
    for arm in arms:
        results = compare["development-"+arm]
        same = [case for case in eligible if baseline[case][effect] is not None and results[case][effect] is not None]
        effects = [results[case][effect] for case in eligible if results[case][effect] is not None]
        failures = [case for case in eligible if rows[case+"-"+arm]["integrity"] != "pass"]
        missed_default = [case for case in failures if rows[case+"-early"]["integrity"] == "pass"]
        wer_pairs = [(rows[case+"-"+arm]["wer"],rows[case+"-early"]["wer"]) for case in eligible]
        sv_pairs = [(results[case]["speaker_cosine"],baseline[case]["speaker_cosine"]) for case in eligible]
        wer_changes = [a-b for a,b in wer_pairs if a is not None and b is not None]
        sv_changes = [a-b for a,b in sv_pairs if a is not None and b is not None]
        cosine = [a for a,_ in sv_pairs if a is not None]
        floor_misses = [case for case in eligible if results[case]["speaker_cosine"] is None or results[case]["speaker_cosine"] < speaker_line]
        wer_ok = bool(eligible) and len(wer_changes)==len(eligible) and mean(wer_changes)<=0.02
        sv_ok = bool(eligible) and len(sv_changes)==len(eligible) and mean(sv_changes)>=-0.02 and not floor_misses
        stats[arm] = dict(eligible=len(eligible), equal_words_cases=len(effects), effect=average(effects),
                          mean_absolute_effect=average([abs(x) for x in effects]), effect_on_common_cases=average(
                              [results[c][effect] for c in effect_set]) if arm != "second-off" else None,
                          paired_cases_vs_default=same, gain_vs_default=average([results[c][effect]-baseline[c][effect] for c in same]),
                          same_set_wer_delta=average(wer_changes), mean_wer=average([a for a,_ in wer_pairs if a is not None]),
                          min_cosine=min(cosine,default=None), mean_cosine=average(cosine), same_set_cosine_delta=average(sv_changes),
                          wer_complete=bool(eligible) and len(wer_changes)==len(eligible),
                          cosine_complete=bool(eligible) and len(sv_changes)==len(eligible),
                          integrity_misses=failures, newly_missed_default=missed_default, speaker_line_misses=floor_misses,
                          intact_on_default_passes=bool(eligible) and not missed_default, wer_ok=wer_ok, speaker_ok=sv_ok,
                          pcm_exact=sum(results[c]["pcm_exact"] for c in eligible),
                          pcm_exact_all_cases=sum(results[c]["pcm_exact"] for c in cases))
    strength_arms = ("zero","half","early")
    strength_cases = ([case for case in eligible if all(compare["development-"+arm][case][effect] is not None for arm in strength_arms)]
                      if all(arm in stats for arm in strength_arms) else [])
    strength = [mean(compare["development-"+arm][case][effect] for case in strength_cases) for arm in strength_arms] if strength_cases else []
    return dict(cohort=name, effect_metric=effect, training_seed=controls["training_seed"], raw_sha256=controls["raw"]["sha256"],
                off_excluded=sorted(cases-set(eligible)), all_arm_common_cases=effect_set,
                strength_common_cases=strength_cases, strength_means=strength,
                shifted_monotone=(strength[0]<=strength[1]<=strength[2]) if strength_cases else None, arms=stats)


def aggregate(runs):
    assert len({r["effect_metric"] for r in runs}) == 1
    assert len({r["training_seed"] for r in runs}) == len(runs)
    assert len({r["raw_sha256"] for r in runs}) == len(runs)
    full = {r["training_seed"] for r in runs} == {1,2,3}
    baselines = [r["arms"]["early"]["effect"] for r in runs]
    sd = stdev(baselines) if full and all(x is not None for x in baselines) else None
    threshold = max(0.01,sd) if sd is not None else None
    result = dict(effect_metric=runs[0]["effect_metric"], training_seeds=[r["training_seed"] for r in runs], baseline_means=baselines, sd_base=sd,
                  adoption_margin=threshold, shifted_monotone_seeds=sum(r["shifted_monotone"] is True for r in runs), factors={})
    for arm in ("half","constant"):
        measured = [run for run in runs if arm in run["arms"]]
        per_seed = [run["arms"][arm] for run in measured]
        gains = [s["gain_vs_default"] for s in per_seed]
        wer_change = average([s["same_set_wer_delta"] for s in per_seed]) if per_seed and all(s["wer_complete"] for s in per_seed) else None
        cosine_change = average([s["same_set_cosine_delta"] for s in per_seed]) if per_seed and all(s["cosine_complete"] for s in per_seed) else None
        preserves = (all(s["intact_on_default_passes"] and not s["speaker_line_misses"] for s in per_seed)
                     and wer_change is not None and wer_change<=0.02 and cosine_change is not None and cosine_change>=-0.02)
        comparable = all(x is not None for x in gains)
        half_screen = None
        if threshold is not None:
            first_two = [s["gain_vs_default"] for s,r in zip(per_seed,measured) if r["training_seed"] in (1,2)]
            if all(x is not None for x in first_two):
                half_screen = mean(first_two)>=threshold/2 and min(first_two)>=-threshold
        result["factors"][arm] = dict(measured_seeds=[run["training_seed"] for run in measured],
            per_seed_gain=gains,mean_gain=mean(gains) if gains and comparable else None,
            strictly_better_seeds=sum(x is not None and x>0 for x in gains), preserves=preserves,
            mean_wer_change_vs_default=wer_change, mean_speaker_change_vs_default=cosine_change,
            two_seed_effect_screen=half_screen,
            clears_three_seed_effect_and_preservation=(preserves and mean(gains)>=threshold and sum(x>0 for x in gains)>=2)
                if len(measured)==3 and full and threshold is not None and comparable else None)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", nargs=2, action="append", type=Path, required=True, metavar=("RENDER","SCORED"))
    args = p.parse_args()
    observations = sorted((cohort(*pair) for pair in args.cohort),key=lambda r:r["training_seed"])
    print(json.dumps({"cohorts":observations,"combined":aggregate(observations)},sort_keys=True,indent=2,allow_nan=False))
