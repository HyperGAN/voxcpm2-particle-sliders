"""Recover the native RAW64 comparison from replayed PCM, sidecars and ASR firsts."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from run_arm import CONFIRMATION, record
from score.acoustics import audio, features, wer, words

PACKAGE = "backends/voxcpm2-native/src/voxcpm2_native/current_core.json"
TRAIN = "sleepy-native48k-PG0101-dhalf-example256-v2/quarter-0064/train"
PUBLIC = "docs/sleepy-raw64-shifted-six-native-eos.json"


def read(path):
    return json.loads(Path(path).read_text())


def checked(desc):
    if record(desc["path"]) != desc:
        raise ValueError("descriptor changed: " + desc["path"])
    return Path(desc["path"])


def retained(prod, archive):
    prod = Path(prod)
    pin = read(prod / PACKAGE)
    current = {"core_commit": pin["commit"], "particlegan": pin["particlegan"]}
    archive = Path(archive)
    panel = archive / CONFIRMATION
    public = read(prod / PUBLIC)
    expected = public["four_case_confirmation"]
    original = checked(record(panel / "verified-result.json"))
    assert record(original)["sha256"] == expected["comparison_sha256"]
    verified = read(original)
    bank = read(checked(verified["native"]))
    assert record(verified["native"]["path"])["sha256"] == expected["native_firsts_sha256"]
    raw = verified["raw"]
    checked(raw)
    train = read(archive / TRAIN / "service-plan.json")
    training = read(archive / TRAIN / "training-result.json")
    assert training["RAW"] == raw and training["step"] == 64 and training["ema_decay"] is None
    assert public["raw_sha256"] == raw["sha256"] and not verified["stops"]
    cache = train["teacher_cache"]
    checked(cache)
    voice = read(panel / "collection.json")["original_voice"]
    checked(voice)
    rows, profiles, values = {}, {}, {}
    for entry in bank["outputs"]:
        case, arm = entry["case_id"], entry["profile"]
        native = read(checked(entry["native"]))
        assert native["selection"] == "raw" and native["weight_EMA"] is None and native["native_EOS"]
        assert native["original_artifact"] == raw and entry["source_RAW"] == raw
        assert native["case_id"] == case and native["seed"] == expected["cases"][case]["seed"]
        public_row = expected["cases"][case]["outputs"][arm]
        assert entry["output"]["sha256"] == public_row["sha256"]
        applied = native.get("effective_patch_strengths")
        assert applied == public_row["strengths"] and native["request"]["reference_wav_path"] == voice["path"]
        metric = verified["speech"][f"{case}-{arm.lower()}"]
        first = read(checked(metric["receipt"]))
        assert metric["archive"] == first["archive"] == entry["output"] and metric["verdict"] == first["verdict"] == "pass"
        assert metric["transcript"] == first["transcript"]
        wave = checked(entry["output"])
        item = dict(sha256=entry["output"]["sha256"], render_seed=native["seed"], **features(audio(wave)),
                    words=len(words(first["transcript"])), wer=wer(native["request"]["target_text"], first["transcript"]),
                    integrity=first["verdict"], expected_word_order_fraction=first["expected_word_order_fraction"],
                    native_patches=native["generated_patches"], sidecar_sha256=entry["native"]["sha256"])
        rows.setdefault(case, {})[arm] = item
        profiles[arm] = public["arms"][arm]["effective_strengths_last_repeats"] if arm != "OFF" else [0.0]
    assert len(rows) == 4 and len(bank["outputs"]) == 16
    for arm in ["constant", "early", "late"]:
        gains = []
        for case, by_arm in rows.items():
            off, on = by_arm["OFF"], by_arm[arm]
            assert off["words"] == on["words"]
            gain = on["pace"] - off["pace"]
            assert math.isclose(gain, verified["per_case"][case][arm], abs_tol=1e-12)
            gains.append(gain)
        values[arm] = mean(gains)
        assert math.isclose(values[arm], expected["mean_pacing_gains"][arm], abs_tol=1e-12)
    historical_pin = read(archive / "sleepy-native48k-PG0101-lr8-v1/site/voxcpm2_native95/current_core.json")
    (candidate,) = (c for c in train["candidates"] if c["name"] == "d-half")
    return dict(current_product=current, core_commit=historical_pin["commit"], particlegan=historical_pin["particlegan"],
                renderer_product_commit=native["original_product_commit"], raw_sha256=raw["sha256"],
                teacher_cache_sha256=cache["sha256"], reference_sha256=voice["sha256"], training_seed=train["options"]["seed"],
                budget=training["budget"], completed=training["step"], hosts=train["options"]["hosts"],
                rates=candidate["rates"], rank=train["options"]["rank"], patch_profile=profiles, cases=rows, means=values,
                public_evidence_sha256=record(prod / PUBLIC)["sha256"], verified_result_sha256=record(original)["sha256"])


def parse(prod, out=None):
    """Read native artifact identities from the executing cohort, preserving missing scores."""
    prod = Path(prod)
    current = read(prod / PACKAGE)
    pins = {"core_commit": current["commit"], "particlegan": current["particlegan"]}
    if out is None:
        return pins
    out = Path(out)
    if (out / CONFIRMATION).is_dir():
        return retained(prod,out)
    guard = read(out/"guard-terminal.json")
    if guard["returncode"] != 0 or guard["resource_failure"] or not guard["reaped"]:
        raise ValueError("native inner guard did not close successfully")
    plan = read(out/"service-plan.json")
    if (out/"controls.json").is_file():
        raw = read(out/"controls.json")["raw"]
        checked(raw)
        firsts = read(out/"controls.json")["outputs"]
        historical = Path(plan["pythonpath"].split(":")[0])
        pin = read(historical/"voxcpm2_native95/current_core.json")
        train = Path(plan["saved_audit"]["path"]).parent
        training = read(train/"service-plan.json")
        cache = training["teacher_cache"]
        checked(cache)
        clips = []
        for row in firsts:
            sidecar = read(checked(row["native"]))
            checked(row["output"])
            assert sidecar["original_artifact"] == row["source_RAW"] == raw
            assert sidecar["native_EOS"] and sidecar["weight_EMA"] is None and sidecar["selection"]=="raw"
            assert row["seed"] == sidecar["seed"]
            clips.append(dict(case=row["case_id"],arm=row["arm"],render_seed=row["seed"],
                              sha256=row["output"]["sha256"], sidecar_sha256=row["native"]["sha256"],
                              effective_strengths=sidecar.get("effective_patch_strengths"),
                              native_patches=sidecar["generated_patches"],scalar_strength=sidecar["strength"]))
        return dict(core_commit=pin["commit"],particlegan=pin["particlegan"],raw_sha256=raw["sha256"],
                    teacher_cache_sha256=cache["sha256"],training_seeds=[training["options"]["seed"]],
                    gpus=[guard["physical_GPU"]],clip_sha256=[r["sha256"] for r in clips],clips=clips,
                    patch_profile={r["case"]+"-"+r["arm"]:r["effective_strengths"] for r in clips},
                    score={"name":"paired pacing", "per_seed":[],"off":[],"on":[]},
                    metrics={},observer_required=True)
    trial = read(out/"result.json")
    for name in ("full","raw","teacher_cache","initialization"):
        checked(trial[name])
    assert trial["completed_steps"] == 1 and trial["selection"] == "raw" and trial["ema_decay"] is None
    return dict(**pins,raw_sha256=trial["raw"]["sha256"],teacher_cache_sha256=trial["teacher_cache"]["sha256"],
                training_seeds=[read(out/"config.json")["options"]["seed"]],gpus=[guard["physical_GPU"]],
                clip_sha256=[],patch_profile=None,score={"name":"resource feasibility","per_seed":[],"off":[],"on":[]},
                metrics={"completed_updates":trial["completed_steps"],"peak_own_gpu_mib":guard["peak_own_GPU_MiB"]})



def retained_second_seed(archive):
    quarter = archive / "sleepy-native48k-PG0101-dhalf-seed11723-exact-resume-FULL26-v6/quarter-0064"
    gate = read(quarter / "quarter-gate.json")
    train = read(checked(gate["training"]))
    plan = read(quarter / "train/service-plan.json")
    score = read(checked(gate["score"]))
    pair_list = read(checked(score["native_pairs"]))["pairs"]
    checked(gate["RAW"])
    checked(plan["teacher_cache"])
    assert train["RAW"] == gate["RAW"] == score["RAW8"]
    assert train["seed"] == 11723 and train["step"] == 64 and train["budget"] == 256
    assert gate["weights"] == "raw" and gate["ema_decay"] is None
    assert not score["stopped_cases"] and len(pair_list) == len(score["matched_cases"]) == 2
    rows = {}
    for entry, pair in zip(score["matched_cases"], pair_list):
        case = entry["case"]
        assert pair["ON"]["case_id"] == case and pair["ON"]["source_RAW"] == gate["RAW"]
        assert entry["ON"]["observed_asr_word_count"] == entry["OFF"]["observed_asr_word_count"]
        rows[case] = {}
        for arm in ("OFF", "ON"):
            rated = entry[arm]
            assert rated["speech_verdict"] == "pass" and pair[arm]["output"] == rated["audio"]
            side = read(checked(pair[arm]["native"]))
            assert side["native_EOS"] and side["weight_EMA"] is None and side["selection"] == "raw"
            assert side["strength"] == (0 if arm == "OFF" else 1)
            assert side["seed"] == pair["ON"]["seed"]
            measured = features(audio(checked(rated["audio"])))["pace"]
            assert math.isclose(measured, rated["intensity"], abs_tol=1e-12)
            rows[case][arm] = dict(pacing=measured, observed_asr_word_count=rated["observed_asr_word_count"],
                                   wav_sha256=rated["audio"]["sha256"], sidecar_sha256=pair[arm]["native"]["sha256"],
                                   render_seed=side["seed"], strength=side["strength"])
        rows[case]["gain"] = rows[case]["ON"]["pacing"] - rows[case]["OFF"]["pacing"]
        assert math.isclose(rows[case]["gain"], entry["gain"], abs_tol=1e-12)
    delta = mean(c["gain"] for c in rows.values())
    assert math.isclose(delta, score["mean_intended_pacing_gain"], abs_tol=1e-12)
    return dict(training_seed=train["seed"], raw_sha256=gate["RAW"]["sha256"],
                teacher_cache_sha256=plan["teacher_cache"]["sha256"], completed_steps=64, horizon=256,
                strength=1, score=delta, cases=rows, archived_score_sha256=gate["score"]["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--second-seed", action="store_true", help="retained seed 11723 unit-strength two-case gate")
    args = parser.parse_args()
    result = retained_second_seed(args.archive) if args.second_seed else parse(Path(__file__).resolve().parents[2], args.archive)
    print(json.dumps(result, indent=2, sort_keys=True))
