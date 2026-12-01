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


def parse(prod, out=None):
    prod = Path(prod)
    pin = read(prod / PACKAGE)
    current = {"core_commit": pin["commit"], "particlegan": pin["particlegan"]}
    if out is None:
        return current
    archive = Path(out)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(parse(Path(__file__).resolve().parents[2], args.archive), indent=2, sort_keys=True))
