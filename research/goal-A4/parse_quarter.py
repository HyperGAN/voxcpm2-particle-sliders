"""Reconstruct a current training quarter and its four finished-speech integrity observations."""
import argparse
import json
from pathlib import Path

from quarter_gate import assess
from run_arm import record
from score.acoustics import audio, features, wer, words
from train import CAPS, QUARTERS, checked, read


def reconstruct(origin, lineage, step, render, observer):
    import torch

    initial = read(origin / "result.json")
    config = read(origin / "config.json")
    assert config["options"]["steps"] == 64 and config["options"]["ema_decay"] is None
    checked(initial["teacher_cache"])
    checked(initial["initialization"])
    identity = read(lineage / "identity.json")
    assert identity == {"origin_result": record(origin / "result.json"), "config_record": record(origin / "config.json")}
    previous = initial["full"]
    updates = []
    for count in range(initial["completed_steps"] + 1, step + 1):
        prefix = f"step-{count:04}"
        claim = read(lineage / (prefix + ".claim.json"))
        state = read(lineage / (prefix + ".sealed.json"))
        assert claim["parent_full"] == state["parent_full"] == previous
        assert claim["step"] == state["completed_steps"] == count
        full_path = checked(state["full"])
        assert full_path.parent == Path(claim["attempt"])
        previous = state["full"]
        updates.append({"update": count, "full_sha256": previous["sha256"]})
    full = torch.load(full_path, map_location="cpu", weights_only=True)
    raw = torch.load(checked(state["raw"]), map_location="cpu", weights_only=True)
    game = full["payload"]["game"]
    assert full["manifest"]["config"] == config and full["payload"]["ema"]["decay"] is None
    assert game["completed_steps"] == raw["origin"]["completed_steps"] == step
    assert raw["origin"]["cohort"] == config["cohort"] and raw["selection"] == "raw"
    assert list(game["network"]) == list(raw["network"])
    for name, tensor in game["network"].items():
        assert tensor.dtype == raw["network"][name].dtype and tensor.equal(raw["network"][name])
    training = full_path.parent
    train_result = read(training / "result.json")
    assert train_result["full"] == previous and train_result["raw"] == state["raw"]
    gate = assess(lineage, step, render, observer)
    assert gate == read(lineage / f"quarter-{step:04}.json")
    runs = {}
    for label, path in (("train", training), ("render", render)):
        plan = read(path / "service-plan.json")
        assert plan["limits"] == CAPS
        for source in plan["sources"]:
            checked(source)
        guard = read(path / "guard-terminal.json")
        assert guard["reaped"] and guard["returncode"] == 0 and not guard["resource_failure"]
        assert guard["peak_own_GPU_MiB"] <= 1024 * CAPS["own_nvml_GiB"]
        assert guard["peak_own_RSS_GiB"] <= CAPS["own_rss_GiB"]
        runs[label] = dict(plan=record(path / "service-plan.json"), guard=guard,
                           admission=read(path / "admitted.json"), worker_sha256=record(plan["worker"])["sha256"])
    assert 0 < train_result["peak_allocated_bytes"] <= CAPS["allocator_GiB"] * 2**30
    runs["asr"] = read(observer / "executions/whisper/guardian.json")
    outputs = {}
    transcripts = {row["id"]:row for row in read(observer / "verdicts/result.json")["observations"]}
    for row in read(render / "controls.json")["outputs"]:
        name = row["case_id"] + "-" + row["arm"]
        native = read(checked(row["native"]))
        gains = native["effective_patch_strengths"]
        schedule = [0.75]*6 + [0.80]*6 + [0.70]*6 + [0.75] if row["arm"] == "early" else [0.]
        assert gains == [schedule[min(i, len(schedule)-1)] for i in range(row["generated_patches"])]
        verdict = gate["observations"][name]
        observation = transcripts.get(name, {})
        transcript = observation.get("transcript")
        acoustic = features(audio(checked(row["output"]))) if verdict == "pass" else {}
        outputs[name] = dict(wav_sha256=row["output"]["sha256"], sidecar_sha256=row["native"]["sha256"],
                             samples=row["samples"], native_EOS=native["native_EOS"], resolved_gains=gains,
                             verdict=verdict, coverage=observation.get("expected_word_order_fraction"),
                             wer=wer(native["request"]["target_text"],transcript) if transcript is not None else None,
                             observed_word_count=len(words(transcript)) if transcript is not None else None,
                             speaker_cosine=None, pacing_log_active_seconds=acoustic.get("pace"))
        if "-Whispered-seed" in config["cohort"]:
            outputs[name]["whisper_proxy"]=acoustic.get("whisper")
    return dict(cohort=config["cohort"], training_seed=config["options"]["seed"], step=step, rates=train_result["rates"],
                cache_sha256=initial["teacher_cache"]["sha256"], initialization_sha256=initial["initialization"]["sha256"],
                raw_sha256=state["raw"]["sha256"], full_sha256=previous["sha256"], new_updates=step-train_result["start"],
                updates=updates, caps=CAPS, allocated_peak_bytes=train_result["peak_allocated_bytes"], runs=runs,
                outputs=outputs, verdict=gate["verdict"], gate_sha256=record(lineage / f"quarter-{step:04}.json")["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("origin","lineage","render","observer"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--step", required=True, type=int, choices=QUARTERS)
    args = parser.parse_args()
    print(json.dumps(reconstruct(**vars(args)), sort_keys=True, indent=2, allow_nan=False))
