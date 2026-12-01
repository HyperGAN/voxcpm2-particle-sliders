"""Apply the frozen native speech-integrity observer to a saved current RAW quarter."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np

from run_arm import record
from score.acoustics import audio
from train import CAPS, QUARTERS, checked, durable, read


def verify_training(state, step):
    import torch

    full_path = checked(state["full"])
    raw_path = checked(state["raw"])
    full = torch.load(full_path, map_location="cpu", weights_only=True)
    raw = torch.load(raw_path, map_location="cpu", weights_only=True)
    game = full["payload"]["game"]
    config = full["manifest"]["config"]
    assert full["payload"]["ema"]["decay"] is None and config["options"]["ema_decay"] is None
    assert game["completed_steps"] == raw["origin"]["completed_steps"] == step
    assert raw["selection"] == "raw" and raw["origin"]["cohort"] == config["cohort"]
    assert game["network"].keys() == raw["network"].keys()
    for key, tensor in game["network"].items():
        exported = raw["network"][key]
        assert tensor.dtype == exported.dtype and tensor.equal(exported)
    training = full_path.parent
    terminal = read(training / "guard-terminal.json")
    result = read(training / "result.json")
    plan = read(training / "service-plan.json")
    assert plan["limits"] == CAPS
    assert terminal["returncode"] == 0 and terminal["reaped"] and not terminal["resource_failure"]
    assert terminal["peak_own_GPU_MiB"] <= 1024*CAPS["own_nvml_GiB"] and terminal["peak_own_RSS_GiB"] <= CAPS["own_rss_GiB"]
    assert 0 < result["peak_allocated_bytes"] <= (2**30)*CAPS["allocator_GiB"]
    assert result["raw"] == state["raw"] and result["full"] == state["full"] and result["completed_steps"] == step
    return [record(training/name) for name in ("service-plan.json","guard-terminal.json","result.json")]


def assess(lineage, step, run, observed):
    state=read(lineage/f"step-{step:04}.sealed.json")
    training = verify_training(state, step)
    native=read(run/"controls.json")
    guard=read(run/"guard-terminal.json")
    whisper=read(observed/"execution.json")
    external=observed/"executions/whisper/guardian.json"
    assert guard["returncode"]==0 and guard["reaped"] and not guard["resource_failure"]
    assert read(external)["status"]=="completed"
    assert whisper["qualification"]["sha256"]=="b0219bd80e5f110c488e626e45cb512fed227bd18a8f70b950d2c47a12a3a2c9"
    checked(whisper["qualification"])
    assert whisper["source_pins"][whisper["worker"]]=="12532170155ed4b4285dbfc04d3e8f2b77089182df711cbb8d6d7fb42af32b51"
    assert native["raw"]==state["raw"] and native["phase"]=="check" and native["quarter"]==step
    wanted={(case,arm) for case in ("dev-01-bundled","dev-02-design-a") for arm in ("off","early")}
    assert {(r["case_id"],r["arm"]) for r in native["outputs"]}==wanted and len(native["outputs"])==4
    verdict_data=observed/"verdicts/result.json"
    firsts={r["id"]:r for r in read(verdict_data)["observations"]}
    assert set(firsts)=={r["id"] for r in whisper["fixtures"]}
    evidence=training+[record(path) for path in (run/"guard-terminal.json",run/"controls.json",external,verdict_data,observed/"execution.json")]
    verdicts={}
    catastrophic=[]
    for row in native["outputs"]:
        key=row["case_id"]+"-"+row["arm"]
        source=checked(row["output"])
        side=read(checked(row["native"]))
        assert side["original_artifact"]==state["raw"] and side["seed"]==431 and side["selection"]=="raw" and side["weight_EMA"] is None
        evidence.extend([row["output"],row["native"]])
        if key not in firsts:
            assert row["samples"]>8*48000
            verdicts[key]="unmeasured"
            continue
        path=observed/"verdicts"/(key+"-first.json")
        first=read(path)
        assert first==firsts[key] and first["archive"]==row["output"]
        evidence.append(record(path))
        if first["verdict"]=="fail":
            assert first["silence_exact"] and np.count_nonzero(audio(source))==0
            verdicts[key]="fail"
            if row["arm"]=="early":
                catastrophic.append(key)
        elif first["verdict"]=="pass":
            assert first["expected_word_order_fraction"]>=0.80 and not first["silence_exact"]
            verdicts[key]="pass" if side["native_EOS"] else "unmeasured"
        else:
            assert first["verdict"]=="unmeasured"
            verdicts[key]="unmeasured"
    verdict="fail" if catastrophic else "pass" if all(v=="pass" for v in verdicts.values()) else "unmeasured"
    return dict(verdict=verdict,observations=verdicts,confirmed_catastrophic=catastrophic,
                raw=state["raw"],full=state["full"],controls=record(run/"controls.json"),evidence=evidence)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lineage",required=True,type=Path)
    p.add_argument("--step",required=True,type=int,choices=QUARTERS)
    p.add_argument("--render",required=True,type=Path)
    p.add_argument("--observer",required=True,type=Path)
    a=p.parse_args()
    with (a.lineage/"owner.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gate=assess(a.lineage,a.step,a.render,a.observer)
        name=f"quarter-{a.step:04}.json"
        if gate["verdict"]=="fail" and not (a.lineage/"FAILED.json").is_file():
            durable(a.lineage,"FAILED.json",gate)
        if (a.lineage/name).exists():
            assert read(a.lineage/name)==gate
        else:
            durable(a.lineage,name,gate)
    print(json.dumps({"quarter":a.step,"verdict":gate["verdict"],"observations":gate["observations"]},sort_keys=True))
    return 65 if gate["verdict"]=="fail" else 0


if __name__=="__main__":
    raise SystemExit(main())
