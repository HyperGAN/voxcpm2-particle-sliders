"""Record confirmed catastrophic native development outputs before candidate continuation."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np

from run_arm import record
from score.acoustics import audio
from train import checked, durable, read


def inspect(lineage, render, whisper):
    controls=read(render/"controls.json")
    native_guard=read(render/"guard-terminal.json")
    plan=read(whisper/"execution.json")
    asr_guard=read(whisper/"executions/whisper/guardian.json")
    current=read(lineage/"step-0064.sealed.json")
    assert controls["phase"]=="development" and controls["quarter"]==64 and controls["raw"]==current["raw"]
    checked(current["raw"])
    assert native_guard["returncode"]==0 and native_guard["reaped"] and not native_guard["resource_failure"]
    assert asr_guard["status"]=="completed" and asr_guard["returncode"]==0 and asr_guard["leases_released_on_guardian_exit"]
    assert plan["source_pins"][plan["worker"]]=="12532170155ed4b4285dbfc04d3e8f2b77089182df711cbb8d6d7fb42af32b51"
    assert plan["qualification"]["sha256"]=="b0219bd80e5f110c488e626e45cb512fed227bd18a8f70b950d2c47a12a3a2c9"
    checked(plan["qualification"])
    observed={r["id"]:r for r in read(whisper/"verdicts/result.json")["observations"]}
    reused=read(whisper/"reuse-whisper.json") if (whisper/"reuse-whisper.json").is_file() else {}
    catastrophic=[]
    off_failures=[]
    unmeasured=[]
    for row in controls["outputs"]:
        key=row["case_id"]+"-"+row["arm"]
        source=checked(row["output"])
        side=read(checked(row["native"]))
        assert side["original_artifact"]==current["raw"] and side["weight_EMA"] is None and side["selection"]=="raw"
        if key in reused:
            first=whisper/"reused-firsts"/(key+"-first.json")
            assert record(first)["sha256"]==reused[key]["first"]["sha256"] and key not in observed
            observation=read(first)
        elif key in observed:
            first=whisper/"verdicts"/(key+"-first.json")
            observation=read(first)
            assert observation==observed[key]
        else:
            assert row["samples"]>8*48000
            unmeasured.append(key)
            continue
        assert observation["archive"]==row["output"]
        if observation["verdict"]=="fail":
            assert observation["silence_exact"] and np.count_nonzero(audio(source))==0
            report=dict(case=key,wav=row["output"],sidecar=row["native"],qualified_first=record(first))
            if row["arm"] in ("half","early","constant"):
                catastrophic.append(report)
            else:
                off_failures.append(report)
        elif observation["verdict"]=="unmeasured" or not side["native_EOS"]:
            unmeasured.append(key)
        else:
            assert observation["verdict"]=="pass" and observation["expected_word_order_fraction"]>=0.80
    return dict(raw=current["raw"],full=current["full"],native=record(render/"controls.json"),observer=record(whisper/"execution.json"),
                confirmed_catastrophic=catastrophic,off_failures=off_failures,unmeasured=unmeasured)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("lineage","render","whisper"):
        p.add_argument("--"+name,required=True,type=Path)
    a=p.parse_args()
    with (a.lineage/"owner.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=inspect(a.lineage,a.render,a.whisper)
        receipt=a.whisper/"development-integrity.json"
        if receipt.exists():
            assert read(receipt)==result
        else:
            durable(a.whisper,receipt.name,result)
        if result["confirmed_catastrophic"] and not (a.lineage/"FAILED.json").is_file():
            durable(a.lineage,"FAILED.json",dict(verdict="fail",development_gate=record(receipt),**result))
    print(json.dumps({"catastrophic":len(result["confirmed_catastrophic"]),"off_failures":len(result["off_failures"]),
                      "unmeasured":len(result["unmeasured"])},sort_keys=True))
    raise SystemExit(65 if result["confirmed_catastrophic"] else 0)
