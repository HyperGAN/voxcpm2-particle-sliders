"""Read per-arm native measurements and authenticate the observers used for current development."""
import argparse
import json
from pathlib import Path
import sys

from run_arm import record
from train import checked, read

sys.path.insert(0, str(Path(__file__).with_name("score")))
from development import cohort


def parse(render, whisper, speaker, scored, arm):
    controls=read(render/"controls.json")
    plan=read(render/"service-plan.json")
    summary=cohort(render,scored)
    stats=summary["arms"][arm]
    raw=checked(controls["raw"])
    assert plan["raw"]==controls["raw"] and controls["cohort"]==summary["cohort"]
    data=read(scored)
    asr=read(whisper/"execution.json")
    gate=read(whisper/"development-integrity.json")
    assert gate["raw"]==controls["raw"] and gate["native"]==record(render/"controls.json")
    assert gate["observer"]==record(whisper/"execution.json")
    asr_guard=read(whisper/"executions/whisper/guardian.json")
    assert asr_guard["status"]=="completed" and asr_guard["returncode"]==0 and asr_guard["leases_released_on_guardian_exit"]
    assert asr["source_pins"][asr["worker"]]=="12532170155ed4b4285dbfc04d3e8f2b77089182df711cbb8d6d7fb42af32b51"
    assert checked(asr["qualification"]) and asr["qualification"]["sha256"]=="b0219bd80e5f110c488e626e45cb512fed227bd18a8f70b950d2c47a12a3a2c9"
    speaker_guard=read(speaker/"guard-terminal.json")
    assert speaker_guard["returncode"]==0 and speaker_guard["reaped"] and not speaker_guard["resource_failure"]
    speaker_plan=read(speaker/"service-plan.json")
    weights=record(Path(speaker_plan["model_dir"])/"pytorch_model.bin")
    assert weights["sha256"]=="e906bce2fa42fb497a1d1a9ecf81548adb7e03b12a5644e32d2f42f0d6500fad"
    for source in speaker_plan["sources"]:
        checked(source)
    assert read(whisper/"clips.json")==read(speaker/"clips.json")
    reused=read(whisper/"reuse-whisper.json") if (whisper/"reuse-whisper.json").is_file() else {}
    clips={}
    for row in controls["outputs"]:
        if row["arm"] not in ("off",arm):
            continue
        key=row["case_id"]+"-"+row["arm"]
        output=row["output"];native=row["native"]
        checked(output)
        side=read(checked(native))
        assert side["original_artifact"]==controls["raw"] and side["selection"]=="raw" and side["weight_EMA"] is None
        assert side["case_id"]==row["case_id"] and side["samples"]==row["samples"] and side["seed"]==row["seed"]
        observed=data["rows"][key]
        assert observed["sha256"]==output["sha256"] and observed["effective_strengths"]==side["effective_patch_strengths"]
        first=whisper/("reused-firsts" if key in reused else "verdicts")/(key+"-first.json")
        if first.exists():
            asr_row=read(first)
            assert asr_row["archive"]==output
            if key in reused:
                assert record(first)["sha256"]==reused[key]["first"]["sha256"]
            expected=asr_row["verdict"] if side["native_EOS"] or asr_row["verdict"]=="fail" else "unmeasured"
            assert observed["integrity"]==expected
        else:
            assert row["samples"]>8*48000 and observed["integrity"]=="unmeasured"
        vector=speaker/(output["sha256"]+".json")
        assert read(vector)["audio_sha256"]==output["sha256"]
        clips[key]=dict(wav_sha256=output["sha256"],pcm_sha256=observed["pcm_sha256"],sidecar_sha256=native["sha256"],
                        asr_first_sha256=record(first)["sha256"] if first.exists() else None,
                        embedding_sha256=record(vector)["sha256"],native_EOS=side["native_EOS"],
                        patches=side["generated_patches"],gains=side["effective_patch_strengths"],samples=side["samples"],
                        integrity=observed["integrity"],wer=observed["wer"],word_count=observed["word_count"],
                        coverage=observed["coverage"],pacing=observed["pace"],whisper=observed["whisper"])
    assert len(clips)==32 and len({k.rsplit("-",1)[0] for k in clips if k.endswith("-off") and not k.endswith("-second-off")})==16
    return dict(training_seed=summary["training_seed"],cohort=summary["cohort"],effect_metric=summary["effect_metric"],arm=arm,
                raw_sha256=record(raw)["sha256"],summary=stats,off_excluded=summary["off_excluded"],
                scores_per_case=data["comparisons"]["development-"+arm],clips=clips,calibration=data["calibration"],
                calibration_source_sha256=data["calibration_source_sha256"],scored_sha256=record(scored)["sha256"],
                reused_whisper_firsts=sum(k in reused for k in clips),render_guard=read(render/"guard-terminal.json"),
                confirmed_catastrophic=gate["confirmed_catastrophic"],integrity_gate_sha256=record(whisper/"development-integrity.json")["sha256"],
                whisper_guard={k:asr_guard[k] for k in ("status","returncode","max_RSS_bytes","max_NVML_MiB","leases_released_on_guardian_exit")},
                speaker_guard=speaker_guard,speaker_weights_sha256=weights["sha256"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("render","whisper","speaker","scored"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arm",choices=("second-off","zero","half","early","constant"),required=True)
    print(json.dumps(parse(**vars(parser.parse_args())),sort_keys=True,indent=2,allow_nan=False))
