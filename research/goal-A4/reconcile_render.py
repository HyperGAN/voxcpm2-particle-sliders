"""Reconcile a reaped partial native render without repeating any finished observation."""
import ast
import hashlib
from pathlib import Path

from run_arm import record
from train import checked, read


def functions(path):
    source=path.read_text()
    return {func.name:hashlib.sha256(ast.get_source_segment(source,func).encode()).hexdigest()
            for func in ast.parse(source).body if isinstance(func,ast.FunctionDef) and func.name in ("render","worker")}


def reconciled(old_dir, plan, source_file):
    earlier=read(old_dir/"service-plan.json")
    closed=read(old_dir/"guard-terminal.json")
    assert closed["reaped"] and closed["returncode"]!=0 and closed["resource_failure"]
    for key in ("raw","cohort","phase","step","training_seed","panel","frozen_voices","voices","native_options",
                "official_model_source","limits","python","pythonpath","gpu_uuids","arms"):
        assert earlier[key]==plan[key],key
    old_source=next(s for s in earlier["sources"] if s["path"]==earlier["worker"])
    old_functions=functions(checked(old_source))
    assert set(old_functions)=={"render","worker"} and old_functions==functions(source_file)
    rows={}
    for entry in read(checked(earlier["check_controls"]))["outputs"]:
        rows[entry["case_id"]+"-"+entry["arm"]]=entry
    for result in sorted(old_dir.glob("*.result.json")):
        row=read(result)
        key=row["case_id"]+"-"+row["arm"]
        assert result.name==key+".result.json" and key not in rows
        rows[key]=row
    for key,row in rows.items():
        checked(row["output"])
        side=read(checked(row["native"]))
        assert row["source_RAW"]==side["original_artifact"]==plan["raw"] and side["selection"]=="raw" and side["weight_EMA"] is None
        assert row["samples"]==side["samples"] and row["generated_patches"]==side["generated_patches"]
        assert side["case_id"]==row["case_id"] and side["seed"]==row["seed"]
        assert checked(side["actual_official_model_source"]).is_file() and side["actual_official_model_source"]["sha256"]==plan["official_model_source"]["sha256"]
    unfinished=[]
    for path in sorted(old_dir.glob("*.claim.json")):
        key=path.name.removesuffix(".claim.json")
        if key in rows:
            continue
        claim=read(path)
        assert claim["case"]+"-"+claim["arm"]==key and claim["raw"]==plan["raw"]
        for suffix in (".wav",".wav.native.json",".result.json"):
            if (old_dir/(key+suffix)).exists():
                raise ValueError("partially published first requires manual sample reconciliation: "+key)
        unfinished.append(dict(case=key,claim=record(path),status="reaped before a finished waveform or sidecar was published"))
    assert all(old_dir.joinpath(p.name.removesuffix(".wav")+".result.json").is_file() for p in old_dir.glob("*.wav"))
    return dict(outputs=list(rows.values()),raw=plan["raw"],source=record(old_dir/"service-plan.json"),
                guard=record(old_dir/"guard-terminal.json"),termination=closed,
                finished_prior=len(rows),aborted_observations=unfinished,equivalent_render_functions=old_functions)
