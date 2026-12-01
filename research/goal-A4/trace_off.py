"""Trace the retained same-seed OFF and scheduled-zero sources without further rendering."""
import argparse
import json
from pathlib import Path
import sys

from run_arm import record
from train import checked,read
sys.path.insert(0,str(Path(__file__).with_name("score")))
from analyze import pcm_sha


def entry(row):
    path=checked(row["output"])
    side=read(checked(row["native"]))
    assert side["case_id"]==row["case_id"] and side["seed"]==row["seed"] and side["native_EOS"] and not side["cap_reached"]
    assert side["selection"]=="raw" and side["weight_EMA"] is None and side["strength"]==0
    assert not any(side.get("effective_patch_strengths",[]))
    claims=sorted(path.parent.glob("*.claim.json"),key=lambda p:p.stat().st_mtime_ns)
    index=next(i for i,item in enumerate(claims,1) if item.name==path.stem+".claim.json")
    return dict(run=path.parent.name,claim_order=index,seed=row["seed"],patches=row["generated_patches"],
                pcm_sha256=pcm_sha(path),wav_sha256=row["output"]["sha256"],sidecar_sha256=row["native"]["sha256"],
                execution_sha256=side["actual_execution_source"]["sha256"],official_sha256=side["actual_official_model_source"]["sha256"]),side


def trace(current,prior,quarters):
    current_rows=read(current/"controls.json")["outputs"]
    historical=read(prior/"controls.json")["outputs"]
    current_map={(r["case_id"],r["arm"]):r for r in current_rows}
    historical_map={r["case_id"]:r for r in historical if r["arm"]=="off"}
    comparisons={}
    for case,older in historical_map.items():
        off,a=entry(current_map[case,"off"]); zero,b=entry(current_map[case,"zero"]); archived,c=entry(older)
        assert off["seed"]==zero["seed"]==archived["seed"]==431
        assert a["request"]==b["request"]==c["request"] and off["official_sha256"]==zero["official_sha256"]==archived["official_sha256"]
        assert a["original_artifact"]==b["original_artifact"] and off["execution_sha256"]==zero["execution_sha256"]
        comparisons[case]=dict(current_off=off,current_zero=zero,historical_off=archived,
                               current_off_matches_zero=off["pcm_sha256"]==zero["pcm_sha256"],
                               zero_matches_historical_off=zero["pcm_sha256"]==archived["pcm_sha256"])
    sequence={}
    for q in quarters:
        native=read(q/"controls.json")
        for row in native["outputs"]:
            if row["arm"]=="off":
                data,_=entry(row)
                sequence.setdefault(row["case_id"],{})[str(native["quarter"])]=data
    assert len(comparisons)==16 and all(set(rows)=={"16","32","48","64"} for rows in sequence.values())
    return dict(cases=comparisons,quarter_off=sequence,current_raw_sha256=read(current/"controls.json")["raw"]["sha256"],
                cross_run_exact=sum(r["current_off_matches_zero"] for r in comparisons.values()),
                zero_matches_saved_off=sum(r["zero_matches_historical_off"] for r in comparisons.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--current",type=Path,required=True)
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--quarters",type=Path,nargs=4,required=True)
    print(json.dumps(trace(**vars(p.parse_args())),sort_keys=True,indent=2))
