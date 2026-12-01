"""Compare decoded zero-strength audio with both matched OFF render seeds."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from acoustics import audio
from analyze import pcm_sha, read


def compare(render):
    panel=read(render/"controls.json")
    guard=read(render/"guard-terminal.json")
    assert guard["returncode"]==0 and guard["reaped"] and not guard["resource_failure"]
    rows={(r["case_id"],r["arm"]):r for r in panel["outputs"]}
    cases=sorted(case for case,arm in rows if arm=="off")
    result={}
    for case in cases:
        waves={}
        hashes={}
        for arm in ("off","zero","second-off"):
            row=rows[case,arm]
            assert row["source_RAW"]==panel["raw"] and row["seed"]==(1431 if arm=="second-off" else 431)
            desc=row["output"]
            path=Path(desc["path"])
            with path.open("rb") as stream:
                assert hashlib.file_digest(stream,"sha256").hexdigest()==desc["sha256"]
            waves[arm]=audio(path)
            hashes[arm]=pcm_sha(path)
        n=max(map(len,waves.values()))
        padded={key:np.pad(signal,(0,n-len(signal))) for key,signal in waves.items()}
        base=padded["off"]
        norm=float(np.linalg.norm(base))
        delta={}
        for key in ("zero","second-off"):
            diff=base-padded[key]
            delta[key]=dict(rmse=float(np.sqrt(np.mean(diff**2))),
                            normalized_l2=float(np.linalg.norm(diff)/norm) if norm else None,
                            peak_difference=float(np.max(np.abs(diff))))
        result[case]=dict(pcm_exact=hashes["off"]==hashes["zero"],pcm_sha256=hashes,
                          lengths={key:len(x) for key,x in waves.items()},distances=delta,
                          within_matched_off_rmse=delta["zero"]["rmse"]<=delta["second-off"]["rmse"])
    return dict(training_seed=panel["training_seed"],raw_sha256=panel["raw"]["sha256"],cases=result,
                num_exact=sum(row["pcm_exact"] for row in result.values()),
                num_within_matched_off_rmse=sum(row["within_matched_off_rmse"] for row in result.values()),
                definition="Same original sample clock, shorter tails zero-padded. RMSE uses the shared three-waveform support. Normalized L2 divides by OFF431 norm.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render",type=Path,required=True)
    print(json.dumps(compare(parser.parse_args().render),sort_keys=True,indent=2,allow_nan=False))
