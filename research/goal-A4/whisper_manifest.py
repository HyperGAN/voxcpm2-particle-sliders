"""Resolve the registered matched whisper teachers against the actual bundled reference."""
import argparse
from pathlib import Path

from run_arm import record
from train import durable, read


def materialize(registration, reference, destination):
    plan = read(registration)
    asset = record(reference)
    if asset["sha256"] != plan["reference_sha256"]:
        raise ValueError("bundled reference differs from the second-concept registration")
    rows = [dict(row,split="train",neutral_reference=asset["path"],positive_reference=asset["path"],
                 positive_control=plan["positive_control"]) for row in plan["rows"]]
    manifest = dict(schema="A4-current-PG0111-native-whisper-two-matched-pairs-v1",
                    direction=plan["concept"], rows=rows)
    if destination.is_file():
        assert read(destination) == manifest
    else:
        destination.parent.mkdir(parents=True,exist_ok=True)
        durable(destination.parent,destination.name,manifest)
    return record(destination)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    import json
    print(json.dumps(materialize(Path(__file__).with_name("panels")/"whisper-targets.json",args.reference,args.out),sort_keys=True))
