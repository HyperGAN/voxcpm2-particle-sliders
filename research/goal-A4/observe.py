"""Run the archived Whisper integrity observer or WavLM on A4 native results."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from run_arm import CONFIRMATION, HERE, PLAN_SHA, record


def dataset(archive, runs):
    panel = archive / CONFIRMATION
    panel_cases = {c["id"]: c["text"] for c in json.loads((panel / "collection.json").read_text())["cases"]}
    observations = json.loads((panel / "native-firsts.json").read_text())["outputs"]
    for row in observations:
        row["arm"] = row["profile"]
    for run in runs:
        if json.loads((run / "guard-terminal.json").read_text())["returncode"] != 0:
            raise ValueError("native run did not complete")
        observations.extend(json.loads((run / "controls.json").read_text())["outputs"])
    rows = []
    for r in observations:
        if record(r["output"]["path"]) != r["output"] or record(r["native"]["path"]) != r["native"]:
            raise ValueError("render or sidecar changed")
        case = r["case_id"]
        native = json.loads(Path(r["native"]["path"]).read_text())
        if not native["native_EOS"] or native["selection"] != "raw" or native["weight_EMA"] is not None:
            raise ValueError("unexpected native result")
        rows.append({"id": case+"-"+r["arm"].lower(), "condition": "intact", "expected": None, "case": case,
                     "arm": r["arm"], "seed": native["seed"], "raw_sha256": r["source_RAW"]["sha256"],
                     "reference": panel_cases.get(case, native["request"]["target_text"]), "audio": r["output"],
                     "sidecar": r["native"], "samples": r["samples"]})
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate case / arm")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observer", choices=["whisper", "wavlm"])
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--gpu", type=int, choices=[0, 1], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    panel = args.archive / CONFIRMATION
    rows = dataset(args.archive, args.run)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "clips.json").write_text(json.dumps(rows, indent=2)+"\n")
    if args.observer == "whisper":
        plan = json.loads((panel / "observed" / f"GPU{args.gpu}" / "execution.json").read_text())
        # The qualified observer accepts at most 8 seconds. Preserve rejected rows.
        # Existing frozen firsts are read by the parser; never re-run them.
        fixtures = [{"id": r["id"], "condition": "intact", "expected": None, "reference": r["reference"], "audio": r["audio"]}
                    for r in rows if r["samples"] <= 8 * 48000 and r["arm"] not in ("OFF", "constant", "early", "late")]
        # A new development panel has an early arm of its own, distinct from the archive.
        for r in rows:
            if r["case"].startswith("dev-") and r["arm"] == "early" and r["samples"] <= 8 * 48000:
                fixtures.append({k: r[k] for k in ("id","condition","expected","reference","audio")})
        execution = out / "execution.json"
        plan.update(cohort_root=str(out), execution_directory=str(out/"executions/whisper"),
                    output=str(out/"verdicts"), fixtures=fixtures, worker_args=[str(execution)])
        execution.write_text(json.dumps(plan, indent=2)+"\n")
        runner = [sys.executable, plan["guardian"], str(execution)]
    else:
        source = panel / "service-plan.json"
        if record(source)["sha256"] != PLAN_SHA or not args.model_dir:
            raise ValueError("expected original execution plan and a local pinned WavLM directory")
        plan = json.loads(source.read_text())
        guard = plan["launch_guard"]
        if record(guard["path"]) != guard:
            raise ValueError("renderer owner changed")
        for n in ("embed.py", "acoustics.py"):
            shutil.copyfile(HERE/"score"/n, out/n)
        plan.update(python=sys.executable, pythonpath=str(out), worker=str(out/"embed.py"),
                    sources=[record(out/n) for n in ("embed.py","acoustics.py")],
                    model_dir=str(args.model_dir.resolve()), clips=rows, admission_seconds=900,
                    gpu_uuids={str(args.gpu):plan["gpu_uuids"][str(args.gpu)]})
        plan["limits"].update(allocator_GiB=2, own_nvml_GiB=4, own_rss_GiB=7)
        (out/"service-plan.json").write_text(json.dumps(plan, indent=2)+"\n")
        runner = [sys.executable, guard["path"], str(out)]
    lease = Path.home()/".cache/particle-sliders"/f"gpu{args.gpu}.lock"
    return subprocess.run(["flock", "-w", "90", str(lease), "timeout", "7200", *runner]).returncode


if __name__ == "__main__":
    sys.exit(main())
