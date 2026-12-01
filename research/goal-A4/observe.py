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
        guard = json.loads((run / "guard-terminal.json").read_text())
        if guard["returncode"] != 0 or guard["resource_failure"] or not guard["reaped"]:
            raise ValueError("native run did not complete")
        observations.extend(json.loads((run / "controls.json").read_text())["outputs"])
    rows = []
    for r in observations:
        if record(r["output"]["path"]) != r["output"] or record(r["native"]["path"]) != r["native"]:
            raise ValueError("render or sidecar changed")
        case = r["case_id"]
        native = json.loads(Path(r["native"]["path"]).read_text())
        current = native.get("source_profile") == "current-PG0111-native-EOS"
        normal_end = native["native_EOS"] and not native["cap_reached"]
        native_cap = current and native["cap_reached"] and not native["native_EOS"]
        if (not (normal_end or native_cap) or native["selection"] != "raw"
            or native["weight_EMA"] is not None or native["original_artifact"] != r["source_RAW"]
            or native["samples"] != r["samples"] or native["case_id"] != case or native["seed"] != r["seed"]):
            raise ValueError("unexpected native result")
        rows.append({"id": case+"-"+r["arm"].lower(), "condition": "intact", "expected": None, "case": case,
                     "arm": r["arm"], "seed": native["seed"], "raw_sha256": r["source_RAW"]["sha256"],
                     "reference": panel_cases.get(case, native["request"]["target_text"]), "audio": r["output"],
                     "sidecar": r["native"], "samples": r["samples"]})
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate case / arm")
    return rows


def reuse_speaker_rows(previous, receipt, out, plan):
    # A previous completed native observation can supply a vector only for the
    # same audio bytes, exact model and scoring source. Its public receipt
    # authenticates the private embedding bytes without publishing the vector.
    terminal = json.loads((previous / "guard-terminal.json").read_text())
    if terminal != receipt["guard"] or terminal["returncode"] or not terminal["reaped"]:
        raise ValueError("speaker observer did not finish")
    if receipt["observer_sources"] != {Path(x["path"]).name: x["sha256"] for x in plan["sources"]}:
        raise ValueError("embedding sources differ")
    if receipt["observer_weights_sha256"] != record(Path(plan["model_dir"]) / "pytorch_model.bin")["sha256"]:
        raise ValueError("embedding model differs")
    used = {}
    for digest in {clip["audio"]["sha256"] for clip in plan["clips"]}:
        expected = receipt["embedding_sha256"].get(digest)
        if expected is None:
            continue
        source = previous / (digest + ".json")
        if record(source)["sha256"] != expected or json.loads(source.read_text())["audio_sha256"] != digest:
            raise ValueError("previous vector changed")
        shutil.copyfile(source, out / source.name)
        used[digest] = expected
    return used


def reuse_whisper_rows(previous_runs, fixtures, out, plan):
    wanted = {f["id"]:f for f in fixtures}
    reused = {}
    for previous in previous_runs:
        old_plan = json.loads((previous/"execution.json").read_text())
        terminal = json.loads((previous/"executions/whisper/guardian.json").read_text())
        if terminal["status"]!="completed" or terminal["returncode"] or not terminal["leases_released_on_guardian_exit"]:
            raise ValueError("previous Whisper owner did not finish")
        for key in ("worker","source_pins","qualification","model_files","model_dir","ema_decay"):
            if old_plan[key]!=plan[key]:
                raise ValueError("previous Whisper identity differs")
        old_fixtures = {f["id"]:f for f in old_plan["fixtures"]}
        firsts = json.loads((previous/"verdicts/result.json").read_text())["observations"]
        for row in firsts:
            key = row["id"]
            if key not in wanted or old_fixtures[key] != wanted[key]:
                continue
            first = previous/"verdicts"/(key+"-first.json")
            if row != json.loads(first.read_text()) or row["archive"] != wanted[key]["audio"]:
                raise ValueError("previous Whisper first differs from the matched native WAV")
            if key in reused:
                if record(first)["sha256"] != reused[key]["first"]["sha256"]:
                    raise ValueError("competing first measurements")
                continue
            copies = out/"reused-firsts"
            copies.mkdir(exist_ok=True)
            shutil.copyfile(first,copies/first.name)
            reused[key] = {"first":record(first),"execution":record(previous/"execution.json"),
                           "closure":record(previous/"executions/whisper/guardian.json")}
    (out/"reuse-whisper.json").write_text(json.dumps(reused,indent=2)+"\n")
    return [f for f in fixtures if f["id"] not in reused]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observer", choices=["whisper", "wavlm"])
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--gpu", type=int, choices=[0, 1], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--reuse-speaker", nargs=2, type=Path, metavar=("PREVIOUS_RUN", "PUBLIC_RECEIPT"))
    parser.add_argument("--reuse-whisper", action="append", type=Path, default=[], metavar="PREVIOUS_RUN")
    args = parser.parse_args()
    if args.reuse_speaker and args.observer != "wavlm":
        parser.error("--reuse-speaker applies only to WavLM")
    if args.reuse_whisper and args.observer != "whisper":
        parser.error("--reuse-whisper applies only to Whisper")
    panel = args.archive / CONFIRMATION
    rows = dataset(args.archive, args.run)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "clips.json").write_text(json.dumps(rows, indent=2)+"\n")
    if args.observer == "whisper":
        plan = json.loads((panel / "observed" / f"GPU{args.gpu}" / "execution.json").read_text())
        # The qualified observer accepts at most 8 seconds. Preserve rejected rows.
        # Existing frozen firsts are read by the parser; never re-run them.
        archived_ids = set(json.loads((panel / "verified-result.json").read_text())["speech"])
        fixtures = [{"id": r["id"], "condition": "intact", "expected": None, "reference": r["reference"], "audio": r["audio"]}
                    for r in rows if r["samples"] <= 8 * 48000 and r["id"] not in archived_ids]
        if args.reuse_whisper:
            fixtures = reuse_whisper_rows(args.reuse_whisper,fixtures,out,plan)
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
        # This speaker verifier has its own smaller caps. Reserve the full cap
        # above each shared floor at entry, then keep the native live checks.
        plan["limits"].update(allocator_GiB=2, own_nvml_GiB=4, own_rss_GiB=7,
                              host_entry_GiB=54, gpu_entry_GiB=9)
        if args.reuse_speaker:
            previous, receipt = args.reuse_speaker
            plan["reused_vectors"] = reuse_speaker_rows(previous, json.loads(receipt.read_text()), out, plan)
            plan["reused_receipt_sha256"] = record(receipt)["sha256"]
        (out/"service-plan.json").write_text(json.dumps(plan, indent=2)+"\n")
        runner = [sys.executable, guard["path"], str(out)]
    lease = Path.home()/".cache/particle-sliders"/f"gpu{args.gpu}.lock"
    return subprocess.run(["flock", "-w", "90", str(lease), "timeout", "-k", "30", "7050", *runner]).returncode


if __name__ == "__main__":
    sys.exit(main())
