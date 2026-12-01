"""Run baseline controls through the archived execution owner on its original RAW."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PLAN_SHA = "10f8ae5a4ed7c071e5a620870e449f3f6d58410a973783a3471acebd590fb2fe"
CONFIRMATION = "scheduled-strength-sleepy-raw64-confirmation-20261121.fxxixmvj"


def record(path):
    path = Path(path).resolve()
    with path.open("rb") as reader:
        digest = hashlib.file_digest(reader, "sha256").hexdigest()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=["s0-vox-controls", "s0-vox-voices"])
    parser.add_argument("--seed", required=True, type=int, choices=[7], help="saved RAW training seed")
    parser.add_argument("--gpu", type=int, choices=[0, 1], required=True)
    parser.add_argument("--archive", type=Path, required=True, help="original VoxCPM2 experiment root")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    panel = args.archive / CONFIRMATION
    source = panel / "service-plan.json"
    if record(source)["sha256"] != PLAN_SHA:
        raise ValueError("archived native plan differs")
    plan = json.loads(source.read_text())
    guard = plan["launch_guard"]
    if record(guard["path"]) != guard:
        raise ValueError("original execution owner differs")
    for descriptor in plan["sources"]:
        if record(descriptor["path"]) != descriptor:
            raise ValueError("original source differs: " + descriptor["path"])
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for name in ["eos.py", "frame_strength.py"]:
        shutil.copyfile(panel / name, out / name)
    names = ["controls.py", "eos.py", "frame_strength.py"]
    worker = "controls.py" if args.arm == "s0-vox-controls" else "references.py"
    shutil.copyfile(HERE / "controls.py", out / "controls.py")
    if worker == "references.py":
        shutil.copyfile(HERE / worker, out / worker)
        shutil.copyfile(HERE / "panels/panel.json", out / "panel.json")
        names.extend([worker, "panel.json"])
    plan["sources"] = [*plan["sources"], *(record(out / name) for name in names)]
    plan.update(worker=str(out / worker), gpu_uuids={str(args.gpu): plan["gpu_uuids"][str(args.gpu)]},
                archive_worker=record(panel / "worker.py"), admission_seconds=900)
    (out / "service-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    lease = Path.home() / ".cache/particle-sliders" / f"gpu{args.gpu}.lock"
    lease.parent.mkdir(parents=True, exist_ok=True)
    # The outside A4 lease binds the same physical GPU as the inner owner.
    return subprocess.run(["flock", "-w", "30", str(lease), "timeout", "7200", sys.executable,
                           guard["path"], str(out)], check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
