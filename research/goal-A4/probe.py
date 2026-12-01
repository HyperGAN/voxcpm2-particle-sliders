"""One current-pin training update under the existing resource owner's original caps."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from run_arm import record

TRAIN_PLAN_SHA = "1d51c18d7c69365ec03c0f992383c5a4b40a99270b288977b0f556be23d86920"
TRAIN_DIR = "sleepy-native48k-PG0101-dhalf-example256-v2/quarter-0064/train"
COHORT = "A4-current-PG0111-Sleepy-seed1-resource-only"


def write(path, data):
    with path.open("x") as writer:
        json.dump(data, writer, sort_keys=True, indent=2, allow_nan=False)
        writer.write("\n")
        writer.flush()
        os.fsync(writer.fileno())


def worker(out):
    import psutil
    import torch
    from particle_sliders.lifecycle import SessionConfig
    from voxcpm2_native.contracts import validate_installed_core, SOURCE_PROFILE, INITIALIZATION_POLICY
    from voxcpm2_native.factory import open_training
    from voxcpm2_native.initialization import validate_receipt
    from voxcpm2_native.runtime import OwnedCUDAAdmission, HeldLease, admitted

    plan = json.loads((out / "service-plan.json").read_text())
    admission = json.loads((out / "admitted.json").read_text())
    assert torch.cuda.device_count() == 1 and os.environ["CUDA_VISIBLE_DEVICES"] == admission["uuid"]
    caps = plan["limits"]

    def live():
        if str(os.getppid()) != os.environ["VOX_GUARDIAN_PID"] or os.getppid() != admission["parent_pid"]:
            raise RuntimeError("parent identity changed")
        for lease in admission["leases"]:
            fd = lease["fd"]
            if not any(line.startswith("lock:") and "FLOCK" in line.split() and lease["mode"] in line.split()
                       for line in Path(f"/proc/self/fdinfo/{fd}").read_text().splitlines()):
                raise RuntimeError("execution lease lost")
        if torch.cuda.mem_get_info(0)[0] < caps["gpu_floor_GiB"] * 2**30:
            raise RuntimeError("GPU memory floor crossed")
        if psutil.virtual_memory().available < caps["host_floor_GiB"] * 2**30:
            raise RuntimeError("host memory floor crossed")

    assert [r["mode"] for r in admission["leases"]] == ["READ","READ","WRITE","READ"]
    leases = [HeldLease(r["path"], r["fd"]) for r in admission["leases"]]
    owner = OwnedCUDAAdmission("cuda:0", admission["uuid"], record(out/"admitted.json"),
                               tuple(leases[:2]), leases[2], live)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(caps["allocator_GiB"]*2**30/torch.cuda.get_device_properties(0).total_memory,0)
    validate_installed_core()
    with admitted(owner):
        options = dict(plan["options"], source_profile=SOURCE_PROFILE, initialization_policy=INITIALIZATION_POLICY,
                       pg_version="0.11.1", pg_source_profile="release-0.11.1", seed=1, steps=64,
                       teacher_cache=str(out/"current-native-teachers.pt"), **plan["candidate"]["overrides"])
        assert options["ema_decay"] is None and options["device"] == "cuda:0" and options["hosts"]==["dit"]
        config = SessionConfig("voxcpm2_native", COHORT, **options)
        write(out/"config.json", config.as_dict())
        with open_training(config) as session:
            assert session.game.completed_steps == 0
            # Check original initialization eligibility and all actual device placements before updating.
            init = session.binding.inference.configuration["initialization"]
            validate_receipt(init, cohort=COHORT)
            write(out/"scoped-init.json",init)
            for model in (session.game.backend.model, session.game.network, session.game.critic):
                if any(p.device != torch.device("cuda:0") for p in model.parameters()):
                    raise RuntimeError("component outside admitted GPU")
            if session.ema.decay is not None or next(session.game.prior.parameters()).device != torch.device("cuda:0"):
                raise RuntimeError("unexpected EMA or particle bank placement")
            effective = [session.game.opt_g.param_groups[0]["lr"], session.game.opt_d.param_groups[0]["lr"],
                         session.game.opt_g.param_groups[-1]["lr"]]
            if effective != plan["candidate"]["rates"]:
                raise RuntimeError(f"current initialized optimizer groups differ: {effective}")
            owner.check()
            session.checkpoint(out/"FULL0.pt")
            session.export_inference(out/"RAW0.pt",selection="raw")
            write(out/"update1.claim.json",{"parent":record(out/"FULL0.pt"),"cache":record(options["teacher_cache"])})
            session.step()
            torch.cuda.synchronize()
            assert session.game.completed_steps==1
            session.checkpoint(out/"FULL1.pt")
            session.export_inference(out/"RAW1.pt",selection="raw")
            write(out/"result.json", {"completed_steps":1,"selection":"raw","ema_decay":None,
                  "raw":record(out/"RAW1.pt"),"full":record(out/"FULL1.pt"),"teacher_cache":record(options["teacher_cache"]),
                  "initialization":record(out/"scoped-init.json"),"rates":plan["candidate"]["rates"],
                  "device":"cuda:0","allocated_peak_bytes":torch.cuda.max_memory_allocated(0)})
            print("one resource-probe update committed",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--site", type=Path, required=True, help="private current-pin wheel overlay")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.archive / TRAIN_DIR / "service-plan.json"
    if record(source)["sha256"] != TRAIN_PLAN_SHA:
        raise ValueError("archived resource plan differs")
    plan = json.loads(source.read_text())
    assert plan["limits"] == dict(gpu_entry_GiB=18.5,gpu_floor_GiB=5,host_entry_GiB=62,host_floor_GiB=47,
                                  own_nvml_GiB=13,allocator_GiB=12,own_rss_GiB=24,disk_floor_GiB=50)
    guard = args.archive.parent / "vox_native_pg0101_guard_v2_bounded_wait.py"
    assert record(guard)["sha256"]=="7cd054271b8092812a56f7c3b95d806b2b15cedbf513739bfd9de99e8c548302"
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    # The strictly bounded derivative admits on observed floors instead of reserving
    # the full training allowance. The guard retains the exact own and live limits.
    limits = dict(plan["limits"], gpu_entry_GiB=5,host_entry_GiB=47)
    candidate, = (x for x in plan["candidates"] if x["name"]=="d-half")
    outplan = dict(limits=limits, worker=str(Path(__file__).resolve()), python=plan["python"],
                   pythonpath=str(args.site.resolve())+":"+plan["pythonpath"], admission_seconds=900,
                   options=plan["options"], candidate=candidate, gpu_uuids={"1":plan["gpu_uuids"]["1"]},
                   sources=[record(p) for p in [__file__,Path(__file__).with_name("run_arm.py"),guard,source,
                                                plan["options"]["training_file"]]])
    write(out/"service-plan.json",outplan)
    lease = Path.home()/".cache/particle-sliders/gpu1.lock"
    return subprocess.run(["flock","-w","90",str(lease),"timeout","7200",sys.executable,str(guard),str(out)]).returncode


if __name__ == "__main__":
    if len(sys.argv)==2 and Path(sys.argv[1], "admitted.json").exists():
        ctypes.CDLL(None).prctl(1,signal.SIGKILL)
        worker(Path(sys.argv[1]))
    else:
        sys.exit(main())
