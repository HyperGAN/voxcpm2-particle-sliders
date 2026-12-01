"""Continue a current-pin speech cohort from its exact FULL with one durable claim per update."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from probe import write
from run_arm import record

QUARTERS = (16, 32, 48, 64)
CAPS = dict(allocator_GiB=12, disk_floor_GiB=50, gpu_entry_GiB=18.5, gpu_floor_GiB=5,
            host_entry_GiB=62, host_floor_GiB=47, own_nvml_GiB=13, own_rss_GiB=24)


def read(path):
    return json.loads(Path(path).read_text())


def checked(desc):
    if record(desc["path"]) != desc:
        raise ValueError("changed immutable input: " + desc["path"])
    return Path(desc["path"])


def durable(directory, name, value):
    write(directory / name, value)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def worker(out):
    import torch
    from current_owner import owned
    from particle_sliders.lifecycle import SessionConfig
    from voxcpm2_native.factory import open_training

    plan = read(out / "service-plan.json")
    lineage = Path(plan["lineage"])
    original = read(checked(plan["origin_result"]))
    candidate = original
    cfg = read(checked(plan["config_record"]))
    config = SessionConfig(cfg["backend"], cfg["cohort"], **cfg["options"])
    assert cfg["options"]["seed"] in (1, 2, 3) and cfg["options"]["steps"] == 64 and cfg["options"]["ema_decay"] is None
    checked(original["teacher_cache"])
    assert original["teacher_cache"]["path"] == cfg["options"]["teacher_cache"]
    assert not (lineage / "FAILED.json").exists()
    lineage_identity = {k: plan[k] for k in ("origin_result", "config_record")}
    origin_seal = lineage / "origin-sealed.json"
    if origin_seal.exists() or cfg["cohort"] != "A4-current-PG0111-Sleepy-seed1-resource-only":
        origin = read(origin_seal)
        assert origin == {"result": plan["origin_result"], "config": plan["config_record"]}
        origin_claim = read(lineage / "origin-claim.json")
        assert Path(origin_claim["attempt"]) == checked(plan["origin_result"]).parent
        assert checked(origin_claim["parent"]).name == "FULL0.pt" and origin_claim["cache"] == original["teacher_cache"]
    identity = lineage / "identity.json"
    if identity.exists():
        assert read(identity) == lineage_identity
    else:
        durable(lineage, identity.name, lineage_identity)
    for seal in sorted(lineage.glob("step-*.sealed.json")):
        next_state = read(seal)
        if next_state["completed_steps"] != candidate["completed_steps"] + 1 or next_state["parent_full"] != candidate["full"]:
            raise RuntimeError("noncontiguous FULL lineage")
        checked(next_state["full"])
        candidate = next_state
    start = candidate["completed_steps"]
    target = plan["target"]
    if target != next((n for n in QUARTERS if n > start), None):
        raise RuntimeError("requested quarter does not follow last committed update")
    if list(lineage.glob("*.claim.json")):
        for claim in lineage.glob("step-*.claim.json"):
            if not (lineage / claim.name.replace(".claim.", ".sealed.")).is_file():
                raise RuntimeError("unsealed update requires reconciliation: " + claim.name)
    if start >= 16:
        previous = max(q for q in QUARTERS if q <= start)
        state = read(lineage / f"step-{previous:04}.sealed.json")
        gate = read(lineage / f"quarter-{previous:04}.json")
        assert gate["raw"] == state["raw"] and gate["verdict"] in ("pass", "unmeasured")
        for item in gate["evidence"]:
            checked(item)
    full = checked(candidate["full"])
    initial_receipt = read(checked(original["initialization"]))
    with owned(out, plan) as owner, open_training(config, resume=full) as session:
        assert session.game.completed_steps == start
        assert session.binding.inference.configuration["initialization"] == initial_receipt
        assert session.ema.decay is None and next(session.game.prior.parameters()).device == torch.device("cuda:0")
        for model in (session.game.backend.model, session.game.network, session.game.critic):
            assert all(p.device == torch.device("cuda:0") for p in model.parameters())
        rates = [session.game.opt_g.param_groups[0]["lr"],session.game.opt_d.param_groups[0]["lr"],session.game.opt_g.param_groups[-1]["lr"]]
        assert rates == original["rates"]
        assert record(cfg["options"]["teacher_cache"]) == original["teacher_cache"]
        longest = 125.0
        for step in range(start + 1, target + 1):
            if time.time() + max(300., 2*longest) > plan["deadline"]:
                break
            owner.check()
            prefix = f"step-{step:04}"
            before = time.monotonic()
            durable(lineage, prefix + ".claim.json", {"parent_full":candidate["full"],"step":step,"attempt":str(out)})
            session.step()
            torch.cuda.synchronize()
            assert session.game.completed_steps == step
            artifact = out / (prefix + "-FULL.pt")
            session.checkpoint(artifact)
            with artifact.open("rb") as stream:
                os.fsync(stream.fileno())
            state = dict(completed_steps=step, full=record(artifact), parent_full=candidate["full"])
            if step in QUARTERS:
                raw = out / (prefix + "-RAW.pt")
                session.export_inference(raw,selection="raw")
                with raw.open("rb") as stream:
                    os.fsync(stream.fileno())
                state["raw"] = record(raw)
            durable(lineage,prefix+".sealed.json",state)
            candidate=state
            longest = max(longest, time.monotonic()-before)
            print("sealed update",step,flush=True)
        owner.check()
        durable(out,"result.json",dict(start=start,completed_steps=candidate["completed_steps"],target=target,
                full=candidate["full"],raw=candidate.get("raw"),teacher_cache=original["teacher_cache"],
                initial_receipt=original["initialization"],raw_selection="raw",ema_decay=None,rates=rates,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin",type=Path,required=True)
    parser.add_argument("--lineage",type=Path,required=True)
    parser.add_argument("--target",type=int,choices=QUARTERS,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    source=args.origin.resolve()
    guard=read(source/"guard-terminal.json")
    assert guard["returncode"]==0 and guard["reaped"] and not guard["resource_failure"]
    origin_result=read(source/"result.json")
    assert origin_result["completed_steps"]==1 and origin_result["selection"]=="raw" and origin_result["ema_decay"] is None
    for k in ("raw","full","teacher_cache","initialization"):
        checked(origin_result[k])
    prior=read(source/"service-plan.json")
    assert prior["limits"]==CAPS
    guardian=next(x for x in prior["sources"] if x["sha256"]=="7cd054271b8092812a56f7c3b95d806b2b15cedbf513739bfd9de99e8c548302")
    checked(guardian)
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    lineage=args.lineage.resolve()
    lineage.mkdir(parents=True,exist_ok=True)
    local=Path(__file__).resolve().parent
    sources=[]
    for name in ("train.py","current_owner.py","run_arm.py","probe.py"):
        shutil.copyfile(local/name,out/name)
        sources.append(record(out/name))
    plan=dict(limits=CAPS,python=prior["python"],pythonpath=prior["pythonpath"],gpu_uuids=prior["gpu_uuids"],
              admission_seconds=900,worker=str(out/"train.py"),sources=[guardian,*sources],
              origin_result=record(source/"result.json"),config_record=record(source/"config.json"),
              lineage=str(lineage),target=args.target,deadline=time.time()+6900)
    durable(out,"service-plan.json",plan)
    return subprocess.run(["flock","-n",str(lineage/"owner.lock"),"flock","-w","30",str(Path.home()/".cache/particle-sliders/gpu1.lock"),
                           "timeout","-k","30","7050",sys.executable,guardian["path"],str(out)]).returncode


if __name__=="__main__":
    if len(sys.argv)==2 and Path(sys.argv[1],"admitted.json").is_file():
        ctypes.CDLL(None).prctl(1,signal.SIGKILL)
        worker(Path(sys.argv[1]))
    else:
        sys.exit(main())
