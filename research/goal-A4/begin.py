"""Start a preregistered speech seed with matched current-product teacher inputs."""
import argparse
import ctypes
from pathlib import Path
import shutil
import signal
import subprocess
import sys

from run_arm import record
from train import CAPS, checked, durable, read


def worker(out):
    import torch
    from current_owner import owned
    from particle_sliders.lifecycle import SessionConfig
    from voxcpm2_native.factory import open_training
    from voxcpm2_native.initialization import validate_receipt

    plan = read(out / "service-plan.json")
    template = read(checked(plan["template_config"]))
    original = read(checked(plan["template_result"]))
    seed = plan["seed"]
    assert seed in (1, 2, 3) and template["options"]["seed"] == 1
    checked(original["teacher_cache"])
    opts = dict(template["options"], seed=seed)
    assert opts["ema_decay"] is None and opts["steps"] == 64 and opts["teacher_cache"] == original["teacher_cache"]["path"]
    capture = plan.get("new_whisper_manifest")
    if capture:
        assert seed == 1 and plan["concept"] == "Whispered" and "Sleepy-seed1" in template["cohort"]
        opts.update(training_file=str(checked(capture)),teacher_cache=str(out/"current-whisper-teachers.pt"))
    else:
        assert seed in (2, 3) and f'-{plan["concept"]}-seed1' in template["cohort"]
    cohort = f'A4-current-PG0111-{plan["concept"]}-seed{seed}'
    config = SessionConfig(template["backend"], cohort, **opts)
    lineage = Path(plan["lineage"])
    if (lineage / "identity.json").exists() or (lineage / "origin-claim.json").exists():
        raise ValueError("a prior seed origin exists; recover its exact state")
    durable(out, "config.json", config.as_dict())
    if capture:
        durable(lineage, "teacher-capture.json", dict(manifest=capture,cache=opts["teacher_cache"],attempt=str(out)))
    with owned(out, plan) as owner, open_training(config) as session:
        assert session.game.completed_steps == 0 and session.ema.decay is None
        receipt = session.binding.inference.configuration["initialization"]
        validate_receipt(receipt, cohort=cohort)
        durable(out, "scoped-init.json", receipt)
        for model in (session.game.backend.model, session.game.network, session.game.critic, session.game.prior):
            assert all(p.device == torch.device("cuda:0") for p in model.parameters())
        rates = [session.game.opt_g.param_groups[0]["lr"], session.game.opt_d.param_groups[0]["lr"],
                 session.game.opt_g.param_groups[-1]["lr"]]
        cache = record(opts["teacher_cache"])
        assert rates == original["rates"]
        if capture:
            assert cache["sha256"] != original["teacher_cache"]["sha256"]
        else:
            assert cache == original["teacher_cache"]
        session.checkpoint(out / "FULL0.pt")
        session.export_inference(out / "RAW0.pt", selection="raw")
        owner.check()
        claim = dict(parent=record(out / "FULL0.pt"), raw0=record(out / "RAW0.pt"), cache=cache)
        durable(lineage, "origin-claim.json", dict(claim,attempt=str(out)))
        durable(out, "update1.claim.json", claim)
        session.step()
        torch.cuda.synchronize()
        assert session.game.completed_steps == 1
        session.checkpoint(out / "FULL1.pt")
        session.export_inference(out / "RAW1.pt", selection="raw")
        result = dict(completed_steps=1, selection="raw", ema_decay=None, raw=record(out / "RAW1.pt"),
                      full=record(out / "FULL1.pt"), teacher_cache=cache,
                      initialization=record(out / "scoped-init.json"), rates=rates, device="cuda:0",
                      allocated_peak_bytes=torch.cuda.max_memory_allocated(0))
        durable(out, "result.json", result)
        durable(lineage, "origin-sealed.json", dict(result=record(out / "result.json"), config=record(out / "config.json")))
        owner.check()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--template", required=True, type=Path)
    p.add_argument("--seed", required=True, type=int, choices=(1,2,3))
    p.add_argument("--concept", choices=("Sleepy","Whispered"), default="Sleepy")
    p.add_argument("--whisper-manifest", type=Path, help="registered matched targets for the first Whispered seed")
    p.add_argument("--lineage", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if bool(a.whisper_manifest) != (a.seed==1 and a.concept=="Whispered") or (a.seed==1 and a.concept=="Sleepy"):
        p.error("Sleepy seed 1 retains the original origin; the first Whispered seed requires its registered manifest")
    source = a.template.resolve()
    template_plan = read(source / "service-plan.json")
    closure = read(source / "guard-terminal.json")
    assert closure["returncode"] == 0 and closure["reaped"] and not closure["resource_failure"]
    assert template_plan["limits"] == CAPS
    guard = next(s for s in template_plan["sources"] if s["sha256"]=="7cd054271b8092812a56f7c3b95d806b2b15cedbf513739bfd9de99e8c548302")
    checked(guard)
    lineage = a.lineage.resolve()
    lineage.mkdir(parents=True, exist_ok=True)
    assert not any((lineage/d).exists() for d in ("origin-claim.json","identity.json","teacher-capture.json","FAILED.json"))
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sources = [guard]
    for name in ("begin.py","current_owner.py","train.py","probe.py","run_arm.py"):
        shutil.copyfile(Path(__file__).with_name(name),out/name)
        sources.append(record(out/name))
    manifest = None
    if a.whisper_manifest:
        from whisper_manifest import materialize
        registration=Path(__file__).with_name("panels")/"whisper-targets.json"
        expected=read(registration)
        rows=read(a.whisper_manifest)["rows"]
        manifest=materialize(registration,Path(rows[0]["neutral_reference"]),a.whisper_manifest)
        assert len(rows)==len(expected["rows"])==2
        sources.extend((record(registration),manifest))
    plan = dict(limits=CAPS, python=template_plan["python"], pythonpath=template_plan["pythonpath"],
                gpu_uuids=template_plan["gpu_uuids"], admission_seconds=900, worker=str(out/"begin.py"),
                sources=sources, seed=a.seed, concept=a.concept, new_whisper_manifest=manifest,
                lineage=str(lineage), template_config=record(source/"config.json"),
                template_result=record(source/"result.json"))
    durable(out, "service-plan.json", plan)
    return subprocess.run(["flock","-n",str(lineage/"owner.lock"),"flock","-w","30",
                           str(Path.home()/".cache/particle-sliders/gpu1.lock"),"timeout","-k","30","7050",
                           sys.executable,guard["path"],str(out)]).returncode


if __name__ == "__main__":
    if len(sys.argv)==2 and Path(sys.argv[1],"admitted.json").is_file():
        ctypes.CDLL(None).prctl(1,signal.SIGKILL)
        worker(Path(sys.argv[1]))
    else:
        sys.exit(main())
