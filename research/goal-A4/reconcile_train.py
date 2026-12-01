"""Continue a reaped resource-stop attempt from its last sealed FULL in a separate lineage directory."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil

import torch

from run_arm import record
from train import CAPS, QUARTERS, checked, durable, read


def inspect(lineage, stopped):
    plan = read(stopped / "service-plan.json")
    terminal = read(stopped / "guard-terminal.json")
    assert plan["limits"] == CAPS and Path(plan["lineage"]).resolve() == lineage
    assert terminal["reaped"] and terminal["foreign_processes_untouched"]
    assert terminal["returncode"] == -15 and terminal["resource_failure"] == "live host available memory below 47 GiB"
    for source in plan["sources"]:
        checked(source)
    assert not (lineage / "FAILED.json").exists() and not (stopped / "result.json").exists()
    identity = read(lineage / "identity.json")
    assert identity["origin_result"] == plan["origin_result"] and identity["config_record"] == plan["config_record"]
    config = read(checked(identity["config_record"]))
    origin = read(checked(identity["origin_result"]))
    assert origin["completed_steps"] == 1 and origin["ema_decay"] is None
    previous = origin["full"]
    accepted = []
    latest_gate = None
    count = origin["completed_steps"]
    for count, path in enumerate(sorted(lineage.glob("step-*.sealed.json")), 2):
        assert path.name == f"step-{count:04}.sealed.json"
        state = read(path)
        claim_path = lineage / f"step-{count:04}.claim.json"
        claim = read(claim_path)
        assert state["completed_steps"] == claim["step"] == count and state["parent_full"] == claim["parent_full"] == previous
        assert checked(state["full"]).parent == Path(claim["attempt"])
        previous = state["full"]
        accepted.extend((path, claim_path))
        if count in QUARTERS:
            gate_path = lineage / f"quarter-{count:04}.json"
            gate = read(gate_path)
            assert gate["raw"] == state["raw"] and gate["verdict"] in ("pass", "unmeasured")
            for item in gate["evidence"]:
                checked(item)
            latest_gate = previous
            accepted.append(gate_path)
    assert latest_gate and count < plan["target"]
    interrupted_step = count + 1
    prefix = f"step-{interrupted_step:04}"
    interrupted = lineage / (prefix + ".claim.json")
    assert read(interrupted) == {"step":interrupted_step, "attempt":str(stopped), "parent_full":previous}
    assert set(lineage.glob("step-*.claim.json")) == {path for path in accepted if ".claim." in path.name} | {interrupted}
    assert not any(prefix in p.name or p.name.endswith((".tmp", ".partial")) for p in stopped.iterdir())
    full = torch.load(checked(previous), map_location="cpu", weights_only=True)
    earlier = torch.load(checked(latest_gate), map_location="cpu", weights_only=True)
    assert full["manifest"] == earlier["manifest"] and full["manifest"]["config"] == config
    assert full["payload"]["ema"]["decay"] is None and full["payload"]["game"]["completed_steps"] == count
    game = full["payload"]["game"]
    for component in ("network", "critic", "prior"):
        assert {k:(v.dtype, tuple(v.shape)) for k,v in game[component].items()} == {
            k:(v.dtype, tuple(v.shape)) for k,v in earlier["payload"]["game"][component].items()}
    optimizer = {}
    for name in ("opt_g", "opt_d"):
        state = game[name]
        assert state["param_groups"] == earlier["payload"]["game"][name]["param_groups"]
        assert state["state"] and all(int(param["step"]) == count for param in state["state"].values())
        optimizer[name] = {"states":len(state["state"]), "step":count, "rates":[group["lr"] for group in state["param_groups"]]}
    for name in ("identity.json","origin-claim.json","origin-sealed.json","teacher-capture.json","continuation.json"):
        if (lineage/name).exists():
            accepted.append(lineage/name)
    return accepted, dict(parent_lineage=str(lineage), stopped_attempt=str(stopped), completed_steps=count,
                          interrupted_step=interrupted_step, last_full=previous, unsealed_claim=record(interrupted),
                          guard=record(stopped/"guard-terminal.json"), stopped_plan=record(stopped/"service-plan.json"),
                          config=identity["config_record"], teacher_cache=origin["teacher_cache"], optimizer=optimizer,
                          note="No committed checkpoint for the interrupted claim. Its physical in-memory outcome is unmeasured.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("lineage","stopped"):
        parser.add_argument("--"+flag, required=True, type=Path)
    parser.add_argument("--out", type=Path, help="new private continuation directory; omit for a read-only audit")
    args = parser.parse_args()
    lineage, stopped = args.lineage.resolve(), args.stopped.resolve()
    with (lineage/"owner.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        accepted, data = inspect(lineage, stopped)
        if args.out:
            out = args.out.resolve()
            out.mkdir(mode=0o700, parents=True, exist_ok=False)
            for path in accepted:
                dest = out / ("parent-continuation.json" if path.name == "continuation.json" else path.name)
                shutil.copyfile(path, dest)
                assert record(dest)["sha256"] == record(path)["sha256"]
                with dest.open("rb") as stream:
                    os.fsync(stream.fileno())
            durable(out, "continuation.json", data)
        print(json.dumps(data, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
