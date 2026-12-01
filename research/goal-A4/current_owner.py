"""Bind research work to the live native owner's exact physical GPU, leases and caps."""
from contextlib import contextmanager
import json
import os
from pathlib import Path

from run_arm import record


@contextmanager
def owned(out, plan):
    import psutil
    import torch
    from voxcpm2_native.contracts import validate_installed_core
    from voxcpm2_native.runtime import HeldLease, OwnedCUDAAdmission, admitted

    admission = json.loads((out / "admitted.json").read_text())
    caps = plan["limits"]
    assert torch.cuda.device_count() == 1 and os.environ["CUDA_VISIBLE_DEVICES"] == admission["uuid"]
    assert [item["mode"] for item in admission["leases"]] == ["READ", "READ", "WRITE", "READ"]

    def check():
        parent = os.getppid()
        if parent != admission["parent_pid"] or str(parent) != os.environ["VOX_GUARDIAN_PID"]:
            raise RuntimeError("native guardian changed")
        for item in admission["leases"]:
            fd = item["fd"]
            actual, wanted = os.fstat(fd), os.stat(item["path"])
            if (actual.st_dev, actual.st_ino) != (wanted.st_dev, wanted.st_ino):
                raise RuntimeError("native lease path changed")
            if not any(line.startswith("lock:") and "FLOCK" in line.split() and item["mode"] in line.split()
                       for line in Path(f"/proc/self/fdinfo/{fd}").read_text().splitlines()):
                raise RuntimeError("native lease lost")
        if torch.cuda.mem_get_info(0)[0] < caps["gpu_floor_GiB"] * 2**30:
            raise RuntimeError("GPU free floor crossed")
        if psutil.virtual_memory().available < caps["host_floor_GiB"] * 2**30:
            raise RuntimeError("host free floor crossed")

    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(caps["allocator_GiB"] * 2**30 / torch.cuda.get_device_properties(0).total_memory, 0)
    leases = [HeldLease(r["path"], r["fd"]) for r in admission["leases"]]
    owner = OwnedCUDAAdmission("cuda:0", admission["uuid"], record(out / "admitted.json"), tuple(leases[:2]), leases[2], check)
    validate_installed_core()
    with admitted(owner):
        owner.check()
        yield owner
