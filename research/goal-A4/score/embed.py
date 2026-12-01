"""Evaluate a pinned WavLM x-vector head inside the existing GPU execution owner."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import uuid


MODEL = {"config.json": "c6ac8c0ce55b18d4612677931036fe5ce78093e87361c552a173f00a0bb07514",
         "preprocessor_config.json": "99272fe8ccfab114b68b478681ea47ee3a1ce62bb788cb92dd6e4f69fb1f1da2",
         "pytorch_model.bin": "e906bce2fa42fb497a1d1a9ecf81548adb7e03b12a5644e32d2f42f0d6500fad"}


def main(out):
    import torch
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector
    from acoustics import audio

    plan = json.loads((out / "service-plan.json").read_text())
    owner = json.loads((out / "admitted.json").read_text())
    device = torch.device("cuda:0")
    if torch.cuda.device_count() != 1 or os.environ["CUDA_VISIBLE_DEVICES"] != owner["uuid"]:
        raise RuntimeError("CUDA visibility differs from execution owner")
    expected_uuid = uuid.UUID(owner["uuid"].lower().removeprefix("gpu-"))
    physical_uuid = torch.cuda.get_device_properties(0).uuid
    if isinstance(physical_uuid, str):
        actual_uuid = uuid.UUID(physical_uuid.lower().removeprefix("gpu-"))
    else:
        actual_uuid = uuid.UUID(bytes=bytes(physical_uuid.bytes))
    if actual_uuid != expected_uuid:
        raise RuntimeError("physical GPU differs from lease")

    def check():
        if os.getppid() != owner["parent_pid"] or str(os.getppid()) != os.environ["VOX_GUARDIAN_PID"]:
            raise RuntimeError("execution owner ended")
        for lease in owner["leases"]:
            fd = lease["fd"]
            if os.stat(lease["path"]).st_ino != os.fstat(fd).st_ino:
                raise RuntimeError("lease identity changed")
            if not any(line.startswith("lock:") and "FLOCK" in line.split() and lease["mode"] in line.split()
                       for line in Path(f"/proc/self/fdinfo/{fd}").read_text().splitlines()):
                raise RuntimeError("lease lost")
        if torch.cuda.mem_get_info(device)[0] < 5 * 2**30:
            raise RuntimeError("free GPU floor crossed")

    check()
    torch.cuda.set_per_process_memory_fraction(plan["limits"]["allocator_GiB"] * 2**30 /
                                              torch.cuda.get_device_properties(device).total_memory, 0)
    root = Path(plan["model_dir"])
    for name, digest in MODEL.items():
        with (root / name).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError("speaker verifier weight/config identity changed")
    model = WavLMForXVector.from_pretrained(root, local_files_only=True, device_map={"": 0}).eval()
    assert all(p.device == device for p in model.parameters())
    processor = Wav2Vec2FeatureExtractor.from_pretrained(root, local_files_only=True)
    for clip in plan["clips"]:
        check()
        desc = clip["audio"]
        path = Path(desc["path"])
        with path.open("rb") as reader:
            if hashlib.file_digest(reader, "sha256").hexdigest() != desc["sha256"]:
                raise ValueError("clip changed")
        target = out / (desc["sha256"] + ".json")
        if target.exists():
            continue
        signal16 = resample_poly(audio(path), 1, 3).astype("float32")
        packet = processor(signal16, sampling_rate=16000, return_tensors="pt").to(device)
        with torch.inference_mode():
            embedding = model(**packet).embeddings[0]
            if not torch.isfinite(embedding).all() or embedding.norm() == 0:
                raise RuntimeError("invalid WavLM embedding")
            vector = torch.nn.functional.normalize(embedding, dim=0).cpu().tolist()
        with target.open("x") as writer:
            json.dump({"audio_sha256": desc["sha256"], "embedding": vector}, writer)
    check()


if __name__ == "__main__":
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)
    main(Path(sys.argv[1]))
