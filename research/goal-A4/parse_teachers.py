"""Compare the two captured, current-pin speech teacher caches without rerendering either."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from run_arm import record
from train import checked, read


def tensor_hash(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def load(origin):
    config = read(origin / "config.json")["options"]
    result = read(origin / "result.json")
    path = checked(result["teacher_cache"])
    assert path.resolve() == Path(config["teacher_cache"]).resolve()
    packet = torch.load(path, map_location="cpu", weights_only=True)
    assert packet["schema"] == "voxcpm2-native-frozen-teachers-v1"
    manifest = Path(config["training_file"])
    assert record(manifest)["sha256"] == packet["identity"]["manifest_sha256"]
    inputs = read(manifest)["rows"]
    assert len(inputs) == len(packet["rows"]) == 2
    return packet, inputs, result["teacher_cache"]["sha256"]


def compare(sleepy, whispered):
    left, left_rows, left_sha = load(sleepy)
    right, right_rows, right_sha = load(whispered)
    assert left_sha != right_sha
    registration = read(Path(__file__).with_name("panels") / "whisper-targets.json")
    for field in ("model", "architecture", "source_profile", "sampler_sources", "references"):
        assert left["identity"][field] == right["identity"][field]
    assert torch.equal(left["conditions"], right["conditions"])
    result = []
    for a, b, x, y, expected in zip(left_rows, right_rows, left["rows"], right["rows"], registration["rows"]):
        assert b["id"] == expected["id"] and b["positive_control"] == registration["positive_control"]
        assert a["positive_control"] == left_rows[0]["positive_control"] != b["positive_control"]
        assert a["text"] == b["text"] == expected["text"] and a["seed"] == b["seed"] == expected["seed"]
        refs = {record(row[key])["sha256"] for row in (a, b) for key in ("neutral_reference", "positive_reference")}
        assert refs == {registration["reference_sha256"]} == set(right["identity"]["references"].values())
        assert x["steps"] == y["steps"] == 10 and torch.equal(x["noise"], y["noise"])
        assert all(torch.equal(x["neutral_prefix"][k], y["neutral_prefix"][k]) for k in x["neutral_prefix"])
        assert torch.equal(x["neutral"], y["neutral"]) and not torch.equal(x["target"], y["target"])
        assert not torch.equal(y["target"], y["neutral"]) and x["target"].shape == y["target"].shape == y["neutral"].shape
        result.append(dict(text=b["text"], noise_seed=b["seed"], reference_sha256=next(iter(refs)),
                           euler_steps=y["steps"], samples=y["neutral"].numel(), noise_sha256=tensor_hash(y["noise"]),
                           neutral_waveform_sha256=tensor_hash(y["neutral"]), sleepy_positive_sha256=tensor_hash(x["target"]),
                           whispered_positive_sha256=tensor_hash(y["target"])))
    return dict(sleepy_cache_sha256=left_sha, whispered_cache_sha256=right_sha,
                sleepy_manifest_sha256=left["identity"]["manifest_sha256"], whispered_manifest_sha256=right["identity"]["manifest_sha256"],
                shared_condition_sha256=tensor_hash(right["conditions"]), shared_sampler_sources=right["identity"]["sampler_sources"],
                positive_controls={"sleepy":left_rows[0]["positive_control"], "whispered":registration["positive_control"]}, rows=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sleepy", type=Path, required=True)
    parser.add_argument("--whispered", type=Path, required=True)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2, sort_keys=True))
