"""Design independent fictional speakers from text, then render the two development voices."""
from contextlib import nullcontext
import ctypes
import hashlib
import json
from pathlib import Path
import signal
import sys
import struct

from controls import load


def pcm_digest(path):
    with Path(path).open("rb") as reader:
        header = reader.read(12)
        if header[:4] != b"RIFF" or header[8:] != b"WAVE":
            raise ValueError("expected RIFF WAVE")
        while chunk := reader.read(8):
            kind, size = struct.unpack("<4sI", chunk)
            contents = reader.read(size)
            if len(contents) != size:
                raise ValueError("truncated waveform")
            if kind == b"data":
                return hashlib.sha256(contents).hexdigest()
            if size % 2:
                reader.read(1)
    raise ValueError("no PCM chunk")


def main(out):
    from native_first_io_v1 import json_first

    plan = json.loads((out / "service-plan.json").read_text())
    replay = load("archive_worker", plan["archive_worker"]["path"])
    owner = replay.admission(out, plan)
    replay.configure(plan)
    owner.check()
    sys.path.insert(0, str(Path(plan["EOS_source"]["path"]).parent))
    base = load("original_eos", plan["EOS_source"]["path"])
    timed = load("timed_eos", out / "eos.py")
    collection = replay.read(Path(plan["collection"]["path"]))
    reference = collection["original_voice"]
    replay.verified(reference["path"], reference)
    panel = replay.read(out / "panel.json")
    saved = replay.read(Path(plan["saved_audit"]["path"]))
    (raw,) = (row["RAW"] for row in saved["rows"] if row["candidate"] in plan["candidates"])
    replay.verified(raw["path"], raw)
    source = {"official_model_source": plan["official_model_source"], "product_commit": plan["product_commit"]}
    voices = {"bundled": reference}
    rows = []
    def open_native():
        # Preserve the registered backend, RAW loader and model code. Only
        # construction receives a different default for implicit allocations.
        context = replay.torch.device("cuda:0") if plan.get("construction_device") else nullcontext()
        with context:
            return replay.open_inference(
                raw["path"], options=plan["native_options"], backend=replay.INFERENCE, operation="render",
                output_type="audio", native_request={"text": panel["development"][0], "reference_wav": reference["path"],
                                                     "frames": 4, "euler_steps": 10})

    with replay.admitted(owner), open_native() as session:
        response = session.binding.response.__self__
        assert session.selection == "raw" and type(response) is replay.WaveResponse
        native = response.runtime
        assert native.model_identity == replay.read(Path(plan["archived_neutral"]["path"]))["model_identity"]
        assert all(p.device == replay.torch.device("cuda:0") and not p.requires_grad for p in native.model.parameters())

        def render(case, text, seed, voice, profile):
            stem = out / f"{case}-{profile}"
            request = replay.native_request({"text": text}, voice)
            claim = dict(case=case, profile=profile, request=request, seed=seed, raw=raw)
            for previous in map(Path, plan.get("reuse", [])):
                old_stem = previous / stem.name
                result_file = old_stem.with_suffix(".result.json")
                if not result_file.exists():
                    # A committed waveform without a sealed summary needs manual
                    # reconciliation before a retry can repeat that observation.
                    if old_stem.with_suffix(".wav").exists():
                        raise ValueError("unsealed native waveform: " + str(old_stem))
                    continue
                if replay.read(old_stem.with_suffix(".claim.json")) != claim:
                    raise ValueError("previous observation inputs differ")
                result = replay.read(result_file)
                replay.durable_receipts(result)
                side = replay.read(Path(result["native"]["path"]))
                if (result["source_RAW"] != raw or result["arm"] != profile
                    or side["request"] != request or side["seed"] != seed or side["case_id"] != case
                    or side["original_artifact"] != raw or not side["native_EOS"] or side["cap_reached"]
                    or side["selection"] != "raw" or side["weight_EMA"] is not None):
                    raise ValueError("previous observation differs from its claim")
                print(case, profile, "reused", flush=True)
                return result
            opts = dict(seed=seed, case_id=case, path=stem.with_suffix(".wav"), RAW=raw, contract=source, check=owner.check)
            json_first(stem.with_suffix(".claim.json"), claim)
            if profile == "early":
                strengths = [0.75] * 6 + [0.80] * 6 + [0.70] * 6 + [0.75]
                result = timed.render_one(session, native, request, strength=0.75, strengths=strengths, **opts)
            else:
                result = base.render_one(session, native, request, strength=0.0, **opts)
            replay.durable_receipts(result)
            assert result["native_EOS"] and not result["cap_reached"]
            json_first(stem.with_suffix(".result.json"), dict(result, arm=profile))
            print(case, profile, result["generated_patches"], flush=True)
            return result

        if plan.get("construction_device"):
            frozen = plan["parity_archive"]
            replay.verified(frozen["path"], frozen)
            by_case = {row["case_id"]: row for row in replay.read(Path(frozen["path"]))["outputs"]
                       if row["profile"] == "OFF"}
            comparisons = {}
            for case in collection["cases"]:
                expected = by_case[case["id"]]
                if expected["source_RAW"] != raw or expected["seed"] != case["seed"]:
                    raise ValueError("parity case identity differs")
                replay.verified(expected["output"]["path"], expected["output"])
                claim = render(case["id"], case["text"], case["seed"], reference["path"], "parity")
                generated = pcm_digest(claim["output"]["path"])
                if generated != pcm_digest(expected["output"]["path"]):
                    raise ValueError("GPU construction changes archived native OFF " + case["id"])
                comparisons[case["id"]] = generated
            json_first(out / "construction-parity.json", comparisons)
        for design in panel["voice_design"]:
            result = render(design["id"], "(" + design["description"] + ")" + design["text"], design["seed"], "", "design")
            voices[design["id"]] = result["output"]
        json_first(out / "voices.json", voices)
        for i, sentence in enumerate(panel["development"]):
            for speaker in ("bundled", "design-a"):
                case = f"dev-{i+1:02}-{speaker}"
                for arm, seed in [("off", 431), ("second-off", 1431), ("early", 431)]:
                    result = render(case, sentence, seed, voices[speaker]["path"], arm)
                    rows.append(dict(result, speaker=speaker, arm=arm))
    json_first(out / "controls.json", dict(outputs=rows, voices=voices, raw=raw, source=source))


if __name__ == "__main__":
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)
    main(Path(sys.argv[1]))
