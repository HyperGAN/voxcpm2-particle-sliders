"""Original native-EOS executor entry for same-speaker calibration clips."""
import ctypes
import importlib.util
import os
from pathlib import Path
import signal
import sys


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(out):
    import json
    from native_first_io_v1 import json_first, pin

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
    saved = replay.read(Path(plan["saved_audit"]["path"]))
    (raw,) = (row["RAW"] for row in saved["rows"] if row["candidate"] in plan["candidates"])
    replay.verified(raw["path"], raw)
    source = {"official_model_source": plan["official_model_source"], "product_commit": plan["product_commit"]}
    rows = []
    with replay.admitted(owner), replay.open_inference(
        raw["path"], options=plan["native_options"], backend=replay.INFERENCE,
        operation="render", output_type="audio", native_request={
            "text": collection["cases"][0]["text"], "reference_wav": reference["path"], "frames": 4, "euler_steps": 10}
    ) as session:
        response = session.binding.response.__self__
        assert session.selection == "raw" and type(response) is replay.WaveResponse
        native = response.runtime
        assert native.model_identity == replay.read(Path(plan["archived_neutral"]["path"]))["model_identity"]
        assert all(p.device == replay.torch.device("cuda:0") and not p.requires_grad for p in native.model.parameters())
        for case in collection["cases"]:
            # Only the second render seed differs across the OFF noise pair.
            # The whisper pilot holds words, reference, noise and RAW OFF fixed.
            for arm, offset, style, scale in [
                ("zero", 0, "", 0.0), ("second-off", 1000, "", None),
                ("half", 0, "", 0.5), ("whisper-teacher", 0, "(whispered, breathy voice)", None)
            ]:
                path = out / f"{case['id']}-{arm}.wav"
                request = replay.native_request(dict(case, text=style + case["text"]), reference["path"])
                seed = case["seed"] + offset
                json_first(path.with_suffix(".claim.json"), dict(arm=arm, seed=seed, raw=raw, request=request))
                opts = dict(seed=seed, strength=0.0 if scale is None else 0.75 * scale,
                            case_id=case["id"], path=path, RAW=raw, contract=source, check=owner.check)
                if scale is None:
                    result = base.render_one(session, native, request, **opts)
                else:
                    strengths = [scale * x for x in ([0.75]*6 + [0.8]*6 + [0.7]*6 + [0.75])]
                    result = timed.render_one(session, native, request, strengths=strengths, **opts)
                replay.durable_receipts(result)
                assert result["native_EOS"] and not result["cap_reached"] and result["sample_rate"] == 48000
                row = dict(result, arm=arm)
                json_first(path.with_suffix(".result.json"), row)
                rows.append(row)
                print(case["id"], arm, result["generated_patches"], flush=True)
    json_first(out / "controls.json", dict(outputs=rows, raw=raw, source=source))


if __name__ == "__main__":
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)
    main(Path(sys.argv[1]))
