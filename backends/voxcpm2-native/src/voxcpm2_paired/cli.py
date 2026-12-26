"""Dispatch the native product CLI by the declared recipe and RAW protocol."""

import argparse
import json
from pathlib import Path

from particle_sliders.inference import open_inference, read_inference
from particle_sliders.lifecycle import SessionConfig, atomic_json

from . import JOINT2_PROFILE, JOINT2_PROTOCOL, PROFILE, PROTOCOL


def export_policy(resume):
    from particle_sliders.export_v2 import EXPORT_V2
    from voxcpm2_native.artifacts import sha256

    if resume is None:
        return EXPORT_V2
    marker = resume.with_name("run.json")
    if resume.name != "FULL.pt" or not marker.is_file():
        return None
    saved = json.loads(marker.read_text())
    if "export_policy" not in saved:
        return None
    if saved["export_policy"] != EXPORT_V2 or saved.get("training_sha256") != sha256(resume):
        raise ValueError("VoxCPM2 export policy or FULL checksum differs from its receipt")
    return EXPORT_V2


def deliver(session, output, policy):
    from voxcpm2_native.artifacts import sha256

    full = output / "FULL.pt"
    raw = output / "RAW.pt"
    session.checkpoint(full)
    delivery = {}
    if policy:
        delivery.update(export_policy=policy, training_sha256=sha256(full))
    # The product's fit budget can be shorter than its fixed optimizer horizon.
    if policy and session.game.completed_steps == session.config.options["steps"]:
        from particle_sliders.export_v2 import export_weights, verify_receipt, write_receipt

        def group(_, prepared):
            return tuple(prepared.row.neutral.tokens.flatten().tolist())

        # The game exposes flattened parameters. The native slider owns the live branches.
        with export_weights(session.game, adapter=session.game.backend.slider, policy=policy,
                            groups=group, observation=session.binding.observation) as proof:
            session.export_inference(raw, selection="raw")
        write_receipt(raw, dict(proof, training_sha256=delivery["training_sha256"]))
        delivery["export_v2"] = verify_receipt(raw)
    else:
        session.export_inference(raw, selection="raw")
    return delivery


def train(args, profile=JOINT2_PROFILE):
    if profile == JOINT2_PROFILE:
        from .joint2 import DEFAULTS, open_training
    else:
        from .factory import DEFAULTS, open_training

    config = SessionConfig.from_dict(json.loads(args.config.read_text()))
    stop = (
        config.options.get("steps", DEFAULTS["steps"]) if args.stop_after is None else args.stop_after
    )
    if (
        args.out.exists()
        or type(stop) is not int
        or not 1 <= stop <= config.options.get("steps", DEFAULTS["steps"])
    ):
        raise ValueError("Expected a fresh output directory and stop within the requested budget")
    policy = export_policy(args.resume) if profile == JOINT2_PROFILE else None
    with open_training(config, resume=args.resume) as session:
        args.out.mkdir(parents=True, exist_ok=False)
        session.train(stop_after=stop)
        delivery = deliver(session, args.out, policy)
        atomic_json(
            args.out / "run.json",
            {
                "config": session.config.as_dict(),
                "completed_steps": session.game.completed_steps,
                "selection": "raw",
                "weight_EMA": None,
                **delivery,
            },
        )


def route(argv):
    if argv[:1] == ["train"]:
        parser = argparse.ArgumentParser(prog="voxcpm2-native train")
        parser.add_argument("--config", type=Path, required=True)
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument("--resume", type=Path)
        parser.add_argument("--stop-after", type=int)
        args = parser.parse_args(argv[1:])
        options = json.loads(args.config.read_text())["options"]
        # Fresh fits default to the joint2 winner; archived cycle28 configs keep their factory.
        profile = options.get("source_profile", JOINT2_PROFILE)
        if profile in (JOINT2_PROFILE, PROFILE):
            train(args, profile)
            return True
    elif argv[:1] == ["render"]:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--artifact", type=Path)
        head, _ = parser.parse_known_args(argv[1:])
        if head.artifact is None or head.artifact.suffix == ".safetensors":
            return False
        packet = read_inference(head.artifact)
        protocol = packet["specification"]["identity"]["protocol"]
        if protocol not in (JOINT2_PROTOCOL, PROTOCOL):
            return False
        parser = argparse.ArgumentParser(prog="voxcpm2-native render")
        for option in ("artifact", "out", "request", "options"):
            parser.add_argument("--" + option, type=Path, required=True)
        args = parser.parse_args(argv[1:])
        if args.out.exists():
            raise FileExistsError(args.out)
        request = json.loads(args.request.read_text())
        native = {k: v for k, v in request.items() if k not in ("strength", "output_type")}
        if protocol == JOINT2_PROTOCOL:
            from .joint2 import INFERENCE
        else:
            from .factory import INFERENCE

        with open_inference(
            packet,
            options=json.loads(args.options.read_text()),
            backend=INFERENCE,
            operation="render",
            strength=request.get("strength", 1.0),
            output_type="audio",
            native_request=native,
        ) as session:
            session.render(**request).save(args.out)
        return True
    return False
