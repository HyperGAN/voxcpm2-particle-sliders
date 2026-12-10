"""Dispatch the native product CLI by the declared recipe and RAW protocol."""

import argparse
import json
from pathlib import Path

from particle_sliders.inference import open_inference, read_inference
from particle_sliders.lifecycle import SessionConfig, atomic_json

from . import JOINT2_PROFILE, JOINT2_PROTOCOL, PROFILE, PROTOCOL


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
    with open_training(config, resume=args.resume) as session:
        args.out.mkdir(parents=True, exist_ok=False)
        session.train(stop_after=stop)
        session.checkpoint(args.out / "FULL.pt")
        session.export_inference(args.out / "RAW.pt", selection="raw")
        atomic_json(
            args.out / "run.json",
            {
                "config": session.config.as_dict(),
                "completed_steps": session.game.completed_steps,
                "selection": "raw",
                "weight_EMA": None,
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
