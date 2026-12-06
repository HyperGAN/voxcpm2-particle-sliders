"""Keep the native RAW implementation and its recorded source identity intact."""
import argparse
from pathlib import Path
import json
import sys


def main(argv=None):
    from voxcpm2_native.cli import main as native
    argv = sys.argv[1:] if argv is None else argv
    from voxcpm2_paired.cli import route
    if route(argv):
        return
    if argv[:1] != ["render"]:
        return native(argv)

    # Native RAW uses .pt. Dispatch the single-file union through its own
    # reader, then run the same native render and audio writer.
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--artifact", type=Path)
    head, _ = parser.parse_known_args(argv[1:])
    if head.artifact is None or head.artifact.suffix != ".safetensors":
        return native(argv)
    parser = argparse.ArgumentParser(prog="voxcpm2-native render")
    for flag in ("artifact", "options", "request", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args(argv[1:])
    if args.out.exists():
        parser.error("fresh output path required")
    from voxcpm2_merge import merge
    options = json.loads(args.options.read_text())
    request = json.loads(args.request.read_text())
    native_request = {k:v for k,v in request.items() if k not in ("strength", "output_type")}
    with merge.open_inference(args.artifact, options=options, operation="render",
                              strength=request.get("strength", 1.),
                              output_type=request.get("output_type", "audio"),
                              native_request=native_request) as session:
        session.render(**request).save(args.out)
