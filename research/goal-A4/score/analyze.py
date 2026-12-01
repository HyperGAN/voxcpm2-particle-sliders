"""Join frozen ASR firsts, native sidecars, PCM and pinned speaker embeddings."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
from statistics import mean

import numpy as np

from acoustics import audio, features, wer, words


CALIBRATION_SHA = "392fc9670dfab162d349c4186664f83ecf8761ba95c444ae5664947f74a009d2"


def read(path):
    return json.loads(Path(path).read_text())


def pcm_sha(path):
    with Path(path).open("rb") as source:
        header = source.read(12)
        if header[:4] != b"RIFF" or header[8:] != b"WAVE":
            raise ValueError("expected RIFF WAVE")
        while chunk := source.read(8):
            tag, size = struct.unpack("<4sI", chunk)
            payload = source.read(size)
            if len(payload) != size:
                raise ValueError("truncated WAV chunk")
            if tag == b"data":
                return hashlib.sha256(payload).hexdigest()
            if size % 2:
                source.read(1)
    raise ValueError("missing audio data")


def cosine(left, right):
    # Recompute the denominator in float64 after the stored float32 vectors
    # are decoded. Roundoff on an exactly identical vector can exceed one.
    value = np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.clip(value, -1.0, 1.0))


def calibration(rows, vectors):
    same, cross = [], []
    for index in range(1, 9):
        speaker, other = ("bundled","design-a") if index % 2 else ("design-a","bundled")
        a = vectors[rows[f"dev-{index:02}-{speaker}-off"]["sha256"]]
        b = vectors[rows[f"dev-{index:02}-{speaker}-second-off"]["sha256"]]
        c = vectors[rows[f"dev-{index:02}-{other}-second-off"]["sha256"]]
        same.append(cosine(a, b))
        cross.append(cosine(a, c))
    threshold = min(0.85, (mean(same) + mean(cross)) / 2)
    return {"same":same,"different":cross,"threshold":threshold,
            "correct":sum(x>=threshold for x in same) + sum(x<threshold for x in cross),"pairs":16}


def compare(rows, ids, vectors, base_arm, arm):
    case_values = {}
    for case in ids:
        base, test = rows[case + "-" + base_arm], rows[case + "-" + arm]
        left, right = base["sha256"], test["sha256"]
        comparable = (base["integrity"] == test["integrity"] == "pass" and base["word_count"] == test["word_count"]
                      and base["pace"] is not None and test["pace"] is not None)
        case_values[case] = {
            "pacing": test["pace"]-base["pace"] if comparable else None,
            "whisper": test["whisper"]-base["whisper"] if comparable else None,
            "wer_delta": test["wer"]-base["wer"] if base["wer"] is not None and test["wer"] is not None else None,
            "speaker_cosine": cosine(vectors[left], vectors[right]) if left in vectors and right in vectors else None,
            "pcm_exact": test["pcm_sha256"]==base["pcm_sha256"], "container_exact": left==right}
        if base["integrity"] != "pass":
            # Per-clip observations remain in rows; gated comparisons use a
            # common OFF eligibility set for every arm and every metric.
            case_values[case]["wer_delta"] = None
            case_values[case]["speaker_cosine"] = None
            case_values[case]["excluded"] = "OFF integrity did not pass"
    return case_values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True, help="original four-utterance confirmation directory")
    parser.add_argument("--observer", type=Path, required=True, help="A4 Whisper observer output directory")
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--calibration-receipt", type=Path, help="frozen speaker line from the pre-search development calibration")
    args=parser.parse_args()
    archived=read(args.panel/"verified-result.json")["speech"]
    clips=read(args.observer/"clips.json")
    reused_path = args.observer/"reuse-whisper.json"
    reused = read(reused_path) if reused_path.is_file() else {}
    vectors,rows={},{}
    for clip in clips:
        key=clip["id"]
        desc=clip["audio"]
        path=Path(desc["path"])
        with path.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=desc["sha256"]:
                raise ValueError("waveform changed")
        native=read(clip["sidecar"]["path"])
        sidecar_bytes=Path(clip["sidecar"]["path"]).read_bytes()
        if hashlib.sha256(sidecar_bytes).hexdigest()!=clip["sidecar"]["sha256"]:
            raise ValueError("native sidecar changed")
        first_path=args.observer/"verdicts"/(key+"-first.json")
        if key in reused:
            if first_path.exists():
                raise ValueError("both a prior and a new first measurement exist")
            first_path=args.observer/"reused-firsts"/(key+"-first.json")
            if hashlib.sha256(first_path.read_bytes()).hexdigest()!=reused[key]["first"]["sha256"]:
                raise ValueError("reused Whisper first changed")
        first=archived.get(key) or (read(first_path) if first_path.exists() else {})
        if first and first["archive"]!=desc:
            raise ValueError("ASR input differs from native result")
        transcript=first.get("transcript")
        cosine_path=args.embeddings/(desc["sha256"]+".json") if args.embeddings else None
        if cosine_path and cosine_path.is_file():
            item=read(cosine_path)
            vector=np.asarray(item["embedding"])
            if item["audio_sha256"]!=desc["sha256"] or not math.isclose(np.linalg.norm(vector),1.0,abs_tol=2e-5):
                raise ValueError("invalid embedding")
            vectors[desc["sha256"]]=vector
        effects = {"pace": None, "whisper": None}
        try:
            effects = features(audio(path))
        except ValueError as error:
            if str(error) not in ("no speech energy", "below the pacing instrument's minimum 0.2 s active speech"):
                raise
        integrity = first.get("verdict", "unmeasured")
        if native.get("cap_reached") and integrity != "fail":
            integrity = "unmeasured"
        rows[key]=dict(sha256=desc["sha256"],pcm_sha256=pcm_sha(path),render_seed=clip["seed"],
                       native_patches=native["generated_patches"],effective_strengths=native.get("effective_patch_strengths"),
                       integrity=integrity,coverage=first.get("expected_word_order_fraction"),
                       wer=wer(clip["reference"],transcript) if transcript is not None else None,
                       word_count=len(words(transcript)) if transcript is not None else None,**effects)
    retained=sorted({r["case"] for r in clips if r["case"].startswith("sleepy-")})
    dev=sorted({r["case"] for r in clips if r["case"].startswith("dev-")})
    metrics={}
    for arm in ("zero","second-off","half","constant","early","late","whisper-teacher"):
        if all(case+"-"+arm in rows for case in retained):
            metrics["retained-"+arm]=compare(rows,retained,vectors,"off",arm)
    for arm in ("second-off","zero","half","early","constant"):
        if dev and all(case+"-"+arm in rows for case in dev):
            metrics["development-"+arm]=compare(rows,dev,vectors,"off",arm)
    full_panel = len(dev) == 16 and all(case+"-second-off" in rows for case in dev)
    calibrated = calibration(rows,vectors) if full_panel and len(vectors)==len({r["sha256"] for r in rows.values()}) else None
    result = dict(rows=rows,comparisons=metrics,calibration=calibrated)
    if args.calibration_receipt is not None:
        if hashlib.sha256(args.calibration_receipt.read_bytes()).hexdigest() != CALIBRATION_SHA:
            raise ValueError("speaker calibration receipt differs from frozen development source")
        source = read(args.calibration_receipt)
        frozen = source["metrics"]["calibration"]
        if source["wavlm_revision"] != "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e" or frozen["correct"] < 14:
            raise ValueError("unqualified speaker calibration source")
        result["calibration"] = frozen
        result["calibration_source_sha256"] = CALIBRATION_SHA
        result["current_OFF_calibration_diagnostic"] = calibrated
    print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
