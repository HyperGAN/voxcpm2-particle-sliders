import json

import pytest
import torch
from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
from particle_sliders.inference import open_inference, read_inference
from particle_sliders.lifecycle import SessionConfig, read_packet

from voxcpm2_native.waveform import WaveRow, fixed_noise, make_prefix
from voxcpm2_paired import factory, joint2


@pytest.mark.parametrize("profile", [joint2, factory], ids=["joint2", "cycle28"])
@pytest.mark.parametrize(
    ("model_factory", "frames", "patch", "rates", "samples"),
    [(None, 3, 2, [3, 2, 2], 72), ("native-waveform-grid", 4, 4, [8, 6, 5, 2, 2, 2], 30720)],
    indirect=["model_factory"],
)
def test_native_waveform_update_full_replay_raw_render(
    tmp_path, monkeypatch, model_factory, frames, patch, rates, samples, profile
):
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "config.json").write_text(
        json.dumps(
            {
                "architecture": "voxcpm2",
                "patch_size": patch,
                "audio_vae_config": {"decoder_rates": rates},
            }
        )
    )
    training = tmp_path / "train.json"
    training.write_text("{}")
    cfg = SessionConfig(
        profile.BACKEND,
        "native-waveform-test",
        device="cpu",
        model_dir=str(folder),
        revision="a" * 40,
        frames=frames,
        euler_steps=2,
        steps=2,
        training_file=str(training),
        teacher_cache=str(tmp_path / "teachers.pt"),
    )

    def load(options):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(219)
            return profile.native_for_model(
                model_factory(), {"fixture": "random official VoxCPM2"}, options
            )

    monkeypatch.setattr(profile, "load_native", load)
    monkeypatch.setattr(
        factory, "read_manifest", lambda path: {"rows": [{"id": i, "split": "train"} for i in (0, 1)]}
    )

    def native_row(model, record, *, frames, steps):
        return WaveRow(
            make_prefix(model, "one two"),
            make_prefix(model, "one two three"),
            fixed_noise(model, frames, 12 + record["id"]),
            steps=steps,
        )

    monkeypatch.setattr(factory, "native_row", native_row)
    with profile.TRAINING.open(cfg) as session:
        game = session.game
        assert game.signature["formulation"]["formulation"] == (
            "particle-joint2-r16-v1" if profile is joint2 else "anima-2b-v2")
        assert game.response_shape == (1, samples)
        assert len(game.backend.slider.names) == 12
        assert game.critic.channels == 1
        for row, condition in zip(game.rows, game.conditions):
            target, neutral = condition.chunk(2)
            assert torch.equal(target, row.target[0]) and torch.equal(neutral, row.neutral[0])
        session.train(stop_after=1)
        full = session.checkpoint()
        expected = session.train()
        raw = session.export_inference(tmp_path / "RAW.pt", selection="raw")
        assert raw["origin"]["pg_version"] == "0.18.1"
        assert any(branch.up.weight.count_nonzero() for branch in game.backend.slider.branches)
        audio = game.backend.response(
            text="one two", frames=frames, euler_steps=2, strength=1.0, seed=20
        )
        off = game.backend.response(
            text="one two", frames=frames, euler_steps=2, strength=0.0, seed=20
        )
        assert not torch.equal(audio, off)
    monkeypatch.setattr(
        factory, "native_row", lambda *a, **kw: pytest.fail("teacher repeated during restore")
    )
    with profile.open_training(cfg, resume=full) as replay:
        assert replay.train() == expected
        for name, value in replay.export_inference(selection="raw")["network"].items():
            assert torch.equal(raw["network"][name], value)
    if profile is joint2 and samples == 72:
        check_cli_delivery(tmp_path, cfg, raw["network"])
    with open_inference(
        raw,
        backend=profile.INFERENCE,
        operation="render",
        output_type="audio",
        options={"model_dir": str(folder), "device": "cpu", "revision": "a" * 40},
        native_request={"text": "one two", "frames": frames, "euler_steps": 2, "seed": 20},
    ) as reopened:
        out = reopened.render(text="one two", frames=frames, euler_steps=2, strength=1.0, seed=20)
        assert out.sample_rate == 48000 and torch.equal(out.waveform, audio)

    import soundfile as sf
    from voxcpm2_merge_cli import main

    options = tmp_path / "model.json"
    options.write_text(json.dumps({"model_dir": str(folder), "device": "cpu", "revision": "a" * 40}))
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps({"text": "one two", "frames": frames, "euler_steps": 2, "seed": 20})
    )
    wav = tmp_path / "paired.wav"
    main(
        [
            "render",
            "--artifact",
            str(tmp_path / "RAW.pt"),
            "--options",
            str(options),
            "--request",
            str(request),
            "--out",
            str(wav),
        ]
    )
    rendered, rate = sf.read(wav, dtype="float32")
    assert rate == 48000 and torch.equal(torch.from_numpy(rendered), audio[0])


def check_cli_delivery(tmp_path, cfg, expected):
    """The native two-step product budget is shorter than its 1024-step optimizer horizon."""
    from voxcpm2_paired.cli import route

    config = tmp_path / "settings.json"
    config.write_text(json.dumps(cfg.as_dict()))
    first, final = tmp_path / "first", tmp_path / "final"
    command = ["train", "--config", str(config), "--out"]
    assert route(command + [str(first), "--stop-after", "1"])
    marker = first / "run.json"
    receipt = json.loads(marker.read_text())
    assert receipt["export_policy"] == EXPORT_V2 and "export_v2" not in receipt
    assert not (first / "RAW.pt.export-v2.json").exists()
    resume = ["--resume", str(first / "FULL.pt")]
    assert route(command + [str(final), *resume])
    completed = json.loads((final / "run.json").read_text())
    proof = verify_receipt(final / "RAW.pt")
    assert proof == completed["export_v2"] and proof["training_sha256"] == completed["training_sha256"]
    assert proof["report"]["num_sites"] == 12
    assert proof["report"]["num_examples"] == 2 and proof["report"]["num_groups"] == 1
    full = read_packet(final / "FULL.pt")["payload"]["game"]["network"]
    assert all(torch.equal(expected[k], value) for k, value in full.items())
    deployed = read_inference(final / "RAW.pt")["network"]
    assert any(not torch.equal(full[k], value) for k, value in deployed.items())
    marker.write_text(json.dumps(dict(receipt, training_sha256="0" * 64)))
    with pytest.raises(ValueError, match="checksum"):
        route(command + [str(tmp_path / "tampered"), *resume])
