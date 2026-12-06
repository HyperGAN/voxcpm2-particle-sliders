import json

import pytest
import torch
from particle_sliders.inference import open_inference
from particle_sliders.lifecycle import SessionConfig

from voxcpm2_native.waveform import WaveRow, fixed_noise, make_prefix
from voxcpm2_paired import factory


def test_native_waveform_update_full_replay_raw_render(tmp_path, monkeypatch, model_factory):
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "config.json").write_text(
        json.dumps(
            {
                "architecture": "voxcpm2",
                "patch_size": 2,
                "audio_vae_config": {"decoder_rates": [3, 2, 2]},
            }
        )
    )
    training = tmp_path / "train.json"
    training.write_text("{}")
    cfg = SessionConfig(
        factory.BACKEND,
        "native-waveform-test",
        device="cpu",
        model_dir=str(folder),
        revision="a" * 40,
        frames=3,
        euler_steps=2,
        steps=2,
        training_file=str(training),
        teacher_cache=str(tmp_path / "teachers.pt"),
    )

    def load(options):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(219)
            return factory.native_for_model(
                model_factory(), {"fixture": "random official VoxCPM2"}, options
            )

    monkeypatch.setattr(factory, "load_native", load)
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
    with factory.TRAINING.open(cfg) as session:
        game = session.game
        assert game.response_shape == (1, 72)
        assert len(game.backend.slider.names) == 12
        assert game.critic.channels == 1
        for row, condition in zip(game.rows, game.conditions):
            target, neutral = condition.chunk(2)
            assert torch.equal(target, row.target[0]) and torch.equal(neutral, row.neutral[0])
        session.train(stop_after=1)
        full = session.checkpoint()
        expected = session.train()
        raw = session.export_inference(tmp_path / "RAW.pt", selection="raw")
        assert raw["origin"]["pg_version"] == "0.16.2"
        assert any(branch.up.weight.count_nonzero() for branch in game.backend.slider.branches)
        audio = game.backend.response(text="one two", frames=3, euler_steps=2, strength=1.0, seed=20)
        off = game.backend.response(text="one two", frames=3, euler_steps=2, strength=0.0, seed=20)
        assert not torch.equal(audio, off)
    monkeypatch.setattr(
        factory, "native_row", lambda *a, **kw: pytest.fail("teacher repeated during restore")
    )
    with factory.open_training(cfg, resume=full) as replay:
        assert replay.train() == expected
        for name, value in replay.export_inference(selection="raw")["network"].items():
            assert torch.equal(raw["network"][name], value)
    with open_inference(
        raw,
        backend=factory.INFERENCE,
        operation="render",
        output_type="audio",
        options={"model_dir": str(folder), "device": "cpu", "revision": "a" * 40},
        native_request={"text": "one two", "frames": 3, "euler_steps": 2, "seed": 20},
    ) as reopened:
        out = reopened.render(text="one two", frames=3, euler_steps=2, strength=1.0, seed=20)
        assert out.sample_rate == 48000 and torch.equal(out.waveform, audio)

    import soundfile as sf
    from voxcpm2_merge_cli import main

    options = tmp_path / "model.json"
    options.write_text(json.dumps({"model_dir": str(folder), "device": "cpu", "revision": "a" * 40}))
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"text": "one two", "frames": 3, "euler_steps": 2, "seed": 20}))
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
