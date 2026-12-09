"""Native 48 kHz waveform adapter, matched frozen teachers and paired-form session."""

import os
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from particle_sliders import anima_v2 as arch
from particle_sliders.anima_v2_attachment import (
    Cycle28AttentionAdapter,
    NativeConstruction,
    ProjectionSlice,
    open_native_training,
)
from particle_sliders.anima_v2_game import AnimaV2Game
from particle_sliders.engine import _hash
from particle_sliders.field_critic import seed_initialization_rng
from particle_sliders.inference import (
    InferenceBackend,
    InferenceBinding,
    native_identity,
)
from particle_sliders.lifecycle import Binding, Capabilities, SessionConfig
from particle_sliders.response import (
    ResponseBackend,
    ResponseCapabilities,
    ResponseSession,
)

from voxcpm2_native import artifacts, teacher_cache
from voxcpm2_native.contracts import samples
from voxcpm2_native.data import native_row, read_manifest
from voxcpm2_native.factory import WaveResponse, preflight_inference
from voxcpm2_native.finished_audio import generate
from voxcpm2_native.runtime import require_owner
from voxcpm2_native.waveform import VoxCPM2WaveBackend

from . import PROTOCOL

BACKEND = "voxcpm2_native"
HORIZON = 1024
DEFAULTS = {
    "source_profile": arch.PROFILE,
    "pg_version": arch.PG_VERSION,
    "pg_source_profile": arch.PG_SOURCE_PROFILE,
    "penalty_input_domain": "continuous",
    "hosts": ["dit", "lm"],
    "steps": 448,
    "batch": 2,
    "seed": 1,
    "frames": 4,
    "euler_steps": 10,
    "lr": 0.00075,
    "d_lr_mult": 12.0,
    "prior_lr_mult": 40.0,
    "device": "cpu",
}


class WaveCritic(arch.PairedFormCritic):
    """PG sees native [batch,time]; psi sees one mono channel at each position."""

    def __init__(self):
        super().__init__(1, channel_axis=-1)

    def forward(self, response, condition):
        if response.ndim != 2:
            raise ValueError("Expected a batch of native mono waveforms")
        return super().forward(response.unsqueeze(-1), condition)


class Adapter(Cycle28AttentionAdapter):
    def __init__(self, model, hosts):
        roots = {"dit": ("feat_decoder.estimator",), "lm": ("base_lm", "residual_lm")}
        sites = []
        for host in hosts:
            for root in roots[host]:
                groups = {}
                for name, layer in model.get_submodule(root).named_modules():
                    stem, _, terminal = name.rpartition(".")
                    if terminal in ("q_proj", "k_proj", "v_proj", "o_proj"):
                        groups.setdefault(stem, set()).add(terminal)
                        sites.append(ProjectionSlice(root + "." + name, layer))
                if not groups or any(
                    parts != {"q_proj", "k_proj", "v_proj", "o_proj"} for parts in groups.values()
                ):
                    raise ValueError("Incomplete native Q/K/V/O attention group in " + root)
        super().__init__(model, sites)
        self.hosts = tuple(hosts)
        self.to(next(model.parameters()).device)

    def metadata(self):
        return {"geometry": arch.geometry(), "hosts": list(self.hosts), "names": list(self.names)}


def native_for_model(model, identity, options):
    slider = Adapter(model, options["hosts"])
    try:
        native = VoxCPM2WaveBackend(model, slider, model_identity=identity)
        native.owner = require_owner(next(model.parameters()).device)
        return native
    except BaseException:
        slider.close()
        raise


def load_native(options):
    from voxcpm.model.voxcpm2 import VoxCPM2Model

    require_owner(options.get("device", "cpu"))
    identity = artifacts.model_identity(options["model_dir"], options["revision"])
    model = (
        VoxCPM2Model.from_local(
            options["model_dir"], device=options.get("device", "cpu"), optimize=False, training=False
        )
        .requires_grad_(False)
        .eval()
    )
    if (model.audio_vae.sample_rate, model.audio_vae.out_sample_rate) != (16000, 48000):
        raise ValueError("Expected native 16 kHz encoder / 48 kHz decoder")
    return native_for_model(model, identity, options)


def frozen_rows(native, options, *, resume):
    manifest = Path(options["training_file"])
    path = Path(options["teacher_cache"])
    records = [r for r in read_manifest(manifest)["rows"] if r["split"] == "train"]
    if len(records) < 2:
        raise ValueError("The paired game needs two matched training rows")
    identity = {
        "schema": PROTOCOL,
        "model": native.model_identity,
        "manifest": artifacts.sha256(manifest),
        "frames": options["frames"],
        "euler_steps": options["euler_steps"],
        "references": {
            str(p): artifacts.sha256(p)
            for r in records
            for p in (r.get("neutral_reference"), r.get("positive_reference"))
            if p
        },
    }

    def recover():
        packet = torch.load(path, map_location="cpu", weights_only=True)
        if packet.get("identity") != identity or _hash(packet["rows"]) != packet.get("rows_sha256"):
            raise ValueError(
                "VoxCPM2 teacher cache differs from its matched inputs or saved waveforms"
            )
        if len(packet["rows"]) != len(records):
            raise ValueError("VoxCPM2 teacher count differs from its manifest")
        return [teacher_cache._restore(row, native.model) for row in packet["rows"]]

    if path.is_file():
        return recover()
    if resume:
        raise ValueError("FULL resume requires its original teacher cache")
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        native.prepare(
            native_row(native.model, r, frames=options["frames"], steps=options["euler_steps"])
        )
        for r in records
    ]
    state = [teacher_cache._row(row) for row in rows]
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / "rows.pt"
        with pending.open("xb") as stream:
            torch.save({"identity": identity, "rows": state, "rows_sha256": _hash(state)}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            path.hardlink_to(pending)
        except FileExistsError:
            return recover()
    return rows


class Response(WaveResponse):
    def metadata(self):
        return dict(
            self.runtime.metadata(),
            source_profile=arch.PROFILE,
            weight_policy="raw-no-weight-EMA",
            fresh_initialization=self.fresh_initialization,
            penalty_input_domain="continuous",
        )


def validate(options):
    if version("particlegan") != arch.PG_VERSION:
        raise ValueError(f"VoxCPM2 paired training requires ParticleGAN {arch.PG_VERSION}")
    allowed = DEFAULTS.keys() | {
        "model_dir",
        "revision",
        "training_file",
        "teacher_cache",
        "ema_decay",
        "ema",
    }
    if set(options) - allowed or any(options.get(k) is not None for k in ("ema", "ema_decay")):
        raise ValueError("Unknown option or unsupported EMA in VoxCPM2 paired training")
    cfg = DEFAULTS | options
    for key in (
        "source_profile",
        "pg_version",
        "pg_source_profile",
        "penalty_input_domain",
        "batch",
        "lr",
        "d_lr_mult",
        "prior_lr_mult",
    ):
        if cfg[key] != DEFAULTS[key]:
            raise ValueError(f"Invalid {key} for the VoxCPM2 cycle28 profile")
    for key, low, high in (
        ("frames", 1, 64),
        ("euler_steps", 2, 32),
        ("steps", 1, HORIZON),
        ("seed", 0, 2**63 - 101),
    ):
        if type(cfg[key]) is not int or not low <= cfg[key] <= high:
            raise ValueError("Invalid " + key)
    if list(cfg["hosts"]) != DEFAULTS["hosts"]:
        raise ValueError("The fresh profile places Q/K/V/O on native DiT and LM projections")
    if not Path(cfg["teacher_cache"]).is_absolute() or not Path(cfg["training_file"]).is_file():
        raise ValueError("Expected a local training manifest and absolute teacher cache path")
    require_owner(cfg["device"])


def prepare_training(options, *, construction):
    cfg = DEFAULTS | options
    require_owner(cfg["device"])
    device = torch.device(cfg["device"])
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        seed_initialization_rng(cfg["seed"], devices)
        native = load_native(cfg)
        try:
            backend = Response(native)
            rows = frozen_rows(native, cfg, resume=construction.receipt is not None)
            if any(tuple(row.target.shape) != (1, samples(cfg)) for row in rows):
                raise ValueError("Unexpected native waveform length")
            conditions = torch.cat(
                [
                    arch.pair_condition(
                        r.target.unsqueeze(-1), r.neutral.unsqueeze(-1), channel_axis=-1
                    )
                    for r in rows
                ]
            )
            critic = WaveCritic().to(device)
            receipt = construction.initialize(native.slider, critic, backend.model_identity)
            backend.fresh_initialization = receipt
            game = AnimaV2Game(
                backend,
                rows,
                critic,
                particles=native.slider.particles,
                conditions=conditions,
                response_domain="continuous_vector",
                batch_size=2,
                seed=cfg["seed"],
                total_steps=HORIZON,
                recipe_overrides={k: cfg[k] for k in ("lr", "d_lr_mult", "prior_lr_mult")},
            )
            spec = INFERENCE.specification(
                backend,
                model_identity=backend.model_identity,
                protocol=PROTOCOL,
                configuration={
                    "architecture": arch.geometry(),
                    "hosts": cfg["hosts"],
                    "initialization": receipt,
                },
            )
            return Binding(game, backend.close, inference=spec)
        except BaseException:
            native.slider.close()
            raise


def validate_inference(options, spec):
    if (
        set(options) - {"model_dir", "revision", "device"}
        or spec.configuration.get("architecture") != arch.geometry()
        or spec.configuration.get("hosts") != DEFAULTS["hosts"]
        or spec.identity.get("protocol") != PROTOCOL
    ):
        raise ValueError("Unexpected VoxCPM2 cycle28 RAW identity or inference option")
    require_owner(options.get("device", "cpu"))


def prepare_inference(options, spec):
    validate_inference(options, spec)
    native = load_native(dict(options, hosts=spec.configuration["hosts"]))
    try:
        backend = Response(native)
        backend.fresh_initialization = deepcopy(spec.configuration["initialization"])
        return InferenceBinding(
            backend.network,
            native_identity(backend, model_identity=backend.model_identity, protocol=PROTOCOL),
            backend.close,
            response=backend.response,
            render=lambda **request: generate(native, **request),
        )
    except BaseException:
        native.slider.close()
        raise


def capabilities(options):
    width = samples(DEFAULTS | options) if "model_dir" in options else 1
    return ResponseCapabilities(
        "routed_particle_gan",
        "audio",
        "native_mono_waveform",
        "continuous_vector",
        (1, width),
        arch.PG_VERSION,
        arch.PG_SOURCE_PROFILE,
        "continuous",
        base_precisions=("float32", "bfloat16"),
    )


def preflight(options, request, staged):
    construction = staged.get("construction")
    if (
        not isinstance(construction, NativeConstruction)
        or construction.config["options"] != options
        or request["native"]
    ):
        raise ValueError(
            "Use the VoxCPM2 native session opener with explicit fresh or FULL restore intent"
        )


class PairedSession(ResponseSession):
    def train(self, *, stop_after=None, on_step=None):
        budget = self.config.options["steps"]
        stop = budget if stop_after is None else stop_after
        if type(stop) is not int or stop > budget:
            raise ValueError("Requested stop exceeds the VoxCPM2 fit budget")
        return super().train(stop_after=stop, on_step=on_step)


class PairedBackend(ResponseBackend):
    def open(self, config, *, operation="train", **request):
        config = SessionConfig(config.backend, config.cohort, **(DEFAULTS | config.options))
        if operation == "train" and "construction" not in request:
            request["construction"] = NativeConstruction(config.as_dict(), None)
        return super().open(config, operation=operation, **request)

    def _session(self, config, capabilities, binding):
        return PairedSession(config, capabilities, binding)


TRAINING = PairedBackend(
    BACKEND,
    capabilities({}),
    prepare_training,
    validate,
    configure_capabilities=capabilities,
    preflight=preflight,
)
INFERENCE = InferenceBackend(
    BACKEND,
    Capabilities(
        "routed_particle_gan",
        render=True,
        render_outputs=("audio",),
        operations=("response", "render"),
    ),
    prepare_inference,
    validate_inference,
    preflight=preflight_inference,
)


def open_training(config, *, resume=None):
    config = SessionConfig(config.backend, config.cohort, **(DEFAULTS | config.options))
    validate(config.options)
    return open_native_training(TRAINING, config, resume=resume)
