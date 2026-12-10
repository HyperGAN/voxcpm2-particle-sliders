"""The fresh joint2 adapter binds every native Q/K/V/O through one shared net and bank (pure torch)."""
import pytest
import torch
from torch import nn

from particle_sliders.joint2 import PROFILE, JointComparatorCritic, SharedNetBranch, pair_condition
from voxcpm2_paired import JOINT2_PROFILE, JOINT2_PROTOCOL, PROTOCOL, joint2


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(self, name, nn.Linear(width, width, bias=False))

    def forward(self, x):
        return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))


class Stack(nn.Module):
    def __init__(self, width, layers=1):
        super().__init__()
        self.layers = nn.ModuleList(nn.Module() for _ in range(layers))
        for layer in self.layers:
            layer.self_attn = Attention(width)

    def forward(self, x):
        for layer in self.layers:
            x = x + layer.self_attn(x)
        return x


class FakeVoxCPM2(nn.Module):
    """The native DiT estimator and base/residual LM roots that the product binds."""

    def __init__(self, width=8):
        super().__init__()
        self.feat_decoder = nn.Module()
        self.feat_decoder.estimator = Stack(width)
        self.base_lm = Stack(width)
        self.residual_lm = Stack(width)

    def forward(self, x):
        return self.feat_decoder.estimator(self.residual_lm(self.base_lm(x)))


def build():
    torch.manual_seed(3)
    model = FakeVoxCPM2().eval().requires_grad_(False)
    return model, joint2.Adapter(model, joint2.DEFAULTS["hosts"])


def test_fresh_adapter_is_the_shared_net_winner():
    model, adapter = build()
    try:
        assert JOINT2_PROFILE == PROFILE and JOINT2_PROTOCOL != PROTOCOL
        assert joint2.DEFAULTS["source_profile"] == PROFILE
        assert len(adapter.names) == 12
        assert all(isinstance(branch, SharedNetBranch) for branch in adapter.branches)
        assert {id(branch.net) for branch in adapter.branches} == {id(adapter.net)}
        assert tuple(adapter.particles.shape) == (256, 4)
        assert adapter.metadata()["geometry"]["formulation"] == PROFILE
        x = torch.randn(2, 5, 8)
        with adapter.scaled(0.):
            base = model(x)
        assert torch.equal(base, model(x))
    finally:
        adapter.close()


def test_wave_critic_scores_the_target_exactly_zero():
    critic = joint2.WaveCritic()
    assert isinstance(critic, JointComparatorCritic) and critic.channels == 1
    target, neutral = torch.randn(3, 40), torch.randn(3, 40)
    condition = pair_condition(target.unsqueeze(-1), neutral.unsqueeze(-1), channel_axis=-1)
    with torch.no_grad():
        assert torch.equal(critic(torch.zeros_like(target), condition), torch.zeros(3))
    with pytest.raises(ValueError, match="mono"):
        critic(torch.zeros(3, 40, 1), condition)


def test_fresh_validation_refuses_the_archived_profile(tmp_path):
    manifest = tmp_path / "train.json"
    manifest.write_text("{}")
    options = dict(training_file=str(manifest), teacher_cache=str(tmp_path / "teachers.pt"))
    joint2.validate(options)
    with pytest.raises(ValueError, match="source_profile"):
        joint2.validate(dict(options, source_profile="anima-2b-v2"))
