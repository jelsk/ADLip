"""데이터와 체크포인트 없이 실행하는 CPU 테스트. 학습 성능은 검증하지 않는다."""
import re
import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from losses import LossWeights, compute_losses
from models.generator import TemporalLipGenerator

CONFIGS = sorted((ROOT / "configs").rglob("*.yaml"))


def test_generator_shape_and_params():
    model = TemporalLipGenerator().eval()
    z, audio = torch.randn(2, 16, 4, 12, 12), torch.randn(2, 16, 5, 384)
    with torch.no_grad():
        z_out, delta = model(z, audio)
    assert z_out.shape == delta.shape == z.shape
    assert sum(p.numel() for p in model.parameters()) == 13_158_404


def test_one_training_step():
    torch.manual_seed(0)
    model = TemporalLipGenerator(dim=64)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    z_a, z_b, z_gt = (torch.randn(2, 16, 4, 12, 12) for _ in range(3))
    audio = torch.randn(2, 16, 5, 384)
    out_a, delta_a = model(z_a, audio)
    out_b, delta_b = model(z_b, audio)
    _, delta_zero = model(z_a, torch.zeros_like(audio))
    _, delta_neg = model(z_a, audio.roll(1, 0))
    weights = LossWeights.from_cfg(OmegaConf.load(ROOT / "configs/train_stage1.yaml"))
    loss, _ = compute_losses(dict(
        z_out_A=out_a, z_out_B=out_b, z_gt=z_gt, delta_A=delta_a, delta_B=delta_b,
        delta_zero=delta_zero, delta_neg=delta_neg,
    ), weights)
    before = model.z_unproj.weight.detach().clone()
    loss.backward()
    opt.step()
    assert torch.isfinite(loss)
    assert not torch.equal(before, model.z_unproj.weight)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_config(path):
    cfg = OmegaConf.load(path)
    LossWeights.from_cfg(cfg)
    assert not re.search(r":\s*/", path.read_text()), "절대 경로가 남아 있음"
