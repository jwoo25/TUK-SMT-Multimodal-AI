"""Offline Unit & Dry-Run Matrix Tests for Phase 2 Model Architectures, Losses, and Training Pipeline.

Verifies completely offline (no 6GB dataset, no pretrained weight downloads):
1. All 4 Vision encoders (``resnet50``, ``efficientnet_b0``, ``convnext_tiny``, ``mobilenet_v3_small``)
   producing unified 256-d embeddings with ``pretrained=False``.
2. All 3 Sensor encoders (``1d_cnn``, ``bi_lstm``, ``transformer``) producing unified 128-d embeddings
   across variable sequence lengths ``T in {1, 5, 12}`` and optional sequence padding masks.
3. Full Cartesian matrix:
   **4 Vision backbones x 3 Sensor backbones x 4 fusion_modes x 2 losses = 96 combinations**
   printing each combination's parameter count (M) and Forward/Backward PASS/FAIL status.
4. Confidence-Aware Gated Fusion tuple output ``(logits, {"g_v": g_v, "g_s": g_s})`` with
   ``0 < g_v, g_s < 1`` and multiclass compatibility.
5. CrossEntropy & FocalLoss (binary & multiclass, ``gamma=2.0``, scalar & vector ``alpha``).
6. ``train.py --dry_run --train_ratio 0.1`` stratified subsampling, Train-only scaler refit,
   zero-leakage assertion, and automatic export of all 6 standard artifacts under ``outputs/<exp_name>/``.

Usage:
    pytest tests/test_models.py -v -s
    python3 -m tests.test_models --dry_run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from src.data.indexing import (
    load_and_split_metadata,
    load_scaler_stats,
    seed_everything,
    verify_no_leakage,
)
from src.data.inspect_classes import inspect_class_distribution
from src.losses import SUPPORTED_LOSSES, FocalLoss, build_loss, compute_class_alpha
from src.models.encoders import (
    SUPPORTED_SENSOR_BACKBONES,
    SUPPORTED_VISION_BACKBONES,
    SensorEncoder,
    VisionEncoder,
)
from src.models.fusion import (
    SUPPORTED_FUSION_MODES,
    build_multimodal_model,
    count_parameters_millions,
    unpack_model_output,
)
from tests.test_pipeline import build_synthetic_smt_dataset
from train import (
    build_arg_parser,
    resolve_config,
    run_training,
    stratified_subsample_records,
)


# =====================================================================
# 1. Vision & Sensor Encoder Unit Tests
# =====================================================================
@pytest.mark.parametrize("vision_backbone", SUPPORTED_VISION_BACKBONES)
def test_vision_encoder_unified_256d_offline(vision_backbone: str) -> None:
    seed_everything(42)
    encoder = VisionEncoder(
        backbone=vision_backbone,
        out_dim=256,
        pretrained=False,
        use_timm=False,
    )
    x = torch.randn(2, 3, 224, 224)
    feat = encoder(x)
    assert feat.shape == (2, 256)
    assert torch.isfinite(feat).all()
    assert encoder.get_target_layer() is not None


@pytest.mark.parametrize("sensor_backbone", SUPPORTED_SENSOR_BACKBONES)
@pytest.mark.parametrize("seq_len", [1, 5, 12])
def test_sensor_encoder_variable_length_and_masking(sensor_backbone: str, seq_len: int) -> None:
    seed_everything(42)
    encoder = SensorEncoder(
        backbone=sensor_backbone,
        in_channels=5,
        out_dim=128,
    )
    x = torch.randn(2, 5, seq_len)

    # Unmasked forward
    feat = encoder(x)
    assert feat.shape == (2, 128)
    assert torch.isfinite(feat).all()

    # Masked forward (simulate variable valid lengths inside padded batch)
    mask = torch.ones((2, seq_len), dtype=torch.bool)
    if seq_len > 1:
        mask[1, -1] = False
    feat_masked = encoder(x, mask=mask)
    assert feat_masked.shape == (2, 128)
    assert torch.isfinite(feat_masked).all()


# =====================================================================
# 2. Loss Function Tests (CE & Binary/Multiclass Focal Loss)
# =====================================================================
def test_focal_loss_matches_ce_at_gamma_zero_and_supports_alpha() -> None:
    seed_everything(42)

    # Binary (C=2) and Multiclass (C=5) equivalence when gamma=0, alpha=None
    for num_classes in (2, 5):
        logits = torch.randn(8, num_classes, requires_grad=True)
        targets = torch.randint(0, num_classes, (8,))

        ce = build_loss("ce", num_classes=num_classes)
        fl_g0 = FocalLoss(gamma=0.0, alpha=None)
        loss_ce = ce(logits, targets)
        loss_fl0 = fl_g0(logits, targets)
        assert torch.allclose(loss_ce, loss_fl0, atol=1e-6)

        # Standard gamma=2.0 must down-weight easy predictions relative to CE
        easy_logits = torch.full((4, num_classes), -4.0)
        easy_targets = torch.zeros(4, dtype=torch.long)
        easy_logits[:, 0] = 4.0
        assert FocalLoss(gamma=2.0)(easy_logits, easy_targets) < ce(easy_logits, easy_targets)

    # Binary scalar alpha (positive defect class weight = 0.75)
    bin_logits = torch.randn(6, 2, requires_grad=True)
    bin_targets = torch.tensor([0, 1, 0, 1, 1, 0], dtype=torch.long)
    bin_fl = build_loss("focal", num_classes=2, gamma=2.0, alpha=0.75)
    bin_loss = bin_fl(bin_logits, bin_targets)
    assert torch.isfinite(bin_loss)
    bin_loss.backward()
    assert bin_logits.grad is not None and torch.isfinite(bin_logits.grad).all()

    # Multiclass per-class alpha vector (from Train-only label frequency helper)
    mc_labels = [0, 0, 0, 0, 1, 1, 2, 3, 4]
    alpha_vec = compute_class_alpha(mc_labels, num_classes=5)
    assert len(alpha_vec) == 5 and alpha_vec[4] > alpha_vec[0]
    mc_logits = torch.randn(6, 5, requires_grad=True)
    mc_targets = torch.tensor([0, 1, 2, 3, 4, 0], dtype=torch.long)
    mc_fl = build_loss("focal", num_classes=5, gamma=2.0, alpha=alpha_vec)
    mc_loss = mc_fl(mc_logits, mc_targets)
    assert torch.isfinite(mc_loss)
    mc_loss.backward()
    assert mc_logits.grad is not None and torch.isfinite(mc_logits.grad).all()


# =====================================================================
# 3. Full 4 x 3 x 4 x 2 Combination Matrix Dry-Run Verification
# =====================================================================
def run_full_combination_matrix_dry_run(
    num_classes: int = 2,
    batch_size: int = 2,
    image_size: int = 224,
    seq_len: int = 5,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Run Forward/Backward dry-run over all 4 Vision x 3 Sensor x 4 Fusion x 2 Loss combos."""
    seed_everything(42)
    dummy_img = torch.randn(batch_size, 3, image_size, image_size)
    dummy_sensor = torch.randn(batch_size, 5, seq_len)
    dummy_labels = torch.randint(0, num_classes, (batch_size,))

    results: List[Dict[str, Any]] = []

    if verbose:
        header = (
            f"{'Vision':<20} | {'Sensor':<12} | {'Fusion':<12} | {'Loss':<6} | "
            f"{'Params (M)':>10} | {'Fwd/Bwd':<8}"
        )
        print("\n" + "=" * len(header))
        print(
            f"[Dry-Run Matrix] 4 Vision x 3 Sensor x 4 Fusion x 2 Loss = "
            f"{len(SUPPORTED_VISION_BACKBONES) * len(SUPPORTED_SENSOR_BACKBONES) * len(SUPPORTED_FUSION_MODES) * len(SUPPORTED_LOSSES)} combinations "
            f"(num_classes={num_classes}, img={tuple(dummy_img.shape)}, sensor={tuple(dummy_sensor.shape)})"
        )
        print("=" * len(header))
        print(header)
        print("-" * len(header))

    for v_bb in SUPPORTED_VISION_BACKBONES:
        for s_bb in SUPPORTED_SENSOR_BACKBONES:
            for f_mode in SUPPORTED_FUSION_MODES:
                model = build_multimodal_model(
                    vision_backbone=v_bb,
                    sensor_backbone=s_bb,
                    fusion_mode=f_mode,
                    num_classes=num_classes,
                    pretrained=False,
                    use_timm=False,
                )
                model.train()
                params_m = count_parameters_millions(model)

                for loss_name in SUPPORTED_LOSSES:
                    criterion = build_loss(
                        loss_name=loss_name,
                        num_classes=num_classes,
                        gamma=2.0,
                        alpha=0.75 if (loss_name == "focal" and num_classes == 2) else None,
                    )
                    model.zero_grad(set_to_none=True)

                    raw_out = model(dummy_img, dummy_sensor)
                    if f_mode == "gated":
                        assert isinstance(raw_out, tuple) and len(raw_out) == 2
                        logits, gates = raw_out
                        assert isinstance(gates, dict) and "g_v" in gates and "g_s" in gates
                        g_v, g_s = gates["g_v"], gates["g_s"]
                        assert g_v.shape == (batch_size, 1)
                        assert g_s.shape == (batch_size, 1)
                        assert torch.all((g_v > 0.0) & (g_v < 1.0))
                        assert torch.all((g_s > 0.0) & (g_s < 1.0))
                    else:
                        logits, gates = unpack_model_output(raw_out)
                        assert gates is None

                    assert logits.shape == (batch_size, num_classes)
                    assert torch.isfinite(logits).all()

                    loss = criterion(logits, dummy_labels)
                    assert torch.isfinite(loss)
                    loss.backward()

                    # Verify every active parameter received finite gradients
                    for name, param in model.named_parameters():
                        if param.requires_grad:
                            assert param.grad is not None, (
                                f"Gradient is None for '{name}' in "
                                f"({v_bb}, {s_bb}, {f_mode}, {loss_name})"
                            )
                            assert torch.isfinite(param.grad).all(), (
                                f"Non-finite gradient for '{name}' in "
                                f"({v_bb}, {s_bb}, {f_mode}, {loss_name})"
                            )

                    row = {
                        "vision_backbone": v_bb,
                        "sensor_backbone": s_bb,
                        "fusion_mode": f_mode,
                        "loss": loss_name,
                        "params_M": round(params_m, 4),
                        "status": "PASS",
                    }
                    results.append(row)
                    if verbose:
                        print(
                            f"{v_bb:<20} | {s_bb:<12} | {f_mode:<12} | {loss_name:<6} | "
                            f"{params_m:>10.3f} | {'PASS':<8}"
                        )

    if verbose:
        print("-" * 80)
        print(f"[Summary] Passed {len(results)} / 96 model-loss combinations.")
    return results


def test_full_4x3x4x2_combination_matrix_dry_run() -> None:
    rows = run_full_combination_matrix_dry_run(num_classes=2, batch_size=2, verbose=True)
    assert len(rows) == 4 * 3 * 4 * 2
    assert all(r["status"] == "PASS" for r in rows)


def test_gated_fusion_multiclass_forward_backward() -> None:
    seed_everything(42)
    model = build_multimodal_model(
        vision_backbone="mobilenet_v3_small",
        sensor_backbone="transformer",
        fusion_mode="gated",
        num_classes=5,
        pretrained=False,
    )
    img = torch.randn(3, 3, 224, 224)
    sensor = torch.randn(3, 5, 8)
    labels = torch.tensor([0, 2, 4], dtype=torch.long)

    logits, gates = model(img, sensor)
    assert logits.shape == (3, 5)
    assert gates["g_v"].shape == (3, 1) and gates["g_s"].shape == (3, 1)
    assert torch.all((gates["g_v"] > 0.0) & (gates["g_v"] < 1.0))
    assert torch.all((gates["g_s"] > 0.0) & (gates["g_s"] < 1.0))

    loss = build_loss("focal", num_classes=5, gamma=2.0)(logits, labels)
    assert torch.isfinite(loss)
    loss.backward()


# =====================================================================
# 4. --train_ratio 0.1 Stratified Subsampling & train.py --dry_run E2E Tests
# =====================================================================
def test_train_ratio_0_1_stratified_subsampling_and_train_dry_run(tmp_path: Path) -> None:
    seed_everything(42)
    data_dir = build_synthetic_smt_dataset(
        tmp_path / "smt_data",
        n_train_pool=100,  # 80 Train / 20 Val -> train_ratio=0.1 yields 8 stratified Train samples
        n_test=20,
        seq_len=5,
    )
    class_map_path = tmp_path / "configs" / "class_map.json"
    inspect_class_distribution(
        data_dir=data_dir,
        output_csv=tmp_path / "outputs" / "class_distribution.csv",
        class_map_path=class_map_path,
        max_workers=2,
        show_progress=False,
    )

    # 1) Direct stratified_subsample_records check at train_ratio=0.1
    bundle = load_and_split_metadata(
        data_dir=data_dir,
        seed=42,
        val_ratio=0.2,
        sensor_seq_len=5,
        max_workers=2,
        show_progress=False,
    )
    assert len(bundle.train_records) == 80
    assert len(bundle.val_records) == 20
    assert len(bundle.test_records) == 20

    sub_train = stratified_subsample_records(
        train_records=bundle.train_records,
        train_ratio=0.1,
        task="binary",
        seed=42,
    )
    assert len(sub_train) == 8
    n_def = sum(r["binary_label"] for r in sub_train)
    n_nor = len(sub_train) - n_def
    # Original split is 50/50 -> 10% stratified subset must preserve 4 normal / 4 defect
    assert n_def == 4 and n_nor == 4
    verify_no_leakage(sub_train, bundle.val_records, bundle.test_records)

    # 2) End-to-end train.py --dry_run with --train_ratio 0.1 (binary & multiclass)
    out_root = tmp_path / "outputs"
    for task in ("binary", "multiclass"):
        exp_name = f"dryrun_{task}_ratio10_gated_focal"
        argv = [
            "--config",
            "configs/default.yaml",
            "--exp_name",
            exp_name,
            "--data_dir",
            str(data_dir),
            "--output_dir",
            str(out_root),
            "--class_map_path",
            str(class_map_path),
            "--task",
            task,
            "--vision_backbone",
            "mobilenet_v3_small",
            "--sensor_backbone",
            "1d_cnn",
            "--fusion_mode",
            "gated",
            "--loss",
            "focal",
            "--focal_alpha",
            "auto",
            "--use_aug",
            "--train_ratio",
            "0.1",
            "--epochs",
            "1",
            "--batch_size",
            "4",
            "--dry_run",
        ]
        args = build_arg_parser().parse_args(argv)
        cfg = resolve_config(args)
        assert cfg["model"]["pretrained"] is False  # --dry_run forces offline mode
        assert cfg["train"]["train_ratio"] == pytest.approx(0.1)
        assert cfg["train"]["use_aug"] is True

        report = run_training(cfg, show_progress=False)

        exp_dir = out_root / exp_name
        required_files = [
            "config.yaml",
            "scaler_stats.json",
            "history.csv",
            "best_model.pt",
            "confusion_matrix.png",
            "eval_report.json",
        ]
        for fname in required_files:
            fpath = exp_dir / fname
            assert fpath.exists() and fpath.stat().st_size > 0, f"Missing artifact: {fpath}"

        # Verify Train-only scaler was fit strictly on the 10% subsampled train set (8 samples)
        _, _, scaler_payload = load_scaler_stats(exp_dir / "scaler_stats.json")
        assert scaler_payload["fit_split"] == "train_only"
        assert scaler_payload["num_train_samples"] == 8

        # Verify eval_report.json & gated stats
        with open(exp_dir / "eval_report.json", "r", encoding="utf-8") as f:
            saved_report = json.load(f)
        assert saved_report["train_ratio"] == pytest.approx(0.1)
        assert saved_report["split_counts"]["train_full"] == 80
        assert saved_report["split_counts"]["train_used"] == 8
        assert saved_report["split_counts"]["val"] == 20
        assert saved_report["split_counts"]["test_sealed"] == 20
        assert saved_report["test_metrics"]["gate_stats"] is not None
        assert 0.0 < saved_report["test_metrics"]["gate_stats"]["g_v_mean"] < 1.0
        assert 0.0 < saved_report["test_metrics"]["gate_stats"]["g_s_mean"] < 1.0
        assert report["exp_name"] == exp_name

        # Verify history.csv & best_model.pt load cleanly
        hist_df = pd.read_csv(exp_dir / "history.csv")
        assert len(hist_df) == 1
        assert {"val_f1", "val_g_v_mean", "val_g_s_mean"}.issubset(set(hist_df.columns))

        ckpt = torch.load(exp_dir / "best_model.pt", map_location="cpu", weights_only=False)
        assert ckpt["task"] == task
        assert ckpt["fusion_mode"] == "gated"
        assert "model_state_dict" in ckpt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(
        description="Run SMT Phase 2 model/loss/training offline dry-run verification suite."
    )
    cli.add_argument(
        "--dry_run",
        action="store_true",
        help="Run full 4x3x4x2 matrix & train.py --train_ratio 0.1 offline dry-run tests",
    )
    cli.parse_args()
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
