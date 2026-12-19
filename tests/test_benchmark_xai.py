"""Offline Dry-Run Verification Suite for Phase 3 (Degradation Benchmark, XAI, Evaluate, ONNX).

Verifies completely offline using synthetic AI-Hub SMT datasets and dummy checkpoints
(no 6GB dataset, no pretrained weight downloads):
1. ``src/benchmark/degradation.py``:
   - Sealed Test set loading (0 duplicates, Validation-only).
   - Bit-for-bit deterministic reproducibility (``seed=42``) across all 5 degradations
     (``gaussian_blur``, ``illumination_shift``, ``sensor_noise``, ``channel_dropout``,
     ``sensor_full_dropout``) and severities ``1, 2, 3``, independent of iteration order.
2. ``src/xai/gradcam.py``:
   - Grad-CAM heatmap generation via ``VisionEncoder.get_target_layer()`` across all
     4 Vision backbones, RGB overlay PNG saving, and activation area ratio calculation.
   - 5-sensor ``±σ`` deviation calculation from Train-only ``scaler_stats.json`` and
     JSON summary export.
3. ``evaluate.py``:
   - Clean + Harsh-Environment batch evaluation exporting ``robustness_summary.csv``,
     ``robustness_summary.json`` (including ΔF1 and Δg_v/Δg_s), and ``fn_analysis.csv``
     with fine-grained defect labels, predicted probabilities, and gate weights.
4. ``export_onnx.py``:
   - ONNX ``opset=17`` export for FP32, FP16 (GPU artifact), and INT8 (Dynamic Quantization, CPU).
   - ``batch=1`` warm-up latency benchmark, file size (MB), params (M), and Test F1 comparison
     exported to ``benchmark_latency.csv``.

Usage:
    pytest tests/test_benchmark_xai.py -v -s
    python3 -m tests.test_benchmark_xai --dry_run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import numpy as np
import onnx
import pandas as pd
import pytest
import torch
from PIL import Image

import evaluate as eval_mod
import export_onnx as onnx_mod
from src.benchmark import degradation as deg_mod
from src.data.indexing import (
    SENSOR_FEATURES,
    load_and_split_metadata,
    save_scaler_stats,
    seed_everything,
)
from src.data.inspect_classes import inspect_class_distribution
from src.models.encoders import SUPPORTED_VISION_BACKBONES
from src.models.fusion import build_multimodal_model
from src.xai import gradcam as xai_mod
from tests.test_pipeline import build_synthetic_smt_dataset


def _make_dummy_checkpoint_with_fn(
    ckpt_path: Path,
    scaler_stats_path: Path,
    sensor_mean: np.ndarray,
    sensor_std: np.ndarray,
    task: str = "binary",
    num_classes: int = 2,
    class_names: Tuple[str, ...] = ("Normal (0)", "Defect (1)"),
    fusion_mode: str = "gated",
    force_predict_class_zero: bool = True,
) -> Path:
    """Create a lightweight offline checkpoint; optionally bias classifier to induce FNs."""
    seed_everything(42)
    model = build_multimodal_model(
        vision_backbone="mobilenet_v3_small",
        sensor_backbone="1d_cnn",
        fusion_mode=fusion_mode,
        num_classes=num_classes,
        pretrained=False,
    )
    if force_predict_class_zero:
        # Bias final linear layer toward class 0 (Normal) so Defect test samples become FNs
        final_linear = model.classifier[-1]
        assert isinstance(final_linear, torch.nn.Linear)
        with torch.no_grad():
            final_linear.weight.mul_(0.01)
            final_linear.bias.zero_()
            final_linear.bias[0] = 5.0

    save_scaler_stats(
        save_path=scaler_stats_path,
        sensor_mean=sensor_mean,
        sensor_std=sensor_std,
        sensor_features=SENSOR_FEATURES,
        num_train_samples=32,
    )

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": 1,
            "best_val_f1": 0.75,
            "task": task,
            "num_classes": num_classes,
            "class_names": list(class_names),
            "vision_backbone": "mobilenet_v3_small",
            "sensor_backbone": "1d_cnn",
            "fusion_mode": fusion_mode,
            "sensor_mean": sensor_mean.tolist(),
            "sensor_std": sensor_std.tolist(),
            "config": {
                "data": {
                    "task": task,
                    "image_size": 224,
                    "sensor_seq_len": 5,
                    "sensor_features": list(SENSOR_FEATURES),
                },
                "model": {
                    "vision_backbone": "mobilenet_v3_small",
                    "sensor_backbone": "1d_cnn",
                    "fusion_mode": fusion_mode,
                    "vision_out_dim": 256,
                    "sensor_out_dim": 128,
                    "dropout": 0.3,
                    "pretrained": False,
                    "use_timm": False,
                },
            },
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    return ckpt_path


# =====================================================================
# 1. Degradation Benchmark Determinism & Severity Semantics Tests
# =====================================================================
def test_degradation_deterministic_reproducibility(tmp_path: Path) -> None:
    seed_everything(42)
    data_dir = build_synthetic_smt_dataset(tmp_path / "smt_data", n_train_pool=20, n_test=10, seq_len=5)
    bundle = load_and_split_metadata(data_dir, seed=42, max_workers=2, show_progress=False)
    test_records = deg_mod.load_sealed_test_records(data_dir, max_workers=2, show_progress=False)

    assert len(test_records) == 10
    assert [r["id"] for r in test_records] == [r["id"] for r in bundle.test_records]

    clean_ds = deg_mod.DegradedSMTTestDataset(
        records=test_records,
        sensor_mean=bundle.sensor_mean,
        sensor_std=bundle.sensor_std,
        degradation="clean",
        severity=0,
        seed=42,
    )
    clean_img0, clean_sen0, _ = clean_ds[0]

    # Verify exact bit-for-bit reproducibility across all 5 degradations x severities 1, 2, 3
    for deg_name in deg_mod.ALL_DEGRADATIONS:
        prev_noise_diff = -1.0
        for sev in deg_mod.VALID_SEVERITIES:
            ds_a = deg_mod.DegradedSMTTestDataset(
                records=test_records,
                sensor_mean=bundle.sensor_mean,
                sensor_std=bundle.sensor_std,
                degradation=deg_name,
                severity=sev,
                seed=42,
            )
            ds_b = deg_mod.DegradedSMTTestDataset(
                records=list(reversed(test_records)),  # Reversed order must still match per sample ID!
                sensor_mean=bundle.sensor_mean,
                sensor_std=bundle.sensor_std,
                degradation=deg_name,
                severity=sev,
                seed=42,
            )

            img_a0, sen_a0, lbl_a0 = ds_a[0]
            img_b_last, sen_b_last, lbl_b_last = ds_b[len(test_records) - 1]
            assert torch.equal(img_a0, img_b_last), f"Order-dependent image degradation: {deg_name} s={sev}"
            assert torch.equal(sen_a0, sen_b_last), f"Order-dependent sensor degradation: {deg_name} s={sev}"
            assert int(lbl_a0) == int(lbl_b_last)

            if deg_name == "gaussian_blur":
                assert not torch.equal(img_a0, clean_img0)
                assert torch.equal(sen_a0, clean_sen0)
            elif deg_name == "illumination_shift":
                assert not torch.equal(img_a0, clean_img0)
                assert torch.equal(sen_a0, clean_sen0)
            elif deg_name == "occlusion":
                assert not torch.equal(img_a0, clean_img0)
                assert torch.equal(sen_a0, clean_sen0)
            elif deg_name == "sensor_noise":
                assert torch.equal(img_a0, clean_img0)
                diffs = [
                    float(torch.linalg.norm(ds_a[i][1] - clean_ds[i][1]).item())
                    for i in range(len(test_records))
                ]
                diff_norm = float(np.mean(diffs))
                assert diff_norm > prev_noise_diff
                prev_noise_diff = diff_norm
            elif deg_name == "channel_dropout":
                assert torch.equal(img_a0, clean_img0)
                zero_channels = int((sen_a0.abs().sum(dim=1) == 0).sum().item())
                assert zero_channels == sev
            elif deg_name == "sensor_full_dropout":
                assert torch.equal(img_a0, clean_img0)
                assert torch.all(sen_a0 == 0.0)

    # Occlusion area ratio (~10%, ~25%, ~40%) and black vs mean fill verification
    grad_img_arr = np.tile(np.linspace(20, 230, 224, dtype=np.uint8)[None, :, None], (224, 1, 3))
    grad_pil = Image.fromarray(grad_img_arr, mode="RGB")
    expected_ratios = {1: 0.10, 2: 0.25, 3: 0.40}
    for sev, target_ratio in expected_ratios.items():
        occ_black, meta_black = deg_mod.apply_image_degradation(
            grad_pil, "occlusion", severity=sev, seed=42, sample_key="occ_sample_0", occlusion_fill="black"
        )
        assert meta_black["target_area_ratio"] == pytest.approx(target_ratio)
        assert meta_black["actual_area_ratio"] == pytest.approx(target_ratio, abs=0.015)
        x0, y0, pw, ph = meta_black["bbox"]
        occ_black_arr = np.asarray(occ_black)
        assert np.all(occ_black_arr[y0 : y0 + ph, x0 : x0 + pw] == 0)

        occ_mean, meta_mean = deg_mod.apply_image_degradation(
            grad_pil, "occlusion", severity=sev, seed=42, sample_key="occ_sample_0", occlusion_fill="mean"
        )
        assert meta_mean["bbox"] == meta_black["bbox"]
        expected_mean_rgb = np.rint(grad_img_arr.mean(axis=(0, 1))).astype(np.uint8)
        occ_mean_arr = np.asarray(occ_mean)
        assert np.all(occ_mean_arr[y0 : y0 + ph, x0 : x0 + pw] == expected_mean_rgb)

    # Explicit channel_dropout targeting named channels
    s_in = np.ones((5, 5), dtype=np.float32) * 2.5
    s_drop, meta = deg_mod.apply_sensor_degradation(
        s_in,
        degradation="channel_dropout",
        severity=2,
        seed=42,
        sample_key="sample_0",
        dropout_channels=["vibration", "noise"],
    )
    assert meta["dropped_indices"] == [2, 4]
    assert np.all(s_drop[2] == 0.0) and np.all(s_drop[4] == 0.0)
    assert np.all(s_drop[0] == 2.5)

    # Overexposure vs underexposure illumination_shift check
    base_pil = Image.fromarray(np.full((64, 64, 3), 100, dtype=np.uint8), mode="RGB")
    bright_pil = deg_mod.degrade_image(
        base_pil, "illumination_shift", severity=2, seed=42, illumination_mode="overexposure"
    )
    dark_pil = deg_mod.degrade_image(
        base_pil, "illumination_shift", severity=2, seed=42, illumination_mode="underexposure"
    )
    assert float(np.asarray(bright_pil).mean()) > 100.0
    assert float(np.asarray(dark_pil).mean()) < 100.0

    # Standalone CLI dry-run verification
    cli_out = tmp_path / "deg_cli"
    manifest = deg_mod.main(
        [
            "--dry_run",
            "--degradation",
            "gaussian_blur",
            "--severity",
            "2",
            "--seed",
            "42",
            "--output_dir",
            str(cli_out),
            "--num_preview",
            "2",
        ]
    )
    assert manifest["deterministic_verified"] is True
    assert len(manifest["preview_files"]) == 2
    for p in manifest["preview_files"]:
        assert Path(p).exists() and Path(p).stat().st_size > 0


# =====================================================================
# 2. Grad-CAM Visual XAI & 5-Sensor ±σ Analysis Tests
# =====================================================================
@pytest.mark.parametrize("vision_backbone", SUPPORTED_VISION_BACKBONES)
def test_gradcam_all_vision_backbones_and_area_ratio(vision_backbone: str) -> None:
    seed_everything(42)
    model = build_multimodal_model(
        vision_backbone=vision_backbone,
        sensor_backbone="1d_cnn",
        fusion_mode="gated",
        num_classes=2,
        pretrained=False,
    )
    img = torch.randn(1, 3, 224, 224)
    sensor = torch.randn(1, 5, 5)

    with xai_mod.MultimodalGradCAM(model) as cam:
        res = cam.generate(img_tensor=img, sensor_tensor=sensor, target_class=1, activation_threshold=0.5)

    heatmap = res["heatmap"]
    assert heatmap.shape == (224, 224)
    assert np.isfinite(heatmap).all()
    assert float(heatmap.min()) >= 0.0 and float(heatmap.max()) <= 1.0 + 1e-6

    stats = res["activation_stats"]
    assert 0.0 <= stats["activation_area_ratio"] <= 1.0
    assert res["gates"] is not None
    assert 0.0 < res["gates"]["g_v"] < 1.0
    assert 0.0 < res["gates"]["g_s"] < 1.0

    # Higher threshold must yield <= activation area ratio
    low_ratio = xai_mod.compute_activation_area_ratio(heatmap, threshold=0.2)["activation_area_ratio"]
    high_ratio = xai_mod.compute_activation_area_ratio(heatmap, threshold=0.8)["activation_area_ratio"]
    assert low_ratio >= high_ratio


def test_gradcam_sensor_only_raises_and_sensor_sigma_export(tmp_path: Path) -> None:
    seed_everything(42)
    sensor_only_model = build_multimodal_model(
        sensor_backbone="1d_cnn",
        fusion_mode="sensor_only",
        num_classes=2,
        pretrained=False,
    )
    with pytest.raises(ValueError, match="VisionEncoder"):
        xai_mod.MultimodalGradCAM(sensor_only_model)

    # Save Train-only scaler_stats.json and verify exact ±σ calculation
    mean = np.array([25.0, 50.0, 0.30, 0.020, 70.0], dtype=np.float32)
    std = np.array([2.0, 5.0, 0.05, 0.005, 4.0], dtype=np.float32)
    scaler_path = save_scaler_stats(tmp_path / "scaler_stats.json", mean, std, SENSOR_FEATURES, 100)

    # Inject -2.5σ on temperature (t=1) and +3.0σ on vibration (t=3)
    raw_sensor = np.repeat(mean[:, None], 5, axis=1).astype(np.float32)
    raw_sensor[0, 1] = mean[0] - 2.5 * std[0]  # temperature: -2.50σ
    raw_sensor[2, 3] = mean[2] + 3.0 * std[2]  # vibration: +3.00σ

    dev_raw = xai_mod.compute_sensor_deviations(
        raw_sensor, scaler_stats=scaler_path, is_standardized=False, anomaly_sigma_threshold=2.0
    )
    assert dev_raw["most_deviated_sensor"] == "vibration"
    assert dev_raw["max_abs_sigma"] == pytest.approx(3.0, abs=1e-3)
    assert set(dev_raw["anomalous_sensors"]) == {"temperature", "vibration"}
    assert dev_raw["sensors"]["temperature"]["z_peak_signed"] == pytest.approx(-2.5, abs=1e-3)
    assert dev_raw["sensors"]["temperature"]["direction"] == "low"
    assert dev_raw["sensors"]["vibration"]["z_peak_signed"] == pytest.approx(3.0, abs=1e-3)
    assert dev_raw["sensors"]["vibration"]["direction"] == "high"
    assert dev_raw["sensors"]["vibration"]["formatted_sigma"] == "+3.00σ"

    # Standardized input mode must yield identical ±σ results
    z_sensor = (raw_sensor - mean[:, None]) / std[:, None]
    dev_std = xai_mod.compute_sensor_deviations(
        z_sensor, scaler_stats=scaler_path, is_standardized=True, anomaly_sigma_threshold=2.0
    )
    assert dev_std["sensors"]["vibration"]["z_peak_signed"] == pytest.approx(3.0, abs=1e-3)

    # Full CLI --dry_run test: saves overlay PNG and XAI JSON summary
    xai_out = tmp_path / "xai_dryrun"
    summary = xai_mod.main(["--dry_run", "--output_dir", str(xai_out), "--sample_id", "pcb_001"])
    overlay_path = Path(summary["visual_xai"]["overlay_path"])
    summary_json = Path(summary["summary_json_path"])
    assert overlay_path.exists() and overlay_path.stat().st_size > 0
    assert summary_json.exists() and summary_json.stat().st_size > 0
    with Image.open(overlay_path) as ov:
        assert ov.mode == "RGB" and ov.size == (224, 224)
    with open(summary_json, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    assert set(loaded["sensor_xai"]["sensors"].keys()) == set(SENSOR_FEATURES)


# =====================================================================
# 3. evaluate.py Robustness Benchmark & FN Error Anatomy Tests
# =====================================================================
def test_evaluate_robustness_and_fn_analysis_dry_run(tmp_path: Path) -> None:
    seed_everything(42)
    data_dir = build_synthetic_smt_dataset(tmp_path / "smt_data", n_train_pool=30, n_test=12, seq_len=5)
    bundle = load_and_split_metadata(data_dir, seed=42, max_workers=2, show_progress=False)

    # Binary checkpoint biased toward class 0 so every Defect test sample becomes an FN
    ckpt_dir = tmp_path / "exp_binary_gated"
    ckpt_path = _make_dummy_checkpoint_with_fn(
        ckpt_path=ckpt_dir / "best_model.pt",
        scaler_stats_path=ckpt_dir / "scaler_stats.json",
        sensor_mean=bundle.sensor_mean,
        sensor_std=bundle.sensor_std,
        task="binary",
        num_classes=2,
        fusion_mode="gated",
        force_predict_class_zero=True,
    )

    eval_out = tmp_path / "eval_binary_out"
    report = eval_mod.run_comprehensive_evaluation(
        checkpoint_path=ckpt_path,
        data_dir=data_dir,
        output_dir=eval_out,
        severities=[1, 2],
        seed=42,
        batch_size=4,
        num_workers=0,
        parse_workers=2,
        show_progress=False,
    )

    summary_csv = eval_out / "robustness_summary.csv"
    summary_json = eval_out / "robustness_summary.json"
    fn_csv = eval_out / "fn_analysis.csv"
    threshold_csv = eval_out / "threshold_analysis.csv"
    fp_boundary_csv = eval_out / "fp_boundary_cases.csv"
    assert (
        summary_csv.exists()
        and summary_json.exists()
        and fn_csv.exists()
        and threshold_csv.exists()
        and fp_boundary_csv.exists()
    )

    df_sum = pd.read_csv(summary_csv)
    # 1 clean + 5 degradations * 2 severities + 1 sensor_full_dropout = 12 conditions
    assert len(df_sum) == 12
    assert {"occlusion_s1", "occlusion_s2"}.issubset(set(df_sum["condition"].tolist()))
    expected_cols = {
        "condition",
        "degradation",
        "severity",
        "accuracy",
        "precision",
        "recall",
        "binary_f1",
        "macro_f1",
        "f1",
        "roc_auc",
        "delta_f1",
        "g_v_mean",
        "g_s_mean",
        "delta_g_v",
        "delta_g_s",
        "fn_count",
        "fp_count",
    }
    assert expected_cols.issubset(set(df_sum.columns))
    clean_row = df_sum[df_sum["condition"] == "clean"].iloc[0]
    assert float(clean_row["delta_f1"]) == pytest.approx(0.0)
    assert float(clean_row["delta_g_v"]) == pytest.approx(0.0)
    assert float(clean_row["delta_g_s"]) == pytest.approx(0.0)
    assert int(clean_row["fp_count"]) == 0

    # threshold_analysis.csv must have 17 rows (0.10 to 0.90 step 0.05) with full schema
    df_thr = pd.read_csv(threshold_csv)
    assert len(df_thr) == 17
    assert list(df_thr.columns) == eval_mod.THRESHOLD_ANALYSIS_COLUMNS
    assert df_thr["threshold"].iloc[0] == pytest.approx(0.10)
    assert df_thr["threshold"].iloc[-1] == pytest.approx(0.90)

    # fp_boundary_cases.csv must preserve full header schema even when 0 cases
    df_fpb = pd.read_csv(fp_boundary_csv)
    assert list(df_fpb.columns) == eval_mod.FP_BOUNDARY_COLUMNS

    # All 6 defect test samples (out of 12 balanced samples) must be extracted into fn_analysis.csv
    df_fn = pd.read_csv(fn_csv)
    expected_defects = sum(r["binary_label"] for r in bundle.test_records)
    assert len(df_fn) == expected_defects and len(df_fn) > 0
    assert set(eval_mod.FN_ANALYSIS_COLUMNS).issubset(set(df_fn.columns))
    assert (df_fn["g_v"] > 0.0).all() and (df_fn["g_v"] < 1.0).all()
    assert (df_fn["g_s"] > 0.0).all() and (df_fn["g_s"] < 1.0).all()
    assert df_fn["true_defect_label"].str.contains("불량").all()
    assert report["fn_summary"]["total_fn"] == expected_defects

    # Multiclass evaluation check with class_map.json
    cmap_path = tmp_path / "class_map.json"
    _, class_map = inspect_class_distribution(
        data_dir=data_dir,
        output_csv=tmp_path / "class_dist.csv",
        class_map_path=cmap_path,
        max_workers=2,
        show_progress=False,
    )
    mc_classes = int(class_map["num_classes"])
    mc_names = tuple(class_map["idx_to_name"][str(i)] for i in range(mc_classes))
    mc_ckpt_dir = tmp_path / "exp_mc_gated"
    mc_ckpt = _make_dummy_checkpoint_with_fn(
        ckpt_path=mc_ckpt_dir / "best_model.pt",
        scaler_stats_path=mc_ckpt_dir / "scaler_stats.json",
        sensor_mean=bundle.sensor_mean,
        sensor_std=bundle.sensor_std,
        task="multiclass",
        num_classes=mc_classes,
        class_names=mc_names,
        fusion_mode="gated",
        force_predict_class_zero=True,
    )
    mc_report = eval_mod.run_comprehensive_evaluation(
        checkpoint_path=mc_ckpt,
        data_dir=data_dir,
        output_dir=tmp_path / "eval_mc_out",
        class_map_path=cmap_path,
        degradations=["gaussian_blur", "occlusion", "sensor_full_dropout"],
        severities=[1],
        seed=42,
        batch_size=4,
        show_progress=False,
    )
    assert len(mc_report["conditions"]) == 4
    assert mc_report["fn_summary"]["total_fn"] == expected_defects
    assert Path(mc_report["artifacts"]["threshold_analysis_csv"]).exists()
    assert Path(mc_report["artifacts"]["fp_boundary_cases_csv"]).exists()

    # Standalone CLI --dry_run check
    cli_report = eval_mod.main(["--dry_run", "--output_dir", str(tmp_path / "eval_cli_dryrun")])
    assert Path(cli_report["artifacts"]["robustness_summary_csv"]).exists()
    assert Path(cli_report["artifacts"]["fn_analysis_csv"]).exists()
    assert Path(cli_report["artifacts"]["threshold_analysis_csv"]).exists()
    assert Path(cli_report["artifacts"]["fp_boundary_cases_csv"]).exists()


def test_evaluate_occlusion_suite_threshold_and_fp_boundary_cases(tmp_path: Path) -> None:
    seed_everything(42)
    data_dir = build_synthetic_smt_dataset(tmp_path / "smt_data", n_train_pool=24, n_test=12, seq_len=5)
    bundle = load_and_split_metadata(data_dir, seed=42, max_workers=2, show_progress=False)
    expected_normals = sum(1 for r in bundle.test_records if r["binary_label"] == 0)

    # Verify default full benchmark suite has 17 conditions (14 legacy + 3 occlusion)
    full_specs = deg_mod.build_benchmark_suite()
    cond_ids = [s.condition_id for s in full_specs]
    assert len(full_specs) == 17
    assert {"occlusion_s1", "occlusion_s2", "occlusion_s3"}.issubset(set(cond_ids))

    # 1) Bias checkpoint toward class 1 (Defect) so all Normal samples become FPs
    fp_ckpt_dir = tmp_path / "exp_fp_gated"
    fp_ckpt = _make_dummy_checkpoint_with_fn(
        ckpt_path=fp_ckpt_dir / "best_model.pt",
        scaler_stats_path=fp_ckpt_dir / "scaler_stats.json",
        sensor_mean=bundle.sensor_mean,
        sensor_std=bundle.sensor_std,
        task="binary",
        num_classes=2,
        fusion_mode="gated",
        force_predict_class_zero=False,
    )
    ckpt_obj = torch.load(fp_ckpt, map_location="cpu", weights_only=False)
    state = ckpt_obj["model_state_dict"]
    cls_weight_key = sorted(
        (k for k in state if k.startswith("classifier.") and k.endswith(".weight")),
        key=lambda k: int(k.split(".")[1]),
    )[-1]
    cls_bias_key = cls_weight_key.replace(".weight", ".bias")
    state[cls_weight_key].mul_(0.001)
    state[cls_bias_key].zero_()
    state[cls_bias_key][1] = 4.0  # p_defect ~ 0.982 -> all normal samples become FP
    torch.save(ckpt_obj, fp_ckpt)

    fp_eval_out = tmp_path / "eval_fp_out"
    fp_report = eval_mod.run_comprehensive_evaluation(
        checkpoint_path=fp_ckpt,
        data_dir=data_dir,
        output_dir=fp_eval_out,
        degradations=["occlusion"],
        severities=[1, 2, 3],
        seed=42,
        batch_size=4,
        show_progress=False,
    )
    df_sum = pd.read_csv(fp_eval_out / "robustness_summary.csv")
    assert list(df_sum["condition"]) == ["clean", "occlusion_s1", "occlusion_s2", "occlusion_s3"]
    assert int(df_sum[df_sum["condition"] == "clean"].iloc[0]["fp_count"]) == expected_normals

    df_fpb = pd.read_csv(fp_eval_out / "fp_boundary_cases.csv")
    assert len(df_fpb) == expected_normals
    assert (df_fpb["is_fp"] == True).all()  # noqa: E712
    assert (df_fpb["case_type"] == "fp").all()
    assert df_fpb["true_class_name"].str.startswith("정상").all()
    assert (df_fpb["pred_prob_defect"] > 0.9).all()
    assert (df_fpb["g_v"] > 0.0).all() and (df_fpb["g_v"] < 1.0).all()
    assert (df_fpb["g_s"] > 0.0).all() and (df_fpb["g_s"] < 1.0).all()
    assert fp_report["fp_boundary_summary"]["total_fp"] == expected_normals

    # 2) Bias logits near 0 so all samples fall inside ambiguous boundary [0.40, 0.60]
    bnd_ckpt_dir = tmp_path / "exp_bnd_gated"
    bnd_ckpt = _make_dummy_checkpoint_with_fn(
        ckpt_path=bnd_ckpt_dir / "best_model.pt",
        scaler_stats_path=bnd_ckpt_dir / "scaler_stats.json",
        sensor_mean=bundle.sensor_mean,
        sensor_std=bundle.sensor_std,
        task="binary",
        num_classes=2,
        fusion_mode="gated",
        force_predict_class_zero=False,
    )
    bnd_obj = torch.load(bnd_ckpt, map_location="cpu", weights_only=False)
    bnd_state = bnd_obj["model_state_dict"]
    bnd_state[cls_weight_key].mul_(0.0001)
    bnd_state[cls_bias_key].zero_()
    bnd_state[cls_bias_key][1] = 0.05  # p_defect ~ 0.5125 -> boundary + FP for normals
    torch.save(bnd_obj, bnd_ckpt)

    bnd_eval_out = tmp_path / "eval_bnd_out"
    eval_mod.run_comprehensive_evaluation(
        checkpoint_path=bnd_ckpt,
        data_dir=data_dir,
        output_dir=bnd_eval_out,
        degradations=["occlusion"],
        severities=[1],
        occlusion_fill="mean",
        seed=42,
        batch_size=4,
        show_progress=False,
    )
    df_bnd = pd.read_csv(bnd_eval_out / "fp_boundary_cases.csv")
    assert len(df_bnd) == len(bundle.test_records)
    assert (df_bnd["is_boundary"] == True).all()  # noqa: E712
    assert set(df_bnd["case_type"].tolist()) == {"fp_and_boundary", "boundary"}
    assert ((df_bnd["pred_prob_defect"] >= 0.40) & (df_bnd["pred_prob_defect"] <= 0.60)).all()

    # 3) Unit-check compute_threshold_analysis math & monotonicity
    y_true_toy = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    probs_toy = np.array([0.05, 0.25, 0.52, 0.78, 0.32, 0.55, 0.72, 0.95], dtype=np.float64)
    thr_rows = eval_mod.compute_threshold_analysis(y_true_toy, probs_toy)
    assert len(thr_rows) == 17
    # At thr=0.50: pred=[0,0,1,1, 0,1,1,1] -> TP=3, FP=2, FN=1, TN=2 -> Prec=0.6, Rec=0.75, FPR=0.5
    row_50 = next(r for r in thr_rows if r["threshold"] == 0.50)
    assert row_50["tp"] == 3 and row_50["fp"] == 2 and row_50["fn"] == 1 and row_50["tn"] == 2
    assert row_50["precision"] == pytest.approx(0.6)
    assert row_50["recall"] == pytest.approx(0.75)
    assert row_50["fpr"] == pytest.approx(0.5)
    # Monotonicity as threshold increases
    fps = [r["fp"] for r in thr_rows]
    fns = [r["fn"] for r in thr_rows]
    fprs = [r["fpr"] for r in thr_rows]
    assert fps == sorted(fps, reverse=True)
    assert fns == sorted(fns)
    assert fprs == sorted(fprs, reverse=True)


# =====================================================================
# 4. export_onnx.py (opset=17, FP32/FP16/INT8) & CPU Benchmark Tests
# =====================================================================
def test_export_onnx_and_cpu_latency_benchmark_dry_run(tmp_path: Path) -> None:
    seed_everything(42)
    data_dir = build_synthetic_smt_dataset(tmp_path / "smt_data", n_train_pool=20, n_test=8, seq_len=5)
    bundle = load_and_split_metadata(data_dir, seed=42, max_workers=2, show_progress=False)

    ckpt_dir = tmp_path / "exp_onnx_gated"
    ckpt_path = _make_dummy_checkpoint_with_fn(
        ckpt_path=ckpt_dir / "best_model.pt",
        scaler_stats_path=ckpt_dir / "scaler_stats.json",
        sensor_mean=bundle.sensor_mean,
        sensor_std=bundle.sensor_std,
        task="binary",
        num_classes=2,
        fusion_mode="gated",
        force_predict_class_zero=False,
    )

    onnx_out = tmp_path / "onnx_bench_out"
    summary = onnx_mod.run_onnx_export_and_benchmark(
        checkpoint_path=ckpt_path,
        output_dir=onnx_out,
        data_dir=data_dir,
        opset_version=17,
        warmup_runs=2,
        benchmark_runs=5,
        eval_batch_size=4,
        num_workers=0,
        parse_workers=2,
        seed=42,
        show_progress=False,
    )

    fp32_path = Path(summary["artifacts"]["onnx_fp32"])
    fp16_path = Path(summary["artifacts"]["onnx_fp16"])
    int8_path = Path(summary["artifacts"]["onnx_int8"])
    csv_path = Path(summary["artifacts"]["benchmark_latency_csv"])
    json_path = Path(summary["artifacts"]["benchmark_latency_json"])

    for p in (fp32_path, fp16_path, int8_path, csv_path, json_path):
        assert p.exists() and p.stat().st_size > 0, f"Missing ONNX benchmark artifact: {p}"

    # Verify opset=17 and valid ONNX graphs
    fp32_proto = onnx.load(str(fp32_path))
    fp16_proto = onnx.load(str(fp16_path))
    assert any(op.version == 17 for op in fp32_proto.opset_import)
    assert any(op.version == 17 for op in fp16_proto.opset_import)
    onnx.checker.check_model(str(fp32_path))
    onnx.checker.check_model(str(fp16_path))

    # FP16 and INT8 files must be smaller than FP32
    assert fp16_path.stat().st_size < fp32_path.stat().st_size
    assert int8_path.stat().st_size < fp32_path.stat().st_size

    # Verify benchmark_latency.csv schema and CPU runtime measurements
    df = pd.read_csv(csv_path)
    variants = set(df["variant"].tolist())
    assert {"pytorch_fp32_cpu", "onnx_fp32_cpu", "onnx_fp16_gpu", "onnx_int8_cpu"}.issubset(variants)

    pt_row = df[df["variant"] == "pytorch_fp32_cpu"].iloc[0]
    ort_fp32_row = df[df["variant"] == "onnx_fp32_cpu"].iloc[0]
    ort_int8_row = df[df["variant"] == "onnx_int8_cpu"].iloc[0]

    assert int(pt_row["batch_size"]) == 1
    assert float(pt_row["latency_mean_ms"]) > 0.0
    assert float(ort_fp32_row["latency_mean_ms"]) > 0.0
    assert float(ort_int8_row["latency_mean_ms"]) > 0.0
    assert float(ort_fp32_row["params_m"]) > 0.0
    assert float(ort_fp32_row["max_logit_diff"]) < 1e-3
    assert float(ort_fp32_row["delta_f1_vs_pt"]) == pytest.approx(0.0, abs=1e-6)

    # Standalone CLI --dry_run check
    cli_summary = onnx_mod.main(["--dry_run", "--output_dir", str(tmp_path / "onnx_cli_dryrun")])
    assert Path(cli_summary["artifacts"]["benchmark_latency_csv"]).exists()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(
        description="Run Phase 3 (Degradation, XAI, Evaluate, ONNX) offline dry-run verification suite."
    )
    cli.add_argument(
        "--dry_run",
        action="store_true",
        help="Execute offline dry-run tests with synthetic data and dummy checkpoints",
    )
    cli.parse_args()
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
