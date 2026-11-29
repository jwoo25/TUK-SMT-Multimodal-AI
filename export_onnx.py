"""ONNX (opset=17) Export, FP16/INT8 Optimization & Batch=1 Latency Benchmark Pipeline.

Converts a trained SMT multimodal PyTorch checkpoint (``best_model.pt``) into
deployment-ready ONNX artifacts and benchmarks inference speed, footprint, and
Test F1 fidelity before and after conversion:

1. **ONNX Export (``opset=17``)**:
   - ``model_fp32.onnx``: Full-precision ONNX graph validated via ``onnx.checker``.
   - ``model_fp16.onnx``: Half-precision FP16 ONNX graph for GPU TensorCore deployment
     (uses ``onnxconverter_common`` when installed, with a built-in zero-dependency
     pure-ONNX FP16 graph converter fallback).
   - ``model_int8.onnx``: Dynamic Quantization (INT8/UINT8 weights) for fast CPU edge
     inference via ``onnxruntime.quantization.quantize_dynamic``.
2. **``batch=1`` Warm-Up Latency & Accuracy Comparison (``benchmark_latency.csv``)**:
   - Measures warm-up + repeated ``batch=1`` latency (mean / std / p50 / p95 ms/image),
     throughput (FPS), exact model file size (MB), parameter count (M), Test Accuracy,
     Test F1 (Binary/Macro), ΔF1 vs PyTorch FP32, and max logit discrepancy.

CLI Usage
---------
Export and benchmark a trained checkpoint on the sealed Test set::

    python export_onnx.py \\
        --checkpoint outputs/exp_gated/best_model.pt \\
        --data_dir data/smt_data \\
        --output_dir outputs/exp_gated/onnx_benchmark \\
        --warmup_runs 20 --benchmark_runs 100

Offline dry-run verification (synthetic Test set & dummy checkpoint, CPU benchmark)::

    python export_onnx.py --dry_run --output_dir outputs/onnx_dryrun
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from onnx import AttributeProto, TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from evaluate import _create_dummy_checkpoint, load_checkpoint_bundle
from src.benchmark.degradation import (
    DegradedSMTTestDataset,
    _create_synthetic_validation_dir,
    load_sealed_test_records,
)
from src.data.indexing import seed_everything
from src.models.fusion import unpack_model_output

DEFAULT_ONNX_OPSET: int = 17


# =====================================================================
# ONNX Export Wrapper (Handles all 4 fusion_modes cleanly)
# =====================================================================
class ONNXExportWrapper(nn.Module):
    """Thin tensor-only wrapper around ``SMTMultimodalClassifier`` for clean ONNX export.

    Converts the ``gated`` dictionary output ``(logits, {"g_v": g_v, "g_s": g_s})``
    into a flat tuple ``(logits, g_v, g_s)`` required by ONNX opset 17.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.fusion_mode = str(getattr(model, "fusion_mode", "gated"))

    def forward(self, *args: torch.Tensor) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        if self.fusion_mode == "vision_only":
            return self.model(img=args[0])
        if self.fusion_mode == "sensor_only":
            return self.model(sensor=args[0])
        if self.fusion_mode == "concat":
            return self.model(img=args[0], sensor=args[1])
        # gated
        logits, gates = self.model(img=args[0], sensor=args[1])
        return logits, gates["g_v"], gates["g_s"]


def _get_io_spec(
    fusion_mode: str,
    image_size: int,
    sensor_seq_len: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Build dummy batch=1 tensors, ONNX input/output names, and dynamic_axes."""
    dummy_img = torch.randn(1, 3, image_size, image_size, dtype=torch.float32, device=device)
    dummy_sensor = torch.randn(1, 5, sensor_seq_len, dtype=torch.float32, device=device)

    if fusion_mode == "vision_only":
        return {
            "dummy_inputs": (dummy_img,),
            "input_names": ["image"],
            "output_names": ["logits"],
            "dynamic_axes": {"image": {0: "batch_size"}, "logits": {0: "batch_size"}},
        }
    if fusion_mode == "sensor_only":
        return {
            "dummy_inputs": (dummy_sensor,),
            "input_names": ["sensor"],
            "output_names": ["logits"],
            "dynamic_axes": {"sensor": {0: "batch_size"}, "logits": {0: "batch_size"}},
        }
    if fusion_mode == "concat":
        return {
            "dummy_inputs": (dummy_img, dummy_sensor),
            "input_names": ["image", "sensor"],
            "output_names": ["logits"],
            "dynamic_axes": {
                "image": {0: "batch_size"},
                "sensor": {0: "batch_size"},
                "logits": {0: "batch_size"},
            },
        }
    # gated
    return {
        "dummy_inputs": (dummy_img, dummy_sensor),
        "input_names": ["image", "sensor"],
        "output_names": ["logits", "g_v", "g_s"],
        "dynamic_axes": {
            "image": {0: "batch_size"},
            "sensor": {0: "batch_size"},
            "logits": {0: "batch_size"},
            "g_v": {0: "batch_size"},
            "g_s": {0: "batch_size"},
        },
    }


def _build_ort_feed(
    fusion_mode: str,
    img_np: np.ndarray,
    sensor_np: np.ndarray,
) -> Dict[str, np.ndarray]:
    if fusion_mode == "vision_only":
        return {"image": np.ascontiguousarray(img_np, dtype=np.float32)}
    if fusion_mode == "sensor_only":
        return {"sensor": np.ascontiguousarray(sensor_np, dtype=np.float32)}
    return {
        "image": np.ascontiguousarray(img_np, dtype=np.float32),
        "sensor": np.ascontiguousarray(sensor_np, dtype=np.float32),
    }


def _file_size_mb(path: Union[str, Path]) -> float:
    return round(os.path.getsize(path) / (1024.0 * 1024.0), 4)


# =====================================================================
# ONNX Export (FP32, FP16, INT8 Dynamic Quantization)
# =====================================================================
def export_fp32_onnx(
    model: nn.Module,
    save_path: Union[str, Path],
    image_size: int = 224,
    sensor_seq_len: int = 5,
    opset_version: int = DEFAULT_ONNX_OPSET,
) -> Path:
    """Export an ``SMTMultimodalClassifier`` to a validated FP32 ONNX (opset=17) file."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cpu_model = model.to("cpu").eval()
    wrapper = ONNXExportWrapper(cpu_model).eval()
    fusion_mode = wrapper.fusion_mode
    io_spec = _get_io_spec(
        fusion_mode=fusion_mode,
        image_size=image_size,
        sensor_seq_len=sensor_seq_len,
        device=torch.device("cpu"),
    )

    export_kwargs: Dict[str, Any] = {
        "input_names": io_spec["input_names"],
        "output_names": io_spec["output_names"],
        "dynamic_axes": io_spec["dynamic_axes"],
        "opset_version": int(opset_version),
        "do_constant_folding": True,
        "export_params": True,
    }
    # Use deterministic TorchScript ONNX exporter on PyTorch 2.5+ to preserve exact opset=17 single-file output
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            io_spec["dummy_inputs"],
            str(out_path),
            **export_kwargs,
        )

    onnx.checker.check_model(str(out_path))
    return out_path


def _convert_fp32_proto_to_fp16_builtin(model_proto: onnx.ModelProto) -> onnx.ModelProto:
    """Zero-dependency pure-ONNX FP32->FP16 converter preserving FP32 graph I/O boundaries."""
    fp16_model = onnx.ModelProto()
    fp16_model.CopyFrom(model_proto)
    graph = fp16_model.graph

    # 1. Convert all FLOAT initializers to FLOAT16 (clamped to IEEE-754 FP16 range)
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init).astype(np.float32)
            arr_f16 = np.clip(arr, -65504.0, 65504.0).astype(np.float16)
            new_init = numpy_helper.from_array(arr_f16, name=init.name)
            init.CopyFrom(new_init)

    # 2. Convert FLOAT Constant / ConstantOfShape attributes and Cast(to=FLOAT) nodes
    for node in graph.node:
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.FLOAT:
                    attr.i = TensorProto.FLOAT16
        else:
            for attr in node.attribute:
                if attr.type == AttributeProto.TENSOR and attr.t.data_type == TensorProto.FLOAT:
                    arr = numpy_helper.to_array(attr.t).astype(np.float32)
                    arr_f16 = np.clip(arr, -65504.0, 65504.0).astype(np.float16)
                    new_t = numpy_helper.from_array(arr_f16, name=attr.t.name)
                    attr.t.CopyFrom(new_t)

    # 3. Insert Cast(FLOAT -> FLOAT16) after each FLOAT graph input (keep_io_types=True)
    init_names = {init.name for init in graph.initializer}
    input_renames: Dict[str, str] = {}
    prepend_nodes: List[onnx.NodeProto] = []
    for inp in graph.input:
        if inp.name in init_names:
            continue
        if inp.type.tensor_type.elem_type == TensorProto.FLOAT:
            cast_out = f"{inp.name}__fp16"
            input_renames[inp.name] = cast_out
            prepend_nodes.append(
                helper.make_node(
                    "Cast",
                    inputs=[inp.name],
                    outputs=[cast_out],
                    name=f"CastInputToFP16_{inp.name}",
                    to=TensorProto.FLOAT16,
                )
            )

    if input_renames:
        for node in graph.node:
            for idx, name in enumerate(node.input):
                if name in input_renames:
                    node.input[idx] = input_renames[name]

    # 4. Insert Cast(FLOAT16 -> FLOAT) before each FLOAT graph output (keep_io_types=True)
    output_renames: Dict[str, str] = {}
    append_nodes: List[onnx.NodeProto] = []
    for out in graph.output:
        if out.type.tensor_type.elem_type == TensorProto.FLOAT:
            fp16_out = f"{out.name}__fp16"
            output_renames[out.name] = fp16_out
            append_nodes.append(
                helper.make_node(
                    "Cast",
                    inputs=[fp16_out],
                    outputs=[out.name],
                    name=f"CastOutputToFP32_{out.name}",
                    to=TensorProto.FLOAT,
                )
            )

    if output_renames:
        for node in graph.node:
            for idx, name in enumerate(node.output):
                if name in output_renames:
                    node.output[idx] = output_renames[name]
            for idx, name in enumerate(node.input):
                if name in output_renames:
                    node.input[idx] = output_renames[name]

    # Rebuild node list: prepend input casts + existing nodes + append output casts
    existing_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(prepend_nodes)
    graph.node.extend(existing_nodes)
    graph.node.extend(append_nodes)

    # Clear stale FP32 intermediate value_info so shape/type inference stays consistent
    del graph.value_info[:]
    try:
        fp16_model = onnx.shape_inference.infer_shapes(fp16_model)
    except Exception:
        pass
    return fp16_model


def convert_onnx_to_fp16(
    fp32_onnx_path: Union[str, Path],
    fp16_onnx_path: Union[str, Path],
) -> Path:
    """Convert an FP32 ONNX model to FP16 (for GPU TensorCore deployment) and validate it."""
    src_path = Path(fp32_onnx_path)
    dst_path = Path(fp16_onnx_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    model_fp32 = onnx.load(str(src_path))
    model_fp16: Optional[onnx.ModelProto] = None

    try:
        from onnxconverter_common import float16 as occ_float16  # type: ignore[import-not-found]

        model_fp16 = occ_float16.convert_float_to_float16(
            model_fp32,
            keep_io_types=True,
        )
    except ImportError:
        model_fp16 = _convert_fp32_proto_to_fp16_builtin(model_fp32)
    except Exception as exc:
        warnings.warn(
            f"[export_onnx] onnxconverter_common FP16 변환 실패({exc}). 내장 FP16 변환기로 폴백합니다.",
            RuntimeWarning,
            stacklevel=2,
        )
        model_fp16 = _convert_fp32_proto_to_fp16_builtin(model_fp32)

    onnx.save(model_fp16, str(dst_path))
    onnx.checker.check_model(str(dst_path))
    return dst_path


def quantize_onnx_int8_dynamic(
    fp32_onnx_path: Union[str, Path],
    int8_onnx_path: Union[str, Path],
    fusion_mode: str = "gated",
    image_size: int = 224,
    sensor_seq_len: int = 5,
) -> Path:
    """Apply CPU Dynamic Quantization (INT8/UINT8) to an FP32 ONNX model and verify ORT loading."""
    src_path = Path(fp32_onnx_path)
    dst_path = Path(int8_onnx_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    # Try full dynamic quantization first; fall back to MatMul/Gemm-only if ORT rejects quantized Conv
    candidates: List[Optional[List[str]]] = [None, ["MatMul", "Gemm"]]
    last_exc: Optional[Exception] = None

    dummy_img = np.zeros((1, 3, image_size, image_size), dtype=np.float32)
    dummy_sensor = np.zeros((1, 5, sensor_seq_len), dtype=np.float32)
    smoke_feed = _build_ort_feed(fusion_mode, dummy_img, dummy_sensor)

    for op_types in candidates:
        try:
            q_kwargs: Dict[str, Any] = {
                "model_input": str(src_path),
                "model_output": str(dst_path),
                "weight_type": QuantType.QUInt8,
            }
            if op_types is not None:
                q_kwargs["op_types_to_quantize"] = op_types

            quantize_dynamic(**q_kwargs)

            # Smoke-test inference on CPUExecutionProvider to guarantee valid quantized graph
            sess = ort.InferenceSession(str(dst_path), providers=["CPUExecutionProvider"])
            out = sess.run(None, smoke_feed)
            if not out or not np.isfinite(out[0]).all():
                raise RuntimeError("Quantized ONNX smoke inference produced non-finite logits.")
            return dst_path
        except Exception as exc:
            last_exc = exc
            continue

    raise RuntimeError(
        f"INT8 Dynamic Quantization 변환 및 CPU 검증에 실패했습니다: {last_exc}"
    )


# =====================================================================
# Batch=1 Warm-Up Latency & Sealed Test F1 Benchmarking
# =====================================================================
def _summarize_timings_ms(timings_ms: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(timings_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "latency_mean_ms": round(mean_ms, 4),
        "latency_std_ms": round(float(arr.std()), 4),
        "latency_p50_ms": round(float(np.percentile(arr, 50)), 4),
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 4),
        "throughput_fps": round(1000.0 / max(mean_ms, 1e-6), 2),
    }


def benchmark_pytorch_latency(
    model: nn.Module,
    fusion_mode: str,
    image_size: int,
    sensor_seq_len: int,
    device: torch.device,
    warmup_runs: int = 10,
    benchmark_runs: int = 100,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Measure PyTorch batch=1 inference latency after warm-up and return reference logits."""
    model = model.to(device).eval()
    img = torch.randn(1, 3, image_size, image_size, dtype=torch.float32, device=device)
    sensor = torch.randn(1, 5, sensor_seq_len, dtype=torch.float32, device=device)

    def _run_once() -> torch.Tensor:
        if fusion_mode == "vision_only":
            raw = model(img=img)
        elif fusion_mode == "sensor_only":
            raw = model(sensor=sensor)
        else:
            raw = model(img=img, sensor=sensor)
        logits, _ = unpack_model_output(raw)
        return logits

    with torch.no_grad():
        for _ in range(max(int(warmup_runs), 1)):
            _ = _run_once()
        if device.type == "cuda":
            torch.cuda.synchronize()

        timings_ms: List[float] = []
        ref_logits: Optional[torch.Tensor] = None
        for _ in range(max(int(benchmark_runs), 1)):
            t0 = time.perf_counter()
            ref_logits = _run_once()
            if device.type == "cuda":
                torch.cuda.synchronize()
            timings_ms.append((time.perf_counter() - t0) * 1000.0)

    assert ref_logits is not None
    return _summarize_timings_ms(timings_ms), ref_logits.detach().float().cpu().numpy()


def benchmark_ort_latency(
    session: ort.InferenceSession,
    feed_dict: Dict[str, np.ndarray],
    warmup_runs: int = 10,
    benchmark_runs: int = 100,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Measure ONNXRuntime batch=1 inference latency after warm-up and return logits."""
    for _ in range(max(int(warmup_runs), 1)):
        _ = session.run(None, feed_dict)

    timings_ms: List[float] = []
    logits_out: Optional[np.ndarray] = None
    for _ in range(max(int(benchmark_runs), 1)):
        t0 = time.perf_counter()
        outputs = session.run(None, feed_dict)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
        logits_out = np.asarray(outputs[0], dtype=np.float32)

    assert logits_out is not None
    return _summarize_timings_ms(timings_ms), logits_out


def _compute_f1_summary(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    task: str,
    num_classes: int,
) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    acc = float(accuracy_score(yt, yp)) if len(yt) > 0 else 0.0
    macro_f1 = float(f1_score(yt, yp, average="macro", zero_division=0)) if len(yt) > 0 else 0.0
    if task == "binary" and num_classes == 2:
        primary_f1 = float(f1_score(yt, yp, pos_label=1, zero_division=0)) if len(yt) > 0 else 0.0
    else:
        primary_f1 = macro_f1
    return {
        "test_accuracy": round(acc, 6),
        "test_f1": round(primary_f1, 6),
        "test_macro_f1": round(macro_f1, 6),
    }


def evaluate_pytorch_test_f1(
    model: nn.Module,
    loader: DataLoader,
    fusion_mode: str,
    device: torch.device,
    task: str,
    num_classes: int,
    max_batches: Optional[int] = None,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Evaluate PyTorch model on the sealed Clean Test DataLoader and return sample-0 logits."""
    model = model.to(device).eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    first_logits: Optional[np.ndarray] = None

    with torch.no_grad():
        for batch_idx, (imgs, sensors, labels) in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            imgs = imgs.to(device)
            sensors = sensors.to(device)
            if fusion_mode == "vision_only":
                raw = model(img=imgs)
            elif fusion_mode == "sensor_only":
                raw = model(sensor=sensors)
            else:
                raw = model(img=imgs, sensor=sensors)
            logits, _ = unpack_model_output(raw)
            logits_np = logits.detach().float().cpu().numpy()
            if first_logits is None:
                first_logits = logits_np[:1]
            preds = np.argmax(logits_np, axis=-1)
            y_true.extend([int(y) for y in labels.tolist()])
            y_pred.extend([int(p) for p in preds.tolist()])

    metrics = _compute_f1_summary(y_true, y_pred, task=task, num_classes=num_classes)
    assert first_logits is not None
    return metrics, first_logits


def evaluate_ort_test_f1(
    session: ort.InferenceSession,
    loader: DataLoader,
    fusion_mode: str,
    task: str,
    num_classes: int,
    max_batches: Optional[int] = None,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Evaluate an ONNXRuntime session on the sealed Clean Test DataLoader."""
    y_true: List[int] = []
    y_pred: List[int] = []
    first_logits: Optional[np.ndarray] = None

    for batch_idx, (imgs, sensors, labels) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        feed = _build_ort_feed(
            fusion_mode=fusion_mode,
            img_np=imgs.numpy(),
            sensor_np=sensors.numpy(),
        )
        outputs = session.run(None, feed)
        logits_np = np.asarray(outputs[0], dtype=np.float32)
        if first_logits is None:
            first_logits = logits_np[:1]
        preds = np.argmax(logits_np, axis=-1)
        y_true.extend([int(y) for y in labels.tolist()])
        y_pred.extend([int(p) for p in preds.tolist()])

    metrics = _compute_f1_summary(y_true, y_pred, task=task, num_classes=num_classes)
    assert first_logits is not None
    return metrics, first_logits


# =====================================================================
# End-to-End Export & Benchmark Orchestrator
# =====================================================================
def run_onnx_export_and_benchmark(
    checkpoint_path: Union[str, Path],
    output_dir: Union[str, Path],
    data_dir: Optional[Union[str, Path]] = None,
    scaler_stats_path: Optional[Union[str, Path]] = None,
    class_map_path: Optional[Union[str, Path]] = None,
    opset_version: int = DEFAULT_ONNX_OPSET,
    warmup_runs: int = 10,
    benchmark_runs: int = 100,
    eval_batch_size: int = 32,
    num_workers: int = 0,
    parse_workers: int = 8,
    seed: int = 42,
    strict_full_counts: bool = False,
    max_batches: Optional[int] = None,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Export PyTorch checkpoint to FP32/FP16/INT8 ONNX and write ``benchmark_latency.csv``."""
    seed_everything(int(seed))
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_checkpoint_bundle(
        checkpoint_path=checkpoint_path,
        device=torch.device("cpu"),
        scaler_stats_path=scaler_stats_path,
        class_map_path=class_map_path,
    )
    model = bundle["model"]
    fusion_mode = bundle["fusion_mode"]
    image_size = bundle["image_size"]
    sensor_seq_len = bundle["sensor_seq_len"]
    params_m = bundle["params_m"]
    task = bundle["task"]
    num_classes = bundle["num_classes"]

    # Optional sealed Clean Test loader for before/after Test F1 comparison
    test_loader: Optional[DataLoader] = None
    num_test_samples = 0
    if data_dir is not None and Path(data_dir).exists():
        test_records = load_sealed_test_records(
            data_dir=data_dir,
            sensor_features=bundle["sensor_features"],
            sensor_seq_len=sensor_seq_len,
            max_workers=int(parse_workers),
            strict_full_counts=bool(strict_full_counts),
            show_progress=show_progress,
        )
        num_test_samples = len(test_records)
        test_ds = DegradedSMTTestDataset(
            records=test_records,
            sensor_mean=bundle["sensor_mean"],
            sensor_std=bundle["sensor_std"],
            degradation="clean",
            severity=0,
            seed=int(seed),
            task=task,
            class_map=bundle["class_map"],
            image_size=image_size,
            sensor_features=bundle["sensor_features"],
            return_index=False,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=int(eval_batch_size),
            shuffle=False,
            num_workers=int(num_workers),
        )

    # 1. Export FP32, FP16, and INT8 Dynamic Quantized ONNX models
    fp32_path = export_fp32_onnx(
        model=model,
        save_path=out_dir / "model_fp32.onnx",
        image_size=image_size,
        sensor_seq_len=sensor_seq_len,
        opset_version=int(opset_version),
    )
    fp16_path = convert_onnx_to_fp16(
        fp32_onnx_path=fp32_path,
        fp16_onnx_path=out_dir / "model_fp16.onnx",
    )
    int8_path = quantize_onnx_int8_dynamic(
        fp32_onnx_path=fp32_path,
        int8_onnx_path=out_dir / "model_int8.onnx",
        fusion_mode=fusion_mode,
        image_size=image_size,
        sensor_seq_len=sensor_seq_len,
    )

    # Deterministic batch=1 input for latency & numerical parity benchmark
    rng = np.random.default_rng(int(seed))
    sample_img_np = rng.standard_normal((1, 3, image_size, image_size)).astype(np.float32)
    sample_sensor_np = rng.standard_normal((1, 5, sensor_seq_len)).astype(np.float32)
    ort_sample_feed = _build_ort_feed(fusion_mode, sample_img_np, sample_sensor_np)

    rows: List[Dict[str, Any]] = []
    pt_ckpt_size_mb = _file_size_mb(checkpoint_path)

    # 2. Benchmark PyTorch FP32 (CPU baseline)
    pt_cpu_timing, _ = benchmark_pytorch_latency(
        model=model,
        fusion_mode=fusion_mode,
        image_size=image_size,
        sensor_seq_len=sensor_seq_len,
        device=torch.device("cpu"),
        warmup_runs=warmup_runs,
        benchmark_runs=benchmark_runs,
    )
    if test_loader is not None:
        pt_metrics, ref_logits = evaluate_pytorch_test_f1(
            model=model,
            loader=test_loader,
            fusion_mode=fusion_mode,
            device=torch.device("cpu"),
            task=task,
            num_classes=num_classes,
            max_batches=max_batches,
        )
    else:
        with torch.no_grad():
            img_t = torch.from_numpy(sample_img_np)
            sen_t = torch.from_numpy(sample_sensor_np)
            raw = (
                model(img=img_t)
                if fusion_mode == "vision_only"
                else model(sensor=sen_t)
                if fusion_mode == "sensor_only"
                else model(img=img_t, sensor=sen_t)
            )
            logits_t, _ = unpack_model_output(raw)
            ref_logits = logits_t.detach().float().cpu().numpy()
        pt_metrics = {"test_accuracy": np.nan, "test_f1": np.nan, "test_macro_f1": np.nan}

    ref_f1 = pt_metrics["test_f1"]

    rows.append(
        {
            "variant": "pytorch_fp32_cpu",
            "runtime": "pytorch",
            "precision": "fp32",
            "device": "cpu",
            "opset": "N/A",
            "batch_size": 1,
            "warmup_runs": int(warmup_runs),
            "benchmark_runs": int(benchmark_runs),
            **pt_cpu_timing,
            "model_size_mb": pt_ckpt_size_mb,
            "params_m": params_m,
            **pt_metrics,
            "delta_f1_vs_pt": 0.0 if not np.isnan(ref_f1) else np.nan,
            "max_logit_diff": 0.0,
            "artifact_path": str(checkpoint_path),
            "status": "ok",
        }
    )

    # Optional PyTorch FP32 (GPU) when CUDA is available
    has_cuda = torch.cuda.is_available()
    if has_cuda:
        pt_gpu_timing, _ = benchmark_pytorch_latency(
            model=model,
            fusion_mode=fusion_mode,
            image_size=image_size,
            sensor_seq_len=sensor_seq_len,
            device=torch.device("cuda"),
            warmup_runs=warmup_runs,
            benchmark_runs=benchmark_runs,
        )
        if test_loader is not None:
            pt_gpu_metrics, pt_gpu_logits = evaluate_pytorch_test_f1(
                model=model,
                loader=test_loader,
                fusion_mode=fusion_mode,
                device=torch.device("cuda"),
                task=task,
                num_classes=num_classes,
                max_batches=max_batches,
            )
            gpu_diff = float(np.max(np.abs(pt_gpu_logits - ref_logits)))
        else:
            pt_gpu_metrics = dict(pt_metrics)
            gpu_diff = 0.0
        rows.append(
            {
                "variant": "pytorch_fp32_gpu",
                "runtime": "pytorch",
                "precision": "fp32",
                "device": "cuda",
                "opset": "N/A",
                "batch_size": 1,
                "warmup_runs": int(warmup_runs),
                "benchmark_runs": int(benchmark_runs),
                **pt_gpu_timing,
                "model_size_mb": pt_ckpt_size_mb,
                "params_m": params_m,
                **pt_gpu_metrics,
                "delta_f1_vs_pt": (
                    round(float(pt_gpu_metrics["test_f1"]) - float(ref_f1), 6)
                    if not np.isnan(ref_f1)
                    else np.nan
                ),
                "max_logit_diff": round(gpu_diff, 6),
                "artifact_path": str(checkpoint_path),
                "status": "ok",
            }
        )
        # Return model to CPU to free GPU memory before ORT GPU sessions
        model.to("cpu")

    # Helper to benchmark any ORT session
    def _run_ort_variant(
        variant_name: str,
        onnx_path: Path,
        precision: str,
        device_label: str,
        providers: List[str],
    ) -> Dict[str, Any]:
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
        timing, sample_logits = benchmark_ort_latency(
            session=session,
            feed_dict=ort_sample_feed,
            warmup_runs=warmup_runs,
            benchmark_runs=benchmark_runs,
        )
        if test_loader is not None:
            metrics, first_logits = evaluate_ort_test_f1(
                session=session,
                loader=test_loader,
                fusion_mode=fusion_mode,
                task=task,
                num_classes=num_classes,
                max_batches=max_batches,
            )
            max_diff = float(np.max(np.abs(first_logits - ref_logits)))
        else:
            metrics = {"test_accuracy": np.nan, "test_f1": np.nan, "test_macro_f1": np.nan}
            max_diff = float(np.max(np.abs(sample_logits - ref_logits)))

        delta_f1 = (
            round(float(metrics["test_f1"]) - float(ref_f1), 6)
            if (not np.isnan(ref_f1) and not np.isnan(metrics["test_f1"]))
            else np.nan
        )
        return {
            "variant": variant_name,
            "runtime": "onnxruntime",
            "precision": precision,
            "device": device_label,
            "opset": int(opset_version),
            "batch_size": 1,
            "warmup_runs": int(warmup_runs),
            "benchmark_runs": int(benchmark_runs),
            **timing,
            "model_size_mb": _file_size_mb(onnx_path),
            "params_m": params_m,
            **metrics,
            "delta_f1_vs_pt": delta_f1,
            "max_logit_diff": round(max_diff, 6),
            "artifact_path": str(onnx_path),
            "status": "ok",
        }

    # 3. Benchmark ONNX FP32 (CPU)
    rows.append(
        _run_ort_variant(
            variant_name="onnx_fp32_cpu",
            onnx_path=fp32_path,
            precision="fp32",
            device_label="cpu",
            providers=["CPUExecutionProvider"],
        )
    )

    available_providers = ort.get_available_providers()
    has_ort_cuda = has_cuda and ("CUDAExecutionProvider" in available_providers)

    # 4. Benchmark ONNX FP32 (GPU) if CUDAExecutionProvider is available
    if has_ort_cuda:
        rows.append(
            _run_ort_variant(
                variant_name="onnx_fp32_gpu",
                onnx_path=fp32_path,
                precision="fp32",
                device_label="cuda",
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
        )

    # 5. Benchmark ONNX FP16 (GPU) — export always succeeds; run on GPU when available
    if has_ort_cuda:
        rows.append(
            _run_ort_variant(
                variant_name="onnx_fp16_gpu",
                onnx_path=fp16_path,
                precision="fp16",
                device_label="cuda",
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
        )
    else:
        rows.append(
            {
                "variant": "onnx_fp16_gpu",
                "runtime": "onnxruntime",
                "precision": "fp16",
                "device": "cuda (unavailable)",
                "opset": int(opset_version),
                "batch_size": 1,
                "warmup_runs": int(warmup_runs),
                "benchmark_runs": int(benchmark_runs),
                "latency_mean_ms": np.nan,
                "latency_std_ms": np.nan,
                "latency_p50_ms": np.nan,
                "latency_p95_ms": np.nan,
                "throughput_fps": np.nan,
                "model_size_mb": _file_size_mb(fp16_path),
                "params_m": params_m,
                "test_accuracy": np.nan,
                "test_f1": np.nan,
                "test_macro_f1": np.nan,
                "delta_f1_vs_pt": np.nan,
                "max_logit_diff": np.nan,
                "artifact_path": str(fp16_path),
                "status": "exported_gpu_unavailable",
            }
        )

    # 6. Benchmark ONNX INT8 Dynamic Quantization (CPU)
    rows.append(
        _run_ort_variant(
            variant_name="onnx_int8_cpu",
            onnx_path=int8_path,
            precision="int8",
            device_label="cpu",
            providers=["CPUExecutionProvider"],
        )
    )

    bench_df = pd.DataFrame(rows)
    csv_path = out_dir / "benchmark_latency.csv"
    bench_df.to_csv(csv_path, index=False)

    # Convert NaNs cleanly to null in JSON
    json_rows = json.loads(bench_df.to_json(orient="records"))
    summary: Dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "vision_backbone": bundle["vision_backbone"],
        "sensor_backbone": bundle["sensor_backbone"],
        "fusion_mode": fusion_mode,
        "task": task,
        "num_classes": num_classes,
        "params_total": bundle["params_total"],
        "params_m": params_m,
        "opset_version": int(opset_version),
        "num_test_samples": num_test_samples,
        "available_ort_providers": available_providers,
        "cuda_available": has_cuda,
        "artifacts": {
            "onnx_fp32": str(fp32_path),
            "onnx_fp16": str(fp16_path),
            "onnx_int8": str(int8_path),
            "benchmark_latency_csv": str(csv_path),
            "benchmark_latency_json": str(out_dir / "benchmark_latency.json"),
        },
        "benchmarks": json_rows,
    }
    json_path = out_dir / "benchmark_latency.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


# =====================================================================
# CLI Interface
# =====================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SMT Multimodal ONNX (opset=17) Export & FP32/FP16/INT8 Latency Benchmark"
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="학습된 best_model.pt 경로")
    parser.add_argument("--data_dir", type=str, default=None, help="봉인 Test F1 비교용 데이터셋 경로")
    parser.add_argument("--output_dir", type=str, default=None, help="ONNX 및 benchmark_latency.csv 저장 경로")
    parser.add_argument("--scaler_stats", type=str, default=None, help="Train 전용 scaler_stats.json 경로")
    parser.add_argument("--class_map_path", type=str, default=None, help="multiclass class_map.json 경로")
    parser.add_argument("--opset", type=int, default=DEFAULT_ONNX_OPSET, help="ONNX opset 버전 (기본: 17)")
    parser.add_argument("--warmup_runs", type=int, default=10, help="지연시간 측정 전 Warm-up 횟수 (기본: 10)")
    parser.add_argument(
        "--benchmark_runs",
        type=int,
        default=100,
        help="batch=1 추론 지연시간 반복 측정 횟수 (기본: 100)",
    )
    parser.add_argument("--eval_batch_size", type=int, default=32, help="Test F1 검증 배치 크기")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader num_workers")
    parser.add_argument("--parse_workers", type=int, default=8, help="JSON 파싱 스레드 수")
    parser.add_argument("--seed", type=int, default=42, help="난수 시드 (기본: 42)")
    parser.add_argument(
        "--strict_full_counts",
        action="store_true",
        help="봉인 Test 5,135건 엄격 검증 활성화",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="더미 체크포인트 및 합성 Test 셋으로 ONNX(FP32/FP16/INT8) 변환 및 CPU 추론 벤치마크 빠른 검증",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    tmp_ctx: Optional[tempfile.TemporaryDirectory[str]] = None

    try:
        ckpt_path = args.checkpoint
        data_dir = Path(args.data_dir) if args.data_dir else None
        out_dir = Path(args.output_dir) if args.output_dir else (
            Path(ckpt_path).parent / "onnx_benchmark" if ckpt_path else Path("outputs/onnx_benchmark")
        )

        if args.dry_run and (ckpt_path is None or data_dir is None or not data_dir.exists()):
            tmp_ctx = tempfile.TemporaryDirectory(prefix="smt_onnx_dryrun_")
            tmp_root = Path(tmp_ctx.name)
            if data_dir is None or not data_dir.exists():
                data_dir, s_mean, s_std = _create_synthetic_validation_dir(
                    tmp_root / "smt_data", n_samples=8
                )
            else:
                s_mean = np.zeros(5, dtype=np.float32)
                s_std = np.ones(5, dtype=np.float32)
            if ckpt_path is None:
                ckpt_path = str(
                    _create_dummy_checkpoint(
                        tmp_root / "dummy_best_model.pt",
                        sensor_mean=s_mean,
                        sensor_std=s_std,
                        seed=int(args.seed),
                    )
                )

        if ckpt_path is None:
            raise ValueError("--checkpoint 경로를 지정하거나 --dry_run 모드를 사용하세요.")

        summary = run_onnx_export_and_benchmark(
            checkpoint_path=ckpt_path,
            output_dir=out_dir,
            data_dir=data_dir,
            scaler_stats_path=args.scaler_stats,
            class_map_path=args.class_map_path,
            opset_version=int(args.opset),
            warmup_runs=2 if args.dry_run else int(args.warmup_runs),
            benchmark_runs=5 if args.dry_run else int(args.benchmark_runs),
            eval_batch_size=4 if args.dry_run else int(args.eval_batch_size),
            num_workers=0 if args.dry_run else int(args.num_workers),
            parse_workers=2 if args.dry_run else int(args.parse_workers),
            seed=int(args.seed),
            strict_full_counts=bool(args.strict_full_counts) and not args.dry_run,
            max_batches=2 if args.dry_run else None,
            show_progress=not args.dry_run,
        )

        print(f"\n[ONNX EXPORT & BENCHMARK DONE] opset={summary['opset_version']} | Params={summary['params_m']:.2f}M")
        for row in summary["benchmarks"]:
            lat = f"{row['latency_mean_ms']:.2f} ms" if row["latency_mean_ms"] is not None else "N/A (GPU req)"
            f1_str = f"{row['test_f1']:.4f}" if row["test_f1"] is not None else "N/A"
            print(
                f"  - {row['variant']:<18} | Size: {row['model_size_mb']:>6.2f} MB | "
                f"Latency(bs=1): {lat:<14} | Test F1: {f1_str} | Status: {row['status']}"
            )
        print(f"[ARTIFACTS] Saved under: {out_dir}")
        return summary
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
