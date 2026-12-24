"""What the GPU Details window shows: this computer's GPU and what the latest predictions ran on.

For a user who reports a problem. RWKV-SRS asks for such a view: its FP16 check
answers with FP32 arithmetic, or the CPU, without a message, so only these values
say what ran (its V2O_DOWNSTREAM_INTEGRATION.md). Everything shown is RWKV-SRS's own
report. The add-on judges no result, measures nothing and sends nothing.
"""

from __future__ import annotations

import json
import os
import platform
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .addon_config import (
    configured_model_generation,
    configured_prediction_mode,
    configured_runtime_model_id,
    process_many_mode,
    state_precision,
)
from .addon_version import addon_human_version
from .constants import VENDOR_ROOT
from .model_generation import model_generation_label
from .rwkv_performance_modes import predict_many_uses_gpu, prediction_mode_label
from .rwkv_processing import new_rwkvp_runtime
from .rwkv_runtime_resources import release_runtime_resources

Section = tuple[str, tuple[tuple[str, str], ...]]

_GRAPHICS_INTERFACES = {"Dx12": "Direct3D 12"}
_CARD_TYPES = {"DiscreteGpu": "dedicated", "IntegratedGpu": "integrated", "VirtualGpu": "virtual"}
# RWKV-SRS and its graphics library choose by these when they are set.
_CHOICE_VARIABLES = ("WGPU_BACKEND", "RWKV_SRS_GPU_ADAPTER", "WGPU_ADAPTER_NAME")


@dataclass(frozen=True)
class GPUPredictionUse:
    """What the latest predictions in a GPU Prediction Mode ran on."""

    at: float
    model_generation: str
    requested_math: str
    # RWKV-SRS's report on its GPU predictor; None when the CPU predicted.
    profile: Mapping[str, Any] | None
    failure: str = ""


_latest_use: GPUPredictionUse | None = None


def remember_gpu_predictions(use: GPUPredictionUse) -> None:
    global _latest_use
    _latest_use = use


def collect_gpu_details(
    config: Mapping[str, Any], *, anki_version: str, live_session_running: bool = False,
) -> tuple[Section, ...]:
    """Ask a runtime of the configured model for its GPU, and add what is known here."""

    generation = configured_model_generation(config)
    model_id = configured_runtime_model_id(config)
    runtime = new_rwkvp_runtime(
        model_id=model_id, model_generation=generation, gpu_prediction_math="fp16",
    )
    try:
        predict, predict_reason = _initialized_gpu(runtime, "predict")
        process, process_reason = _initialized_gpu(runtime, "process")
    finally:
        release_runtime_resources(runtime)
    prediction_mode = configured_prediction_mode(config)
    return (
        ("This Computer", _computer_rows(predict, predict_reason, process, process_reason)),
        (
            "Latest Predictions with a GPU Mode",
            _latest_rows(_latest_use, prediction_mode, live_session_running),
        ),
        ("Saved Settings", (
            ("RWKV Generation", model_generation_label(generation)),
            ("Underlying Model", model_id),
            ("Prediction Mode", prediction_mode_label(prediction_mode)),
            ("State Building Mode", prediction_mode_label(process_many_mode(config))),
            ("Card/note state", state_precision(config).upper()),
        )),
        ("Versions", (
            ("RWKV4Anki", addon_human_version() or "Unknown"),
            ("RWKV-SRS", _rwkv_srs_version()),
            ("Anki", anki_version),
            ("System", platform.platform()),
        )),
    )


def gpu_details_text(sections: Sequence[Section]) -> str:
    """The window's rows as plain text, for a bug report."""

    lines = ["RWKV4Anki GPU details"]
    for heading, rows in sections:
        lines += ["", heading, *(f"{label}: {text}" for label, text in rows)]
    return "\n".join(lines)


def _initialized_gpu(runtime: Any, operation: str) -> tuple[Mapping[str, Any] | None, str]:
    try:
        return runtime.initialize_gpu(operation), ""
    except Exception as exc:
        return None, str(exc) or type(exc).__name__


def _computer_rows(
    predict: Mapping[str, Any] | None,
    predict_reason: str,
    process: Mapping[str, Any] | None,
    process_reason: str,
) -> tuple[tuple[str, str], ...]:
    gpu = predict or process
    rows = [("Graphics card", "None that RWKV can use")] if gpu is None else list(_gpu_rows(gpu))
    if predict is None:
        predictions = f"Not available: {predict_reason}"
    else:
        fp16 = predict.get("prediction_math") == "fp16"
        predictions = f"Available, with {'FP16 and FP32' if fp16 else 'only FP32'} arithmetic"
        if reason := predict.get("prediction_math_fallback_reason"):
            predictions += f": {reason}"
    rows += [
        ("GPU predictions", predictions),
        ("GPU state building", "Available" if process else f"Not available: {process_reason}"),
    ]
    rows += [
        (f"{name} (environment)", os.environ[name])
        for name in _CHOICE_VARIABLES if os.environ.get(name)
    ]
    return tuple(rows)


def _gpu_rows(profile: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    name = str(profile.get("device_name") or "Unknown")
    kind = _CARD_TYPES.get(str(profile.get("device_type")))
    interface = str(profile.get("backend") or "Unknown")
    driver = (str(profile.get(key) or "").strip() for key in ("driver", "driver_info"))
    return (
        ("Graphics card", f"{name}, {kind}" if kind else name),
        ("Graphics interface", _GRAPHICS_INTERFACES.get(interface, interface)),
        ("Driver", ", ".join(filter(None, driver)) or "Not reported"),
    )


def _latest_rows(
    use: GPUPredictionUse | None, saved_mode: str, live_session_running: bool,
) -> tuple[tuple[str, str], ...]:
    if use is None:
        hint = (
            "Open Average Retrievability or start a Live Session, then open this window again."
            if predict_many_uses_gpu(saved_mode)
            else f"The saved Prediction Mode, {prediction_mode_label(saved_mode)}, uses the CPU."
        )
        return (("Predictions", f"None since Anki was started. {hint}"),)
    when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(use.at))
    rows = [
        ("When", "In the Live Session running now" if live_session_running else when),
        ("RWKV Generation", model_generation_label(use.model_generation)),
    ]
    requested = use.requested_math.upper()
    if use.profile is None:
        rows.append(("Ran on", f"The CPU (Fast), instead of the GPU with {requested} arithmetic"))
        rows.append(("Reason", use.failure or "RWKV-SRS did not report one"))
        return tuple(rows)
    used = str(use.profile.get("prediction_math") or "unknown").upper()
    instead = "" if used == requested else f", instead of {requested}"
    rows.append(("Ran on", f"The GPU, with {used} arithmetic{instead}"))
    if checked := use.profile.get("prediction_self_check_rows"):
        difference = float(use.profile.get("last_prediction_self_check_difference") or 0.0)
        rows.append((
            "Compared with the CPU",
            f"{checked:,} predictions; largest difference in the last comparison: "
            f"{difference * 100:.3f} percentage points",
        ))
    if reason := use.profile.get("prediction_math_fallback_reason"):
        rows.append(("Reason", str(reason)))
    return tuple(rows)


def _rwkv_srs_version() -> str:
    from rwkv_srs._native import native_api_version

    native_api = f"native API {native_api_version()}"
    try:
        vendor = json.loads((VENDOR_ROOT / "RWKV_SRS_VENDOR.json").read_text(encoding="utf-8"))
        # A development bundle names only its wheel: rwkv_srs-VERSION-cp39-....whl.
        version = vendor.get("rwkv_srs_version") or vendor["wheel"]["name"].split("-")[1]
    except (OSError, ValueError, LookupError, AttributeError, TypeError):
        return native_api
    return f"{version}, {native_api}"
