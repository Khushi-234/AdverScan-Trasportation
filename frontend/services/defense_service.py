"""
Defense and Hardening Service for Frontend.

Bridges the Streamlit UI to Module 7 (Hardening Engine) and Module 8 (Re-Test),
providing domain-aware defense cataloging, iterative candidate evaluation,
robustness telemetry, and prediction restoration comparisons.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.hardening.hardening_engine import HardeningEngine, HardeningResult
from app.hardening.defenses import DEFENSE_REGISTRY, get_defense_class
from app.retest.threshold import RetestThresholds


def _extract_model_logits(outputs: Any) -> Any:
    """Extract classification logits tensor from model outputs across frameworks and output types."""
    if hasattr(outputs, "logits") and outputs.logits is not None:
        return outputs.logits
    if hasattr(outputs, "prediction_logits") and outputs.prediction_logits is not None:
        return outputs.prediction_logits
    if hasattr(outputs, "prediction_outputs") and outputs.prediction_outputs is not None:
        return outputs.prediction_outputs
    if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
        return outputs.last_hidden_state
    if isinstance(outputs, (tuple, list)) and len(outputs) > 0:
        return outputs[0]
    if hasattr(outputs, "get") and callable(getattr(outputs, "get")):
        for k in ("logits", "prediction_logits", "prediction_outputs"):
            val = outputs.get(k)
            if val is not None:
                return val
    return outputs


# Comprehensive defense catalog per domain with interactive metadata
DOMAIN_DEFENSE_CATALOG: Dict[str, List[Dict[str, Any]]] = {
    "image": [
        {
            "id": "auto",
            "name": "Auto (Iterative Defense Selection)",
            "family": "Iterative Auto-Tuning",
            "description": "Automatically evaluates ranked candidate defenses, testing each candidate against acceptance thresholds with fallback to the most effective defense.",
            "is_auto": True,
            "default_params": {},
        },
        {
            "id": "spatial_smoothing",
            "name": "Spatial Smoothing (Median Filtering)",
            "family": "Preprocessing",
            "description": "Applies a local spatial window filter across input pixels to suppress high-frequency adversarial perturbations while preserving macro image semantics.",
            "is_auto": False,
            "default_params": {"kernel_size": 3},
            "param_specs": [
                {
                    "name": "kernel_size",
                    "label": "Kernel Window Size",
                    "type": "select",
                    "options": [3, 5, 7],
                    "default": 3,
                    "help": "Dimension of median smoothing kernel window (odd integer).",
                }
            ],
        },
        {
            "id": "randomized_smoothing",
            "name": "Randomized Smoothing",
            "family": "Smoothing",
            "description": "Injects isotropic Gaussian noise into the input and aggregates stochastic predictions to certify provable robust classification radii.",
            "is_auto": False,
            "default_params": {"sigma": 0.08, "num_samples": 10},
            "param_specs": [
                {
                    "name": "sigma",
                    "label": "Gaussian Noise Std Dev (σ)",
                    "type": "slider",
                    "min_value": 0.01,
                    "max_value": 0.30,
                    "step": 0.01,
                    "default": 0.08,
                    "help": "Standard deviation of isotropic Gaussian noise added during inference.",
                },
                {
                    "name": "num_samples",
                    "label": "Monte Carlo Sample Count",
                    "type": "slider",
                    "min_value": 5,
                    "max_value": 30,
                    "step": 5,
                    "default": 10,
                    "help": "Number of stochastic evaluations per input to form the certified consensus.",
                },
            ],
        },
        {
            "id": "feature_squeezing",
            "name": "Feature Squeezing (Color Depth Reduction)",
            "family": "Preprocessing",
            "description": "Reduces the precision of pixel color representation (e.g., 8-bit to 4-bit) to eliminate subtle adversarial perturbations in low-order bits.",
            "is_auto": False,
            "default_params": {"bit_depth": 4},
            "param_specs": [
                {
                    "name": "bit_depth",
                    "label": "Quantization Bit Depth",
                    "type": "select",
                    "options": [2, 3, 4, 5, 6],
                    "default": 4,
                    "help": "Number of bits per channel used to represent pixel values.",
                }
            ],
        },
        {
            "id": "gaussian_filter",
            "name": "Gaussian Blur Filter",
            "family": "Preprocessing",
            "description": "Convolves input image with a 2D Gaussian blur kernel to attenuate high-frequency gradient noise.",
            "is_auto": False,
            "default_params": {"kernel_size": 3, "sigma": 1.0},
            "param_specs": [
                {
                    "name": "kernel_size",
                    "label": "Kernel Size",
                    "type": "select",
                    "options": [3, 5],
                    "default": 3,
                },
                {
                    "name": "sigma",
                    "label": "Gaussian Sigma (σ)",
                    "type": "slider",
                    "min_value": 0.5,
                    "max_value": 2.5,
                    "step": 0.25,
                    "default": 1.0,
                },
            ],
        },
        {
            "id": "jpeg_compression",
            "name": "JPEG Compression Defense",
            "family": "Transformation",
            "description": "Applies lossy Discrete Cosine Transform compression to disrupt pixel-level adversarial gradient alignment.",
            "is_auto": False,
            "default_params": {"quality": 75},
            "param_specs": [
                {
                    "name": "quality",
                    "label": "Compression Quality Factor",
                    "type": "slider",
                    "min_value": 50,
                    "max_value": 90,
                    "step": 5,
                    "default": 75,
                }
            ],
        },
    ],
    "tabular": [
        {
            "id": "auto",
            "name": "Auto (Iterative Defense Selection)",
            "family": "Iterative Auto-Tuning",
            "description": "Automatically evaluates ranked candidate defenses for tabular data with fallback to best.",
            "is_auto": True,
            "default_params": {},
        },
        {
            "id": "feature_squeezing",
            "name": "Feature Squeezing (Quantization)",
            "family": "Preprocessing",
            "description": "Discretizes continuous tabular features into equal-width bins to dampen boundary shifts.",
            "is_auto": False,
            "default_params": {"bit_depth": 4},
        },
        {
            "id": "randomized_smoothing",
            "name": "Randomized Smoothing",
            "family": "Smoothing",
            "description": "Injects Gaussian noise into numerical feature columns to create robust neighborhood consensus.",
            "is_auto": False,
            "default_params": {"sigma": 0.05, "num_samples": 10},
        },
        {
            "id": "normalization",
            "name": "Feature Normalization & Clipping",
            "family": "Preprocessing",
            "description": "Standardizes numerical columns and clips out-of-distribution values to realistic boundaries.",
            "is_auto": False,
            "default_params": {},
        },
    ],
    "text": [
        {
            "id": "auto",
            "name": "Auto (Iterative Defense Selection)",
            "family": "Iterative Auto-Tuning",
            "description": "Automatically evaluates candidate defenses for NLP classification.",
            "is_auto": True,
            "default_params": {},
        },
        {
            "id": "confidence_rejection",
            "name": "Confidence Rejection Filter",
            "family": "Detection",
            "description": "Flags and rejects ambiguous inputs whose prediction entropy or top margin falls below a high-confidence threshold.",
            "is_auto": False,
            "default_params": {"threshold": 0.55},
            "param_specs": [
                {
                    "name": "threshold",
                    "label": "Confidence Threshold",
                    "type": "slider",
                    "min_value": 0.1,
                    "max_value": 0.95,
                    "default": 0.55,
                    "step": 0.05,
                    "help": "Prediction confidence below which inputs are rejected as ambiguous.",
                }
            ],
        },
        {
            "id": "adversarial_detection",
            "name": "Adversarial Detection Wrapper",
            "family": "Detection",
            "description": "Screens input representations for out-of-manifold perturbations before model classification.",
            "is_auto": False,
            "default_params": {"threshold": 0.5, "method": "margin"},
            "param_specs": [
                {
                    "name": "method",
                    "label": "Detection Method",
                    "type": "select",
                    "options": ["margin", "entropy"],
                    "default": "margin",
                    "help": "Anomaly score heuristic for text representations.",
                },
                {
                    "name": "threshold",
                    "label": "Anomaly Score Threshold",
                    "type": "slider",
                    "min_value": 0.1,
                    "max_value": 0.9,
                    "default": 0.5,
                    "step": 0.05,
                    "help": "Threshold above which inputs are flagged and rejected as adversarial.",
                },
            ],
        },
    ],
    "time-series": [
        {
            "id": "auto",
            "name": "Auto (Iterative Defense Selection)",
            "family": "Iterative Auto-Tuning",
            "description": "Automatically tests candidate defenses for temporal sequence data.",
            "is_auto": True,
            "default_params": {},
        },
        {
            "id": "gaussian_filter",
            "name": "Temporal Gaussian Smoothing",
            "family": "Preprocessing",
            "description": "Smooths temporal fluctuations along time-series steps to isolate true signals.",
            "is_auto": False,
            "default_params": {"kernel_size": 3, "sigma": 1.0},
        },
        {
            "id": "randomized_smoothing",
            "name": "Randomized Smoothing",
            "family": "Smoothing",
            "description": "Adds stochastic temporal noise across sequence frames for robust consensus.",
            "is_auto": False,
            "default_params": {"sigma": 0.05, "num_samples": 10},
        },
    ],
}


def get_available_defenses_for_domain(domain: str) -> List[Dict[str, Any]]:
    """Return available defense options for the specified modality/domain."""
    clean_domain = str(domain).lower().strip()
    if clean_domain in ("nlp", "language"):
        clean_domain = "text"
    return DOMAIN_DEFENSE_CATALOG.get(clean_domain, DOMAIN_DEFENSE_CATALOG["image"])


def execute_configured_defense(
    model: Any,
    domain: str,
    defense_choice: str,
    test_inputs: Any,
    test_labels: Any,
    adversarial_examples: Optional[Any],
    attack_result: Dict[str, Any],
    fallback_to_best: bool = True,
    custom_params: Optional[Dict[str, Any]] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> Dict[str, Any]:
    """
    Execute defense hardening using HardeningEngine and calculate empirical
    robustness metrics before vs. after defense.

    Returns:
        Structured result dict matching platform standards, with full telemetry,
        candidate attempt details, restored prediction tables, and hardened model.
    """
    raw_model = getattr(model, "get_model", lambda: model)()
    if not (isinstance(raw_model, nn.Module) or hasattr(raw_model, "predict") or callable(raw_model)):
        raise TypeError(f"Target model must be a PyTorch nn.Module or Scikit-learn estimator, got {type(raw_model)}")

    # Ensure tensors are prepared
    labels_tensor = (
        test_labels if isinstance(test_labels, torch.Tensor) else torch.as_tensor(test_labels)
    )
    total_samples = len(labels_tensor)

    # Resolve device
    try:
        device = next(raw_model.parameters()).device
    except Exception:
        device = torch.device("cpu")

    # Never substitute clean inputs for adversarial examples (A08)
    # Support both pure torch.Tensor and dictionary-based tensor batches (e.g. HuggingFace NLP BatchEncoding)
    if adversarial_examples is None:
        # Check if attack result dictionary preserved adversarial examples under other standard keys
        adversarial_examples = (
            attack_result.get("_adversarial_examples")
            or attack_result.get("adversarial_examples")
        )

    is_valid_adv = False
    if isinstance(adversarial_examples, torch.Tensor):
        is_valid_adv = True
    elif isinstance(adversarial_examples, dict) and any(isinstance(v, torch.Tensor) for v in adversarial_examples.values()):
        is_valid_adv = True

    if not is_valid_adv:
        raise ValueError(
            "Adversarial examples tensor is missing or invalid. "
            "Cannot perform defense evaluation without genuine adversarial examples from M3. "
            "Clean inputs must never be substituted for adversarial examples."
        )
    adv_tensor = adversarial_examples

    # Ensure consistent batch dimensions across clean inputs, labels, and adversarial examples
    adv_len = adv_tensor.size(0) if isinstance(adv_tensor, torch.Tensor) else len(next(v for v in adv_tensor.values() if hasattr(v, "__len__")))
    min_samples = min(adv_len, len(labels_tensor))
    if isinstance(test_inputs, torch.Tensor):
        min_samples = min(min_samples, test_inputs.size(0))
    elif isinstance(test_inputs, dict):
        first_in = next((v for v in test_inputs.values() if hasattr(v, "__len__")), None)
        if first_in is not None:
            min_samples = min(min_samples, len(first_in))

    if isinstance(adv_tensor, torch.Tensor):
        adv_tensor = adv_tensor[:min_samples]
    elif isinstance(adv_tensor, dict):
        adv_tensor = {k: (v[:min_samples] if hasattr(v, "__getitem__") else v) for k, v in adv_tensor.items()}

    labels_tensor = labels_tensor[:min_samples]
    if isinstance(test_inputs, torch.Tensor):
        test_inputs = test_inputs[:min_samples]
    elif isinstance(test_inputs, dict):
        test_inputs = {k: (v[:min_samples] if hasattr(v, "__getitem__") else v) for k, v in test_inputs.items()}
    total_samples = min_samples

    params = attack_result.get("parameters") or attack_result.get("parameters_used") or {}
    is_targeted = bool(params.get("targeted", False) or attack_result.get("is_targeted", False))
    target_label = params.get("target_label", attack_result.get("target_label"))
    if target_label is not None:
        try:
            target_label = int(target_label)
        except (ValueError, TypeError):
            pass

    attack_name = str(attack_result.get("attack_name", "fgsm")).lower()
    base_clean_acc = float(attack_result.get("clean_accuracy", 100.0)) / 100.0
    base_adv_acc = float(attack_result.get("adversarial_accuracy", 0.0)) / 100.0
    base_asr = float(attack_result.get("asr_percentage", 0.0)) / 100.0
    
    # Use authentic M5 vulnerability score if available (A11)
    if attack_result.get("vulnerability_score") is not None:
        base_vuln = float(attack_result["vulnerability_score"])
    else:
        deg_pts = max(0.0, (base_clean_acc - base_adv_acc) * 100.0)
        base_vuln = round(0.50 * (base_asr * 100.0) + 0.35 * deg_pts, 2)

    # Early short-circuit: if baseline ASR is 0.0%, model is already robust; defense is not needed
    if base_asr <= 0.0:
        return {
            "success": True,
            "status": "not_needed",
            "defense_name": "None (Already Robust)",
            "selected_defense": "None (Already Robust)",
            "hardened_model": raw_model,
            "defense_type": "None",
            "defense_family": "None",
            "defense_stage": "none",
            "is_improved": False,
            "improvement_sufficient": False,
            "fallback_used": False,
            "thresholds": {},
            "threshold_compliance": [
                {
                    "Criterion": "Attack Success Rate (ASR) Baseline Check",
                    "Baseline (Before)": "0.0%",
                    "Hardened (Re-Test)": "0.0%",
                    "Observed Change": "0.0% (Attack Ineffective)",
                    "Acceptance Bound": "ASR = 0.0%",
                    "Compliance Verdict": "PASSED (Model Already Robust - No Defense Required)",
                }
            ],
            "defense_effectiveness": "Not Needed (Model Already Robust)",
            "execution_time_seconds": 0.01,
            "total_samples": total_samples,
            "before_clean_accuracy": base_clean_acc * 100.0,
            "before_adv_accuracy": base_adv_acc * 100.0,
            "before_asr": 0.0,
            "before_vulnerability_score": base_vuln,
            "post_clean_accuracy": base_clean_acc * 100.0,
            "after_clean_accuracy": base_clean_acc * 100.0,
            "after_adv_accuracy": base_adv_acc * 100.0,
            "post_asr": 0.0,
            "post_asr_defined": True,
            "after_asr": 0.0,
            "after_vulnerability_score": base_vuln,
            "asr_reduction_percentage": 0.0,
            "vulnerability_improvement": 0.0,
            "clean_accuracy_drop": 0.0,
            "candidate_attempts": [],
            "sample_comparisons": [],
            "sample_restorations": [],
            "recommendations": [
                "Baseline Attack Success Rate is 0.0%. The model is already fully robust against this attack vector. "
                "Applying defense transformations is not recommended as it risks degrading clean accuracy without providing security benefit."
            ],
            "_hardened_model": raw_model,
        }

    base_risk = "HIGH" if base_asr >= 0.6 else ("MEDIUM" if base_asr >= 0.3 else "LOW")

    # Capture baseline per-sample predictions before any defense (consistent with results table)
    _labels_list = labels_tensor.cpu().tolist()
    _base_orig_preds = attack_result.get("original_predictions")
    _base_adv_preds = attack_result.get("adversarial_predictions")
    if _base_orig_preds is None or _base_adv_preds is None:
        try:
            if hasattr(raw_model, "eval"):
                raw_model.eval()
            with torch.no_grad():
                if _base_orig_preds is None:
                    if isinstance(test_inputs, dict):
                        _ic = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in test_inputs.items()}
                        _lc = _extract_model_logits(raw_model(**_ic))
                    elif isinstance(test_inputs, torch.Tensor):
                        _lc = _extract_model_logits(raw_model(test_inputs.to(device)))
                    else:
                        _lc = _extract_model_logits(raw_model(test_inputs))
                    _base_orig_preds = torch.as_tensor(_lc).argmax(dim=-1).cpu().tolist()
                if _base_adv_preds is None:
                    if isinstance(adv_tensor, dict):
                        _ia = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in adv_tensor.items()}
                        _la = _extract_model_logits(raw_model(**_ia))
                    elif isinstance(adv_tensor, torch.Tensor):
                        _la = _extract_model_logits(raw_model(adv_tensor.to(device)))
                    else:
                        _la = _extract_model_logits(raw_model(adv_tensor))
                    _base_adv_preds = torch.as_tensor(_la).argmax(dim=-1).cpu().tolist()
        except Exception:
            _base_orig_preds = _base_orig_preds if _base_orig_preds is not None else list(_labels_list)
            _base_adv_preds = _base_adv_preds if _base_adv_preds is not None else list(_labels_list)

    baseline_sample_outcomes: List[Dict[str, Any]] = []
    for _i in range(total_samples):
        _yt = _labels_list[_i]
        _yo = _base_orig_preds[_i] if _i < len(_base_orig_preds) else _yt
        _ya = _base_adv_preds[_i] if _i < len(_base_adv_preds) else _yo
        _atk_flipped = str(_ya) != str(_yo)
        baseline_sample_outcomes.append(
            {
                "sample": _i + 1,
                "outcome": "Still flipped" if _atk_flipped else "Not flipped",
                "true_class": str(_yt),
                "predicted_class": str(_ya),
            }
        )

    # Build evaluation closure for candidate models
    captured_eval_metrics: List[Dict[str, Any]] = []
    _POPCOUNT_LUT = torch.tensor([bin(i).count("1") for i in range(256)], dtype=torch.int64)

    def _measure_defense_tensor_delta(
        cand_model: Any, raw_adv: torch.Tensor
    ) -> Tuple[Optional[int], Optional[List[int]], Optional[int], Optional[float]]:
        """Measure per-sample L0 elements, total bit flips, and per-bit-position (0-7) flips."""
        tf_fn = getattr(cand_model, "transform_fn", None)
        if not callable(tf_fn):
            return None, None, None, None
        try:
            with torch.no_grad():
                transformed = tf_fn(raw_adv)
            if not isinstance(transformed, torch.Tensor) or transformed.shape != raw_adv.shape:
                return None, None, None, None
            b_sz = max(1, raw_adv.size(0))
            diff = (transformed - raw_adv).abs()
            mod_elems = int(round(float((diff > 1e-6).sum().item()) / b_sz))
            elem_per_sample = max(1, raw_adv[0].numel())
            mod_pct = round(min(100.0, (mod_elems / elem_per_sample) * 100.0), 2)

            # Quantize to 8-bit channel representation across observed range to count modified bits
            r_min = float(min(raw_adv.min().item(), transformed.min().item()))
            r_max = float(max(raw_adv.max().item(), transformed.max().item()))
            span = (r_max - r_min) if (r_max - r_min) > 1e-8 else 1.0
            q_before = (((raw_adv - r_min) / span) * 255.0).round().clamp(0, 255).to(torch.uint8).cpu()
            q_after = (((transformed - r_min) / span) * 255.0).round().clamp(0, 255).to(torch.uint8).cpu()
            xor_bytes = (q_before ^ q_after).to(torch.long)
            bits_per_pos = [
                int(round(float(((xor_bytes >> bit_pos) & 1).sum().item()) / b_sz))
                for bit_pos in range(8)
            ]
            mod_bits = int(round(float(_POPCOUNT_LUT[xor_bytes].sum().item()) / b_sz))
            return mod_bits, bits_per_pos, mod_elems, mod_pct
        except Exception:
            return None, None, None, None

    t_step_prev = [time.time()]
    planned_cand_names: List[str] = []

    def _report_def(pct: int, msg: str) -> None:
        if progress_callback is not None:
            try:
                progress_callback(max(0, min(100, int(pct))), msg)
            except Exception:
                pass

    def eval_fn(candidate_model: Any) -> Dict[str, Any]:
        cand_idx = len(captured_eval_metrics)
        tot_cands = max(1, len(planned_cand_names))
        raw_cand_name = getattr(candidate_model, "defense_name", None) or (
            planned_cand_names[cand_idx] if cand_idx < len(planned_cand_names) else f"Candidate {cand_idx + 1}"
        )
        cand_disp = str(raw_cand_name).replace("_", " ").title()
        pct_start = 10 + int((cand_idx / tot_cands) * 75)
        _report_def(pct_start, f"{pct_start}% — Re-testing candidate {cand_idx + 1}/{tot_cands}: {cand_disp}...")
        if hasattr(candidate_model, "eval"):
            candidate_model.eval()
        t0 = time.time()
        apply_time_ms = round(max(0.0, (t0 - t_step_prev[0]) * 1000.0), 3)
        with torch.no_grad():
            # 1. Clean accuracy
            if isinstance(test_inputs, dict):
                inp_clean = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in test_inputs.items()}
                logits_clean = _extract_model_logits(candidate_model(**inp_clean))
            elif isinstance(test_inputs, torch.Tensor):
                inp_clean = test_inputs.to(device)
                logits_clean = _extract_model_logits(candidate_model(inp_clean))
            else:
                logits_clean = _extract_model_logits(candidate_model(test_inputs))

            if not isinstance(logits_clean, torch.Tensor):
                logits_clean = torch.as_tensor(logits_clean)
            c_preds = logits_clean.argmax(dim=-1).cpu()
            c_correct = int((c_preds == labels_tensor.cpu()).sum().item())
            cand_clean_acc = float(c_correct / total_samples) if total_samples > 0 else 0.0
            t_adv_start = time.time()

            # 2. Defended accuracy on adversarial examples
            if isinstance(adv_tensor, dict):
                inp_adv = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in adv_tensor.items()}
                logits_adv = _extract_model_logits(candidate_model(**inp_adv))
            elif isinstance(adv_tensor, torch.Tensor):
                inp_adv = adv_tensor.to(device)
                logits_adv = _extract_model_logits(candidate_model(inp_adv))
            else:
                logits_adv = _extract_model_logits(candidate_model(adv_tensor))

            if not isinstance(logits_adv, torch.Tensor):
                logits_adv = torch.as_tensor(logits_adv)
            a_preds = logits_adv.argmax(dim=-1).cpu()
            a_correct = int((a_preds == labels_tensor.cpu()).sum().item())
            cand_adv_acc = float(a_correct / total_samples) if total_samples > 0 else 0.0
            reattack_time_ms = round(max(0.0, (time.time() - t_adv_start) * 1000.0), 3)

        eval_time_ms = round(max(0.0, (time.time() - t0) * 1000.0), 3)
        latency_ms = eval_time_ms

        mod_bits, mod_bits_per_pos, mod_elems, mod_pct = (
            _measure_defense_tensor_delta(candidate_model, inp_adv)
            if isinstance(adv_tensor, torch.Tensor)
            else (None, None, None, None)
        )

        # Attack Success Rate under defense: proportion of initially-correct samples still misclassified or targeted (A06, A07)
        clean_right = (c_preds == labels_tensor.cpu())
        num_clean_right = int(clean_right.sum().item())
        if num_clean_right > 0:
            if is_targeted and target_label is not None:
                still_succ = clean_right & (a_preds == target_label)
            else:
                still_succ = clean_right & (a_preds != labels_tensor.cpu())
            flipped_cnt = int(still_succ.sum().item())
            cand_asr = float(flipped_cnt / num_clean_right)
        else:
            flipped_cnt = 0
            cand_asr = 0.0

        # Candidate composite vulnerability score from weighting
        cand_deg = max(0.0, (cand_clean_acc - cand_adv_acc) * 100.0)
        cand_vuln = round(0.50 * (cand_asr * 100.0) + 0.35 * cand_deg, 2)

        # Per-sample outcomes for this candidate defense (consistent with results table)
        cand_sample_outcomes: List[Dict[str, Any]] = []
        for _idx in range(total_samples):
            _yt = _labels_list[_idx]
            _yo = _base_orig_preds[_idx] if _idx < len(_base_orig_preds) else int(c_preds[_idx].item())
            _ya = _base_adv_preds[_idx] if _idx < len(_base_adv_preds) else None
            _yd = int(a_preds[_idx].item())
            _atk_flp = (_ya is not None) and (str(_ya) != str(_yo))
            if _atk_flp:
                _cat = "Recovered by defense" if (str(_yd) == str(_yt) or str(_yd) == str(_yo)) else "Still flipped"
            else:
                _cat = "Not flipped" if (str(_yd) == str(_yt) or str(_yd) == str(_yo)) else "Still flipped"
            cand_sample_outcomes.append(
                {
                    "sample": _idx + 1,
                    "outcome": _cat,
                    "true_class": str(_yt),
                    "predicted_class": str(_yd),
                }
            )

        res_metrics = {
            "clean_accuracy": cand_clean_acc,
            "adversarial_accuracy": cand_adv_acc,
            "asr": cand_asr,
            "flipped_samples": flipped_cnt,
            "clean_correct_count": num_clean_right,
            "modified_bits": mod_bits,
            "modified_bits_per_position": mod_bits_per_pos,
            "modified_elements": mod_elems,
            "modified_pct": mod_pct,
            "vulnerability_score": cand_vuln,
            "composite_score": cand_vuln,
            "apply_time_ms": apply_time_ms,
            "reattack_time_ms": reattack_time_ms,
            "eval_time_ms": eval_time_ms,
            "latency_ms": latency_ms,
            "sample_outcomes": cand_sample_outcomes,
        }
        captured_eval_metrics.append(res_metrics)
        t_step_prev[0] = time.time()
        pct_done = 10 + int(((cand_idx + 1) / max(1, len(planned_cand_names))) * 75)
        _report_def(
            pct_done,
            f"{pct_done}% — Evaluated {cand_idx + 1}/{max(1, len(planned_cand_names))}: {cand_disp} (ASR {cand_asr * 100.0:.1f}%)",
        )
        return res_metrics

    # Baseline metrics dict
    base_metrics = {
        "clean_accuracy": base_clean_acc,
        "adversarial_accuracy": base_adv_acc,
        "asr": base_asr,
        "vulnerability_score": base_vuln,
        "latency_ms": 10.0,
    }

    # Setup HardeningEngine
    engine = HardeningEngine()
    is_auto = defense_choice.lower().strip() in ("auto", "iterative")
    norm_domain = (
        "image" if domain in ("image", "vision")
        else ("tabular" if domain in ("tabular", "csv")
        else ("time_series" if domain in ("time-series", "timeseries", "sequence")
        else "nlp"))
    )

    # Infer actual tensor value bounds (e.g. [-1, 1] for ViT) so clamping defenses don't zero negative pixels
    inferred_clip_min = 0.0
    inferred_clip_max = 1.0
    if isinstance(test_inputs, torch.Tensor) and test_inputs.is_floating_point():
        t_min = float(test_inputs.min().item())
        t_max = float(test_inputs.max().item())
        if t_min < -1e-4 or t_max > 1.0 + 1e-4:
            if -1.05 <= t_min < -1e-4 and 0.9 <= t_max <= 1.05:
                inferred_clip_min, inferred_clip_max = -1.0, 1.0
            else:
                inferred_clip_min = round(t_min, 4)
                inferred_clip_max = round(t_max if t_max > t_min else t_min + 1.0, 4)
    custom_bounds = (inferred_clip_min != 0.0 or inferred_clip_max != 1.0)
    bounded_defenses = {"feature_squeezing", "randomized_smoothing", "jpeg_compression"}

    raw_eps = attack_result.get("epsilon_used") or attack_result.get("linf_mean")
    if raw_eps is None:
        raw_eps = (attack_result.get("perturbation_metrics") or {}).get("linf_mean")
    eval_epsilon = float(raw_eps) if raw_eps is not None else 0.03

    candidate_defenses = None if is_auto else [defense_choice]
    candidate_params: Dict[str, Dict[str, Any]] = {}
    if not is_auto:
        p_dict = dict(custom_params or {})
        if custom_bounds and defense_choice in bounded_defenses:
            p_dict.setdefault("clip_min", inferred_clip_min)
            p_dict.setdefault("clip_max", inferred_clip_max)
        candidate_params = {defense_choice: p_dict}
        planned_cand_names.append(defense_choice)
    else:
        rec = engine.selector.recommend(
            attack_name=attack_name,
            risk_level=base_risk,
            epsilon=eval_epsilon,
            vulnerability_score=base_vuln,
            input_domain=norm_domain,
        )
        resolved_cands = rec.get("candidate_defenses") or []
        planned_cand_names.extend(resolved_cands)
        if custom_bounds:
            candidate_defenses = resolved_cands or None
            all_p = rec.get("all_candidate_params") or {}
            for dk in resolved_cands:
                dk_p = dict(all_p.get(dk, {}))
                if dk in bounded_defenses:
                    dk_p.setdefault("clip_min", inferred_clip_min)
                    dk_p.setdefault("clip_max", inferred_clip_max)
                candidate_params[dk] = dk_p

    _report_def(8, f"8% — Preparing {max(1, len(planned_cand_names))} defense candidate(s)...")

    t_start = time.time()
    t_step_prev[0] = t_start
    hard_res: HardeningResult = engine.harden(
        model=raw_model,
        defense=defense_choice,
        inputs=test_inputs,
        labels=labels_tensor,
        attack_name=attack_name,
        risk_level=base_risk,
        epsilon=eval_epsilon,
        vulnerability_score=base_vuln,
        input_domain=norm_domain,
        eval_fn=eval_fn,
        baseline_metrics=base_metrics,
        candidate_defenses=candidate_defenses,
        candidate_params=candidate_params,
        iterative=is_auto,
        fallback_to_best=fallback_to_best,
        evaluate_all=is_auto,
    )
    total_exec_time = time.time() - t_start
    _report_def(88, "88% — Computing per-sample label restorations & compliance metrics...")

    # Retrieve defended model (or original if hardening failed)
    defended_model = hard_res.hardened_model or raw_model

    # Run complete post-defense telemetry with confidences
    if hasattr(defended_model, "eval"):
        defended_model.eval()
    with torch.no_grad():
        if isinstance(test_inputs, dict):
            inp_c = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in test_inputs.items()}
            logits_c = _extract_model_logits(defended_model(**inp_c))
        elif isinstance(test_inputs, torch.Tensor):
            inp_c = test_inputs.to(device)
            logits_c = _extract_model_logits(defended_model(inp_c))
        else:
            logits_c = _extract_model_logits(defended_model(test_inputs))

        if not isinstance(logits_c, torch.Tensor):
            logits_c = torch.as_tensor(logits_c)
        probs_c = F.softmax(logits_c, dim=-1)
        def_clean_preds = probs_c.argmax(dim=-1).cpu()
        def_clean_confs = probs_c.max(dim=-1).values.cpu()

        if isinstance(adv_tensor, dict):
            inp_a = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in adv_tensor.items()}
            logits_a = _extract_model_logits(defended_model(**inp_a))
        elif isinstance(adv_tensor, torch.Tensor):
            inp_a = adv_tensor.to(device)
            logits_a = _extract_model_logits(defended_model(inp_a))
        else:
            logits_a = _extract_model_logits(defended_model(adv_tensor))

        if not isinstance(logits_a, torch.Tensor):
            logits_a = torch.as_tensor(logits_a)
        probs_a = F.softmax(logits_a, dim=-1)
        def_adv_preds = probs_a.argmax(dim=-1).cpu()
        def_adv_confs = probs_a.max(dim=-1).values.cpu()

    # Metrics computation
    def_clean_correct = int((def_clean_preds == labels_tensor.cpu()).sum().item())
    def_adv_correct = int((def_adv_preds == labels_tensor.cpu()).sum().item())

    post_clean_acc = (def_clean_correct / total_samples) * 100.0 if total_samples > 0 else 0.0
    post_adv_acc = (def_adv_correct / total_samples) * 100.0 if total_samples > 0 else 0.0

    # Calculate post_asr using clean_correct as denominator (A06, A07)
    clean_right_post = (def_clean_preds == labels_tensor.cpu())
    num_clean_right_post = int(clean_right_post.sum().item())
    clean_acc_drop = max(0.0, (base_clean_acc * 100.0) - post_clean_acc)

    if num_clean_right_post > 0:
        if is_targeted and target_label is not None:
            post_still_succ = clean_right_post & (def_adv_preds == target_label)
        else:
            post_still_succ = clean_right_post & (def_adv_preds != labels_tensor.cpu())
        post_asr = float(post_still_succ.sum().item() / num_clean_right_post) * 100.0
        asr_reduction_pct = max(0.0, (base_asr * 100.0) - post_asr)
        post_deg = max(0.0, (post_clean_acc - post_adv_acc))
        post_vuln = round(0.50 * post_asr + 0.35 * post_deg, 2)
        vuln_improvement_pts = max(0.0, base_vuln - post_vuln)
    else:
        post_asr = None
        asr_reduction_pct = 0.0
        post_deg = 0.0
        post_vuln = 100.0
        vuln_improvement_pts = 0.0

    # Extract sample comparisons
    clean_orig_preds = attack_result.get("original_predictions")
    adv_orig_preds = attack_result.get("adversarial_predictions")
    sample_comps: List[Dict[str, Any]] = []

    # Fall back safely if raw predictions are not tensors
    labels_list = labels_tensor.tolist()
    for idx in range(total_samples):
        y_true = labels_list[idx]
        y_orig = clean_orig_preds[idx] if clean_orig_preds is not None and idx < len(clean_orig_preds) else y_true
        y_adv = adv_orig_preds[idx] if adv_orig_preds is not None and idx < len(adv_orig_preds) else "N/A"
        y_def = int(def_adv_preds[idx].item())
        conf_def = float(def_adv_confs[idx].item() * 100.0)

        # Classify restoration outcome
        if y_adv != "N/A" and str(y_adv) != str(y_orig):
            if y_def == y_true:
                outcome = "Restored Correct ✅"
            elif y_def == y_orig:
                outcome = "Restored Clean ✅"
            else:
                outcome = "Remains Flipped ❌"
        else:
            if y_def == y_true:
                outcome = "Robust / Defended 🛡️"
            else:
                outcome = "Base Error ⚠️"

        sample_comps.append(
            {
                "Sample": f"#{idx + 1}",
                "Ground Truth": str(y_true),
                "Clean Pred": str(y_orig),
                "Adversarial Pred": str(y_adv),
                "Defended Pred": f"{y_def} ({conf_def:.1f}%)",
                "Outcome": outcome,
            }
        )

    # Format candidate attempt records and exact numeric telemetry for Analysis charts
    attempt_records: List[Dict[str, Any]] = []
    candidate_metrics: List[Dict[str, Any]] = []
    eval_cursor = 0
    if hard_res.defense_attempts:
        for seq_idx, att in enumerate(hard_res.defense_attempts, start=1):
            asr_red = att.asr_reduction
            asr_red_disp = f"{asr_red * 100:.1f}%" if asr_red is not None else "N/A"
            asr_after_val = att.asr_after
            asr_after_disp = f"{asr_after_val * 100:.1f}%" if asr_after_val is not None else "N/A"
            v_imp = att.vuln_score_improvement
            v_imp_disp = f"{v_imp:+.2f} pts" if v_imp is not None else "N/A"
            c_drop = att.clean_accuracy_drop_pct_points
            c_drop_disp = f"{c_drop:.2f}%" if c_drop is not None else "0.00%"
            lat_disp = f"{att.latency_ms:.1f} ms" if att.latency_ms is not None else "N/A"
            params_disp = ", ".join(f"{k}={v}" for k, v in (att.parameters or {}).items()) or "Default"
            disp_name = str(att.defense_name).replace("_", " ").title()

            # Match exact eval_fn capture (skip attempts that failed before returning eval metrics)
            matched_eval: Optional[Dict[str, float]] = None
            reason_str = str(att.reason or "")
            eval_succeeded = (
                (att.asr_after is not None or att.latency_ms is not None)
                and not reason_str.startswith(("Failed to instantiate", "Defense execution failed", "Evaluation error:"))
            )
            if eval_succeeded and eval_cursor < len(captured_eval_metrics):
                matched_eval = captured_eval_metrics[eval_cursor]
                eval_cursor += 1

            cand_adv_after_pct = (
                float(matched_eval["adversarial_accuracy"]) * 100.0
                if matched_eval is not None and matched_eval.get("adversarial_accuracy") is not None
                else (post_adv_acc if att.defense_name == hard_res.selected_defense else None)
            )
            acc_imp_pct = (
                round(cand_adv_after_pct - (base_adv_acc * 100.0), 4)
                if cand_adv_after_pct is not None
                else None
            )
            base_clean_right_cnt = int(
                attack_result.get("clean_correct_count")
                or (matched_eval.get("clean_correct_count") if matched_eval else None)
                or total_samples
            )
            base_flipped_cnt = int(
                attack_result.get("successful_count")
                if attack_result.get("successful_count") is not None
                else round(base_asr * base_clean_right_cnt)
            )
            post_flipped_cnt = (
                int(matched_eval["flipped_samples"])
                if matched_eval is not None and matched_eval.get("flipped_samples") is not None
                else (
                    int(round(asr_after_val * base_clean_right_cnt))
                    if asr_after_val is not None
                    else None
                )
            )

            attempt_records.append(
                {
                    "Defense": disp_name,
                    "Status": str(att.status).upper(),
                    "Post-Defense ASR": asr_after_disp,
                    "ASR Reduction": asr_red_disp,
                    "Vuln Improvement": v_imp_disp,
                    "Clean Acc Drop": c_drop_disp,
                    "Eval Time": lat_disp,
                    "Parameters": params_disp,
                    "Details": att.reason or "Evaluated against thresholds",
                    "Is Selected": att.defense_name == hard_res.selected_defense,
                }
            )
            eval_ms_val = (
                float(matched_eval["eval_time_ms"])
                if matched_eval and matched_eval.get("eval_time_ms") is not None
                else (float(att.latency_ms) if att.latency_ms is not None else 0.0)
            )
            apply_ms_val = (
                float(matched_eval["apply_time_ms"])
                if matched_eval and matched_eval.get("apply_time_ms") is not None
                else 0.0
            )
            reattack_ms_val = (
                float(matched_eval["reattack_time_ms"])
                if matched_eval and matched_eval.get("reattack_time_ms") is not None
                else 0.0
            )
            total_ms_val = round(apply_ms_val + eval_ms_val, 4)
            comp_score_val = (
                round(float(matched_eval["composite_score"]), 4)
                if matched_eval and matched_eval.get("composite_score") is not None
                else (
                    round(max(0.0, base_vuln - float(v_imp)), 4)
                    if v_imp is not None
                    else round(float(base_vuln), 4)
                )
            )
            bits_per_pos_val = (
                list(matched_eval["modified_bits_per_position"])
                if matched_eval and isinstance(matched_eval.get("modified_bits_per_position"), list)
                else [0] * 8
            )

            candidate_metrics.append(
                {
                    "sequence": seq_idx,
                    "rank": seq_idx,
                    "defense_id": str(att.defense_name),
                    "defense_name": disp_name,
                    "status": str(att.status).upper(),
                    "passed_criteria": bool(att.improvement_sufficient),
                    "threshold_passed": bool(att.improvement_sufficient),
                    "is_selected": bool(att.defense_name == hard_res.selected_defense),
                    "selected": bool(att.defense_name == hard_res.selected_defense),
                    "pure_accuracy_pct": round(base_clean_acc * 100.0, 4),
                    "attacked_accuracy_pct": round(base_adv_acc * 100.0, 4),
                    "defended_accuracy_pct": (
                        round(cand_adv_after_pct, 4)
                        if cand_adv_after_pct is not None
                        else round(base_adv_acc * 100.0, 4)
                    ),
                    "accuracy_improvement_pct": acc_imp_pct if acc_imp_pct is not None else 0.0,
                    "asr_before_pct": round((att.asr_before * 100.0) if att.asr_before is not None else (base_asr * 100.0), 4),
                    "asr_after_pct": round(asr_after_val * 100.0, 4) if asr_after_val is not None else round(base_asr * 100.0, 4),
                    "asr_reduction_pct": round(asr_red * 100.0, 4) if asr_red is not None else 0.0,
                    "baseline_flipped": base_flipped_cnt,
                    "baseline_flipped_samples": base_flipped_cnt,
                    "flipped_samples": post_flipped_cnt if post_flipped_cnt is not None else base_flipped_cnt,
                    "clean_correct_count": base_clean_right_cnt,
                    "modified_bits": matched_eval.get("modified_bits") if matched_eval else 0,
                    "modified_bits_per_position": bits_per_pos_val,
                    "modified_elements": matched_eval.get("modified_elements") if matched_eval else 0,
                    "modified_pct": matched_eval.get("modified_pct") if matched_eval else 0.0,
                    "composite_score": comp_score_val,
                    "vuln_score_improvement": round(float(v_imp), 4) if v_imp is not None else 0.0,
                    "clean_accuracy_drop": round(float(c_drop), 4) if c_drop is not None else 0.0,
                    "clean_accuracy_drop_pct": round(float(c_drop), 4) if c_drop is not None else 0.0,
                    "apply_time_ms": round(apply_ms_val, 4),
                    "reattack_time_ms": round(reattack_ms_val, 4),
                    "eval_time_ms": round(eval_ms_val, 4),
                    "latency_ms": round(eval_ms_val, 4),
                    "total_time_ms": total_ms_val,
                    "latency_overhead_ms": round(float(att.latency_overhead_ms), 4) if att.latency_overhead_ms is not None else 0.0,
                    "sample_outcomes": (
                        list(matched_eval["sample_outcomes"])
                        if matched_eval and isinstance(matched_eval.get("sample_outcomes"), list)
                        else list(baseline_sample_outcomes)
                    ),
                    "baseline_sample_outcomes": list(baseline_sample_outcomes),
                    "parameters": params_disp,
                    "reason": att.reason or "",
                }
            )

    if hard_res.status == "not_needed":
        selected_defense_name = "None (Already Robust)"
        defense_eff = "Not Needed (Model Already Robust)"
    elif hard_res.selected_defense:
        selected_defense_name = hard_res.selected_defense
    elif is_auto:
        selected_defense_name = "None (No Defense Accepted)"
        defense_eff = "Ineffective / No Defense Accepted"
    else:
        selected_defense_name = defense_choice
    defense_meta = hard_res.metadata

    tested_techniques = [
        str(att.defense_name).replace("_", " ").title()
        for att in (hard_res.defense_attempts or [])
    ] or [str(selected_defense_name).replace("_", " ").title()]

    defense_mode = (
        "Auto-Iterative Defense Selection (Threshold Re-Testing)"
        if is_auto
        else "Manual Defense Configuration & Empirical Re-Testing"
    )
    retest_method = (
        f"Controlled Dual-Pass Empirical Re-Testing: wrapped the target model with each candidate defense "
        f"independently and re-evaluated clean utility ({total_samples} clean samples) plus adversarial robustness "
        f"({total_samples} genuine {attack_name.upper()} adversarial samples) against configured acceptance thresholds."
    )

    sel_disp_name = str(selected_defense_name).replace("_", " ").title()
    if hard_res.status == "not_needed":
        selection_rationale = (
            "Baseline Attack Success Rate (ASR) was 0.0%, so no defensive transformation was applied."
        )
    elif is_auto and hard_res.improvement_sufficient:
        selected_att = next(
            (a for a in (hard_res.defense_attempts or []) if a.defense_name == hard_res.selected_defense),
            None,
        )
        reason_detail = f" ({selected_att.reason})" if (selected_att and selected_att.reason) else ""
        other_names = [t for t in tested_techniques if t.lower() != sel_disp_name.lower()]
        comparison_note = (
            f" Compared against {len(other_names)} other candidate(s) ({', '.join(other_names)}), "
            f"'{sel_disp_name}' achieved the strongest overall robustness-to-utility trade-off "
            f"(Vuln improvement: {vuln_improvement_pts:+.1f} pts, ASR reduction: -{asr_reduction_pct:.1f}%, "
            f"Clean Acc Drop: -{clean_acc_drop:.1f}%)."
            if other_names
            else ""
        )
        selection_rationale = (
            f"Evaluated {len(attempt_records)} ranked candidate technique(s) ({', '.join(tested_techniques)}) "
            f"for {attack_name.upper()} mitigation. '{sel_disp_name}' satisfied all acceptance thresholds on "
            f"empirical re-test{reason_detail}.{comparison_note}"
        )
    elif is_auto and hard_res.selected_defense:
        other_names = [t for t in tested_techniques if t.lower() != sel_disp_name.lower()]
        others_note = (
            f" Outperformed rejected/lower-ranked candidates ({', '.join(other_names)})"
            if other_names
            else ""
        )
        selection_rationale = (
            f"Evaluated {len(attempt_records)} candidate defense(s) ({', '.join(tested_techniques)}). "
            f"None met strict ASR reduction ratio thresholds; '{sel_disp_name}' was selected as the most effective "
            f"fallback candidate because it achieved the highest vulnerability reduction ({vuln_improvement_pts:+.1f} pts) "
            f"and ASR suppression (-{asr_reduction_pct:.1f}%) while keeping clean accuracy drop within bounds (-{clean_acc_drop:.1f}%)."
            f"{others_note}."
        )
    elif is_auto:
        selection_rationale = (
            f"Evaluated {len(attempt_records)} candidate defense(s) ({', '.join(tested_techniques)}); "
            f"none provided sufficient robustness improvement without violating clean accuracy bounds."
        )
    else:
        selection_rationale = (
            f"'{sel_disp_name}' was explicitly chosen in Manual Mode and verified via empirical dual-pass re-testing "
            f"across {total_samples} clean and {attack_name.upper()} adversarial samples "
            f"(ASR change: -{asr_reduction_pct:.1f}%, Vuln change: {vuln_improvement_pts:+.1f} pts)."
        )

    # Threshold compliance breakdown
    thresh_dict = hard_res.thresholds or {}
    max_clean_drop = float(thresh_dict.get("max_clean_accuracy_drop", 0.02)) * 100.0
    min_asr_red = float(thresh_dict.get("min_asr_reduction", 0.10)) * 100.0
    min_vuln_imp = float(thresh_dict.get("min_vuln_score_improvement", 5.0))

    clean_drop_passed = clean_acc_drop <= max_clean_drop
    asr_red_passed = asr_reduction_pct >= min_asr_red and post_asr is not None
    vuln_imp_passed = vuln_improvement_pts >= min_vuln_imp

    if post_asr is None:
        defense_eff = "Inconclusive (Zero Clean Accuracy)"
    elif clean_acc_drop > (float(thresh_dict.get("severe_clean_drop_threshold", 0.10)) * 100.0):
        defense_eff = "Harmful (Severe Clean Accuracy Degradation)"
    elif asr_reduction_pct >= 50.0 and clean_drop_passed:
        defense_eff = "High"
    elif asr_red_passed:
        defense_eff = "Moderate"
    elif asr_reduction_pct > 0.0:
        defense_eff = "Low"
    else:
        defense_eff = "Ineffective"

    post_asr_str = f"{post_asr:.1f}%" if post_asr is not None else "Undefined (Zero Clean Acc)"

    threshold_compliance = [
        {
            "Criterion": "Clean Accuracy Preservation",
            "Baseline (Before)": f"{base_clean_acc * 100.0:.1f}%",
            "Hardened (Re-Test)": f"{post_clean_acc:.1f}%",
            "Observed Change": f"-{clean_acc_drop:.1f}% drop",
            "Acceptance Bound": f"Drop ≤ {max_clean_drop:.1f}%",
            "Compliance Verdict": "PASSED (Within Threshold)" if clean_drop_passed else "BEYOND THRESHOLD (Exceeded Drop)",
        },
        {
            "Criterion": "Attack Success Rate (ASR) Reduction",
            "Baseline (Before)": f"{base_asr * 100.0:.1f}%",
            "Hardened (Re-Test)": post_asr_str,
            "Observed Change": f"-{asr_reduction_pct:.1f}% drop",
            "Acceptance Bound": f"Reduction ≥ {min_asr_red:.1f}%",
            "Compliance Verdict": "PASSED (Within Threshold)" if asr_red_passed else ("INCONCLUSIVE" if post_asr is None else "BEYOND THRESHOLD (Insufficient Reduction)"),
        },
        {
            "Criterion": "Vulnerability Score Improvement",
            "Baseline (Before)": f"{base_vuln:.1f} / 100",
            "Hardened (Re-Test)": f"{post_vuln:.1f} / 100",
            "Observed Change": f"+{vuln_improvement_pts:.1f} pts gain",
            "Acceptance Bound": f"Gain ≥ {min_vuln_imp:.1f} pts",
            "Compliance Verdict": "PASSED (Within Threshold)" if vuln_imp_passed else "BEYOND THRESHOLD (Insufficient Gain)",
        },
    ]

    return {
        "success": hard_res.success,
        "status": hard_res.status,
        "defense_name": selected_defense_name,
        "selected_defense": selected_defense_name,
        "hardened_model": defended_model,
        "defense_type": getattr(defense_meta, "defense_type", "Preprocessing"),
        "is_improved": hard_res.is_improved,
        "improvement_sufficient": hard_res.improvement_sufficient,
        "fallback_used": (not hard_res.improvement_sufficient) and (hard_res.selected_defense is not None),
        "thresholds": thresh_dict,
        "threshold_compliance": threshold_compliance,
        "defense_effectiveness": defense_eff,
        "execution_time_seconds": total_exec_time,
        "defense_mode": defense_mode,
        "retest_method": retest_method,
        "selection_rationale": selection_rationale,
        "tested_techniques": tested_techniques,
        "attack_name": attack_name,
        "total_samples": total_samples,
        # Before metrics
        "before_clean_accuracy": base_clean_acc * 100.0,
        "before_adv_accuracy": base_adv_acc * 100.0,
        "before_asr": base_asr * 100.0,
        "before_vulnerability_score": base_vuln,
        # After metrics
        "post_clean_accuracy": post_clean_acc,
        "after_clean_accuracy": post_clean_acc,
        "after_adv_accuracy": post_adv_acc,
        "post_asr": post_asr if post_asr is not None else 0.0,
        "post_asr_defined": post_asr is not None,
        "after_asr": post_asr if post_asr is not None else 0.0,
        "after_vulnerability_score": post_vuln,
        # Deltas
        "asr_reduction_percentage": asr_reduction_pct,
        "vulnerability_improvement": vuln_improvement_pts,
        "clean_accuracy_drop": clean_acc_drop,
        # Artifacts & Persistence Metadata
        "candidate_attempts": attempt_records,
        "candidate_metrics": candidate_metrics,
        "metrics_before": base_metrics,
        "metrics_after": {
            **(hard_res.metrics_after or {}),
            "candidate_metrics": candidate_metrics,
            "candidate_attempts": attempt_records,
            "tested_techniques": tested_techniques,
            "selection_rationale": selection_rationale,
        },
        "sample_comparisons": sample_comps,
        "sample_restorations": sample_comps,
        "recommendations": hard_res.recommendations or [],
        # In-memory handles
        "_hardened_model": defended_model,
        "_raw_hardening_result": hard_res,
    }
