"""
Analysis Page View Component for AdverScan.

Displays four Cyber-UI data-driven visualizations from actual scan and defense evaluations:
1. Grouped Bar Chart — ACCURACY VS DEFENSE TECHNIQUE (0% -> 100%)
2. Line Chart — FLIPPED SAMPLES BY DEFENSE (Single Axis + Baseline Reference)
3. Heatmap — BIT-FLIP HEATMAP (LSB BIT 0 TO MSB BIT 7)
4. Execution Line Chart — EXECUTION TIME VS DEFENSES (Per-Defense + Cumulative + Threshold Marker)
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import plotly.graph_objects as go
import streamlit as st

from frontend.services.assessment_history_service import (
    get_scan_detail,
    get_scan_history,
)
from frontend.utils.session_state import (
    get_active_assessment,
    get_attack_result,
    get_defense_result,
    get_state,
)

MONO_FONT = "JetBrains Mono, Fira Code, SFMono-Regular, Consolas, ui-monospace, monospace"


def _parse_pct(val: Any) -> Optional[float]:
    """Parse a numeric string (e.g., '7.1%', '1743.7 ms', 'N/A') into a float."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    text = str(val).strip()
    if not text or text.upper() == "N/A":
        return None
    m = re.search(r"[-+]?\d+(?:\.\d+)?", text)
    return float(m.group(0)) if m else None


def _coerce_bits_per_pos(raw: Any) -> List[int]:
    """Ensure bit-position array has exactly 8 integer counts (LSB bit 0 -> MSB bit 7)."""
    if isinstance(raw, list) and len(raw) == 8:
        out: List[int] = []
        for x in raw:
            try:
                out.append(int(x or 0))
            except (TypeError, ValueError):
                out.append(0)
        return out
    return [0] * 8


def _normalize_candidate_row(idx: int, raw: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a candidate defense record so all views and charts share an identical schema."""
    seq = int(raw.get("rank") or raw.get("sequence") or idx)
    is_sel = bool(raw.get("is_selected") or raw.get("selected"))
    status_val = str(raw.get("status") or "EVALUATED").upper()
    thresh_passed = bool(
        raw.get("threshold_passed")
        if raw.get("threshold_passed") is not None
        else (
            raw.get("passed_criteria")
            if raw.get("passed_criteria") is not None
            else (status_val == "ACCEPTED")
        )
    )
    eval_ms = raw.get("eval_time_ms")
    if eval_ms is None:
        eval_ms = raw.get("latency_ms")
    eval_ms_f = float(eval_ms) if eval_ms is not None else 0.0

    apply_ms_f = float(raw.get("apply_time_ms") or 0.0)
    reattack_ms_f = float(raw.get("reattack_time_ms") or 0.0)
    total_ms_f = float(raw.get("total_time_ms") if raw.get("total_time_ms") is not None else (apply_ms_f + eval_ms_f))
    if total_ms_f <= 0.0 and eval_ms_f > 0.0:
        total_ms_f = eval_ms_f

    bits_list = _coerce_bits_per_pos(raw.get("modified_bits_per_position"))
    mod_bits = raw.get("modified_bits")
    if mod_bits is None:
        mod_bits = sum(bits_list) if any(bits_list) else 0

    clean_drop = raw.get("clean_accuracy_drop")
    if clean_drop is None:
        clean_drop = raw.get("clean_accuracy_drop_pct")
    clean_drop_f = float(clean_drop or 0.0)

    comp_score = raw.get("composite_score")
    comp_score_f = float(comp_score) if comp_score is not None else 0.0

    return {
        "sequence": seq,
        "rank": seq,
        "defense_id": str(raw.get("defense_id") or raw.get("defense_name") or f"defense_{seq}"),
        "defense_name": str(raw.get("defense_name") or f"Defense {seq}"),
        "status": status_val,
        "threshold_passed": thresh_passed,
        "passed_criteria": thresh_passed,
        "selected": is_sel,
        "is_selected": is_sel,
        "pure_accuracy_pct": float(raw.get("pure_accuracy_pct") or 0.0),
        "attacked_accuracy_pct": float(raw.get("attacked_accuracy_pct") or 0.0),
        "defended_accuracy_pct": float(
            raw.get("defended_accuracy_pct")
            if raw.get("defended_accuracy_pct") is not None
            else (raw.get("attacked_accuracy_pct") or 0.0)
        ),
        "accuracy_improvement_pct": float(raw.get("accuracy_improvement_pct") or 0.0),
        "asr_before_pct": float(raw.get("asr_before_pct") or 0.0),
        "asr_after_pct": float(
            raw.get("asr_after_pct")
            if raw.get("asr_after_pct") is not None
            else (raw.get("asr_before_pct") or 0.0)
        ),
        "asr_reduction_pct": float(raw.get("asr_reduction_pct") or 0.0),
        "baseline_flipped": int(
            raw.get("baseline_flipped")
            if raw.get("baseline_flipped") is not None
            else (raw.get("baseline_flipped_samples") or 0)
        ),
        "baseline_flipped_samples": int(
            raw.get("baseline_flipped_samples")
            if raw.get("baseline_flipped_samples") is not None
            else (raw.get("baseline_flipped") or 0)
        ),
        "flipped_samples": int(raw.get("flipped_samples") if raw.get("flipped_samples") is not None else 0),
        "clean_correct_count": int(raw.get("clean_correct_count") or 0),
        "modified_bits": int(mod_bits or 0),
        "modified_bits_per_position": bits_list,
        "modified_elements": int(raw.get("modified_elements") or 0),
        "modified_pct": float(raw.get("modified_pct") or 0.0),
        "composite_score": comp_score_f,
        "vuln_score_improvement": float(raw.get("vuln_score_improvement") or 0.0),
        "clean_accuracy_drop": clean_drop_f,
        "clean_accuracy_drop_pct": clean_drop_f,
        "apply_time_ms": round(apply_ms_f, 2),
        "reattack_time_ms": round(reattack_ms_f, 2),
        "eval_time_ms": round(eval_ms_f, 2),
        "latency_ms": round(eval_ms_f, 2),
        "total_time_ms": round(total_ms_f, 2),
        "sample_outcomes": list(raw.get("sample_outcomes") or []),
        "baseline_sample_outcomes": list(raw.get("baseline_sample_outcomes") or []),
        "parameters": str(raw.get("parameters") or "Default"),
        "reason": str(raw.get("reason") or ""),
    }


def extract_analysis_data_from_session() -> Tuple[List[Dict[str, Any]], str]:
    """Build normalized candidate defense records from the active session."""
    def_res = get_defense_result()
    if not def_res:
        return [], ""

    atk_res = get_attack_result() or {}
    active_data = get_active_assessment() or {}
    model_name = (
        (active_data.get("metadata_dict") or {}).get("Model Name")
        or get_state("active_model_name")
        or "Active Model"
    )
    atk_name = str(
        def_res.get("attack_name") or atk_res.get("attack_name") or "Adversarial Attack"
    ).upper()
    subtitle = f"{model_name} • {atk_name}"

    tot_samples = int(def_res.get("total_samples") or atk_res.get("total_samples") or 0)
    clean_correct_cnt = int(atk_res.get("clean_correct_count") or tot_samples or 0)
    base_asr_pct = float(def_res.get("before_asr") or atk_res.get("asr_percentage") or 0.0)
    base_flipped = (
        int(atk_res["successful_count"])
        if atk_res.get("successful_count") is not None
        else (int(round((base_asr_pct / 100.0) * clean_correct_cnt)) if clean_correct_cnt > 0 else 0)
    )

    # 1. Preferred: exact numeric candidate_metrics captured during evaluation
    cand_metrics = def_res.get("candidate_metrics")
    if isinstance(cand_metrics, list) and len(cand_metrics) > 0:
        norm_cands = [_normalize_candidate_row(i + 1, r) for i, r in enumerate(cand_metrics)]
        # Backfill active session sample outcomes from sample_comparisons if evaluated prior to telemetry upgrade
        if not any(r.get("sample_outcomes") for r in norm_cands) and def_res.get("sample_comparisons"):
            base_outs = []
            sel_outs = []
            for idx_s, sc in enumerate(def_res.get("sample_comparisons") or [], start=1):
                yt = str(sc.get("Ground Truth", "N/A"))
                yo = str(sc.get("Clean Pred", yt))
                ya = str(sc.get("Adversarial Pred", "N/A"))
                ydef_raw = str(sc.get("Defended Pred", "N/A")).split(" (")[0].strip()
                out_str = str(sc.get("Outcome", ""))
                atk_flp = (ya != "N/A") and (ya != yo)
                base_outs.append({
                    "sample": idx_s,
                    "outcome": "Still flipped" if atk_flp else "Not flipped",
                    "true_class": yt,
                    "predicted_class": ya if ya != "N/A" else yo,
                })
                if "Restored" in out_str:
                    cat = "Recovered by defense"
                elif "Remains Flipped" in out_str or (not atk_flp and ydef_raw != yt and ydef_raw != yo):
                    cat = "Still flipped"
                else:
                    cat = "Not flipped"
                sel_outs.append({
                    "sample": idx_s,
                    "outcome": cat,
                    "true_class": yt,
                    "predicted_class": ydef_raw,
                })
            for r in norm_cands:
                r["baseline_sample_outcomes"] = list(base_outs)
                if r.get("is_selected"):
                    r["sample_outcomes"] = list(sel_outs)
        return norm_cands, subtitle

    # 2. Fallback: combine _raw_hardening_result / candidate_attempts for existing sessions
    pure_acc = float(def_res.get("before_clean_accuracy", 0.0) or 0.0)
    atk_acc = float(def_res.get("before_adv_accuracy", 0.0) or 0.0)
    after_adv = float(def_res.get("after_adv_accuracy", atk_acc) or atk_acc)
    selected_name = str(def_res.get("selected_defense") or "").replace("_", " ").title()

    raw_hr = def_res.get("_raw_hardening_result")
    raw_attempts = getattr(raw_hr, "defense_attempts", None) if raw_hr is not None else None

    rows: List[Dict[str, Any]] = []
    attempts = def_res.get("candidate_attempts") or []
    if attempts:
        for idx, att in enumerate(attempts, start=1):
            raw_att = raw_attempts[idx - 1] if (raw_attempts and idx - 1 < len(raw_attempts)) else None
            d_name = str(att.get("Defense") or getattr(raw_att, "defense_name", f"Candidate {idx}")).replace("_", " ").title()
            is_sel = bool(att.get("Is Selected")) or (d_name.lower() == selected_name.lower())
            status_val = str(att.get("Status") or getattr(raw_att, "status", "EVALUATED")).upper()
            asr_red = (
                float(raw_att.asr_reduction) * 100.0
                if (raw_att is not None and raw_att.asr_reduction is not None)
                else _parse_pct(att.get("ASR Reduction"))
            )
            asr_after_pct = (
                float(raw_att.asr_after) * 100.0
                if (raw_att is not None and raw_att.asr_after is not None)
                else _parse_pct(att.get("Post-Defense ASR"))
            )
            clean_drop = (
                float(raw_att.clean_accuracy_drop_pct_points)
                if (raw_att is not None and raw_att.clean_accuracy_drop_pct_points is not None)
                else (_parse_pct(att.get("Clean Acc Drop")) or 0.0)
            )
            lat_ms = (
                float(raw_att.latency_ms)
                if (raw_att is not None and raw_att.latency_ms is not None)
                else (_parse_pct(att.get("Eval Time")) or 0.0)
            )
            post_flipped = (
                int(round((asr_after_pct / 100.0) * clean_correct_cnt))
                if (asr_after_pct is not None and clean_correct_cnt > 0)
                else base_flipped
            )
            def_acc_val = after_adv if is_sel else (max(0.0, pure_acc - clean_drop) * (1.0 - (asr_after_pct or 0.0) / 100.0) if asr_after_pct is not None else atk_acc)
            passed = bool(getattr(raw_att, "improvement_sufficient", status_val == "ACCEPTED")) if raw_att is not None else (status_val == "ACCEPTED")

            rows.append(
                _normalize_candidate_row(
                    idx,
                    {
                        "rank": idx,
                        "defense_name": d_name,
                        "status": status_val,
                        "threshold_passed": passed,
                        "is_selected": is_sel,
                        "pure_accuracy_pct": pure_acc,
                        "attacked_accuracy_pct": atk_acc,
                        "defended_accuracy_pct": def_acc_val,
                        "asr_before_pct": base_asr_pct,
                        "asr_after_pct": asr_after_pct,
                        "asr_reduction_pct": asr_red,
                        "baseline_flipped": base_flipped,
                        "flipped_samples": post_flipped,
                        "clean_correct_count": clean_correct_cnt,
                        "clean_accuracy_drop": clean_drop,
                        "eval_time_ms": lat_ms,
                        "latency_ms": lat_ms,
                        "parameters": str(att.get("Parameters") or "Default"),
                        "reason": str(att.get("Details") or getattr(raw_att, "reason", "") or ""),
                    },
                )
            )
        return rows, subtitle

    # 3. Single defense fallback if candidate_attempts list is empty
    post_asr_pct = float(def_res.get("after_asr", base_asr_pct) or 0.0)
    post_flipped = int(round((post_asr_pct / 100.0) * clean_correct_cnt)) if clean_correct_cnt > 0 else 0
    rows.append(
        _normalize_candidate_row(
            1,
            {
                "rank": 1,
                "defense_name": selected_name or "Applied Defense",
                "status": str(def_res.get("status") or "EVALUATED").upper(),
                "threshold_passed": bool(def_res.get("improvement_sufficient", False)),
                "is_selected": True,
                "pure_accuracy_pct": pure_acc,
                "attacked_accuracy_pct": atk_acc,
                "defended_accuracy_pct": after_adv,
                "asr_before_pct": base_asr_pct,
                "asr_after_pct": post_asr_pct,
                "asr_reduction_pct": float(def_res.get("asr_reduction_percentage", 0.0) or 0.0),
                "baseline_flipped": base_flipped,
                "flipped_samples": post_flipped,
                "clean_correct_count": clean_correct_cnt,
                "clean_accuracy_drop": float(def_res.get("clean_accuracy_drop", 0.0) or 0.0),
                "eval_time_ms": float(def_res.get("execution_time_seconds", 0.0) or 0.0) * 1000.0,
                "latency_ms": float(def_res.get("execution_time_seconds", 0.0) or 0.0) * 1000.0,
                "reason": str(def_res.get("selection_rationale") or ""),
            },
        )
    )
    return rows, subtitle


def extract_analysis_data_from_scan(scan_id: str) -> Tuple[List[Dict[str, Any]], str]:
    """Build normalized defense analysis records from persisted SQLite scan records."""
    det = get_scan_detail(scan_id)
    if not det:
        return [], ""

    defenses = det.get("defenses") or []
    if not defenses:
        return [], ""

    attacks = det.get("attacks") or []
    latest_atk = attacks[-1] if attacks else {}
    atk_name = str(latest_atk.get("attack_name", "Attack")).upper()
    model_name = det.get("model_name") or "Stored Model"
    subtitle = f"{model_name} • {atk_name} ({scan_id})"

    # 1. Preferred: check if persisted defense run includes full candidate_metrics from the selector loop
    for d in reversed(defenses):
        after_m = d.get("after_metrics") or {}
        if isinstance(after_m, dict):
            persisted_cands = after_m.get("candidate_metrics")
            if isinstance(persisted_cands, list) and len(persisted_cands) > 0:
                return [_normalize_candidate_row(i + 1, r) for i, r in enumerate(persisted_cands)], subtitle

    # 2. Fallback: aggregate all persisted DefenseExecutionRecord rows on this scan
    tot_samples = int(latest_atk.get("total_samples") or 0)
    clean_acc_atk = float(latest_atk.get("clean_accuracy") or 0.0)
    clean_correct_cnt = (
        int(round((clean_acc_atk / 100.0) * tot_samples))
        if tot_samples > 0 and clean_acc_atk > 0
        else tot_samples
    )
    base_flipped = int(
        latest_atk.get("successful_attacks_count")
        if latest_atk.get("successful_attacks_count") is not None
        else 0
    )

    accepted_indices = [
        i for i, d in enumerate(defenses) if str(d.get("validation_status", "")).lower() == "accepted"
    ]
    selected_idx = accepted_indices[-1] if accepted_indices else (len(defenses) - 1)

    rows: List[Dict[str, Any]] = []
    for idx, d in enumerate(defenses, start=1):
        d_name = str(d.get("defense_name") or f"Defense {idx}").replace("_", " ").title()
        pure_acc = float(d.get("clean_accuracy_before") or clean_acc_atk or 0.0)
        atk_acc = float(d.get("adv_accuracy_before") or latest_atk.get("adversarial_accuracy") or 0.0)
        def_acc = float(d.get("adv_accuracy_after") or atk_acc)
        asr_before = float(d.get("asr_before") or latest_atk.get("attack_success_rate") or 0.0)
        asr_after = float(d.get("asr_after") or 0.0)
        asr_red = float(d.get("asr_reduction") or max(0.0, asr_before - asr_after))
        clean_drop = float(d.get("clean_accuracy_drop") or 0.0)
        exec_sec = d.get("execution_time_seconds")
        lat_ms = float(exec_sec) * 1000.0 if exec_sec is not None else 0.0
        status_val = str(d.get("validation_status") or "EVALUATED").upper()
        is_sel = (idx - 1) == selected_idx

        base_flp = base_flipped if base_flipped > 0 else (int(round((asr_before / 100.0) * clean_correct_cnt)) if clean_correct_cnt > 0 else 0)
        post_flp = int(round((asr_after / 100.0) * clean_correct_cnt)) if clean_correct_cnt > 0 else 0

        rows.append(
            _normalize_candidate_row(
                idx,
                {
                    "rank": idx,
                    "defense_name": d_name,
                    "status": status_val,
                    "threshold_passed": status_val == "ACCEPTED",
                    "is_selected": is_sel,
                    "pure_accuracy_pct": pure_acc,
                    "attacked_accuracy_pct": atk_acc,
                    "defended_accuracy_pct": def_acc,
                    "asr_before_pct": asr_before,
                    "asr_after_pct": asr_after,
                    "asr_reduction_pct": asr_red,
                    "baseline_flipped": base_flp,
                    "flipped_samples": post_flp,
                    "clean_correct_count": clean_correct_cnt,
                    "clean_accuracy_drop": clean_drop,
                    "eval_time_ms": lat_ms,
                    "latency_ms": lat_ms,
                    "reason": f"Persisted status: {status_val}",
                },
            )
        )
    return rows, subtitle


def _get_cyber_palette() -> Dict[str, Any]:
    """Return Cyber-UI theme palette for Plotly figures across Light and Dark modes."""
    is_light = str(get_state("theme", "Dark")).lower() == "light"
    if is_light:
        return {
            "is_light": True,
            "paper_bg": "#f8fafc",
            "plot_bg": "#f1f5f9",
            "grid": "rgba(14, 116, 144, 0.16)",
            "axis_line": "rgba(15, 23, 42, 0.22)",
            "text": "#0f172a",
            "muted": "#475569",
            "cyan": "#0284c7",
            "cyan_glow": "rgba(2, 132, 199, 0.22)",
            "cyan_fill": "rgba(2, 132, 199, 0.10)",
            "purple": "#7c3aed",
            "purple_glow": "rgba(124, 58, 237, 0.22)",
            "amber": "#d97706",
            "amber_glow": "rgba(217, 119, 6, 0.24)",
            "emerald": "#059669",
            "rose": "#e11d48",
            "highlight_fill": "rgba(217, 119, 6, 0.10)",
            "highlight_border": "#d97706",
            "sel_outline": "#d97706",
            "other_outline": "rgba(15, 23, 42, 0.24)",
            "hover_bg": "#0f172a",
            "hover_fg": "#f8fafc",
            "heatmap_scale": [
                [0.0, "#eef2ff"],
                [0.28, "#c4b5fd"],
                [0.62, "#0284c7"],
                [1.0, "#d97706"],
            ],
            "heatmap_text_light": "#f8fafc",
            "heatmap_text_dark": "#0f172a",
        }
    return {
        "is_light": False,
        "paper_bg": "#050b18",
        "plot_bg": "#070f24",
        "grid": "rgba(34, 211, 238, 0.15)",
        "axis_line": "rgba(34, 211, 238, 0.32)",
        "text": "#e2e8f0",
        "muted": "#94a3b8",
        "cyan": "#22d3ee",
        "cyan_glow": "rgba(34, 211, 238, 0.24)",
        "cyan_fill": "rgba(34, 211, 238, 0.10)",
        "purple": "#a855f7",
        "purple_glow": "rgba(168, 85, 247, 0.24)",
        "amber": "#fbbf24",
        "amber_glow": "rgba(251, 191, 36, 0.28)",
        "emerald": "#10b981",
        "rose": "#fb7185",
        "highlight_fill": "rgba(251, 191, 36, 0.08)",
        "highlight_border": "#fbbf24",
        "sel_outline": "#fbbf24",
        "other_outline": "rgba(56, 189, 248, 0.30)",
        "hover_bg": "#040814",
        "hover_fg": "#f1f5f9",
        "heatmap_scale": [
            [0.0, "#060d1f"],
            [0.32, "#4c1d95"],
            [0.68, "#0891b2"],
            [1.0, "#fbbf24"],
        ],
        "heatmap_text_light": "#f8fafc",
        "heatmap_text_dark": "#e2e8f0",
    }


def _disambiguate_labels(rows: List[Dict[str, Any]], include_selected_tag: bool = True) -> List[str]:
    """Build clean X/Y-axis labels while disambiguating duplicate technique names."""
    raw_names = [r["defense_name"] for r in rows]
    labels: List[str] = []
    for r in rows:
        base_n = r["defense_name"]
        lbl = base_n if raw_names.count(base_n) == 1 else f"{base_n} (#{r['rank']})"
        if include_selected_tag and r["is_selected"]:
            lbl = f"★ {lbl}"
        labels.append(lbl)
    return labels


def _apply_cyber_layout(
    fig: go.Figure,
    pal: Dict[str, Any],
    title_text: str,
    subtitle: str,
    height: int = 430,
) -> None:
    """Apply consistent Cyber-UI near-black navy styling, monospace typography, and hover styling."""
    fig.update_layout(
        title=dict(
            text=f"<b>{title_text.upper()}</b><br><span style='font-size:11px;color:{pal['muted']};'>{subtitle}</span>",
            x=0.01,
            xanchor="left",
            y=0.96,
            font=dict(color=pal["cyan"] if not pal["is_light"] else pal["text"], size=15, family=MONO_FONT),
        ),
        height=height,
        margin=dict(l=36, r=28, t=92, b=44),
        paper_bgcolor=pal["paper_bg"],
        plot_bgcolor=pal["plot_bg"],
        font=dict(color=pal["text"], size=12, family=MONO_FONT),
        hoverlabel=dict(
            bgcolor=pal["hover_bg"],
            font_color=pal["hover_fg"],
            font_family=MONO_FONT,
            bordercolor=pal["cyan"],
        ),
    )


def render_grouped_accuracy_bar_chart(
    rows: List[Dict[str, Any]],
    subtitle: str,
    chart_key: str = "chart_accuracy_vs_defense",
) -> None:
    """
    Chart 1: ACCURACY VS DEFENSE TECHNIQUE (Grouped Bar Chart, 0% -> 100%).
    """
    pal = _get_cyber_palette()
    x_labels = _disambiguate_labels(rows, include_selected_tag=True)

    pure_vals = [r["pure_accuracy_pct"] for r in rows]
    atk_vals = [r["attacked_accuracy_pct"] for r in rows]
    def_vals = [r["defended_accuracy_pct"] for r in rows]

    line_colors = [pal["sel_outline"] if r["is_selected"] else pal["other_outline"] for r in rows]
    line_widths = [2.8 if r["is_selected"] else 1.0 for r in rows]
    opacities = [1.0 if r["is_selected"] else 0.86 for r in rows]

    fig = go.Figure()

    hover_rows = [
        [
            r["defense_name"],
            r["rank"],
            "SELECTED" if r["is_selected"] else r["status"],
            "PASS" if r["threshold_passed"] else "FAIL",
            f"{r['composite_score']:.2f}",
            f"{r['clean_accuracy_drop']:.2f}%",
            f"{r['asr_reduction_pct']:+.1f}%",
        ]
        for r in rows
    ]

    fig.add_trace(
        go.Bar(
            name="Pure Accuracy (Clean)",
            x=x_labels,
            y=pure_vals,
            text=[f"{v:.1f}%" for v in pure_vals],
            textposition="outside",
            textfont=dict(color=pal["cyan"], size=10.5, family=MONO_FONT),
            marker=dict(
                color=pal["cyan"],
                cornerradius=5,
                opacity=opacities,
                line=dict(color=line_colors, width=line_widths),
            ),
            customdata=hover_rows,
            hovertemplate=(
                "<b>%{customdata[0]}</b> (Rank #%{customdata[1]} • %{customdata[2]})<br>"
                "Pure Accuracy: <b>%{y:.1f}%</b><br>"
                "Threshold: %{customdata[3]} • Composite: %{customdata[4]}<extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Bar(
            name="Attacked Accuracy",
            x=x_labels,
            y=atk_vals,
            text=[f"{v:.1f}%" for v in atk_vals],
            textposition="outside",
            textfont=dict(color=pal["purple"], size=10.5, family=MONO_FONT),
            marker=dict(
                color=pal["purple"],
                cornerradius=5,
                opacity=opacities,
                line=dict(color=line_colors, width=line_widths),
            ),
            customdata=hover_rows,
            hovertemplate=(
                "<b>%{customdata[0]}</b> (Rank #%{customdata[1]} • %{customdata[2]})<br>"
                "Attacked Accuracy: <b>%{y:.1f}%</b><br>"
                "Threshold: %{customdata[3]} • Composite: %{customdata[4]}<extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Bar(
            name="Defended Accuracy",
            x=x_labels,
            y=def_vals,
            text=[f"{v:.1f}%" for v in def_vals],
            textposition="outside",
            textfont=dict(color=pal["amber"], size=10.5, family=MONO_FONT),
            marker=dict(
                color=pal["amber"],
                cornerradius=5,
                opacity=opacities,
                line=dict(color=line_colors, width=line_widths),
            ),
            customdata=hover_rows,
            hovertemplate=(
                "<b>%{customdata[0]}</b> (Rank #%{customdata[1]} • %{customdata[2]})<br>"
                "Defended Accuracy: <b>%{y:.1f}%</b><br>"
                "ASR Reduction: %{customdata[6]} • Clean Drop: %{customdata[5]}<br>"
                "Threshold: %{customdata[3]} • Composite: %{customdata[4]}<extra></extra>"
            ),
        )
    )

    for idx, r in enumerate(rows):
        if r["is_selected"]:
            fig.add_vrect(
                x0=idx - 0.44,
                x1=idx + 0.44,
                fillcolor=pal["highlight_fill"],
                line_width=1.4,
                line_dash="dot",
                line_color=pal["highlight_border"],
                layer="below",
            )

    _apply_cyber_layout(fig, pal, "ACCURACY VS DEFENSE TECHNIQUE", subtitle, height=440)
    fig.update_layout(
        barmode="group",
        bargap=0.26,
        bargroupgap=0.10,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=11, color=pal["text"], family=MONO_FONT),
        ),
        xaxis=dict(
            title="DEFENSE TECHNIQUE",
            tickfont=dict(color=pal["text"], size=11, family=MONO_FONT),
            showgrid=False,
            linecolor=pal["axis_line"],
        ),
        yaxis=dict(
            title="ACCURACY (%)",
            range=[0, 116],
            dtick=20,
            ticksuffix="%",
            gridcolor=pal["grid"],
            gridwidth=1,
            zeroline=True,
            zerolinecolor=pal["axis_line"],
            tickfont=dict(color=pal["text"], size=11, family=MONO_FONT),
        ),
    )
    st.plotly_chart(fig, width="stretch", key=chart_key)


def render_sample_outcome_by_defense_chart(
    rows: List[Dict[str, Any]],
    subtitle: str,
    chart_key: str = "chart_sample_outcome_by_defense",
) -> None:
    """
    Chart: SAMPLE OUTCOME BY DEFENSE
    Step lines per evaluated defense + baseline row across samples 1..N.
    """
    pal = _get_cyber_palette()
    outcome_map = {
        "Not flipped": 0,
        "Recovered by defense": 1,
        "Still flipped": 2,
    }

    has_samples = any(isinstance(r.get("sample_outcomes"), list) and len(r["sample_outcomes"]) > 0 for r in rows)
    if not has_samples:
        st.info("Per-sample outcome telemetry is not available for this legacy record. Re-run Defense & Hardening to capture per-sample outcomes across all candidate defenses.")
        return

    line_palette = (
        ["#0284c7", "#7c3aed", "#059669", "#e11d48", "#0891b2", "#db2777", "#4f46e5"]
        if pal["is_light"]
        else ["#22d3ee", "#a855f7", "#10b981", "#fb7185", "#38bdf8", "#f472b6", "#818cf8"]
    )
    baseline_col = "#64748b" if pal["is_light"] else "#94a3b8"

    fig = go.Figure()

    # Determine baseline outcomes from first row carrying it
    base_outcomes = next(
        (r.get("baseline_sample_outcomes") for r in rows if r.get("baseline_sample_outcomes")),
        [],
    )
    n_traces = len(rows) + (1 if base_outcomes else 0)

    def _y_offset(trace_idx: int) -> float:
        return (trace_idx - (n_traces - 1) / 2.0) * 0.055

    trace_cursor = 0
    max_samples = 1

    # Baseline row before any defense
    if base_outcomes:
        off = _y_offset(trace_cursor)
        trace_cursor += 1
        bx = [int(item.get("sample", i + 1)) for i, item in enumerate(base_outcomes)]
        max_samples = max(max_samples, max(bx) if bx else 1)
        by = [outcome_map.get(item.get("outcome", "Still flipped"), 2) + off for item in base_outcomes]
        bcustom = [
            [
                int(item.get("sample", i + 1)),
                "Baseline (Before Defense)",
                item.get("outcome", "Still flipped"),
                str(item.get("true_class", "N/A")),
                str(item.get("predicted_class", "N/A")),
            ]
            for i, item in enumerate(base_outcomes)
        ]
        fig.add_trace(
            go.Scatter(
                name="Baseline (Before Defense)",
                x=bx,
                y=by,
                mode="lines+markers",
                line=dict(color=baseline_col, width=2.0, dash="dash", shape="hv"),
                marker=dict(color=baseline_col, size=6, symbol="square"),
                customdata=bcustom,
                hovertemplate=(
                    "Sample: <b>#%{customdata[0]}</b><br>"
                    "Defense: <b>%{customdata[1]}</b><br>"
                    "Outcome: <b>%{customdata[2]}</b><br>"
                    "True Class: %{customdata[3]} • Predicted Class: %{customdata[4]}<extra></extra>"
                ),
            )
        )

    # One step line per evaluated defense
    color_idx = 0
    for r in rows:
        s_outs = r.get("sample_outcomes") or []
        if not s_outs:
            trace_cursor += 1
            continue
        off = _y_offset(trace_cursor)
        trace_cursor += 1

        is_sel = bool(r.get("is_selected"))
        if is_sel:
            col = pal["amber"]
            glow_col = pal["amber_glow"]
        else:
            col = line_palette[color_idx % len(line_palette)]
            glow_col = col
            color_idx += 1

        sx = [int(item.get("sample", i + 1)) for i, item in enumerate(s_outs)]
        max_samples = max(max_samples, max(sx) if sx else 1)
        sy = [outcome_map.get(item.get("outcome", "Still flipped"), 2) + off for item in s_outs]
        disp_name = f"★ {r['defense_name']} (Selected)" if is_sel else r["defense_name"]
        scustom = [
            [
                int(item.get("sample", i + 1)),
                disp_name,
                item.get("outcome", "Still flipped"),
                str(item.get("true_class", "N/A")),
                str(item.get("predicted_class", "N/A")),
            ]
            for i, item in enumerate(s_outs)
        ]

        if is_sel:
            fig.add_trace(
                go.Scatter(
                    x=sx,
                    y=sy,
                    mode="lines",
                    line=dict(color=glow_col, width=10, shape="hv"),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

        fig.add_trace(
            go.Scatter(
                name=disp_name,
                x=sx,
                y=sy,
                mode="lines+markers",
                line=dict(color=col, width=3.4 if is_sel else 2.0, shape="hv"),
                marker=dict(
                    color=col,
                    symbol="star" if is_sel else "circle",
                    size=11 if is_sel else 6.5,
                    line=dict(color=pal["paper_bg"], width=1.2 if is_sel else 0.6),
                ),
                customdata=scustom,
                hovertemplate=(
                    "Sample: <b>#%{customdata[0]}</b><br>"
                    "Defense: <b>%{customdata[1]}</b><br>"
                    "Outcome: <b>%{customdata[2]}</b><br>"
                    "True Class: %{customdata[3]} • Predicted Class: %{customdata[4]}<extra></extra>"
                ),
            )
        )

    _apply_cyber_layout(fig, pal, "SAMPLE OUTCOME BY DEFENSE", subtitle, height=430)
    fig.update_layout(
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=10.5, color=pal["text"], family=MONO_FONT),
        ),
        xaxis=dict(
            title="SAMPLE NUMBER",
            dtick=1 if max_samples <= 25 else None,
            tickfont=dict(color=pal["text"], size=11, family=MONO_FONT),
            gridcolor=pal["grid"],
            linecolor=pal["axis_line"],
        ),
        yaxis=dict(
            title="OUTCOME CATEGORY",
            range=[-0.42, 2.42],
            tickmode="array",
            tickvals=[0, 1, 2],
            ticktext=["Not flipped", "Recovered by defense", "Still flipped"],
            gridcolor=pal["grid"],
            zeroline=False,
            linecolor=pal["axis_line"],
            tickfont=dict(color=pal["text"], size=11, family=MONO_FONT),
        ),
    )
    st.plotly_chart(fig, width="stretch", key=chart_key)


# Backward-compatible aliases
render_flipped_samples_line_chart = render_sample_outcome_by_defense_chart
render_flipped_and_bits_line_chart = render_sample_outcome_by_defense_chart


def render_bit_flip_heatmap(
    rows: List[Dict[str, Any]],
    subtitle: str,
    chart_key: str = "chart_bit_flip_heatmap",
) -> None:
    """
    Chart 3: BIT-FLIP HEATMAP (Defenses on Y-axis, Bit positions 0-7 LSB->MSB on X-axis).
    """
    pal = _get_cyber_palette()
    y_labels = _disambiguate_labels(rows, include_selected_tag=True)
    x_bits = [f"BIT {b}" + (" (LSB)" if b == 0 else (" (MSB)" if b == 7 else "")) for b in range(8)]

    z_matrix = [_coerce_bits_per_pos(r.get("modified_bits_per_position")) for r in rows]
    flat_vals = [v for row_z in z_matrix for v in row_z]
    max_z = max(flat_vals) if flat_vals else 0

    hover_text = []
    text_labels = []
    for r, bit_row in zip(rows, z_matrix):
        tot_b = sum(bit_row) or int(r.get("modified_bits") or 0)
        row_h = []
        row_t = []
        for b_idx, cnt in enumerate(bit_row):
            row_h.append(
                f"<b>{r['defense_name']}</b> (Rank #{r['rank']})<br>"
                f"Bit Position: <b>{x_bits[b_idx]}</b><br>"
                f"Modified Bits: <b>{cnt:,}</b><br>"
                f"Total Bits Modified: {tot_b:,}"
            )
            row_t.append(f"{cnt:,}" if cnt >= 1000 or cnt == 0 else str(cnt))
        hover_text.append(row_h)
        text_labels.append(row_t)

    fig = go.Figure(
        data=go.Heatmap(
            z=z_matrix,
            x=x_bits,
            y=y_labels,
            text=text_labels,
            texttemplate="%{text}",
            textfont=dict(size=10.5, family=MONO_FONT),
            hovertext=hover_text,
            hoverinfo="text",
            colorscale=pal["heatmap_scale"],
            colorbar=dict(
                title=dict(text="BITS", font=dict(color=pal["text"], size=11, family=MONO_FONT)),
                tickfont=dict(color=pal["text"], size=10.5, family=MONO_FONT),
            ),
            xgap=3,
            ygap=4,
        )
    )

    _apply_cyber_layout(
        fig,
        pal,
        "BIT-FLIP HEATMAP (LSB BIT 0 TO MSB BIT 7)",
        subtitle,
        height=max(330, 170 + 48 * len(rows)),
    )
    fig.update_layout(
        xaxis=dict(
            title="BIT POSITION (0 LSB → 7 MSB)",
            tickfont=dict(color=pal["text"], size=10.5, family=MONO_FONT),
            side="bottom",
            showgrid=False,
        ),
        yaxis=dict(
            title="DEFENSE TECHNIQUE",
            autorange="reversed",
            tickfont=dict(color=pal["text"], size=11, family=MONO_FONT),
            showgrid=False,
        ),
    )
    st.plotly_chart(fig, width="stretch", key=chart_key)
    if max_z == 0:
        st.caption("No pixel/tensor bit-plane flips detected (or per-bit telemetry not applicable for non-transform defenses).")


def render_execution_time_per_defense_chart(
    rows: List[Dict[str, Any]],
    subtitle: str,
    chart_key: str = "chart_execution_time_per_defense",
) -> None:
    """
    Chart: EXECUTION TIME PER DEFENSE
    One bar per defense in trial order, amber outline + star on selected, dotted average line.
    """
    pal = _get_cyber_palette()
    x_labels = _disambiguate_labels(rows, include_selected_tag=True)
    times_ms = [float(r.get("eval_time_ms") or r.get("latency_ms") or 0.0) for r in rows]
    avg_ms = (sum(times_ms) / len(times_ms)) if times_ms else 0.0

    bar_colors = [pal["cyan"] if not r["is_selected"] else pal["purple"] for r in rows]
    line_colors = [pal["amber"] if r["is_selected"] else pal["other_outline"] for r in rows]
    line_widths = [3.0 if r["is_selected"] else 1.0 for r in rows]

    custom_rows = [
        [
            r["defense_name"],
            r["rank"],
            "SELECTED" if r["is_selected"] else r["status"],
            f"{r['apply_time_ms']:.2f} ms",
            f"{r['reattack_time_ms']:.2f} ms",
        ]
        for r in rows
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Execution Time (ms)",
            x=x_labels,
            y=times_ms,
            text=[f"{v:.1f} ms" for v in times_ms],
            textposition="outside",
            textfont=dict(color=pal["text"], size=10.5, family=MONO_FONT),
            marker=dict(
                color=bar_colors,
                cornerradius=6,
                opacity=[1.0 if r["is_selected"] else 0.86 for r in rows],
                line=dict(color=line_colors, width=line_widths),
            ),
            customdata=custom_rows,
            hovertemplate=(
                "<b>%{customdata[0]}</b> (Rank #%{customdata[1]} • %{customdata[2]})<br>"
                "Execution Time: <b>%{y:.2f} ms</b><br>"
                "Apply: %{customdata[3]} • Re-Attack: %{customdata[4]}<extra></extra>"
            ),
        )
    )

    # Star marker on selected defense bar top
    for idx, r in enumerate(rows):
        if r["is_selected"]:
            fig.add_trace(
                go.Scatter(
                    x=[x_labels[idx]],
                    y=[times_ms[idx]],
                    mode="markers",
                    marker=dict(
                        color=pal["amber"],
                        symbol="star",
                        size=15,
                        line=dict(color=pal["paper_bg"], width=1.4),
                    ),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    fig.add_hline(
        y=avg_ms,
        line_dash="dot",
        line_color=pal["amber"],
        line_width=2.0,
        annotation_text=f"AVG: {avg_ms:.1f} ms",
        annotation_position="top right",
        annotation_font=dict(color=pal["amber"], size=11, family=MONO_FONT),
    )

    max_y = max(times_ms + [avg_ms, 10.0])
    _apply_cyber_layout(fig, pal, "EXECUTION TIME PER DEFENSE", subtitle, height=400)
    fig.update_layout(
        showlegend=False,
        xaxis=dict(
            title="DEFENSE TECHNIQUE (TRIAL ORDER)",
            tickfont=dict(color=pal["text"], size=11, family=MONO_FONT),
            showgrid=False,
            linecolor=pal["axis_line"],
        ),
        yaxis=dict(
            title="EXECUTION TIME (MS)",
            range=[0, max_y * 1.24],
            gridcolor=pal["grid"],
            zeroline=True,
            zerolinecolor=pal["axis_line"],
            tickfont=dict(color=pal["text"], size=11, family=MONO_FONT),
        ),
    )
    st.plotly_chart(fig, width="stretch", key=chart_key)


def render_execution_time_chart(
    rows: List[Dict[str, Any]],
    subtitle: str,
    chart_key: str = "chart_execution_time_vs_defenses",
) -> None:
    """
    Chart 4: EXECUTION TIME VS DEFENSES (Per-Defense + Cumulative lines with Threshold Met marker).
    Uses exact same candidate list as Charts 1-3 so defense counts always match.
    """
    pal = _get_cyber_palette()

    x_counts = [str(i) for i in range(1, len(rows) + 1)]
    per_def_ms = [float(r.get("eval_time_ms") or r.get("latency_ms") or 0.0) for r in rows]
    cum_ms: List[float] = []
    running = 0.0
    for val in per_def_ms:
        running += val
        cum_ms.append(round(running, 2))

    thresh_idx: Optional[int] = next((i for i, r in enumerate(rows) if r.get("threshold_passed")), None)
    if thresh_idx is None:
        thresh_idx = next((i for i, r in enumerate(rows) if r.get("is_selected")), None)

    custom_rows = [
        [
            r["defense_name"],
            r["rank"],
            "SELECTED" if r["is_selected"] else r["status"],
            "PASS" if r["threshold_passed"] else "FAIL",
            f"{r['apply_time_ms']:.1f} ms",
            f"{r['reattack_time_ms']:.1f} ms",
            f"{r['eval_time_ms']:.1f} ms",
            f"{cum_ms[i]:.1f} ms",
            f"{r['composite_score']:.2f}",
        ]
        for i, r in enumerate(rows)
    ]

    fig = go.Figure()

    # Cumulative line halo + crisp cyan trace
    fig.add_trace(
        go.Scatter(
            x=x_counts,
            y=cum_ms,
            mode="lines",
            line=dict(color=pal["cyan_glow"], width=10),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            name="Cumulative Execution Time (ms)",
            x=x_counts,
            y=cum_ms,
            mode="lines+markers",
            line=dict(color=pal["cyan"], width=2.8),
            fill="tozeroy",
            fillcolor=pal["cyan_fill"],
            marker=dict(
                color=[pal["amber"] if i == thresh_idx else pal["cyan"] for i in range(len(rows))],
                symbol=["diamond" if i == thresh_idx else "circle" for i in range(len(rows))],
                size=[14 if i == thresh_idx else 8 for i in range(len(rows))],
                line=dict(color=pal["paper_bg"], width=2),
            ),
            customdata=custom_rows,
            hovertemplate=(
                "<b>Step %{x}: %{customdata[0]}</b> (Rank #%{customdata[1]} • %{customdata[2]})<br>"
                "Cumulative Time: <b>%{y:.1f} ms</b><br>"
                "Per-Defense Eval: %{customdata[6]} (Apply: %{customdata[4]}, Re-Attack: %{customdata[5]})<br>"
                "Threshold: %{customdata[3]} • Composite: %{customdata[8]}<extra></extra>"
            ),
        )
    )

    # Per-defense line halo + crisp purple/amber trace
    fig.add_trace(
        go.Scatter(
            x=x_counts,
            y=per_def_ms,
            mode="lines",
            line=dict(color=pal["purple_glow"], width=9),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            name="Per-Defense Execution Time (ms)",
            x=x_counts,
            y=per_def_ms,
            mode="lines+markers",
            line=dict(color=pal["purple"], width=2.6),
            marker=dict(
                color=[pal["amber"] if r["is_selected"] else pal["purple"] for r in rows],
                symbol=["star" if r["is_selected"] else "circle" for r in rows],
                size=[15 if r["is_selected"] else 8 for r in rows],
                line=dict(
                    color=[pal["sel_outline"] if r["is_selected"] else pal["paper_bg"] for r in rows],
                    width=2,
                ),
            ),
            customdata=custom_rows,
            hovertemplate=(
                "<b>Step %{x}: %{customdata[0]}</b> (Rank #%{customdata[1]} • %{customdata[2]})<br>"
                "Eval Time: <b>%{y:.1f} ms</b><br>"
                "Apply Time: %{customdata[4]} • Re-Attack Time: %{customdata[5]}<br>"
                "Cumulative: %{customdata[7]} • Threshold: %{customdata[3]}<extra></extra>"
            ),
        )
    )

    if thresh_idx is not None:
        thresh_label = rows[thresh_idx]["defense_name"]
        fig.add_vline(
            x=x_counts[thresh_idx],
            line_dash="dot",
            line_color=pal["amber"],
            line_width=2.0,
        )
        fig.add_annotation(
            x=x_counts[thresh_idx],
            y=1.03,
            yref="paper",
            text=f"THRESHOLD MET @ #{thresh_idx + 1} ({thresh_label})",
            showarrow=False,
            font=dict(color=pal["amber"], size=10.5, family=MONO_FONT),
            bgcolor=pal["paper_bg"],
            bordercolor=pal["amber"],
            borderwidth=1,
            borderpad=4,
        )

    max_y = max(cum_ms + per_def_ms + [50.0])
    _apply_cyber_layout(fig, pal, "EXECUTION TIME VS DEFENSES", subtitle, height=420)
    fig.update_layout(
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=11, color=pal["text"], family=MONO_FONT),
        ),
        xaxis=dict(
            title="NUMBER OF DEFENSES EVALUATED",
            tickfont=dict(color=pal["text"], size=11, family=MONO_FONT),
            showgrid=False,
            linecolor=pal["axis_line"],
        ),
        yaxis=dict(
            title="EXECUTION TIME (MS)",
            range=[0, max_y * 1.24],
            gridcolor=pal["grid"],
            zeroline=True,
            zerolinecolor=pal["axis_line"],
            tickfont=dict(color=pal["text"], size=11, family=MONO_FONT),
        ),
    )
    st.plotly_chart(fig, width="stretch", key=chart_key)


def render_analysis_charts(
    rows: List[Dict[str, Any]],
    subtitle: str,
    key_prefix: str = "analysis",
) -> None:
    """Render all four Cyber-UI Analysis charts inside separate elevated floating cards."""
    norm_rows = [_normalize_candidate_row(i + 1, r) for i, r in enumerate(rows)]

    with st.container(border=True, key=f"{key_prefix}_card_1"):
        render_grouped_accuracy_bar_chart(norm_rows, subtitle, chart_key=f"{key_prefix}_bar_chart")

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    with st.container(border=True, key=f"{key_prefix}_card_2"):
        render_sample_outcome_by_defense_chart(norm_rows, subtitle, chart_key=f"{key_prefix}_line_chart")

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    with st.container(border=True, key=f"{key_prefix}_card_3"):
        render_bit_flip_heatmap(norm_rows, subtitle, chart_key=f"{key_prefix}_heatmap_chart")

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    with st.container(border=True, key=f"{key_prefix}_card_4"):
        render_execution_time_per_defense_chart(norm_rows, subtitle, chart_key=f"{key_prefix}_per_def_time_chart")


def build_evaluated_defenses_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Format normalized candidate defense records into clean display table rows."""
    table_rows: List[Dict[str, Any]] = []
    for i, r in enumerate(rows, start=1):
        norm = _normalize_candidate_row(i, r)
        table_rows.append(
            {
                "Rank": f"#{norm['rank']}",
                "Defense": norm["defense_name"],
                "Status": norm["status"],
                "Selected": "★ Yes" if norm["is_selected"] else "No",
                "Threshold Passed": "Pass" if norm["threshold_passed"] else "Fail",
                "Flipped / Baseline": f"{norm['flipped_samples']} / {norm['baseline_flipped']}",
                "Defended Acc": f"{norm['defended_accuracy_pct']:.1f}%",
                "Mod Bits (Total)": f"{norm['modified_bits']:,}",
                "Apply (ms)": f"{norm['apply_time_ms']:.1f}",
                "Re-Attack (ms)": f"{norm['reattack_time_ms']:.1f}",
                "Eval (ms)": f"{norm['eval_time_ms']:.1f}",
                "Composite Score": f"{norm['composite_score']:.2f}",
                "Clean Drop": f"{norm['clean_accuracy_drop']:.2f}%",
            }
        )
    return table_rows


def render_evaluated_defenses_table(
    rows: List[Dict[str, Any]],
    title: str = "Evaluated Candidate Defenses Telemetry",
) -> None:
    """Render all evaluated candidate defense records in a structured dataframe table."""
    if not rows:
        return
    import pandas as pd

    st.markdown(f"##### 📋 {title}")
    df = pd.DataFrame(build_evaluated_defenses_rows(rows))
    st.dataframe(df, use_container_width=True, hide_index=True)


def render_analysis_view() -> None:
    """Render the Analysis page containing all four Cyber-UI visualizations."""
    st.markdown("## 📊 Analysis")
    st.caption("Cyber-UI empirical comparison of accuracy, flipped samples, bit-plane flips (0–7), and execution scaling")

    session_rows, session_sub = extract_analysis_data_from_session()
    scans = get_scan_history(limit=50)
    scans_with_def = [s for s in scans if len(s.get("defenses") or []) > 0]

    sources: List[Tuple[str, str]] = []
    if session_rows:
        sources.append(("session", f"Active Session ({session_sub})"))
    for s in scans_with_def:
        sid = s.get("scan_id", "")
        m_name = s.get("model_name") or "Model"
        def_cnt = len(s.get("defenses") or [])
        sources.append((sid, f"{sid} • {m_name} ({def_cnt} defense run(s))"))

    if not sources:
        st.info(
            "No completed defense evaluation data is available yet. Run a Defense & Hardening evaluation first to view Analysis charts."
        )
        return

    if len(sources) > 1:
        selected_src = st.selectbox(
            "Data Source",
            options=[s[0] for s in sources],
            format_func=lambda k: dict(sources).get(k, k),
            index=0,
            key="analysis_data_source",
        )
    else:
        selected_src = sources[0][0]

    if selected_src == "session":
        rows, subtitle = session_rows, session_sub
    else:
        rows, subtitle = extract_analysis_data_from_scan(selected_src)

    if not rows:
        st.info("No defense metrics found for the selected assessment.")
        return

    render_analysis_charts(rows, subtitle, key_prefix="analysis")
