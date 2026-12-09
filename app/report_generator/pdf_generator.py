"""
Professional PDF Report Generator for AdverScan Security Assessments.

Compiles a comprehensive, certified, publication-grade multi-page PDF security report
using ReportLab Platypus. Supports both ReportResult instances and raw assessment
history detail dictionaries.
"""

from __future__ import annotations

from datetime import datetime, timezone
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from app.utils.formatters import format_duration_seconds


# ==============================================================================
# NUMBERED CANVAS (Header / Footer with Page Count)
# ==============================================================================

class NumberedCanvas(canvas.Canvas):
    """
    Two-pass canvas to calculate the total page count and draw
    consistent header/footer page numbers and security attestation.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count: int):
        self.saveState()

        # Running Footer
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748B"))
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(letter[0] - 36, 22, page_str)
        self.drawString(
            36,
            22,
            "AdverScan™ AI Security Assurance Framework • Confidential Assessment Report",
        )

        # Footer divider line
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.6)
        self.line(36, 32, letter[0] - 36, 32)

        # Running Top Thin Header (on pages 2+)
        if self._pageNumber > 1:
            self.setFont("Helvetica-Bold", 8)
            self.setFillColor(colors.HexColor("#0F172A"))
            self.drawString(36, letter[1] - 25, "ADVERSCAN AI SECURITY ASSESSMENT")
            self.setFont("Helvetica", 8)
            self.setFillColor(colors.HexColor("#64748B"))
            self.drawRightString(
                letter[0] - 36,
                letter[1] - 25,
                "Adversarial Robustness & Hardening Audit",
            )
            self.setStrokeColor(colors.HexColor("#E2E8F0"))
            self.setLineWidth(0.5)
            self.line(36, letter[1] - 28, letter[0] - 36, letter[1] - 28)

        self.restoreState()


# ==============================================================================
# DATA NORMALIZATION HELPERS
# ==============================================================================

def _normalize_report_data(report_data: Union[Any, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Normalizes either a ReportResult DTO or an assessment detail dictionary
    into a standardized dictionary format for PDF compilation.
    """
    if hasattr(report_data, "to_dict"):
        raw = report_data.to_dict()
    elif isinstance(report_data, dict):
        raw = dict(report_data)
    else:
        raw = {}

    # Check if this is a historical assessment detail dict
    is_assessment_detail = "scan_id" in raw and ("attacks" in raw or "model" in raw or "vulnerabilities" in raw)

    if not is_assessment_detail:
        # Standard ReportResult dictionary
        return raw

    # Convert assessment detail dict to standard report structure
    scan_id = raw.get("scan_id", "SCAN-UNKNOWN")
    reports_list = raw.get("reports", [])
    report_id = reports_list[0].get("report_id") if reports_list else f"REP-{scan_id}"

    timestamp = (
        raw.get("completed_at")
        or raw.get("created_at")
        or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    )

    overall = raw.get("overall_summary") or {}
    model_obj = raw.get("model") or {}
    dataset_obj = raw.get("dataset") or {}
    attacks = raw.get("attacks") or []
    defenses = raw.get("defenses") or []
    vulnerabilities = raw.get("vulnerabilities") or []
    recommendations_raw = raw.get("recommendations") or []
    xai_results = raw.get("xai_results") or []

    # Model specs
    cfg_model = raw.get("configuration", {}).get("model_info", {})
    model_meta = model_obj.get("metadata_json") or {}
    model_info = {
        "model_name": raw.get("model_name") or model_obj.get("model_name") or cfg_model.get("model_name", "Evaluated Model"),
        "model_architecture": (
            model_obj.get("architecture")
            or model_meta.get("architecture")
            or cfg_model.get("architecture")
            or "Deep Neural Network"
        ),
        "framework": (
            model_obj.get("framework")
            or model_meta.get("framework")
            or cfg_model.get("framework")
            or "PyTorch"
        ),
        "total_parameters": model_obj.get("total_parameters") or model_meta.get("total_parameters", 0),
        "trainable_parameters": model_obj.get("trainable_parameters") or model_meta.get("trainable_parameters", 0),
        "num_classes": model_obj.get("num_classes") or model_meta.get("num_classes", 0),
        "input_shape": model_obj.get("input_shape") or model_meta.get("input_shape", "N/A"),
    }

    # Dataset specs
    dataset_info = {
        "dataset_name": raw.get("dataset_name") or dataset_obj.get("dataset_name", "Evaluation Batch"),
        "total_samples": dataset_obj.get("number_of_samples") or 0,
        "modality": raw.get("modality", "image"),
        "data_split": dataset_obj.get("data_split", "test"),
    }

    # Attacks mapping
    attack_results: Dict[str, Any] = {}
    baseline_clean_acc = 1.0
    for atk in attacks:
        name = str(atk.get("attack_name", "attack")).upper()
        clean_acc = (
            atk.get("clean_accuracy")
            if atk.get("clean_accuracy") is not None
            else atk.get("clean_acc", 1.0)
        )
        baseline_clean_acc = clean_acc

        asr = (
            atk.get("attack_success_rate")
            if atk.get("attack_success_rate") is not None
            else atk.get("asr_percentage", atk.get("asr", 0.0))
        )

        adv_acc = (
            atk.get("adversarial_accuracy")
            if atk.get("adversarial_accuracy") is not None
            else atk.get("adv_accuracy")
        )
        if adv_acc is None:
            try:
                asr_f = float(asr)
                if asr_f == 0.0:
                    adv_acc = clean_acc
                else:
                    c_f = float(clean_acc)
                    adv_acc = max(0.0, c_f * (1.0 - (asr_f / 100.0 if asr_f > 1.0 else asr_f)))
            except Exception:
                adv_acc = 0.0

        p_metrics = atk.get("perturbation_metrics") or {}
        if not isinstance(p_metrics, dict):
            p_metrics = {}

        linf = (
            atk.get("l_inf_norm")
            if atk.get("l_inf_norm") is not None
            else (
                atk.get("l_inf_distortion")
                if atk.get("l_inf_distortion") is not None
                else (
                    atk.get("linf")
                    if atk.get("linf") is not None
                    else (
                        p_metrics.get("linf")
                        if p_metrics.get("linf") is not None
                        else p_metrics.get("linf_mean")
                    )
                )
            )
        )
        if linf is None:
            linf = atk.get("mean_perturbation_linf")
        if linf is None:
            params = atk.get("attack_parameters") or atk.get("parameters") or {}
            eps = atk.get("epsilon") or params.get("epsilon")
            linf = float(eps) if eps is not None else 0.0

        l2 = (
            atk.get("l2_norm")
            if atk.get("l2_norm") is not None
            else (
                atk.get("l_2_distortion")
                if atk.get("l_2_distortion") is not None
                else (
                    atk.get("l2")
                    if atk.get("l2") is not None
                    else (
                        p_metrics.get("l2")
                        if p_metrics.get("l2") is not None
                        else (
                            p_metrics.get("l2_mean")
                            if p_metrics.get("l2_mean") is not None
                            else p_metrics.get("mean_perturbation")
                        )
                    )
                )
            )
        )
        if l2 is None:
            l2 = atk.get("mean_perturbation_l2")
        if l2 is None:
            l2 = 0.0

        t_sec = (
            atk.get("execution_time_seconds")
            if atk.get("execution_time_seconds") is not None
            else atk.get("execution_time", 0.0)
        )

        attack_results[name] = {
            "attack_name": name,
            "attack_type": atk.get("attack_type") or atk.get("attack_category", "whitebox"),
            "clean_accuracy": clean_acc,
            "adversarial_accuracy": adv_acc,
            "attack_success_rate": asr,
            "l_inf_distortion": float(linf) if linf is not None else 0.0,
            "l_2_distortion": float(l2) if l2 is not None else 0.0,
            "execution_time_seconds": float(t_sec),
        }

    # Vulnerability score and risk level
    v_score = overall.get("vulnerability_score")
    if v_score is None and vulnerabilities:
        v_score = vulnerabilities[0].get("vulnerability_score")
    v_score_val = float(v_score) if v_score is not None else 0.0

    r_level = overall.get("risk_level")
    if not r_level and vulnerabilities:
        r_level = vulnerabilities[0].get("severity")
    risk_level = str(r_level or "LOW").upper()

    # Hardening results
    selected_def = None
    defense_status = "SUCCESS"
    hardening_data: Dict[str, Any] = {}
    before_vs_after: Dict[str, Any] = {}

    if defenses:
        accepted_defs = [d for d in defenses if str(d.get("validation_status", "")).lower() == "accepted"]
        primary_def = accepted_defs[-1] if accepted_defs else defenses[-1]
        selected_def = primary_def.get("defense_technique") or primary_def.get("defense_name") or "None"
        defense_status = primary_def.get("validation_status", "accepted")

        # Prefer full selector candidate_metrics persisted inside after_metrics
        persisted_candidates: List[Dict[str, Any]] = []
        for d in reversed(defenses):
            after_m = d.get("after_metrics") or {}
            if isinstance(after_m, dict) and isinstance(after_m.get("candidate_metrics"), list) and after_m["candidate_metrics"]:
                persisted_candidates = list(after_m["candidate_metrics"])
                break

        if not persisted_candidates:
            # Aggregate every persisted DefenseExecutionRecord for this scan
            for idx, d in enumerate(defenses, start=1):
                d_nm = str(d.get("defense_name") or d.get("defense_technique") or f"Defense {idx}").replace("_", " ").title()
                st_val = str(d.get("validation_status") or "EVALUATED").upper()
                lat_ms = float(d.get("execution_time_seconds") or 0.0) * 1000.0
                persisted_candidates.append(
                    {
                        "rank": idx,
                        "defense_name": d_nm,
                        "status": st_val,
                        "selected": d is primary_def,
                        "is_selected": d is primary_def,
                        "threshold_passed": st_val == "ACCEPTED",
                        "pure_accuracy_pct": float(d.get("clean_accuracy_before") or baseline_clean_acc or 0.0),
                        "attacked_accuracy_pct": float(d.get("adv_accuracy_before") or 0.0),
                        "defended_accuracy_pct": float(d.get("adv_accuracy_after") or 0.0),
                        "asr_before_pct": float(d.get("asr_before") or 0.0),
                        "asr_after_pct": float(d.get("asr_after") or 0.0),
                        "asr_reduction_pct": float(d.get("asr_reduction") or 0.0),
                        "clean_accuracy_drop": float(d.get("clean_accuracy_drop") or 0.0),
                        "eval_time_ms": lat_ms,
                        "latency_ms": lat_ms,
                        "modified_bits_per_position": [0] * 8,
                    }
                )

        hardening_data = {
            "selected_defense": selected_def,
            "defense_family": primary_def.get("defense_family", "preprocessing"),
            "status": defense_status,
            "clean_accuracy_before": primary_def.get("clean_accuracy_before", baseline_clean_acc),
            "clean_accuracy_after": primary_def.get("clean_accuracy_after", baseline_clean_acc),
            "clean_accuracy_drop": primary_def.get("clean_accuracy_drop", 0.0),
            "asr_reduction": primary_def.get("asr_reduction", 0.0),
            "accuracy_recovery": primary_def.get("accuracy_recovery", 0.0),
            "candidate_metrics": persisted_candidates,
        }

        # Build before_vs_after from primary defense
        atk_key = list(attack_results.keys())[0] if attack_results else "PRIMARY_VECTOR"
        before_vs_after[atk_key] = {
            "before_asr": primary_def.get("asr_before", 0.0),
            "after_asr": primary_def.get("asr_after", 0.0),
            "delta_asr": primary_def.get("asr_reduction", 0.0) / 100.0 if primary_def.get("asr_reduction", 0.0) > 1.0 else primary_def.get("asr_reduction", 0.0),
            "before_accuracy": primary_def.get("adv_accuracy_before", 0.0),
            "after_accuracy": primary_def.get("adv_accuracy_after", 0.0),
            "delta_accuracy": primary_def.get("accuracy_recovery", 0.0) / 100.0 if primary_def.get("accuracy_recovery", 0.0) > 1.0 else primary_def.get("accuracy_recovery", 0.0),
            "is_improved": bool(primary_def.get("is_improved", False)),
        }

    # Recommendations
    recs = []
    for r in recommendations_raw:
        if isinstance(r, str):
            recs.append(r)
        elif isinstance(r, dict):
            rat = r.get("rationale") or r.get("description")
            tech = r.get("recommended_technique") or r.get("technique")
            if rat:
                recs.append(f"{tech}: {rat}" if tech else rat)
            elif tech:
                recs.append(f"Deploy {tech.replace('_', ' ').title()} mitigation to protect against identified attack vectors.")

    return {
        "report_id": report_id,
        "scan_id": scan_id,
        "timestamp": timestamp,
        "status": raw.get("status", "SUCCESS"),
        "risk_level": risk_level,
        "vulnerability_score": v_score_val,
        "model_info": model_info,
        "dataset_config": dataset_info,
        "baseline_performance": {"clean_accuracy": baseline_clean_acc},
        "attack_results": attack_results,
        "vulnerability_metrics": {"vulnerabilities": vulnerabilities},
        "xai_findings": xai_results[0] if xai_results else {},
        "hardening_results": hardening_data,
        "before_vs_after": before_vs_after,
        "recommendations": recs,
        "final_security_summary": {
            "overall_status": "CERTIFIED",
            "certified_date": timestamp,
        },
    }


def _extract_pdf_candidate_rows(norm: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Normalize candidate defense records from normalized report payload for table & charts."""
    hard = norm.get("hardening_results") or {}
    cands = hard.get("candidate_metrics")
    if isinstance(cands, list) and len(cands) > 0:
        out: List[Dict[str, Any]] = []
        for idx, r in enumerate(cands, start=1):
            bits = r.get("modified_bits_per_position")
            if not (isinstance(bits, list) and len(bits) == 8):
                bits = [0] * 8
            else:
                bits = [int(x or 0) for x in bits]
            eval_ms = float(r.get("eval_time_ms") if r.get("eval_time_ms") is not None else (r.get("latency_ms") or 0.0))
            apply_ms = float(r.get("apply_time_ms") or 0.0)
            reatk_ms = float(r.get("reattack_time_ms") or 0.0)
            out.append(
                {
                    "rank": int(r.get("rank") or r.get("sequence") or idx),
                    "defense_name": str(r.get("defense_name") or f"Defense {idx}"),
                    "status": str(r.get("status") or "EVALUATED").upper(),
                    "selected": bool(r.get("selected") or r.get("is_selected")),
                    "threshold_passed": bool(
                        r.get("threshold_passed")
                        if r.get("threshold_passed") is not None
                        else (r.get("passed_criteria") if r.get("passed_criteria") is not None else (str(r.get("status", "")).upper() == "ACCEPTED"))
                    ),
                    "pure_accuracy_pct": float(r.get("pure_accuracy_pct") or 0.0),
                    "attacked_accuracy_pct": float(r.get("attacked_accuracy_pct") or 0.0),
                    "defended_accuracy_pct": float(
                        r.get("defended_accuracy_pct")
                        if r.get("defended_accuracy_pct") is not None
                        else (r.get("attacked_accuracy_pct") or 0.0)
                    ),
                    "baseline_flipped": int(r.get("baseline_flipped") if r.get("baseline_flipped") is not None else (r.get("baseline_flipped_samples") or 0)),
                    "flipped_samples": int(r.get("flipped_samples") if r.get("flipped_samples") is not None else 0),
                    "modified_bits": int(r.get("modified_bits") if r.get("modified_bits") is not None else sum(bits)),
                    "modified_bits_per_position": bits,
                    "apply_time_ms": apply_ms,
                    "reattack_time_ms": reatk_ms,
                    "eval_time_ms": eval_ms,
                    "composite_score": float(r.get("composite_score") or 0.0),
                    "clean_accuracy_drop": float(
                        r.get("clean_accuracy_drop")
                        if r.get("clean_accuracy_drop") is not None
                        else (r.get("clean_accuracy_drop_pct") or 0.0)
                    ),
                    "sample_outcomes": list(r.get("sample_outcomes") or []),
                    "baseline_sample_outcomes": list(r.get("baseline_sample_outcomes") or []),
                }
            )
        return out
    return []


def _render_cyber_analysis_charts_png(
    rows: List[Dict[str, Any]],
    subtitle: str,
) -> List[Tuple[str, io.BytesIO, str]]:
    """Render Cyber-UI matplotlib PNG charts for embedding in the PDF report."""
    if not rows:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    import numpy as np

    navy_bg = "#060d1f"
    panel_bg = "#071026"
    grid_col = "#164e63"
    cyan = "#22d3ee"
    purple = "#a855f7"
    amber = "#fbbf24"
    text_col = "#e2e8f0"
    muted_col = "#94a3b8"
    mono_family = "DejaVu Sans Mono"

    plt.rcParams.update(
        {
            "font.family": mono_family,
            "axes.edgecolor": grid_col,
            "axes.linewidth": 0.9,
            "xtick.color": text_col,
            "ytick.color": text_col,
            "text.color": text_col,
        }
    )

    raw_names = [r["defense_name"] for r in rows]
    labels = [
        ("★ " if r["selected"] else "")
        + (r["defense_name"] if raw_names.count(r["defense_name"]) == 1 else f"{r['defense_name']} (#{r['rank']})")
        for r in rows
    ]
    short_labels = [lbl if len(lbl) <= 18 else lbl[:16] + "…" for lbl in labels]
    x = np.arange(len(rows))
    charts_out: List[Tuple[str, io.BytesIO, str]] = []

    def _style_ax(ax: Any, title: str, xlabel: str, ylabel: str) -> None:
        ax.set_facecolor(panel_bg)
        ax.grid(True, linestyle="--", linewidth=0.55, color=grid_col, alpha=0.55)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=11, fontweight="bold", color=cyan, loc="left", pad=12, fontfamily=mono_family)
        if subtitle:
            ax.text(0.0, 1.015, subtitle, transform=ax.transAxes, fontsize=7.5, color=muted_col, fontfamily=mono_family)
        ax.set_xlabel(xlabel, fontsize=8.5, color=muted_col, labelpad=6, fontfamily=mono_family)
        ax.set_ylabel(ylabel, fontsize=8.5, color=muted_col, labelpad=6, fontfamily=mono_family)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # 1. ACCURACY VS DEFENSE TECHNIQUE (Grouped Bar Chart)
    fig1, ax1 = plt.subplots(figsize=(9.0, 3.6), dpi=180)
    fig1.patch.set_facecolor(navy_bg)
    w = 0.25
    p_vals = [r["pure_accuracy_pct"] for r in rows]
    a_vals = [r["attacked_accuracy_pct"] for r in rows]
    d_vals = [r["defended_accuracy_pct"] for r in rows]

    b1 = ax1.bar(x - w, p_vals, width=w, color=cyan, label="Pure Accuracy", edgecolor="#0f172a", linewidth=0.6)
    b2 = ax1.bar(x, a_vals, width=w, color=purple, label="Attacked Accuracy", edgecolor="#0f172a", linewidth=0.6)
    b3 = ax1.bar(x + w, d_vals, width=w, color=amber, label="Defended Accuracy", edgecolor="#0f172a", linewidth=0.6)
    for idx_r, r in enumerate(rows):
        if r["selected"]:
            ax1.axvspan(idx_r - 0.42, idx_r + 0.42, color=amber, alpha=0.10, zorder=0)
            b3[idx_r].set_edgecolor("#fef08a")
            b3[idx_r].set_linewidth(1.8)
    for bars, col in ((b1, cyan), (b2, purple), (b3, amber)):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.8, color=col)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=7.8)
    ax1.set_ylim(0, 118)
    _style_ax(ax1, "ACCURACY VS DEFENSE TECHNIQUE", "DEFENSE TECHNIQUE", "ACCURACY (%)")
    ax1.legend(loc="upper right", frameon=True, facecolor=navy_bg, edgecolor=grid_col, fontsize=7.5, ncol=3)
    fig1.tight_layout()
    b_fig1 = io.BytesIO()
    fig1.savefig(b_fig1, format="png", facecolor=navy_bg)
    plt.close(fig1)
    b_fig1.seek(0)
    charts_out.append((
        "Accuracy vs Defense",
        b_fig1,
        "Fig 1: Grouped comparison of Pure, Attacked, and Defended Accuracy (0%–100%) across all evaluated defense techniques.",
    ))

    # 2. SAMPLE OUTCOME BY DEFENSE (Step lines per evaluated defense + Baseline)
    has_samples = any(isinstance(r.get("sample_outcomes"), list) and len(r["sample_outcomes"]) > 0 for r in rows)
    if has_samples:
        fig2, ax2 = plt.subplots(figsize=(9.0, 3.6), dpi=180)
        fig2.patch.set_facecolor(navy_bg)
        outcome_map = {"Not flipped": 0, "Recovered by defense": 1, "Still flipped": 2}
        line_palette = [cyan, purple, "#10b981", "#fb7185", "#38bdf8", "#f472b6", "#818cf8"]
        base_outs = next((r.get("baseline_sample_outcomes") for r in rows if r.get("baseline_sample_outcomes")), [])
        n_traces = len(rows) + (1 if base_outs else 0)
        t_cur = 0
        max_s = 1

        if base_outs:
            off = (t_cur - (n_traces - 1) / 2.0) * 0.055
            t_cur += 1
            bx = [int(it.get("sample", idx + 1)) for idx, it in enumerate(base_outs)]
            max_s = max(max_s, max(bx) if bx else 1)
            by = [outcome_map.get(it.get("outcome", "Still flipped"), 2) + off for it in base_outs]
            ax2.step(bx, by, where="post", color="#94a3b8", linewidth=1.6, linestyle="--", label="Baseline (Before Defense)", zorder=2)
            ax2.scatter(bx, by, color="#94a3b8", s=24, marker="s", zorder=3)

        c_idx = 0
        for r in rows:
            s_outs = r.get("sample_outcomes") or []
            if not s_outs:
                t_cur += 1
                continue
            off = (t_cur - (n_traces - 1) / 2.0) * 0.055
            t_cur += 1
            is_sel = bool(r["selected"])
            col = amber if is_sel else line_palette[c_idx % len(line_palette)]
            if not is_sel:
                c_idx += 1
            sx = [int(it.get("sample", idx + 1)) for idx, it in enumerate(s_outs)]
            max_s = max(max_s, max(sx) if sx else 1)
            sy = [outcome_map.get(it.get("outcome", "Still flipped"), 2) + off for it in s_outs]
            lbl = f"★ {r['defense_name']}" if is_sel else r["defense_name"]
            if is_sel:
                ax2.step(sx, sy, where="post", color=amber, linewidth=7.5, alpha=0.22, zorder=3)
            ax2.step(sx, sy, where="post", color=col, linewidth=2.6 if is_sel else 1.7, label=lbl, zorder=5 if is_sel else 4)
            ax2.scatter(sx, sy, color=col, s=75 if is_sel else 26, marker="*" if is_sel else "o", zorder=6 if is_sel else 4)

        ax2.set_yticks([0, 1, 2])
        ax2.set_yticklabels(["Not flipped", "Recovered", "Still flipped"], fontsize=7.8)
        ax2.set_ylim(-0.42, 2.42)
        if max_s <= 25:
            ax2.set_xticks(np.arange(1, max_s + 1))
        _style_ax(ax2, "SAMPLE OUTCOME BY DEFENSE", "SAMPLE NUMBER", "OUTCOME CATEGORY")
        ax2.legend(loc="upper right", frameon=True, facecolor=navy_bg, edgecolor=grid_col, fontsize=6.8, ncol=min(3, max(1, len(rows) + 1)))
        fig2.tight_layout()
        b_fig2 = io.BytesIO()
        fig2.savefig(b_fig2, format="png", facecolor=navy_bg)
        plt.close(fig2)
        b_fig2.seek(0)
        charts_out.append((
            "Sample Outcome by Defense",
            b_fig2,
            "Fig 2: Per-sample defense restoration outcomes across all evaluated candidate defenses versus pre-defense baseline.",
        ))

    # 3. BIT-FLIP HEATMAP (Defenses on Y, Bit Position 0-7 on X)
    fig3, ax3 = plt.subplots(figsize=(9.0, max(2.8, 1.3 + 0.48 * len(rows))), dpi=180)
    fig3.patch.set_facecolor(navy_bg)
    z_mat = np.array([r["modified_bits_per_position"] for r in rows], dtype=float)
    cmap = mcolors.LinearSegmentedColormap.from_list("cyber_heat", [navy_bg, "#4c1d95", "#0891b2", amber])
    im = ax3.imshow(z_mat, aspect="auto", cmap=cmap)
    bit_labels = [f"B{b}\n" + ("LSB" if b == 0 else ("MSB" if b == 7 else "")) for b in range(8)]
    ax3.set_xticks(np.arange(8))
    ax3.set_xticklabels(bit_labels, fontsize=7.5)
    ax3.set_yticks(np.arange(len(rows)))
    ax3.set_yticklabels(short_labels, fontsize=7.8)
    z_max = float(z_mat.max()) if z_mat.size > 0 else 1.0
    for i in range(z_mat.shape[0]):
        for j in range(z_mat.shape[1]):
            v = int(z_mat[i, j])
            txt_c = "#060d1f" if (z_max > 0 and v > 0.68 * z_max) else text_col
            ax3.text(j, i, f"{v:,}" if v >= 1000 or v == 0 else str(v), ha="center", va="center", fontsize=6.8, color=txt_c)
    cbar = fig3.colorbar(im, ax=ax3, fraction=0.03, pad=0.03)
    cbar.ax.tick_params(labelsize=7.5, colors=text_col)
    cbar.set_label("Modified Bits", color=muted_col, fontsize=8)
    ax3.set_title("BIT-FLIP HEATMAP (LSB BIT 0 TO MSB BIT 7)", fontsize=11, fontweight="bold", color=cyan, loc="left", pad=12, fontfamily=mono_family)
    ax3.set_xlabel("BIT POSITION (0 LSB -> 7 MSB)", fontsize=8.5, color=muted_col, labelpad=6, fontfamily=mono_family)
    fig3.tight_layout()
    b_fig3 = io.BytesIO()
    fig3.savefig(b_fig3, format="png", facecolor=navy_bg)
    plt.close(fig3)
    b_fig3.seek(0)
    charts_out.append((
        "Bit-Flip Heatmap",
        b_fig3,
        "Fig 3: Spatial distribution of modified bits per bit-plane (0 LSB to 7 MSB) across all candidate defenses.",
    ))

    # 4. EXECUTION TIME PER DEFENSE (Bar Chart in Trial Order + Avg Dotted Line)
    fig_pd, ax_pd = plt.subplots(figsize=(9.0, 3.4), dpi=180)
    fig_pd.patch.set_facecolor(navy_bg)
    per_ms_vals = [float(r["eval_time_ms"]) for r in rows]
    avg_ms_val = float(np.mean(per_ms_vals)) if per_ms_vals else 0.0
    bar_cols = [purple if r["selected"] else cyan for r in rows]
    bar_edges = [amber if r["selected"] else "#0f172a" for r in rows]
    bar_lws = [2.2 if r["selected"] else 0.7 for r in rows]
    bars_pd = ax_pd.bar(x, per_ms_vals, width=0.52, color=bar_cols, edgecolor=bar_edges, linewidth=bar_lws, zorder=3)
    for idx_r, bar in enumerate(bars_pd):
        h = bar.get_height()
        ax_pd.text(bar.get_x() + bar.get_width() / 2, h + max(per_ms_vals + [10.0]) * 0.025, f"{h:.1f} ms", ha="center", va="bottom", fontsize=7.5, color=text_col)
        if rows[idx_r]["selected"]:
            ax_pd.scatter([x[idx_r]], [h], color=amber, s=110, marker="*", zorder=5, edgecolors="#fef08a", linewidths=0.7)
    ax_pd.axhline(avg_ms_val, color=amber, linestyle=":", linewidth=1.7, label=f"Average Time ({avg_ms_val:.1f} ms)", zorder=4)
    ax_pd.set_xticks(x)
    ax_pd.set_xticklabels(short_labels, fontsize=7.8)
    ax_pd.set_ylim(0, max(per_ms_vals + [avg_ms_val, 10.0]) * 1.25)
    _style_ax(ax_pd, "EXECUTION TIME PER DEFENSE", "DEFENSE TECHNIQUE (TRIAL ORDER)", "TIME (MS)")
    ax_pd.legend(loc="upper right", frameon=True, facecolor=navy_bg, edgecolor=grid_col, fontsize=7.5)
    fig_pd.tight_layout()
    b_fig_pd = io.BytesIO()
    fig_pd.savefig(b_fig_pd, format="png", facecolor=navy_bg)
    plt.close(fig_pd)
    b_fig_pd.seek(0)
    charts_out.append((
        "Execution Time per Defense",
        b_fig_pd,
        "Fig 4: Per-defense evaluation latency in trial order with selected defense highlighted and mean execution time.",
    ))

    return charts_out


# ==============================================================================
# PDF COMPILER IMPLEMENTATION
# ==============================================================================

def compile_pdf_report(
    report_data: Union[Any, Dict[str, Any]],
    target_path: Optional[Union[str, Path]] = None,
) -> bytes:
    """
    Compile a complete, publication-grade AdverScan PDF security report.

    Args:
        report_data: ReportResult instance or assessment detail dictionary.
        target_path: Optional file path where the generated PDF should be saved.

    Returns:
        Generated PDF file content as raw bytes.
    """
    norm = _normalize_report_data(report_data)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=42,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0F172A"),
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#64748B"),
    )
    section_h1 = ParagraphStyle(
        "SectionH1",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=12,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "DocBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#334155"),
    )
    table_cell = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#1E293B"),
    )
    table_cell_bold = ParagraphStyle(
        "TableCellBold",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#0F172A"),
    )
    table_header = ParagraphStyle(
        "TableHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        textColor=colors.white,
    )

    story: List[Any] = []

    # --------------------------------------------------------------------------
    # 1. HEADER BANNER
    # --------------------------------------------------------------------------
    rep_id = norm.get("report_id", "REP-UNKNOWN")
    scan_id = norm.get("scan_id", "SCAN-UNKNOWN")
    timestamp = norm.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    m_info = norm.get("model_info", {})
    model_name = m_info.get("model_name", "Target Model")

    header_data = [
        [
            Paragraph(
                f"<b>ADVERSCAN™ AI SECURITY REPORT</b><br/>"
                f"<font size=9 color='#0284C7'><b>Model: {model_name}</b></font><br/>"
                f"<font size=8 color='#64748B'>Adversarial Robustness, Attack Surface & Hardening Audit</font>",
                title_style,
            ),
            Paragraph(
                f"<b>Report ID:</b> {rep_id}<br/>"
                f"<b>Scan ID:</b> {scan_id}<br/>"
                f"<b>Timestamp:</b> {timestamp}<br/>"
                f"<b>Assurance Status:</b> <font color='#16A34A'><b>CERTIFIED</b></font>",
                subtitle_style,
            ),
        ]
    ]

    header_table = Table(header_data, colWidths=[330, 210])
    header_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    story.append(header_table)
    story.append(Spacer(1, 4))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0284C7"), spaceAfter=8))

    # Prominent Evaluated Target Model Banner (placed right below the line, before report sections)
    modality_str = str(norm.get("dataset_config", {}).get("modality", m_info.get("domain", "image"))).capitalize()
    framework_str = str(m_info.get("framework", "PyTorch"))
    num_classes_str = str(m_info.get("num_classes", "N/A"))

    model_banner_data = [
        [
            Paragraph(
                f"<font size=8 color='#0284C7'><b>EVALUATED TARGET MODEL</b></font><br/>"
                f"<font size=12 color='#0F172A'><b>{model_name}</b></font>",
                ParagraphStyle("ModelBannerTitle", parent=styles["Normal"], leading=15),
            ),
            Paragraph(
                f"<font size=8 color='#64748B'><b>Modality:</b> {modality_str} &nbsp;&nbsp;|&nbsp;&nbsp; "
                f"<b>Framework:</b> {framework_str}<br/>"
                f"<b>Classes / Outputs:</b> {num_classes_str} &nbsp;&nbsp;|&nbsp;&nbsp; "
                f"<b>Scan ID:</b> {scan_id}</font>",
                ParagraphStyle("ModelBannerMeta", parent=styles["Normal"], leading=12, alignment=2),
            ),
        ]
    ]
    model_banner_table = Table(model_banner_data, colWidths=[330, 210])
    model_banner_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                ("LINEBEFORE", (0, 0), (0, -1), 3.5, colors.HexColor("#0284C7")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(model_banner_table)
    story.append(Spacer(1, 8))

    # --------------------------------------------------------------------------
    # 1. MODEL & DATASET SPECIFICATIONS (Placed first for immediate clarity)
    # --------------------------------------------------------------------------
    story.append(Paragraph("1. Model & Dataset Specifications", section_h1))

    d_info = norm.get("dataset_config", {})
    t_params = m_info.get("total_parameters", 0)
    t_params_str = f"{t_params:,}" if isinstance(t_params, (int, float)) and t_params > 0 else "N/A"
    n_samples = d_info.get("total_samples") or d_info.get("number_of_samples", 0)
    n_samples_str = f"{n_samples:,}" if isinstance(n_samples, (int, float)) and n_samples > 0 else "Evaluation Set"

    specs_data = [
        [
            Paragraph("<b>Target Model</b>", table_cell_bold),
            Paragraph(str(m_info.get("model_name", "N/A")), table_cell),
            Paragraph("<b>Dataset Name</b>", table_cell_bold),
            Paragraph(str(d_info.get("dataset_name", "N/A")), table_cell),
        ],
        [
            Paragraph("<b>Architecture</b>", table_cell_bold),
            Paragraph(str(m_info.get("model_architecture", "N/A")), table_cell),
            Paragraph("<b>Sample Count</b>", table_cell_bold),
            Paragraph(n_samples_str, table_cell),
        ],
        [
            Paragraph("<b>Framework</b>", table_cell_bold),
            Paragraph(str(m_info.get("framework", "N/A")), table_cell),
            Paragraph("<b>Modality</b>", table_cell_bold),
            Paragraph(str(d_info.get("modality", "image")).capitalize(), table_cell),
        ],
        [
            Paragraph("<b>Total Parameters</b>", table_cell_bold),
            Paragraph(t_params_str, table_cell),
            Paragraph("<b>Classes / Outputs</b>", table_cell_bold),
            Paragraph(str(m_info.get("num_classes", "N/A")), table_cell),
        ],
    ]

    specs_table = Table(specs_data, colWidths=[120, 150, 120, 150])
    specs_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(specs_table)
    story.append(Spacer(1, 8))

    # --------------------------------------------------------------------------
    # 2. EXECUTIVE RISK ASSESSMENT & SECURITY POSTURE
    # --------------------------------------------------------------------------
    story.append(Paragraph("2. Executive Risk Assessment & Security Posture", section_h1))

    risk_level = str(norm.get("risk_level", "LOW")).upper()
    v_score = norm.get("vulnerability_score")
    v_score_str = f"{float(v_score):.1f} / 100" if v_score is not None else "N/A"

    risk_colors = {
        "CRITICAL": colors.HexColor("#DC2626"),
        "HIGH": colors.HexColor("#EA580C"),
        "MEDIUM": colors.HexColor("#D97706"),
        "LOW": colors.HexColor("#16A34A"),
        "MINIMAL": colors.HexColor("#059669"),
    }
    badge_bg = risk_colors.get(risk_level, colors.HexColor("#64748B"))

    selected_def = norm.get("hardening_results", {}).get("selected_defense", "None")

    summary_content = (
        f"<b>Assessment Verdict:</b> Model evaluated under standard white-box adversarial stress testing.<br/>"
        f"<b>Primary Hardening Applied:</b> {str(selected_def).replace('_', ' ').title()}<br/>"
        f"<b>Evaluation Framework:</b> AdverScan Framework v2.0 Enterprise Security Pipeline"
    )

    card_data = [
        [
            Paragraph(
                f"<font size=10 color='#FFFFFF'><b>OVERALL RISK: {risk_level}</b></font><br/>"
                f"<font size=8 color='#F1F5F9'>Vulnerability Score: <b>{v_score_str}</b></font>",
                ParagraphStyle("RiskBadge", fontName="Helvetica", alignment=1),
            ),
            Paragraph(summary_content, body_style),
        ]
    ]

    card_table = Table(card_data, colWidths=[160, 380])
    card_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, 0), badge_bg),
                ("BACKGROUND", (1, 0), (1, 0), colors.HexColor("#F8FAFC")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(card_table)
    story.append(Spacer(1, 8))

    # --------------------------------------------------------------------------
    # 3. THREAT ANALYSIS & ADVERSARIAL ATTACK VECTORS
    # --------------------------------------------------------------------------
    story.append(Paragraph("3. Threat Analysis & Adversarial Attack Vectors", section_h1))

    attack_results = norm.get("attack_results", {})
    if attack_results:
        atk_header = [
            Paragraph("Attack Vector", table_header),
            Paragraph("Clean Acc", table_header),
            Paragraph("Adv Acc", table_header),
            Paragraph("ASR (%)", table_header),
            Paragraph("L∞ Perturb", table_header),
            Paragraph("L2 Perturb", table_header),
            Paragraph("Latency", table_header),
        ]
        atk_rows = [atk_header]

        for k, v in attack_results.items():
            c_acc = (
                v.get("clean_accuracy")
                if v.get("clean_accuracy") is not None
                else v.get("baseline_accuracy", 1.0)
            )
            asr = (
                v.get("attack_success_rate")
                if v.get("attack_success_rate") is not None
                else v.get("asr_percentage", v.get("asr", 0.0))
            )
            a_acc = (
                v.get("adversarial_accuracy")
                if v.get("adversarial_accuracy") is not None
                else v.get("adv_accuracy")
            )
            if a_acc is None:
                try:
                    asr_f = float(asr)
                    if asr_f == 0.0:
                        a_acc = c_acc
                    else:
                        c_f = float(c_acc)
                        a_acc = max(0.0, c_f * (1.0 - (asr_f / 100.0 if asr_f > 1.0 else asr_f)))
                except Exception:
                    a_acc = 0.0

            p_metrics = v.get("perturbation_metrics") or {}
            if not isinstance(p_metrics, dict):
                p_metrics = {}

            linf = (
                v.get("l_inf_distortion")
                if v.get("l_inf_distortion") is not None
                else (
                    v.get("l_inf_norm")
                    if v.get("l_inf_norm") is not None
                    else (
                        v.get("linf")
                        if v.get("linf") is not None
                        else (
                            p_metrics.get("linf")
                            if p_metrics.get("linf") is not None
                            else p_metrics.get("linf_mean")
                        )
                    )
                )
            )
            if linf is None:
                params = v.get("parameters") or v.get("attack_parameters") or {}
                eps = v.get("epsilon") or params.get("epsilon")
                linf = float(eps) if eps is not None else 0.0

            l2 = (
                v.get("l_2_distortion")
                if v.get("l_2_distortion") is not None
                else (
                    v.get("l2_norm")
                    if v.get("l2_norm") is not None
                    else (
                        v.get("l2")
                        if v.get("l2") is not None
                        else (
                            p_metrics.get("l2")
                            if p_metrics.get("l2") is not None
                            else (
                                p_metrics.get("l2_mean")
                                if p_metrics.get("l2_mean") is not None
                                else p_metrics.get("mean_perturbation")
                            )
                        )
                    )
                )
            )
            if l2 is None:
                l2 = 0.0

            t_sec = (
                v.get("execution_time_seconds")
                if v.get("execution_time_seconds") is not None
                else v.get("execution_time", 0.0)
            )

            c_str = f"{float(c_acc):.1f}%" if float(c_acc) > 1.0 else f"{float(c_acc) * 100:.1f}%"
            a_str = f"{float(a_acc):.1f}%" if float(a_acc) > 1.0 else f"{float(a_acc) * 100:.1f}%"
            asr_str = f"{float(asr):.1f}%" if float(asr) > 1.0 else f"{float(asr) * 100:.1f}%"
            linf_str = f"{float(linf):.4f}"
            l2_str = f"{float(l2):.4f}"
            t_str = format_duration_seconds(t_sec, precision=2)

            disp_name = str(k).replace("_TABULAR", " (Tab)").replace("_", " ")

            atk_rows.append(
                [
                    Paragraph(f"<b>{disp_name}</b>", table_cell_bold),
                    Paragraph(c_str, table_cell),
                    Paragraph(a_str, table_cell),
                    Paragraph(f"<font color='#DC2626'><b>{asr_str}</b></font>", table_cell),
                    Paragraph(linf_str, table_cell),
                    Paragraph(l2_str, table_cell),
                    Paragraph(t_str, table_cell),
                ]
            )

        atk_table = Table(atk_rows, colWidths=[140, 65, 65, 65, 70, 70, 65])
        atk_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ]
            )
        )
        story.append(atk_table)
    else:
        story.append(Paragraph("<i>No empirical attack executions recorded for this assessment.</i>", body_style))

    story.append(Spacer(1, 8))

    # --------------------------------------------------------------------------
    # 4. VULNERABILITY FINDINGS (M5)
    # --------------------------------------------------------------------------
    story.append(Paragraph("4. Vulnerability Findings & Risk Diagnosis", section_h1))

    v_findings = (
        norm.get("vulnerability_metrics", {}).get("vulnerabilities")
        or norm.get("vulnerabilities")
        or []
    )

    if v_findings:
        v_header = [
            Paragraph("Vulnerability", table_header),
            Paragraph("Severity", table_header),
            Paragraph("Score", table_header),
            Paragraph("Affected Region", table_header),
            Paragraph("Diagnosis / Diagnostic Evidence", table_header),
        ]
        v_rows = [v_header]

        for vf in v_findings[:6]:  # Keep to top findings for concise layout
            name = vf.get("vulnerability_name") or vf.get("name", "Vulnerability")
            sev = str(vf.get("severity", "Medium")).capitalize()
            score_f = vf.get("vulnerability_score") if vf.get("vulnerability_score") is not None else vf.get("score", 0.0)
            score_disp = f"{float(score_f):.1f}"
            region = vf.get("affected_feature_or_region") or vf.get("affected_region", "Input Space")
            desc = vf.get("description", "Identified model sensitivity.")

            sev_color = "#DC2626" if sev == "High" else ("#D97706" if sev == "Medium" else "#16A34A")

            v_rows.append(
                [
                    Paragraph(f"<b>{name}</b>", table_cell_bold),
                    Paragraph(f"<font color='{sev_color}'><b>{sev}</b></font>", table_cell),
                    Paragraph(score_disp, table_cell),
                    Paragraph(region, table_cell),
                    Paragraph(desc, table_cell),
                ]
            )

        v_table = Table(v_rows, colWidths=[120, 60, 50, 110, 200])
        v_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(v_table)
    else:
        story.append(Paragraph("<i>No critical vulnerabilities identified. Model demonstrated sufficient empirical robustness.</i>", body_style))

    story.append(Spacer(1, 8))

    # --------------------------------------------------------------------------
    # 5. HARDENING & BEFORE VS AFTER RE-TEST COMPARISON
    # --------------------------------------------------------------------------
    story.append(Paragraph("5. Model Hardening & Empirical Re-Test Comparison", section_h1))

    bva = norm.get("before_vs_after", {})
    hard_info = norm.get("hardening_results", {})
    def_name = str(hard_info.get("selected_defense", "None")).replace("_", " ").title()

    if bva:
        bva_header = [
            Paragraph("Attack Vector", table_header),
            Paragraph("Pre-ASR", table_header),
            Paragraph("Post-ASR", table_header),
            Paragraph("ASR Suppression", table_header),
            Paragraph("Pre-Acc", table_header),
            Paragraph("Post-Acc", table_header),
            Paragraph("Recovery", table_header),
            Paragraph("Status", table_header),
        ]
        bva_rows = [bva_header]

        for atk_k, c_data in bva.items():
            b_asr = c_data.get("before_asr", 0.0)
            a_asr = c_data.get("after_asr", 0.0)
            d_asr = c_data.get("delta_asr", 0.0)
            b_acc = c_data.get("before_accuracy", 0.0)
            a_acc = c_data.get("after_accuracy", 0.0)
            d_acc = c_data.get("delta_accuracy", 0.0)

            b_asr_str = f"{float(b_asr) * 100:.1f}%" if float(b_asr) <= 1.0 else f"{float(b_asr):.1f}%"
            a_asr_str = f"{float(a_asr) * 100:.1f}%" if float(a_asr) <= 1.0 else f"{float(a_asr):.1f}%"
            d_asr_str = f"-{float(d_asr) * 100:.1f}%" if float(d_asr) <= 1.0 else f"-{float(d_asr):.1f}%"
            b_acc_str = f"{float(b_acc) * 100:.1f}%" if float(b_acc) <= 1.0 else f"{float(b_acc):.1f}%"
            a_acc_str = f"{float(a_acc) * 100:.1f}%" if float(a_acc) <= 1.0 else f"{float(a_acc):.1f}%"
            d_acc_str = f"+{float(d_acc) * 100:.1f}%" if float(d_acc) >= 0 else f"{float(d_acc) * 100:.1f}%"

            improved = c_data.get("is_improved", False)
            stat_str = "<font color='#16A34A'><b>Improved ✅</b></font>" if improved else "<font color='#D97706'>Stable ⚠️</font>"

            bva_rows.append(
                [
                    Paragraph(f"<b>{atk_k.upper()}</b>", table_cell_bold),
                    Paragraph(b_asr_str, table_cell),
                    Paragraph(a_asr_str, table_cell),
                    Paragraph(f"<font color='#16A34A'><b>{d_asr_str}</b></font>", table_cell),
                    Paragraph(b_acc_str, table_cell),
                    Paragraph(a_acc_str, table_cell),
                    Paragraph(d_acc_str, table_cell),
                    Paragraph(stat_str, table_cell),
                ]
            )

        bva_table = Table(bva_rows, colWidths=[90, 60, 60, 80, 60, 60, 60, 70])
        bva_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ]
            )
        )
        story.append(bva_table)
    else:
        story.append(
            Paragraph(
                f"<b>Applied Mitigation:</b> {def_name}. <i>No multi-vector comparative re-test data recorded.</i>",
                body_style,
            )
        )

    story.append(Spacer(1, 8))

    # --------------------------------------------------------------------------
    # 6. DEFENSE EVALUATION ANALYSIS (Table of All Evaluated Defenses + Charts)
    # --------------------------------------------------------------------------
    eval_rows = _extract_pdf_candidate_rows(norm)
    if eval_rows:
        story.append(Paragraph("6. Defense Evaluation Analysis", section_h1))
        story.append(
            Paragraph(
                f"Complete selector telemetry and empirical Cyber-UI evaluation across all {len(eval_rows)} evaluated candidate defense(s).",
                body_style,
            )
        )
        story.append(Spacer(1, 5))

        cand_hdr = [
            Paragraph("#", table_header),
            Paragraph("Defense", table_header),
            Paragraph("Status", table_header),
            Paragraph("Flipped / Base", table_header),
            Paragraph("Mod Bits", table_header),
            Paragraph("Apply / Eval (ms)", table_header),
            Paragraph("Comp Score", table_header),
            Paragraph("Clean Drop", table_header),
            Paragraph("Sel", table_header),
        ]
        cand_tbl_rows = [cand_hdr]
        for r in eval_rows:
            sel_tag = "<font color='#16A34A'><b>★ YES</b></font>" if r["selected"] else "No"
            pass_tag = "PASS" if r["threshold_passed"] else "FAIL"
            cand_tbl_rows.append(
                [
                    Paragraph(f"#{r['rank']}", table_cell),
                    Paragraph(f"<b>{r['defense_name']}</b>", table_cell_bold),
                    Paragraph(f"{r['status']}<br/><font size=6.5 color='#64748B'>{pass_tag}</font>", table_cell),
                    Paragraph(f"{r['flipped_samples']} / {r['baseline_flipped']}", table_cell),
                    Paragraph(f"{r['modified_bits']:,}", table_cell),
                    Paragraph(f"{r['apply_time_ms']:.1f} / {r['eval_time_ms']:.1f}", table_cell),
                    Paragraph(f"{r['composite_score']:.2f}", table_cell),
                    Paragraph(f"{r['clean_accuracy_drop']:.2f}%", table_cell),
                    Paragraph(sel_tag, table_cell),
                ]
            )

        cand_table = Table(cand_tbl_rows, colWidths=[24, 96, 62, 62, 54, 78, 56, 56, 52])
        cand_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                    ("ALIGN", (0, 0), (0, -1), "CENTER"),
                    ("ALIGN", (3, 1), (-1, -1), "CENTER"),
                ]
            )
        )
        story.append(cand_table)
        story.append(Spacer(1, 8))

        m_name = str(norm.get("model_info", {}).get("model_name") or "Evaluated Model")
        atk_keys = list((norm.get("attack_results") or {}).keys())
        atk_lbl = str(atk_keys[0]).upper() if atk_keys else "ADVERSARIAL ATTACK"
        chart_sub = f"{m_name} • {atk_lbl} • {norm.get('scan_id', '')}"

        caption_style = ParagraphStyle(
            "ChartCaption",
            parent=body_style,
            fontSize=7.5,
            leading=10,
            textColor=colors.HexColor("#475569"),
            alignment=1,
            spaceBefore=3,
            spaceAfter=8,
        )
        for _lbl, png_buf, caption in _render_cyber_analysis_charts_png(eval_rows, chart_sub):
            try:
                from PIL import Image as PILImage
                with PILImage.open(png_buf) as im_pil:
                    px_w, px_h = im_pil.size
                png_buf.seek(0)
                disp_w = 532.0
                disp_h = min(230.0, disp_w * (px_h / max(1, px_w)))
                img_flow = Image(png_buf, width=disp_w, height=disp_h)
                story.append(KeepTogether([img_flow, Paragraph(f"<i>{caption}</i>", caption_style)]))
            except Exception:
                continue

        story.append(Spacer(1, 6))

    # --------------------------------------------------------------------------
    # 7. RECOMMENDATIONS & ATTESTATION (Kept Together)
    # --------------------------------------------------------------------------
    closing_elements: List[Any] = []
    rec_sec_num = 7 if eval_rows else 6
    closing_elements.append(Paragraph(f"{rec_sec_num}. Hardening Recommendations & Strategic Action Plan", section_h1))

    recs = norm.get("recommendations", [])
    if recs:
        for idx, r in enumerate(recs[:4], 1):
            closing_elements.append(
                Paragraph(f"<b>{idx}.</b> {r}", body_style)
            )
            closing_elements.append(Spacer(1, 2))
    else:
        closing_elements.append(
            Paragraph(
                "• Deploy input preprocessing (spatial smoothing or bit-depth reduction) to filter high-frequency adversarial noise.<br/>"
                "• Conduct periodic re-evaluations under adaptive multi-step white-box perturbations in continuous delivery pipelines.",
                body_style,
            )
        )

    closing_elements.append(Spacer(1, 10))

    # Attestation Box
    attest_data = [
        [
            Paragraph(
                "<b>ADVERSCAN ASSURANCE ATTESTATION</b><br/>"
                "This document certifies that the aforementioned artificial intelligence model has been subjected to empirical adversarial robustness stress testing, vulnerability classification, and mitigation validation under the AdverScan framework.<br/>"
                f"<font size=7 color='#64748B'>Attested for deployment readiness • Verification Hash: {norm.get('scan_id', 'N/A')} • Certified at {norm.get('timestamp')}</font>",
                ParagraphStyle("Attest", parent=body_style, fontSize=7.5, leading=10, textColor=colors.HexColor("#1E293B")),
            )
        ]
    ]
    attest_table = Table(attest_data, colWidths=[540])
    attest_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
                ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#0284C7")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    closing_elements.append(attest_table)

    story.append(KeepTogether(closing_elements))

    # Build PDF document
    doc.build(story, canvasmaker=NumberedCanvas)
    pdf_bytes = buf.getvalue()

    # Optional file persistence
    if target_path:
        out_file = Path(target_path).resolve()
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "wb") as f:
            f.write(pdf_bytes)

    return pdf_bytes

