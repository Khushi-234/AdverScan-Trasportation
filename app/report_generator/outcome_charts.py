"""
Sample Outcome Charts, Summary Statistics, Validation, and Export Utilities.

Replaces the per-sample line chart with:
1. Stacked bar chart ("Sample Outcome by Defense") — 100% normalized per defense,
   sorted by recovered percentage with Baseline always first.
2. Discrete heatmap strip ("Sample Outcome Heatmap") — first `n_display` samples
   with discrete 3-color mapping and thin row separators.

All counts are validated to sum to N per defense before plotting or exporting.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import plotly.graph_objects as go


# Fixed dark theme & segment palette
DARK_BG = "#050B1A"
PANEL_BG = "#081229"
TITLE_CYAN = "#22D3EE"
AXIS_GREY = "#CBD5E1"
MUTED_GREY = "#94A3B8"
GOLD_ACCENT = "#FACC15"
GRID_COLOR = "rgba(34, 211, 238, 0.14)"

# Fixed segment order: still_flipped -> recovered -> not_flipped
OUTCOME_SPECS: List[Tuple[str, str, str]] = [
    ("still_flipped", "Still flipped", "#EF4444"),        # Red/orange
    ("recovered", "Recovered by defense", "#10B981"),     # Green/teal
    ("not_flipped", "Not flipped", "#4F6D8A"),            # Grey/blue
]
VALID_OUTCOMES = {k for k, _, _ in OUTCOME_SPECS}


def normalize_outcome_label(raw_outcome: Any) -> str:
    """Normalize display or internal outcome labels into canonical keys."""
    txt = str(raw_outcome or "").strip().lower()
    if txt in ("still_flipped", "still flipped", "remains flipped", "flipped"):
        return "still_flipped"
    if txt in ("recovered", "recovered by defense", "restored", "restored correct", "restored clean"):
        return "recovered"
    if txt in ("not_flipped", "not flipped", "robust", "robust / defended"):
        return "not_flipped"
    if "recover" in txt or "restor" in txt:
        return "recovered"
    if "not" in txt and "flip" in txt:
        return "not_flipped"
    if "flip" in txt:
        return "still_flipped"
    raise ValueError(f"Unknown sample outcome value: {raw_outcome!r}")


def rows_to_outcomes_dataframe(candidate_rows: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Build a canonical outcomes DataFrame (`sample_id`, `defense`, `outcome`)
    from candidate defense telemetry rows (including Baseline).
    """
    records: List[Dict[str, Any]] = []

    base_outs = next(
        (r.get("baseline_sample_outcomes") for r in candidate_rows if r.get("baseline_sample_outcomes")),
        None,
    )
    if isinstance(base_outs, list) and base_outs:
        for idx, item in enumerate(base_outs, start=1):
            records.append(
                {
                    "sample_id": int(item.get("sample", idx)),
                    "defense": "Baseline",
                    "outcome": normalize_outcome_label(item.get("outcome", "still_flipped")),
                }
            )

    seen_defenses: List[str] = []
    for i, r in enumerate(candidate_rows, start=1):
        s_outs = r.get("sample_outcomes")
        if not isinstance(s_outs, list) or not s_outs:
            continue
        raw_name = str(r.get("defense_name") or f"Defense {i}")
        def_name = raw_name if raw_name not in seen_defenses else f"{raw_name} (#{i})"
        seen_defenses.append(def_name)
        for idx, item in enumerate(s_outs, start=1):
            records.append(
                {
                    "sample_id": int(item.get("sample", idx)),
                    "defense": def_name,
                    "outcome": normalize_outcome_label(item.get("outcome", "still_flipped")),
                }
            )

    if not records:
        return pd.DataFrame(columns=["sample_id", "defense", "outcome"])
    return pd.DataFrame(records, columns=["sample_id", "defense", "outcome"])


def validate_outcomes_df(outcomes_df: pd.DataFrame, expected_n: Optional[int] = None) -> int:
    """
    Validate outcomes DataFrame structure, labels, and verify that sample counts
    per defense strictly add up to N. Fails loudly with ValueError on mismatch.
    """
    if outcomes_df is None or not isinstance(outcomes_df, pd.DataFrame) or outcomes_df.empty:
        raise ValueError("outcomes_df is empty; expected columns ['sample_id', 'defense', 'outcome'].")

    required_cols = {"sample_id", "defense", "outcome"}
    missing = required_cols - set(outcomes_df.columns)
    if missing:
        raise ValueError(f"outcomes_df is missing required columns: {sorted(missing)}")

    normalized_vals = outcomes_df["outcome"].map(normalize_outcome_label)
    bad = set(normalized_vals.unique()) - VALID_OUTCOMES
    if bad:
        raise ValueError(f"Invalid outcome values detected: {sorted(bad)}")

    counts_per_def = outcomes_df.groupby("defense", sort=False)["sample_id"].count()
    if counts_per_def.empty:
        raise ValueError("No defenses found in outcomes_df.")

    target_n = int(expected_n) if expected_n is not None else int(counts_per_def.iloc[0])
    mismatched = {str(d): int(cnt) for d, cnt in counts_per_def.items() if int(cnt) != target_n}
    if mismatched:
        raise ValueError(
            f"Sample count sanity check failed: expected N={target_n} per defense, got mismatches: {mismatched}"
        )

    dup_mask = outcomes_df.duplicated(subset=["defense", "sample_id"])
    if bool(dup_mask.any()):
        dup_defs = sorted(outcomes_df.loc[dup_mask, "defense"].astype(str).unique().tolist())
        raise ValueError(f"Duplicate sample_id rows detected for defense(s): {dup_defs}")

    return target_n


def _defense_matches_selected(defense_name: str, selected_defense: Optional[str]) -> bool:
    if not selected_defense or str(defense_name).strip().lower() == "baseline":
        return False
    d_norm = str(defense_name).strip().lower().replace("_", " ")
    s_norm = str(selected_defense).strip().lower().replace("_", " ")
    d_clean = re.sub(r"\s*\(#\d+\)$", "", d_norm).strip()
    return d_norm == s_norm or d_clean == s_norm


def compute_outcome_summary(
    outcomes_df: pd.DataFrame,
    selected_defense: Optional[str] = None,
    expected_n: Optional[int] = None,
) -> pd.DataFrame:
    """
    Validate outcomes_df and compute counts & percentages per defense and outcome,
    sorted with Baseline first and defenses ordered descending by recovered percentage.
    """
    total_n = validate_outcomes_df(outcomes_df, expected_n=expected_n)
    df_work = outcomes_df.copy()
    df_work["outcome"] = df_work["outcome"].map(normalize_outcome_label)

    rows: List[Dict[str, Any]] = []
    for def_name, grp in df_work.groupby("defense", sort=False):
        vc = grp["outcome"].value_counts().to_dict()
        sf_c = int(vc.get("still_flipped", 0))
        rec_c = int(vc.get("recovered", 0))
        nf_c = int(vc.get("not_flipped", 0))
        tot = sf_c + rec_c + nf_c
        if tot != total_n:
            raise ValueError(
                f"Sanity check failed for '{def_name}': {sf_c}+{rec_c}+{nf_c}={tot} != {total_n}"
            )
        is_base = str(def_name).strip().lower() == "baseline"
        is_sel = _defense_matches_selected(str(def_name), selected_defense)
        rows.append(
            {
                "defense": str(def_name),
                "total_samples": tot,
                "still_flipped_count": sf_c,
                "still_flipped_pct": round((sf_c / tot) * 100.0, 2),
                "recovered_count": rec_c,
                "recovered_pct": round((rec_c / tot) * 100.0, 2),
                "not_flipped_count": nf_c,
                "not_flipped_pct": round((nf_c / tot) * 100.0, 2),
                "is_baseline": is_base,
                "is_selected": is_sel,
            }
        )

    summary_df = pd.DataFrame(rows)
    # Sort: Baseline always first, then evaluated defenses by recovered_pct DESC, still_flipped_pct ASC
    summary_df["_sort_base"] = summary_df["is_baseline"].map(lambda b: 0 if b else 1)
    summary_df = summary_df.sort_values(
        by=["_sort_base", "recovered_pct", "still_flipped_pct", "defense"],
        ascending=[True, False, True, True],
        kind="mergesort",
    ).drop(columns=["_sort_base"]).reset_index(drop=True)
    return summary_df


def _format_bar_label(def_name: str, is_selected: bool) -> str:
    return f"★ {def_name}" if is_selected else def_name


def plot_outcome_stacked_bar(
    outcomes_df: pd.DataFrame,
    attack_name: str,
    model_name: str,
    selected_defense: Optional[str] = None,
) -> go.Figure:
    """
    Chart 1: Stacked 100% bar chart ("Sample Outcome by Defense").
    - Baseline first, then evaluated defenses sorted descending by recovered %.
    - Selected defense highlighted with star label + gold outline.
    - Fixed segment order & colors: Still flipped, Recovered by defense, Not flipped.
    - Labels count + percent inside segments >= 3% (hidden < 3%).
    """
    summary_df = compute_outcome_summary(outcomes_df, selected_defense=selected_defense)
    total_n = int(summary_df["total_samples"].iloc[0])
    subtitle = f"{model_name} • {str(attack_name).upper()} • N={total_n}"

    x_labels = [
        _format_bar_label(row["defense"], bool(row["is_selected"]))
        for _, row in summary_df.iterrows()
    ]
    border_colors = [
        GOLD_ACCENT if bool(row["is_selected"]) else DARK_BG
        for _, row in summary_df.iterrows()
    ]
    border_widths = [
        2.8 if bool(row["is_selected"]) else 0.8
        for _, row in summary_df.iterrows()
    ]

    fig = go.Figure()

    for key, disp_label, color_hex in OUTCOME_SPECS:
        counts = summary_df[f"{key}_count"].astype(int).tolist()
        pcts = summary_df[f"{key}_pct"].astype(float).tolist()
        in_texts = [
            f"{c}<br>({p:.1f}%)" if p >= 3.0 else ""
            for c, p in zip(counts, pcts)
        ]
        fig.add_trace(
            go.Bar(
                name=disp_label,
                x=x_labels,
                y=pcts,
                text=in_texts,
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="#F8FAFC", size=12, family="JetBrains Mono, monospace"),
                marker=dict(
                    color=color_hex,
                    line=dict(color=border_colors, width=border_widths),
                ),
                customdata=[
                    [row["defense"], c, p, total_n]
                    for (_, row), c, p in zip(summary_df.iterrows(), counts, pcts)
                ],
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    f"Outcome: <b>{disp_label}</b><br>"
                    "Samples: <b>%{customdata[1]} / %{customdata[3]}</b> (%{customdata[2]:.1f}%)<extra></extra>"
                ),
            )
        )

    for idx, (_, row) in enumerate(summary_df.iterrows()):
        if bool(row["is_selected"]):
            fig.add_vrect(
                x0=idx - 0.44,
                x1=idx + 0.44,
                fillcolor="rgba(250, 204, 21, 0.08)",
                line_width=2.0,
                line_dash="dot",
                line_color=GOLD_ACCENT,
                layer="below",
            )

    fig.update_layout(
        barmode="stack",
        bargap=0.28,
        title=dict(
            text=f"<b>Sample Outcome by Defense</b><br><span style='font-size:13px;color:{MUTED_GREY};'>{subtitle}</span>",
            x=0.01,
            xanchor="left",
            y=0.95,
            font=dict(size=20, color=TITLE_CYAN, family="JetBrains Mono, monospace"),
        ),
        height=470,
        margin=dict(l=64, r=28, t=105, b=64),
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_BG,
        font=dict(color=AXIS_GREY, size=13, family="JetBrains Mono, monospace"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=12.5, color=AXIS_GREY),
        ),
        xaxis=dict(
            title=dict(text="Defense Technique", font=dict(size=13, color=AXIS_GREY)),
            tickfont=dict(size=12.5, color=AXIS_GREY),
            showgrid=False,
            linecolor=GRID_COLOR,
        ),
        yaxis=dict(
            title=dict(text="Percentage of Samples (%)", font=dict(size=13, color=AXIS_GREY)),
            range=[0, 102],
            dtick=20,
            ticksuffix="%",
            tickfont=dict(size=12.5, color=AXIS_GREY),
            gridcolor=GRID_COLOR,
            zeroline=False,
        ),
        hoverlabel=dict(bgcolor="#071024", font_color="#F8FAFC", bordercolor=TITLE_CYAN),
    )
    return fig


def plot_outcome_heatmap(
    outcomes_df: pd.DataFrame,
    attack_name: str,
    model_name: str,
    n_display: int = 100,
    selected_defense: Optional[str] = None,
) -> go.Figure:
    """
    Chart 2: Discrete Heatmap Strip of first `n_display` samples.
    - X-axis: sample index, Y-axis: defense (Baseline first, then sorted by recovered %).
    - Discrete 3-color mapping matching Chart 1 with zero interpolation.
    - Thin dark separator between rows.
    """
    summary_df = compute_outcome_summary(outcomes_df, selected_defense=selected_defense)
    total_n = int(summary_df["total_samples"].iloc[0])

    df_work = outcomes_df.copy()
    df_work["outcome"] = df_work["outcome"].map(normalize_outcome_label)

    # First n_display sample IDs ordered ascending
    sample_ids = sorted(df_work["sample_id"].unique().tolist())[: max(1, int(n_display))]
    n_shown = len(sample_ids)

    code_map = {"not_flipped": 0, "recovered": 1, "still_flipped": 2}
    label_map = {k: lbl for k, lbl, _ in OUTCOME_SPECS}
    col_map = {k: col for k, _, col in OUTCOME_SPECS}

    def_order = summary_df["defense"].tolist()
    y_labels = [
        _format_bar_label(row["defense"], bool(row["is_selected"]))
        for _, row in summary_df.iterrows()
    ]

    pivot_df = (
        df_work[df_work["sample_id"].isin(sample_ids)]
        .pivot(index="defense", columns="sample_id", values="outcome")
        .reindex(index=def_order, columns=sample_ids)
    )

    z_mat = [[code_map[pivot_df.loc[d, s]] for s in sample_ids] for d in def_order]
    hover_mat = [
        [
            f"<b>{d}</b><br>Sample ID: <b>{s}</b><br>Outcome: <b>{label_map[pivot_df.loc[d, s]]}</b>"
            for s in sample_ids
        ]
        for d in def_order
    ]

    discrete_scale = [
        [0.0, col_map["not_flipped"]],
        [0.3333, col_map["not_flipped"]],
        [0.3334, col_map["recovered"]],
        [0.6666, col_map["recovered"]],
        [0.6667, col_map["still_flipped"]],
        [1.0, col_map["still_flipped"]],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_mat,
            x=[str(s) for s in sample_ids],
            y=y_labels,
            zmin=0,
            zmax=2,
            zsmooth=False,
            colorscale=discrete_scale,
            hovertext=hover_mat,
            hoverinfo="text",
            ygap=3,
            xgap=0.4,
            colorbar=dict(
                title=dict(text="Outcome", font=dict(color=AXIS_GREY, size=12.5)),
                tickmode="array",
                tickvals=[0.33, 1.0, 1.67],
                ticktext=["Not flipped", "Recovered", "Still flipped"],
                tickfont=dict(color=AXIS_GREY, size=12),
                len=0.85,
            ),
        )
    )

    subtitle = f"{model_name} • {str(attack_name).upper()} • N={total_n}"
    caption_txt = f"First {n_shown} of {total_n} samples shown for readability. Aggregate results are in the bar chart."

    fig.update_layout(
        title=dict(
            text=f"<b>Sample Outcome Heatmap Strip</b><br><span style='font-size:13px;color:{MUTED_GREY};'>{subtitle}</span>",
            x=0.01,
            xanchor="left",
            y=0.95,
            font=dict(size=20, color=TITLE_CYAN, family="JetBrains Mono, monospace"),
        ),
        height=max(360, 180 + 44 * len(def_order)),
        margin=dict(l=160, r=40, t=95, b=85),
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_BG,
        font=dict(color=AXIS_GREY, size=13, family="JetBrains Mono, monospace"),
        xaxis=dict(
            title=dict(text=f"Sample Index (1–{n_shown})", font=dict(size=13, color=AXIS_GREY)),
            tickfont=dict(size=12, color=AXIS_GREY),
            showgrid=False,
            nticks=min(12, n_shown),
        ),
        yaxis=dict(
            title=dict(text="Defense", font=dict(size=13, color=AXIS_GREY)),
            autorange="reversed",
            tickfont=dict(size=12.5, color=AXIS_GREY),
            showgrid=False,
        ),
        annotations=[
            dict(
                text=caption_txt,
                x=0.5,
                y=-0.22,
                xref="paper",
                yref="paper",
                showarrow=False,
                font=dict(size=12, color=MUTED_GREY),
            )
        ],
        hoverlabel=dict(bgcolor="#071024", font_color="#F8FAFC", bordercolor=TITLE_CYAN),
    )
    return fig


def render_outcome_stacked_bar_png(
    outcomes_df: pd.DataFrame,
    attack_name: str,
    model_name: str,
    selected_defense: Optional[str] = None,
    target_path: Optional[Union[str, Path]] = None,
) -> bytes:
    """Render 1920x1080 dark-theme PNG of the Stacked Bar chart via matplotlib Agg."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary_df = compute_outcome_summary(outcomes_df, selected_defense=selected_defense)
    total_n = int(summary_df["total_samples"].iloc[0])

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans Mono",
            "text.color": AXIS_GREY,
            "xtick.color": AXIS_GREY,
            "ytick.color": AXIS_GREY,
            "axes.edgecolor": "#164E63",
        }
    )

    fig, ax = plt.subplots(figsize=(16, 9), dpi=120)  # Exact 1920 x 1080 px
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(DARK_BG)

    x = np.arange(len(summary_df))
    labels = [
        _format_bar_label(row["defense"], bool(row["is_selected"]))
        for _, row in summary_df.iterrows()
    ]
    bottoms = np.zeros(len(summary_df), dtype=float)

    for key, disp_label, color_hex in OUTCOME_SPECS:
        pcts = summary_df[f"{key}_pct"].to_numpy(dtype=float)
        counts = summary_df[f"{key}_count"].to_numpy(dtype=int)
        bars = ax.bar(
            x,
            pcts,
            bottom=bottoms,
            width=0.56,
            color=color_hex,
            label=disp_label,
            edgecolor=DARK_BG,
            linewidth=1.0,
            zorder=3,
        )
        for idx_b, (bar, c, p) in enumerate(zip(bars, counts, pcts)):
            if bool(summary_df.iloc[idx_b]["is_selected"]):
                bar.set_edgecolor(GOLD_ACCENT)
                bar.set_linewidth(2.4)
            if p >= 3.0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bottoms[idx_b] + p / 2.0,
                    f"{c}\n({p:.1f}%)",
                    ha="center",
                    va="center",
                    fontsize=12,
                    fontweight="bold",
                    color="#F8FAFC",
                    zorder=5,
                )
        bottoms = bottoms + pcts

    for idx_r, (_, row) in enumerate(summary_df.iterrows()):
        if bool(row["is_selected"]):
            ax.axvspan(idx_r - 0.36, idx_r + 0.36, color=GOLD_ACCENT, alpha=0.09, zorder=1)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12.5)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=12.5)
    ax.set_xlabel("Defense Technique", fontsize=13.5, color=AXIS_GREY, labelpad=10)
    ax.set_ylabel("Percentage of Samples (%)", fontsize=13.5, color=AXIS_GREY, labelpad=10)
    ax.grid(axis="y", linestyle="--", linewidth=0.8, color="#164E63", alpha=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    ax.set_title(
        "Sample Outcome by Defense",
        fontsize=22,
        fontweight="bold",
        color=TITLE_CYAN,
        loc="left",
        pad=26,
    )
    ax.text(
        0.0,
        1.015,
        f"{model_name} • {str(attack_name).upper()} • N={total_n}",
        transform=ax.transAxes,
        fontsize=13,
        color=MUTED_GREY,
    )
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor=PANEL_BG,
        edgecolor="#164E63",
        fontsize=12.5,
        ncol=3,
    )
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=DARK_BG, dpi=120)
    plt.close(fig)
    png_bytes = buf.getvalue()

    if target_path is not None:
        out_p = Path(target_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(png_bytes)

    return png_bytes


def render_outcome_heatmap_png(
    outcomes_df: pd.DataFrame,
    attack_name: str,
    model_name: str,
    n_display: int = 100,
    selected_defense: Optional[str] = None,
    target_path: Optional[Union[str, Path]] = None,
) -> bytes:
    """Render 1920x1080 dark-theme PNG of the Discrete Outcome Heatmap Strip via matplotlib Agg."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    summary_df = compute_outcome_summary(outcomes_df, selected_defense=selected_defense)
    total_n = int(summary_df["total_samples"].iloc[0])

    df_work = outcomes_df.copy()
    df_work["outcome"] = df_work["outcome"].map(normalize_outcome_label)
    sample_ids = sorted(df_work["sample_id"].unique().tolist())[: max(1, int(n_display))]
    n_shown = len(sample_ids)

    code_map = {"not_flipped": 0, "recovered": 1, "still_flipped": 2}
    col_map = {k: col for k, _, col in OUTCOME_SPECS}
    def_order = summary_df["defense"].tolist()
    y_labels = [
        _format_bar_label(row["defense"], bool(row["is_selected"]))
        for _, row in summary_df.iterrows()
    ]

    pivot_df = (
        df_work[df_work["sample_id"].isin(sample_ids)]
        .pivot(index="defense", columns="sample_id", values="outcome")
        .reindex(index=def_order, columns=sample_ids)
    )
    z_mat = np.array([[code_map[pivot_df.loc[d, s]] for s in sample_ids] for d in def_order], dtype=int)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans Mono",
            "text.color": AXIS_GREY,
            "xtick.color": AXIS_GREY,
            "ytick.color": AXIS_GREY,
        }
    )

    fig, ax = plt.subplots(figsize=(16, 9), dpi=120)  # Exact 1920 x 1080 px
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(DARK_BG)

    cmap = ListedColormap([col_map["not_flipped"], col_map["recovered"], col_map["still_flipped"]])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

    ax.imshow(z_mat, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")

    # Thin separators between rows
    for row_boundary in np.arange(0.5, len(def_order) - 0.5, 1.0):
        ax.axhline(row_boundary, color=DARK_BG, linewidth=2.2)

    tick_step = max(1, n_shown // 10)
    xt_pos = list(range(0, n_shown, tick_step))
    ax.set_xticks(xt_pos)
    ax.set_xticklabels([str(sample_ids[i]) for i in xt_pos], fontsize=12)
    ax.set_yticks(np.arange(len(def_order)))
    ax.set_yticklabels(y_labels, fontsize=12.5)
    ax.set_xlabel(f"Sample Index (1–{n_shown})", fontsize=13.5, color=AXIS_GREY, labelpad=8)
    ax.set_ylabel("Defense Technique", fontsize=13.5, color=AXIS_GREY, labelpad=10)

    ax.set_title(
        "Sample Outcome Heatmap Strip",
        fontsize=22,
        fontweight="bold",
        color=TITLE_CYAN,
        loc="left",
        pad=26,
    )
    ax.text(
        0.0,
        1.018,
        f"{model_name} • {str(attack_name).upper()} • N={total_n}",
        transform=ax.transAxes,
        fontsize=13,
        color=MUTED_GREY,
    )
    legend_handles = [
        Patch(facecolor=col_map["still_flipped"], label="Still flipped"),
        Patch(facecolor=col_map["recovered"], label="Recovered by defense"),
        Patch(facecolor=col_map["not_flipped"], label="Not flipped"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper right",
        frameon=True,
        facecolor=PANEL_BG,
        edgecolor="#164E63",
        fontsize=12,
        ncol=3,
    )
    fig.text(
        0.5,
        0.015,
        f"First {n_shown} of {total_n} samples shown for readability. Aggregate results are in the bar chart.",
        ha="center",
        fontsize=12.5,
        color=MUTED_GREY,
    )
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 1.0])

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=DARK_BG, dpi=120)
    plt.close(fig)
    png_bytes = buf.getvalue()

    if target_path is not None:
        out_p = Path(target_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(png_bytes)

    return png_bytes


def format_outcome_summary_markdown(summary_df: pd.DataFrame) -> str:
    """Format the per-defense outcome summary counts & percentages as a Markdown table."""
    if summary_df is None or summary_df.empty:
        return ""
    lines = [
        "| Defense | Selected | Still Flipped | Recovered by Defense | Not Flipped | Total (N) |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in summary_df.iterrows():
        sel_mark = "★ Yes" if bool(r.get("is_selected")) else ("Baseline" if bool(r.get("is_baseline")) else "No")
        lines.append(
            f"| {r['defense']} | {sel_mark} | "
            f"{int(r['still_flipped_count'])} ({float(r['still_flipped_pct']):.1f}%) | "
            f"{int(r['recovered_count'])} ({float(r['recovered_pct']):.1f}%) | "
            f"{int(r['not_flipped_count'])} ({float(r['not_flipped_pct']):.1f}%) | "
            f"{int(r['total_samples'])} |"
        )
    return "\n".join(lines)


def save_outcome_artifacts(
    outcomes_df: pd.DataFrame,
    attack_name: str,
    model_name: str,
    selected_defense: Optional[str],
    output_dir: Union[str, Path],
    n_display: int = 100,
) -> Dict[str, str]:
    """
    Save per-sample CSV (`outcomes_<attack>.csv`), summary CSV & JSON,
    and 1920x1080 PNGs for both outcome charts into `output_dir`.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    atk_slug = re.sub(r"[^a-z0-9_]+", "_", str(attack_name or "attack").lower()).strip("_") or "attack"

    summary_df = compute_outcome_summary(outcomes_df, selected_defense=selected_defense)

    # 1. Per-sample outcomes_<attack>.csv
    outcomes_csv = out_path / f"outcomes_{atk_slug}.csv"
    df_out = outcomes_df.copy()
    df_out["outcome"] = df_out["outcome"].map(normalize_outcome_label)
    df_out[["sample_id", "defense", "outcome"]].to_csv(outcomes_csv, index=False)

    # 2. Summary CSV & JSON
    summary_cols = [
        "defense",
        "total_samples",
        "still_flipped_count",
        "still_flipped_pct",
        "recovered_count",
        "recovered_pct",
        "not_flipped_count",
        "not_flipped_pct",
        "is_baseline",
        "is_selected",
    ]
    summary_csv = out_path / f"outcome_summary_{atk_slug}.csv"
    summary_df[summary_cols].to_csv(summary_csv, index=False)

    summary_json = out_path / f"outcome_summary_{atk_slug}.json"
    summary_payload = {
        "model_name": model_name,
        "attack_name": str(attack_name).upper(),
        "selected_defense": selected_defense,
        "total_samples": int(summary_df["total_samples"].iloc[0]),
        "summary": summary_df[summary_cols].to_dict(orient="records"),
    }
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # 3. Export 1920x1080 PNGs
    bar_png = out_path / f"sample_outcome_stacked_{atk_slug}.png"
    render_outcome_stacked_bar_png(
        outcomes_df,
        attack_name=attack_name,
        model_name=model_name,
        selected_defense=selected_defense,
        target_path=bar_png,
    )
    heat_png = out_path / f"sample_outcome_heatmap_{atk_slug}.png"
    render_outcome_heatmap_png(
        outcomes_df,
        attack_name=attack_name,
        model_name=model_name,
        n_display=n_display,
        selected_defense=selected_defense,
        target_path=heat_png,
    )

    return {
        "outcomes_csv": str(outcomes_csv.resolve()),
        "summary_csv": str(summary_csv.resolve()),
        "summary_json": str(summary_json.resolve()),
        "stacked_bar_png": str(bar_png.resolve()),
        "heatmap_png": str(heat_png.resolve()),
    }
