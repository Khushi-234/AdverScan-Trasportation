"""
Formatting utilities for AdverScan telemetry and reports.
"""

from typing import Any


def format_duration_seconds(
    seconds: Any,
    precision: int = 2,
    signed: bool = False,
) -> str:
    """
    Format a duration in seconds, converting values >= 60s into minutes + seconds.

    Examples:
        375.05 (precision=2) -> '6m 15.05s'
        60.0   (precision=2) -> '1m 0.00s'
        1.855  (precision=3) -> '1.855s'
    """
    if seconds is None:
        return "N/A"
    try:
        val = float(seconds)
    except (TypeError, ValueError):
        return "N/A"

    if signed:
        sign = "-" if val < 0 else "+"
    else:
        sign = "-" if val < 0 else ""

    abs_val = abs(val)
    if abs_val >= 60.0:
        mins = int(abs_val // 60)
        rem_s = abs_val - (mins * 60.0)
        return f"{sign}{mins}m {rem_s:.{precision}f}s"
    return f"{sign}{abs_val:.{precision}f}s"

