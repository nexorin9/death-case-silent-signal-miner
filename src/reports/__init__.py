"""
报告生成模块
生成最终的结构化『沉默的证词』报告
"""

from .report_generator import (
    generate_silent_report,
    format_as_markdown,
    format_as_json,
    format_as_html,
    generate_executive_summary,
    ReportGenerator,
)

__all__ = [
    "generate_silent_report",
    "format_as_markdown",
    "format_as_json",
    "format_as_html",
    "generate_executive_summary",
    "ReportGenerator",
]