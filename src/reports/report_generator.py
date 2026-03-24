"""
报告生成模块
生成最终的结构化『沉默的证词』报告
支持 Markdown、JSON、HTML 三种格式
"""

from __future__ import annotations

import json
from typing import List, Optional, Dict, Any
from datetime import datetime

from ..models.death_case import (
    DeathCaseDiscussion,
    ExplicitSignal,
    SilentSignal,
    ImplicitRisk,
    DeathCaseSilentReport,
    RiskLevel,
    SignalType,
    TransitionType,
)


def generate_silent_report(
    case_id: str,
    explicit_signals: List[ExplicitSignal],
    silent_signals: List[SilentSignal],
    implicit_risks: List[ImplicitRisk],
    discussion_text: Optional[str] = None,
) -> DeathCaseSilentReport:
    """
    整合显式信号、沉默信号、隐含风险，生成完整报告

    Args:
        case_id: 病例ID
        explicit_signals: 显式信号列表
        silent_signals: 沉默信号列表
        implicit_risks: 隐含风险列表
        discussion_text: 原始讨论文本（可选）

    Returns:
        死亡病例『沉默的证词』综合报告
    """
    # 构建总结
    summary_parts = []
    if explicit_signals:
        summary_parts.append(f"发现 {len(explicit_signals)} 条显式信号")
    if silent_signals:
        summary_parts.append(f"推断 {len(silent_signals)} 条沉默信号")
    if implicit_risks:
        high_risks = sum(1 for r in implicit_risks if r.risk_level == RiskLevel.HIGH)
        medium_risks = sum(1 for r in implicit_risks if r.risk_level == RiskLevel.MEDIUM)
        summary_parts.append(
            f"识别 {len(implicit_risks)} 项隐含风险"
            f"（其中 {high_risks} 项高风险、{medium_risks} 项中风险）"
        )
    summary = "；".join(summary_parts) + "。" if summary_parts else "未检测到明显信号。"

    report = DeathCaseSilentReport(
        case_id=case_id,
        report_date=datetime.now().strftime("%Y-%m-%d %H:%M"),
        explicit_signals=explicit_signals,
        silent_signals=silent_signals,
        implicit_risks=implicit_risks,
        summary=summary,
        total_explicit=len(explicit_signals),
        total_silent=len(silent_signals),
        total_risks=len(implicit_risks),
    )

    return report


def format_as_markdown(report: DeathCaseSilentReport) -> str:
    """
    将报告格式化为 Markdown

    Args:
        report: 死亡病例沉默信号报告

    Returns:
        Markdown 格式的报告字符串
    """
    lines = []

    # 标题
    lines.append("# 死亡病例『沉默的证词』分析报告\n")
    lines.append(f"**病例ID**: {report.case_id}")
    lines.append(f"**生成时间**: {report.report_date}\n")
    lines.append("---\n")

    # 执行摘要
    lines.append("## 执行摘要\n")
    lines.append(f"{report.summary}\n")

    # 统计概览
    lines.append("## 统计概览\n")
    lines.append(f"- 显式信号: {report.total_explicit} 条")
    lines.append(f"- 沉默信号: {report.total_silent} 条")
    lines.append(f"- 隐含风险: {report.total_risks} 项\n")

    # 风险等级分布
    if report.implicit_risks:
        high = sum(1 for r in report.implicit_risks if r.risk_level == RiskLevel.HIGH)
        medium = sum(1 for r in report.implicit_risks if r.risk_level == RiskLevel.MEDIUM)
        low = sum(1 for r in report.implicit_risks if r.risk_level == RiskLevel.LOW)
        lines.append(f"  - 高风险: {high} 项")
        lines.append(f"  - 中风险: {medium} 项")
        lines.append(f"  - 低风险: {low} 项\n")

    # 隐含风险（按风险等级排序）
    if report.implicit_risks:
        lines.append("---\n")
        lines.append("## 隐含风险详情\n")

        # 按风险等级分组
        sorted_risks = sorted(
            report.implicit_risks,
            key=lambda x: (
                0 if x.risk_level == RiskLevel.HIGH else
                1 if x.risk_level == RiskLevel.MEDIUM else 2
            )
        )

        for i, risk in enumerate(sorted_risks, 1):
            risk_emoji = "🔴" if risk.risk_level == RiskLevel.HIGH else "🟡" if risk.risk_level == RiskLevel.MEDIUM else "🟢"
            lines.append(f"### {i}. {risk_emoji} {risk.risk_level.value}级风险: {risk.description}\n")
            lines.append(f"- **风险类型**: {risk.risk_type.value}")
            lines.append(f"- **置信度**: {risk.confidence:.2f}")
            lines.append(f"- **改进建议**: {risk.suggestion}")
            if risk.evidence:
                lines.append(f"- **支持证据**:")
                for ev in risk.evidence:
                    lines.append(f"  - {ev}")
            lines.append("")

    # 沉默信号详情
    if report.silent_signals:
        lines.append("---\n")
        lines.append("## 沉默信号详情\n")

        # 按置信度排序
        sorted_signals = sorted(report.silent_signals, key=lambda x: x.confidence, reverse=True)

        for i, signal in enumerate(sorted_signals, 1):
            signal_type_desc = _get_signal_type_description(signal.signal_type)
            lines.append(f"### {i}. [{signal_type_desc}] {signal.content}\n")
            lines.append(f"- **隐含意义**: {signal.implication}")
            lines.append(f"- **置信度**: {signal.confidence:.2f}")
            lines.append(f"- **推断理由**: {signal.reasoning}")
            lines.append(f"- **上下文**: {signal.context}")
            if signal.transition_type:
                lines.append(f"- **语气转折类型**: {_get_transition_type_description(signal.transition_type)}")
            lines.append("")

    # 显式信号详情
    if report.explicit_signals:
        lines.append("---\n")
        lines.append("## 显式信号详情\n")

        # 按类型分组
        signals_by_type: Dict[str, List[ExplicitSignal]] = {}
        for signal in report.explicit_signals:
            type_name = signal.signal_type.value
            if type_name not in signals_by_type:
                signals_by_type[type_name] = []
            signals_by_type[type_name].append(signal)

        for type_name, signals in signals_by_type.items():
            lines.append(f"### {_get_signal_type_description(SignalType(type_name))} ({len(signals)} 条)\n")
            for j, signal in enumerate(signals, 1):
                lines.append(f"**{j}. {signal.content}**")
                lines.append(f"- 上下文: {signal.context}")
                lines.append(f"- 置信度: {signal.confidence:.2f}")
                if signal.time_point:
                    lines.append(f"- 时间节点: {signal.time_point}")
                lines.append("")

    lines.append("---\n")
    lines.append("*本报告由死亡病例沉默信号挖掘器自动生成*")

    return "\n".join(lines)


def format_as_json(report: DeathCaseSilentReport) -> str:
    """
    将报告格式化为 JSON

    Args:
        report: 死亡病例沉默信号报告

    Returns:
        JSON 格式的报告字符串
    """
    # 转换为字典
    report_dict = {
        "case_id": report.case_id,
        "report_date": report.report_date,
        "summary": report.summary,
        "statistics": {
            "total_explicit": report.total_explicit,
            "total_silent": report.total_silent,
            "total_risks": report.total_risks,
        },
        "implicit_risks": [
            {
                "risk_type": risk.risk_type.value,
                "description": risk.description,
                "evidence": risk.evidence,
                "confidence": round(risk.confidence, 3),
                "risk_level": risk.risk_level.value,
                "suggestion": risk.suggestion,
            }
            for risk in report.implicit_risks
        ],
        "silent_signals": [
            {
                "signal_type": signal.signal_type.value,
                "content": signal.content,
                "implication": signal.implication,
                "confidence": round(signal.confidence, 3),
                "reasoning": signal.reasoning,
                "context": signal.context,
                "transition_type": signal.transition_type.value if signal.transition_type else None,
            }
            for signal in report.silent_signals
        ],
        "explicit_signals": [
            {
                "signal_type": signal.signal_type.value,
                "content": signal.content,
                "context": signal.context,
                "confidence": round(signal.confidence, 3),
                "time_point": signal.time_point,
            }
            for signal in report.explicit_signals
        ],
    }

    return json.dumps(report_dict, ensure_ascii=False, indent=2)


def format_as_html(report: DeathCaseSilentReport) -> str:
    """
    将报告格式化为 HTML（带简单样式）

    Args:
        report: 死亡病例沉默信号报告

    Returns:
        HTML 格式的报告字符串
    """
    # 风险等级颜色
    risk_colors = {
        RiskLevel.HIGH: "#dc3545",
        RiskLevel.MEDIUM: "#ffc107",
        RiskLevel.LOW: "#28a745",
    }

    html_parts = []
    html_parts.append(f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>死亡病例『沉默的证词』分析报告 - {report.case_id}</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            line-height: 1.6;
            max-width: 900px;
            margin: 0 auto;
            padding: 20px;
            color: #333;
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #34495e;
            border-left: 4px solid #3498db;
            padding-left: 10px;
            margin-top: 30px;
        }}
        h3 {{
            color: #7f8c8d;
        }}
        .header-info {{
            background: #f8f9fa;
            padding: 15px;
            border-radius: 5px;
            margin-bottom: 20px;
        }}
        .summary-box {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 8px;
            margin-bottom: 20px;
        }}
        .stats {{
            display: flex;
            gap: 20px;
            margin-bottom: 20px;
        }}
        .stat-card {{
            flex: 1;
            background: #f8f9fa;
            padding: 15px;
            border-radius: 8px;
            text-align: center;
        }}
        .stat-number {{
            font-size: 2em;
            font-weight: bold;
            color: #3498db;
        }}
        .stat-label {{
            color: #7f8c8d;
        }}
        .risk-card {{
            background: #fff;
            border-left: 4px solid {risk_colors[RiskLevel.HIGH]};
            padding: 15px;
            margin: 10px 0;
            border-radius: 4px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .risk-high {{ border-left-color: #dc3545; }}
        .risk-medium {{ border-left-color: #ffc107; }}
        .risk-low {{ border-left-color: #28a745; }}
        .risk-badge {{
            display: inline-block;
            padding: 3px 8px;
            border-radius: 3px;
            color: white;
            font-size: 0.8em;
            margin-right: 10px;
        }}
        .badge-high {{ background: #dc3545; }}
        .badge-medium {{ background: #ffc107; color: #333; }}
        .badge-low {{ background: #28a745; }}
        .signal-card {{
            background: #fff;
            border: 1px solid #e0e0e0;
            padding: 15px;
            margin: 10px 0;
            border-radius: 4px;
        }}
        .evidence {{
            background: #f8f9fa;
            padding: 10px;
            border-radius: 4px;
            margin-top: 10px;
        }}
        .footer {{
            margin-top: 40px;
            padding-top: 20px;
            border-top: 1px solid #e0e0e0;
            text-align: center;
            color: #7f8c8d;
            font-size: 0.9em;
        }}
    </style>
</head>
<body>
    <h1>🩺 死亡病例『沉默的证词』分析报告</h1>

    <div class="header-info">
        <p><strong>病例ID:</strong> {report.case_id}</p>
        <p><strong>生成时间:</strong> {report.report_date}</p>
    </div>

    <div class="summary-box">
        <h2 style="color: white; border: none; margin-top: 0;">📋 执行摘要</h2>
        <p style="font-size: 1.1em;">{report.summary}</p>
    </div>

    <div class="stats">
        <div class="stat-card">
            <div class="stat-number">{report.total_explicit}</div>
            <div class="stat-label">显式信号</div>
        </div>
        <div class="stat-card">
            <div class="stat-number">{report.total_silent}</div>
            <div class="stat-label">沉默信号</div>
        </div>
        <div class="stat-card">
            <div class="stat-number">{report.total_risks}</div>
            <div class="stat-label">隐含风险</div>
        </div>
    </div>
""")

    # 隐含风险
    if report.implicit_risks:
        html_parts.append("    <h2>⚠️ 隐含风险详情</h2>\n")

        sorted_risks = sorted(
            report.implicit_risks,
            key=lambda x: (
                0 if x.risk_level == RiskLevel.HIGH else
                1 if x.risk_level == RiskLevel.MEDIUM else 2
            )
        )

        for risk in sorted_risks:
            color = risk_colors[risk.risk_level]
            badge_class = "badge-high" if risk.risk_level == RiskLevel.HIGH else "badge-medium" if risk.risk_level == RiskLevel.MEDIUM else "badge-low"
            risk_class = "risk-high" if risk.risk_level == RiskLevel.HIGH else "risk-medium" if risk.risk_level == RiskLevel.MEDIUM else "risk-low"

            html_parts.append(f"""
    <div class="risk-card {risk_class}">
        <span class="risk-badge {badge_class}">{risk.risk_level.value}</span>
        <strong>{risk.description}</strong>
        <p><strong>类型:</strong> {risk.risk_type.value} | <strong>置信度:</strong> {risk.confidence:.2f}</p>
        <p><strong>建议:</strong> {risk.suggestion}</p>
""")
            if risk.evidence:
                html_parts.append("""        <div class="evidence">
            <strong>支持证据:</strong>
            <ul>
""")
                for ev in risk.evidence:
                    html_parts.append(f"                <li>{ev}</li>\n")
                html_parts.append("""            </ul>
        </div>
""")
            html_parts.append("    </div>\n")

    # 沉默信号
    if report.silent_signals:
        html_parts.append("    <h2>🔍 沉默信号详情</h2>\n")

        sorted_signals = sorted(report.silent_signals, key=lambda x: x.confidence, reverse=True)

        for i, signal in enumerate(sorted_signals, 1):
            type_desc = _get_signal_type_description(signal.signal_type)
            html_parts.append(f"""
    <div class="signal-card">
        <h3>{i}. [{type_desc}]</h3>
        <p><strong>原始表述:</strong> {signal.content}</p>
        <p><strong>隐含意义:</strong> {signal.implication}</p>
        <p><strong>置信度:</strong> {signal.confidence:.2f}</p>
        <p><strong>推断理由:</strong> {signal.reasoning}</p>
        <p><strong>上下文:</strong> <em>{signal.context}</em></p>
""")
            if signal.transition_type:
                html_parts.append(f"        <p><strong>语气转折类型:</strong> {_get_transition_type_description(signal.transition_type)}</p>\n")
            html_parts.append("    </div>\n")

    # 显式信号
    if report.explicit_signals:
        html_parts.append("    <h2>📌 显式信号详情</h2>\n")

        signals_by_type: Dict[str, List[ExplicitSignal]] = {}
        for signal in report.explicit_signals:
            type_name = signal.signal_type.value
            if type_name not in signals_by_type:
                signals_by_type[type_name] = []
            signals_by_type[type_name].append(signal)

        for type_name, signals in signals_by_type.items():
            type_desc = _get_signal_type_description(SignalType(type_name))
            html_parts.append(f"    <h3>{type_desc} ({len(signals)} 条)</h3>\n")
            for signal in signals:
                html_parts.append(f"""
    <div class="signal-card">
        <p><strong>{signal.content}</strong></p>
        <p><strong>上下文:</strong> {signal.context}</p>
        <p><strong>置信度:</strong> {signal.confidence:.2f}</p>
""")
                if signal.time_point:
                    html_parts.append(f"        <p><strong>时间节点:</strong> {signal.time_point}</p>\n")
                html_parts.append("    </div>\n")

    html_parts.append("""
    <div class="footer">
        <p>本报告由死亡病例沉默信号挖掘器自动生成</p>
    </div>
</body>
</html>
""")

    return "".join(html_parts)


def generate_executive_summary(
    report: DeathCaseSilentReport,
    include_recommendations: bool = True
) -> str:
    """
    生成高管可读的执行摘要

    Args:
        report: 死亡病例沉默信号报告
        include_recommendations: 是否包含具体建议

    Returns:
        执行摘要字符串
    """
    lines = []

    # 总体评价
    lines.append("## 死亡病例讨论质量评估\n")

    if report.total_risks == 0:
        lines.append("✅ **讨论质量良好**：未发现明显的隐含风险信号。")
    elif report.total_risks <= 2:
        lines.append("⚠️ **讨论质量基本合格**：发现少量需要注意的风险点。")
    else:
        high_risks = sum(1 for r in report.implicit_risks if r.risk_level == RiskLevel.HIGH)
        if high_risks > 0:
            lines.append("🔴 **讨论质量需重点关注**：发现多项高风险信号，建议深入复盘。")
        else:
            lines.append("🟡 **讨论质量有待改进**：发现多项风险信号，建议加强质控。")

    lines.append("")

    # 关键发现
    lines.append("### 关键发现\n")

    if report.implicit_risks:
        # 按风险等级排序
        high = [r for r in report.implicit_risks if r.risk_level == RiskLevel.HIGH]
        medium = [r for r in report.implicit_risks if r.risk_level == RiskLevel.MEDIUM]

        if high:
            lines.append("**高风险信号（需立即关注）：**")
            for risk in high[:3]:  # 最多显示3个
                lines.append(f"- {risk.description}")
            lines.append("")

        if medium:
            lines.append("**中风险信号（建议跟进）：**")
            for risk in medium[:3]:
                lines.append(f"- {risk.description}")
            lines.append("")

    if report.silent_signals:
        regret_signals = [s for s in report.silent_signals if s.transition_type == TransitionType.REGRET]
        if regret_signals:
            lines.append(f"**遗憾型表述（{len(regret_signals)}条）**：讨论中包含多处「本应/本来应该」类表述，提示可能存在决策疏漏。")
            lines.append("")

    if report.explicit_signals:
        decision_signals = [s for s in report.explicit_signals if s.signal_type == SignalType.DECISION]
        if decision_signals:
            lines.append(f"**治疗决策（{len(decision_signals)}项）**：记录了 {len(decision_signals)} 项治疗决策，可结合沉默信号进一步分析。")
            lines.append("")

    # 统计指标
    lines.append("### 统计指标\n")
    lines.append(f"| 指标 | 数值 |")
    lines.append("|------|------|")
    lines.append(f"| 显式信号 | {report.total_explicit} |")
    lines.append(f"| 沉默信号 | {report.total_silent} |")
    lines.append(f"| 隐含风险 | {report.total_risks} |")
    if report.implicit_risks:
        high = sum(1 for r in report.implicit_risks if r.risk_level == RiskLevel.HIGH)
        medium = sum(1 for r in report.implicit_risks if r.risk_level == RiskLevel.MEDIUM)
        lines.append(f"| 高风险 | {high} |")
        lines.append(f"| 中风险 | {medium} |")
    lines.append("")

    # 改进建议
    if include_recommendations and report.implicit_risks:
        lines.append("### 改进建议\n")

        # 按风险类型分组建议
        risks_by_type: Dict[str, List[ImplicitRisk]] = {}
        for risk in report.implicit_risks:
            type_name = risk.risk_type.value
            if type_name not in risks_by_type:
                risks_by_type[type_name] = []
            risks_by_type[type_name].append(risk)

        for type_name, risks in risks_by_type.items():
            type_label = _get_risk_type_description(type_name)
            suggestions = [r.suggestion for r in risks if r.suggestion]
            if suggestions:
                unique_suggestions = list(dict.fromkeys(suggestions))  # 去重保持顺序
                lines.append(f"**{type_label}方面**：")
                for sug in unique_suggestions[:2]:  # 每类最多2条
                    lines.append(f"- {sug}")
                lines.append("")

    lines.append("---\n")
    lines.append(f"*本摘要基于 {report.report_date} 的分析报告生成*")

    return "\n".join(lines)


def _get_signal_type_description(signal_type: SignalType) -> str:
    """获取信号类型的中文描述"""
    descriptions = {
        SignalType.DECISION: "治疗决策",
        SignalType.TREATMENT: "治疗选择",
        SignalType.TIME_POINT: "时间节点",
        SignalType.COMPLICATION: "并发症",
        SignalType.OUTCOME: "患者结局",
        SignalType.TONE_TRANSITION: "语气转折",
        SignalType.NEGATION: "否定语境",
        SignalType.GAP: "空白环节",
    }
    return descriptions.get(signal_type, signal_type.value)


def _get_transition_type_description(transition_type: TransitionType) -> str:
    """获取语气转折类型的中文描述"""
    descriptions = {
        TransitionType.REGRET: "遗憾型（本来应该...）",
        TransitionType.EVASION: "回避型（没有正面讨论...）",
        TransitionType.CONTRADICTION: "矛盾型（说了...但又...）",
        TransitionType.DOWNTONE: "淡化型（虽然...但问题不大）",
    }
    return descriptions.get(transition_type, transition_type.value)


def _get_risk_type_description(risk_type: str) -> str:
    """获取风险类型的中文描述"""
    descriptions = {
        "DIAGNOSTIC": "诊断",
        "TREATMENT": "治疗",
        "COMMUNICATION": "沟通",
        "PROCESS": "流程",
    }
    return descriptions.get(risk_type, risk_type)


class ReportGenerator:
    """报告生成器类，提供统一的报告生成接口"""

    def __init__(self, output_format: str = "markdown"):
        """
        初始化报告生成器

        Args:
            output_format: 输出格式 ("markdown", "json", "html")
        """
        self.output_format = output_format

    def generate(
        self,
        case_id: str,
        explicit_signals: List[ExplicitSignal],
        silent_signals: List[SilentSignal],
        implicit_risks: List[ImplicitRisk],
        discussion_text: Optional[str] = None,
    ) -> str:
        """
        生成报告

        Args:
            case_id: 病例ID
            explicit_signals: 显式信号列表
            silent_signals: 沉默信号列表
            implicit_risks: 隐含风险列表
            discussion_text: 原始讨论文本

        Returns:
            格式化后的报告字符串
        """
        report = generate_silent_report(
            case_id=case_id,
            explicit_signals=explicit_signals,
            silent_signals=silent_signals,
            implicit_risks=implicit_risks,
            discussion_text=discussion_text,
        )

        if self.output_format == "json":
            return format_as_json(report)
        elif self.output_format == "html":
            return format_as_html(report)
        else:
            return format_as_markdown(report)

    def generate_with_summary(
        self,
        case_id: str,
        explicit_signals: List[ExplicitSignal],
        silent_signals: List[SilentSignal],
        implicit_risks: List[ImplicitRisk],
        discussion_text: Optional[str] = None,
    ) -> tuple:
        """
        生成报告和执行摘要

        Args:
            case_id: 病例ID
            explicit_signals: 显式信号列表
            silent_signals: 沉默信号列表
            implicit_risks: 隐含风险列表
            discussion_text: 原始讨论文本

        Returns:
            (报告字符串, 执行摘要字符串)
        """
        report = generate_silent_report(
            case_id=case_id,
            explicit_signals=explicit_signals,
            silent_signals=silent_signals,
            implicit_risks=implicit_risks,
            discussion_text=discussion_text,
        )

        report_str = self.generate(case_id, explicit_signals, silent_signals, implicit_risks, discussion_text)
        summary = generate_executive_summary(report)

        return report_str, summary