"""
沉默信号检测精度评估模块

将检测结果与 ground_truth.json 进行对比，计算精确率、召回率、F1分数，
分析误报和漏报的来源，生成检测精度报告。
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Set, Optional
from collections import defaultdict

from src.analyzer import DeathCaseAnalyzer
from src.models.death_case import SilentSignal, SignalType


# 相似度匹配阈值
CONTENT_SIMILARITY_THRESHOLD = 0.6  # 内容相似度阈值
SIGNAL_TYPE_MATCH_BONUS = 0.3  # 信号类型匹配加分


@dataclass
class SignalMatch:
    """信号匹配结果"""
    detected_signal: SilentSignal
    matched_ground_truth: Optional[Dict]  # 匹配的ground truth条目
    is_matched: bool
    match_type: str  # "exact", "similar", "type_only", "none"
    similarity_score: float


@dataclass
class CaseEvaluationResult:
    """单个病例的评估结果"""
    case_id: str
    case_type: str
    # 原始计数
    total_detected: int
    total_ground_truth: int
    # 匹配计数
    true_positives: int
    false_positives: int
    false_negatives: int
    # 详细匹配信息
    matched_signals: List[SignalMatch]
    unmatched_detected: List[SignalMatch]  # FP
    unmatched_ground_truth: List[Dict]  # FN
    # 信号类型统计
    detected_by_type: Dict[str, int]
    ground_truth_by_type: Dict[str, int]
    matched_by_type: Dict[str, int]
    # 精度指标
    precision: float
    recall: float
    f1_score: float


@dataclass
class EvaluationReport:
    """整体评估报告"""
    total_cases: int
    overall_precision: float
    overall_recall: float
    overall_f1: float
    case_results: List[CaseEvaluationResult]
    # 误报分析
    false_positive_sources: Dict[str, List[str]]  # 类型 -> 误报内容列表
    false_negative_sources: Dict[str, List[str]]  # 类型 -> 漏报内容列表
    # 信号类型精度统计
    precision_by_type: Dict[str, float]
    recall_by_type: Dict[str, float]
    f1_by_type: Dict[str, float]
    # 误报模式分析
    common_fp_patterns: List[str]  # 常见误报模式
    common_fn_patterns: List[str]  # 常见漏报模式


def load_ground_truth(ground_truth_path: str) -> Dict:
    """加载ground truth数据"""
    with open(ground_truth_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_case_text(case_id: str, data_dir: str) -> str:
    """加载病例文本"""
    file_path = os.path.join(data_dir, f"{case_id}.txt")
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()


def calculate_content_similarity(text1: str, text2: str) -> float:
    """
    计算两个文本内容的相似度

    Args:
        text1: 检测到的信号内容
        text2: ground truth内容

    Returns:
        相似度分数 (0-1)
    """
    if not text1 or not text2:
        return 0.0

    # 预处理：去除空白、标点，统一小写
    def normalize(t):
        t = re.sub(r'[\s，。！？、；：""''（）【】《》]', '', t)
        return t.lower()

    norm1 = normalize(text1)
    norm2 = normalize(text2)

    # 完全匹配
    if norm1 == norm2:
        return 1.0

    # 计算字符集重叠度
    set1 = set(norm1)
    set2 = set(norm2)

    if not set1 or not set2:
        return 0.0

    # Jaccard相似度
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    jaccard = intersection / union if union > 0 else 0.0

    # 关键词匹配检测
    # 提取关键医疗词汇
    medical_keywords = [
        "手术", "治疗", "诊断", "检查", "会诊", "用药", "抗感染",
        "胰岛素", "血糖", "压疮", "翻身", "心肺复苏", "气管插管",
        "知情同意", "家属", "流程", "延误", "没有", "本应", "应该",
        "没有及时", "没有立即", "本应该", "其实", "虽然", "但是"
    ]

    keyword_match = 0
    total_keywords = 0

    for kw in medical_keywords:
        if kw in norm1:
            total_keywords += 1
            if kw in norm2:
                keyword_match += 1

    keyword_score = keyword_match / total_keywords if total_keywords > 0 else 0.0

    # 综合得分：Jaccard权重0.4，关键词匹配权重0.6
    combined_score = jaccard * 0.4 + keyword_score * 0.6

    return min(1.0, combined_score)


def match_signals(
    detected_signals: List[SilentSignal],
    ground_truth_signals: List[Dict],
    text: str
) -> Tuple[List[SignalMatch], List[SignalMatch], List[Dict]]:
    """
    将检测到的信号与ground truth进行匹配

    Args:
        detected_signals: 检测到的信号列表
        ground_truth_signals: ground truth信号列表
        text: 原始文本（用于上下文匹配）

    Returns:
        (matched_signals, unmatched_detected_signals, unmatched_ground_truth_signals)
    """
    matched_signals = []
    unmatched_detected = []
    unmatched_ground_truth = list(ground_truth_signals)

    # 用于标记已匹配的ground truth索引
    matched_gt_indices: Set[int] = set()

    for detected in detected_signals:
        best_match_idx = -1
        best_match_score = 0.0
        best_match_type = "none"

        for idx, gt in enumerate(ground_truth_signals):
            if idx in matched_gt_indices:
                continue

            # 计算信号类型匹配度
            type_match = 1.0 if detected.signal_type.value == gt.get("signal_type", "") else 0.0

            # 计算内容相似度
            content_sim = calculate_content_similarity(detected.content, gt.get("content", ""))

            # 综合得分：类型匹配加权 + 内容相似度
            if type_match > 0:
                # 类型匹配时，类型占30%，内容占70%
                combined_score = type_match * SIGNAL_TYPE_MATCH_BONUS + content_sim * (1 - SIGNAL_TYPE_MATCH_BONUS)
            else:
                combined_score = content_sim

            # 进一步检查上下文相似度（如果内容相似度较高但不完全匹配）
            if combined_score >= CONTENT_SIMILARITY_THRESHOLD and content_sim < 1.0:
                # 检查上下文是否相似
                detected_context = getattr(detected, 'context', '') or ""
                gt_context = gt.get("context", "")
                context_sim = calculate_content_similarity(detected_context, gt_context)
                # 如果上下文也很相似，提升得分
                if context_sim > 0.5:
                    combined_score = min(1.0, combined_score + 0.1)

            if combined_score > best_match_score and combined_score >= CONTENT_SIMILARITY_THRESHOLD:
                best_match_score = combined_score
                best_match_idx = idx

                if content_sim >= 0.95:
                    best_match_type = "exact"
                elif content_sim >= CONTENT_SIMILARITY_THRESHOLD:
                    best_match_type = "similar"
                elif type_match > 0:
                    best_match_type = "type_only"
                else:
                    best_match_type = "none"

        if best_match_idx >= 0:
            matched_gt_indices.add(best_match_idx)
            signal_match = SignalMatch(
                detected_signal=detected,
                matched_ground_truth=ground_truth_signals[best_match_idx],
                is_matched=True,
                match_type=best_match_type,
                similarity_score=best_match_score
            )
            matched_signals.append(signal_match)
            # 从unmatched_ground_truth中移除
            unmatched_ground_truth = [
                gt for i, gt in enumerate(unmatched_ground_truth)
                if i != best_match_idx or i in [j for j in range(len(unmatched_ground_truth)) if j not in matched_gt_indices]
            ]
        else:
            unmatched_detected.append(SignalMatch(
                detected_signal=detected,
                matched_ground_truth=None,
                is_matched=False,
                match_type="none",
                similarity_score=0.0
            ))

    return matched_signals, unmatched_detected, list(ground_truth_signals[i] for i in range(len(ground_truth_signals)) if i not in matched_gt_indices)


def evaluate_case(
    case_id: str,
    case_data: Dict,
    analyzer: DeathCaseAnalyzer,
    data_dir: str
) -> CaseEvaluationResult:
    """
    评估单个病例的检测精度

    Args:
        case_id: 病例ID
        case_data: ground truth中该病例的数据
        analyzer: 分析器实例
        data_dir: 样本数据目录

    Returns:
        病例评估结果
    """
    # 加载病例文本
    text = load_case_text(case_id, data_dir)

    # 运行分析
    report = analyzer.analyze(
        input_data=text,
        case_id=case_id,
        return_report_object=True
    )

    detected_signals = report.silent_signals
    ground_truth_signals = case_data.get("silent_signals", [])

    # 信号类型统计
    detected_by_type = defaultdict(int)
    for s in detected_signals:
        detected_by_type[s.signal_type.value] += 1

    ground_truth_by_type = defaultdict(int)
    for gt in ground_truth_signals:
        ground_truth_by_type[gt.get("signal_type", "")] += 1

    # 匹配信号
    matched_signals, unmatched_detected, unmatched_ground_truth = match_signals(
        detected_signals, ground_truth_signals, text
    )

    matched_by_type = defaultdict(int)
    for m in matched_signals:
        matched_by_type[m.detected_signal.signal_type.value] += 1

    # 计算精度指标
    total_detected = len(detected_signals)
    total_ground_truth = len(ground_truth_signals)
    true_positives = len(matched_signals)
    false_positives = len(unmatched_detected)
    false_negatives = len(unmatched_ground_truth)

    precision = true_positives / total_detected if total_detected > 0 else 0.0
    recall = true_positives / total_ground_truth if total_ground_truth > 0 else 0.0
    f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return CaseEvaluationResult(
        case_id=case_id,
        case_type=case_data.get("case_type", ""),
        total_detected=total_detected,
        total_ground_truth=total_ground_truth,
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        matched_signals=matched_signals,
        unmatched_detected=unmatched_detected,
        unmatched_ground_truth=unmatched_ground_truth,
        detected_by_type=dict(detected_by_type),
        ground_truth_by_type=dict(ground_truth_by_type),
        matched_by_type=dict(matched_by_type),
        precision=precision,
        recall=recall,
        f1_score=f1_score
    )


def analyze_false_positives(
    case_results: List[CaseEvaluationResult]
) -> Dict[str, List[str]]:
    """
    分析误报来源

    Args:
        case_results: 所有病例的评估结果

    Returns:
        按信号类型分类的误报内容列表
    """
    fp_by_type: Dict[str, List[str]] = defaultdict(list)

    for case_result in case_results:
        for unmatched in case_result.unmatched_detected:
            signal = unmatched.detected_signal
            signal_type = signal.signal_type.value
            content = signal.content
            context = getattr(signal, 'context', '') or ""

            fp_entry = f"[{case_result.case_id}] {content}"
            if context and context != content:
                fp_entry += f" (上下文: {context[:50]}...)"
            fp_entry += f" [置信度: {signal.confidence:.2f}]"

            fp_by_type[signal_type].append(fp_entry)

    return dict(fp_by_type)


def analyze_false_negatives(
    case_results: List[CaseEvaluationResult]
) -> Dict[str, List[str]]:
    """
    分析漏报来源

    Args:
        case_results: 所有病例的评估结果

    Returns:
        按信号类型分类的漏报内容列表
    """
    fn_by_type: Dict[str, List[str]] = defaultdict(list)

    for case_result in case_results:
        for unmatched in case_result.unmatched_ground_truth:
            signal_type = unmatched.get("signal_type", "")
            content = unmatched.get("content", "")
            implication = unmatched.get("implication", "")

            fn_entry = f"[{case_result.case_id}] {content}"
            if implication:
                fn_entry += f" → {implication}"

            fn_by_type[signal_type].append(fn_entry)

    return dict(fn_by_type)


def identify_fp_fn_patterns(
    fp_by_type: Dict[str, List[str]],
    fn_by_type: Dict[str, List[str]]
) -> Tuple[List[str], List[str]]:
    """
    识别常见的误报和漏报模式

    Args:
        fp_by_type: 按类型分类的误报
        fn_by_type: 按类型分类的漏报

    Returns:
        (常见误报模式列表, 常见漏报模式列表)
    """
    common_fp_patterns = []
    common_fn_patterns = []

    # 分析误报模式
    for signal_type, fps in fp_by_type.items():
        if len(fps) >= 2:
            common_fp_patterns.append(
                f"{signal_type}类型误报{len(fps)}次，可能需要调整该类型的检测规则"
            )

    # 分析漏报模式
    for signal_type, fns in fn_by_type.items():
        if len(fns) >= 2:
            common_fn_patterns.append(
                f"{signal_type}类型漏报{len(fns)}次，可能需要增强该类型的检测能力"
            )

    return common_fp_patterns, common_fn_patterns


def calculate_overall_metrics(
    case_results: List[CaseEvaluationResult]
) -> Tuple[float, float, float]:
    """计算整体精度指标"""
    total_tp = sum(r.true_positives for r in case_results)
    total_fp = sum(r.false_positives for r in case_results)
    total_fn = sum(r.false_negatives for r in case_results)

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return precision, recall, f1


def calculate_metrics_by_type(
    case_results: List[CaseEvaluationResult]
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    """计算各信号类型的精度指标"""
    type_tp: Dict[str, int] = defaultdict(int)
    type_fp: Dict[str, int] = defaultdict(int)
    type_fn: Dict[str, int] = defaultdict(int)

    for case_result in case_results:
        # 统计TP（按类型）
        for signal_type, count in case_result.matched_by_type.items():
            type_tp[signal_type] += count

        # 统计FP（按检测到的类型）
        for unmatched in case_result.unmatched_detected:
            signal_type = unmatched.detected_signal.signal_type.value
            type_fp[signal_type] += 1

        # 统计FN（按ground truth类型）
        for gt in case_result.unmatched_ground_truth:
            signal_type = gt.get("signal_type", "")
            type_fn[signal_type] += 1

    precision_by_type = {}
    recall_by_type = {}
    f1_by_type = {}

    all_types = set(type_tp.keys()) | set(type_fp.keys()) | set(type_fn.keys())

    for signal_type in all_types:
        tp = type_tp.get(signal_type, 0)
        fp = type_fp.get(signal_type, 0)
        fn = type_fn.get(signal_type, 0)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        precision_by_type[signal_type] = precision
        recall_by_type[signal_type] = recall
        f1_by_type[signal_type] = f1

    return precision_by_type, recall_by_type, f1_by_type


def generate_evaluation_report(
    ground_truth_path: str,
    data_dir: str,
    output_path: Optional[str] = None
) -> EvaluationReport:
    """
    生成完整的评估报告

    Args:
        ground_truth_path: ground_truth.json文件路径
        data_dir: 样本数据目录
        output_path: 可选的输出文件路径

    Returns:
        评估报告对象
    """
    # 加载ground truth
    ground_truth = load_ground_truth(ground_truth_path)
    cases = ground_truth.get("cases", [])

    # 创建分析器
    analyzer = DeathCaseAnalyzer(use_llm=False)  # 使用规则引擎以确保可复现性

    # 评估每个病例
    case_results = []
    for case_data in cases:
        case_id = case_data.get("case_id", "")
        try:
            result = evaluate_case(case_id, case_data, analyzer, data_dir)
            case_results.append(result)
        except Exception as e:
            print(f"警告：评估病例 {case_id} 时出错: {e}")

    # 计算整体指标
    overall_precision, overall_recall, overall_f1 = calculate_overall_metrics(case_results)

    # 分析误报和漏报
    fp_by_type = analyze_false_positives(case_results)
    fn_by_type = analyze_false_negatives(case_results)

    # 识别常见模式
    common_fp_patterns, common_fn_patterns = identify_fp_fn_patterns(fp_by_type, fn_by_type)

    # 计算各类型指标
    precision_by_type, recall_by_type, f1_by_type = calculate_metrics_by_type(case_results)

    report = EvaluationReport(
        total_cases=len(case_results),
        overall_precision=overall_precision,
        overall_recall=overall_recall,
        overall_f1=overall_f1,
        case_results=case_results,
        false_positive_sources=fp_by_type,
        false_negative_sources=fn_by_type,
        precision_by_type=precision_by_type,
        recall_by_type=recall_by_type,
        f1_by_type=f1_by_type,
        common_fp_patterns=common_fp_patterns,
        common_fn_patterns=common_fn_patterns
    )

    # 如果指定了输出路径，生成报告文件
    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(format_report_as_text(report))

    return report


def format_report_as_text(report: EvaluationReport) -> str:
    """将评估报告格式化为文本"""
    lines = []

    lines.append("=" * 80)
    lines.append("沉默信号检测精度评估报告")
    lines.append("=" * 80)
    lines.append("")

    # 整体指标
    lines.append("## 整体检测精度")
    lines.append("-" * 40)
    lines.append(f"评估病例数: {report.total_cases}")
    lines.append(f"精确率 (Precision): {report.overall_precision:.2%}")
    lines.append(f"召回率 (Recall): {report.overall_recall:.2%}")
    lines.append(f"F1分数 (F1-Score): {report.overall_f1:.2%}")
    lines.append("")

    # 各类型指标
    lines.append("## 各信号类型检测精度")
    lines.append("-" * 40)
    lines.append(f"{'类型':<20} {'精确率':<10} {'召回率':<10} {'F1':<10}")
    for signal_type in sorted(report.precision_by_type.keys()):
        p = report.precision_by_type[signal_type]
        r = report.recall_by_type[signal_type]
        f = report.f1_by_type[signal_type]
        lines.append(f"{signal_type:<20} {p:>8.2%} {r:>8.2%} {f:>8.2%}")
    lines.append("")

    # 各病例详细结果
    lines.append("## 各病例详细结果")
    lines.append("-" * 40)
    for case_result in report.case_results:
        lines.append(f"\n病例: {case_result.case_id} ({case_result.case_type})")
        lines.append(f"  检测到: {case_result.total_detected} | 实际: {case_result.total_ground_truth}")
        lines.append(f"  匹配: {case_result.true_positives} | 误报: {case_result.false_positives} | 漏报: {case_result.false_negatives}")
        lines.append(f"  精确率: {case_result.precision:.2%} | 召回率: {case_result.recall:.2%} | F1: {case_result.f1_score:.2%}")
    lines.append("")

    # 误报分析
    lines.append("## 误报来源分析")
    lines.append("-" * 40)
    if report.false_positive_sources:
        for signal_type, fps in report.false_positive_sources.items():
            lines.append(f"\n{signal_type} 类型误报 ({len(fps)}条):")
            for fp in fps[:5]:  # 最多显示5条
                lines.append(f"  - {fp}")
            if len(fps) > 5:
                lines.append(f"  ... 还有 {len(fps) - 5} 条")
    else:
        lines.append("未发现明显误报")
    lines.append("")

    # 漏报分析
    lines.append("## 漏报来源分析")
    lines.append("-" * 40)
    if report.false_negative_sources:
        for signal_type, fns in report.false_negative_sources.items():
            lines.append(f"\n{signal_type} 类型漏报 ({len(fns)}条):")
            for fn in fns[:5]:  # 最多显示5条
                lines.append(f"  - {fn}")
            if len(fns) > 5:
                lines.append(f"  ... 还有 {len(fns) - 5} 条")
    else:
        lines.append("未发现明显漏报")
    lines.append("")

    # 常见模式
    if report.common_fp_patterns:
        lines.append("## 常见误报模式")
        lines.append("-" * 40)
        for pattern in report.common_fp_patterns:
            lines.append(f"  - {pattern}")
        lines.append("")

    if report.common_fn_patterns:
        lines.append("## 常见漏报模式")
        lines.append("-" * 40)
        for pattern in report.common_fn_patterns:
            lines.append(f"  - {pattern}")
        lines.append("")

    # 改进建议
    lines.append("## 改进建议")
    lines.append("-" * 40)

    # 基于精度分析给出建议
    low_precision_types = [t for t, p in report.precision_by_type.items() if p < 0.5]
    low_recall_types = [t for t, r in report.recall_by_type.items() if r < 0.5]

    if low_precision_types:
        lines.append(f"精确率偏低的类型: {', '.join(low_precision_types)}")
        lines.append("  建议: 这些类型的检测规则可能过于宽松，需要增加更严格的匹配条件")
        lines.append("")

    if low_recall_types:
        lines.append(f"召回率偏低的类型: {', '.join(low_recall_types)}")
        lines.append("  建议: 这些类型的检测规则可能过于严格，需要扩展关键词库或降低阈值")
        lines.append("")

    lines.append("=" * 80)
    lines.append("报告生成完成")
    lines.append("=" * 80)

    return "\n".join(lines)


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="沉默信号检测精度评估")
    parser.add_argument(
        "--ground-truth",
        default="data/ground_truth.json",
        help="ground_truth.json文件路径"
    )
    parser.add_argument(
        "--data-dir",
        default="data/sample_cases",
        help="样本数据目录"
    )
    parser.add_argument(
        "--output",
        "-o",
        help="输出报告文件路径"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="以JSON格式输出详细结果"
    )

    args = parser.parse_args()

    # 获取项目根目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = script_dir

    ground_truth_path = os.path.join(project_root, args.ground_truth)
    data_dir = os.path.join(project_root, args.data_dir)
    output_path = os.path.join(project_root, args.output) if args.output else None

    # 检查文件是否存在
    if not os.path.exists(ground_truth_path):
        print(f"错误: ground_truth.json 不存在: {ground_truth_path}")
        return

    if not os.path.exists(data_dir):
        print(f"错误: 样本数据目录不存在: {data_dir}")
        return

    print("开始评估沉默信号检测精度...")
    print(f"ground_truth: {ground_truth_path}")
    print(f"data_dir: {data_dir}")
    print()

    # 生成评估报告
    report = generate_evaluation_report(
        ground_truth_path=ground_truth_path,
        data_dir=data_dir,
        output_path=output_path
    )

    # 输出报告
    if args.json:
        # JSON格式输出
        result = {
            "total_cases": report.total_cases,
            "overall_precision": report.overall_precision,
            "overall_recall": report.overall_recall,
            "overall_f1": report.overall_f1,
            "precision_by_type": report.precision_by_type,
            "recall_by_type": report.recall_by_type,
            "f1_by_type": report.f1_by_type,
            "case_results": [
                {
                    "case_id": r.case_id,
                    "case_type": r.case_type,
                    "total_detected": r.total_detected,
                    "total_ground_truth": r.total_ground_truth,
                    "true_positives": r.true_positives,
                    "false_positives": r.false_positives,
                    "false_negatives": r.false_negatives,
                    "precision": r.precision,
                    "recall": r.recall,
                    "f1_score": r.f1_score
                }
                for r in report.case_results
            ]
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        # 文本格式输出
        report_text = format_report_as_text(report)
        print(report_text)

    if output_path:
        print(f"\n报告已保存到: {output_path}")


if __name__ == "__main__":
    main()