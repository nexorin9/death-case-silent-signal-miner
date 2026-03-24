"""
沉默信号综合检测器
整合语气转折、否定语境、空白环节三个检测器，生成综合沉默信号报告
"""

from __future__ import annotations

import re
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass, field

from ..models.death_case import (
    SignalType,
    TransitionType,
    SilentSignal,
)
from ..preprocessors.text_cleaner import fast_extract_sentence

# 预编译正则：用于句子归一化
_RE_NORMALIZE_SENTENCE = re.compile(r'[\s，。！？、；：""''（）【】《》]')


@dataclass
class SignalSource:
    """信号来源信息"""
    detector_type: str  # "tone_transition", "negation", "gap"
    position: int
    sentence: str
    confidence: float


@dataclass
class DeduplicatedSignal:
    """去重后的沉默信号"""
    signal: SilentSignal
    sources: List[SignalSource]
    detection_methods: List[str]  # 记录被哪些检测方法同时检测到


@dataclass
class RankedSignal:
    """排序后的沉默信号"""
    signal: SilentSignal
    importance_score: float
    source_count: int  # 被几种检测方法同时检测到


@dataclass
class SilentSignalReport:
    """沉默信号综合报告"""
    total_signals: int
    signals_by_type: Dict[str, int]
    signals_by_confidence: Dict[str, List[SilentSignal]]  # high/medium/low
    ranked_signals: List[RankedSignal]
    summary: str


class SilentSignalDetector:
    """沉默信号综合检测器"""

    def __init__(
        self,
        tone_detector=None,
        negation_detector=None,
        gap_detector=None,
        confidence_threshold: float = 0.5
    ):
        """
        初始化沉默信号综合检测器

        Args:
            tone_detector: 语气转折检测器实例
            negation_detector: 否定语境检测器实例
            gap_detector: 空白环节检测器实例
            confidence_threshold: 置信度阈值，低于此值的信号将被过滤
        """
        # 延迟导入避免循环依赖
        from .tone_transition_detector import ToneTransitionDetector
        from .negation_detector import NegationDetector
        from .gap_detector import GapDetector

        self.tone_detector = tone_detector or ToneTransitionDetector()
        self.negation_detector = negation_detector or NegationDetector()
        self.gap_detector = gap_detector or GapDetector()
        self.confidence_threshold = confidence_threshold

    def detect_all_signals(self, text: str) -> List[SilentSignal]:
        """
        运行三种检测器，整合所有沉默信号

        Args:
            text: 死亡病例讨论文本

        Returns:
            沉默信号列表
        """
        all_signals = []

        # 语气转折检测
        tone_signals = self.tone_detector.detect_all(text)
        for signal in tone_signals:
            signal._source = "tone_transition"  # 标记来源
        all_signals.extend(tone_signals)

        # 否定语境检测
        negation_signals = self.negation_detector.detect_all(text)
        for signal in negation_signals:
            signal._source = "negation"
        all_signals.extend(negation_signals)

        # 空白环节检测
        gap_signals = self.gap_detector.detect_all(text)
        for signal in gap_signals:
            signal._source = "gap"
        all_signals.extend(gap_signals)

        # 过滤低置信度信号
        filtered_signals = [
            s for s in all_signals
            if s.confidence >= self.confidence_threshold
        ]

        return filtered_signals

    def _extract_sentence(self, text: str, position: int) -> str:
        """提取包含position位置的完整句子（使用预编译正则优化）"""
        return fast_extract_sentence(text, position)

    def _get_signal_position(self, signal: SilentSignal, text: str) -> int:
        """获取信号在文本中的位置"""
        if signal.context:
            # 在上下文中查找关键词位置
            match = re.search(re.escape(signal.content), text)
            if match:
                return match.start()
        return 0

    def deduplicate_signals(self, signals: List[SilentSignal], text: str) -> List[DeduplicatedSignal]:
        """
        去除重复信号（同一句话被多种方法检测到）

        Args:
            signals: 信号列表
            text: 原始文本

        Returns:
            去重后的信号列表
        """
        if not signals:
            return []

        # 按句子位置和内容相似度分组
        signal_groups: Dict[Tuple[int, str], List[Tuple[SilentSignal, SignalSource]]] = {}

        for signal in signals:
            # 获取信号位置
            position = self._get_signal_position(signal, text)
            sentence = self._extract_sentence(text, position)

            # 归一化句子用于比较（去除空白和中文标点，使用预编译正则）
            normalized = _RE_NORMALIZE_SENTENCE.sub('', sentence)

            # 使用位置区间作为key（±50字符范围）
            position_key = (position // 100 * 100, normalized)

            source = SignalSource(
                detector_type=getattr(signal, '_source', 'unknown'),
                position=position,
                sentence=sentence,
                confidence=signal.confidence
            )

            if position_key not in signal_groups:
                signal_groups[position_key] = []

            signal_groups[position_key].append((signal, source))

        # 合并同组信号
        deduplicated = []
        for key, group in signal_groups.items():
            if not group:
                continue

            # 取置信度最高的信号作为主信号
            main_signal, main_source = max(group, key=lambda x: x[0].confidence)

            # 收集所有来源
            sources = [src for _, src in group]
            detection_methods = list(set(src.detector_type for src in sources))

            # 如果有多个检测方法同时检测到，提升置信度
            if len(detection_methods) > 1:
                # 创建新的信号对象，避免修改原信号
                from copy import copy
                enhanced_signal = copy(main_signal)
                # 多方法验证，置信度提升（最多提升0.1）
                confidence_boost = min(0.1, (len(detection_methods) - 1) * 0.03)
                enhanced_signal.confidence = min(0.95, enhanced_signal.confidence + confidence_boost)
                enhanced_signal._sources = sources
                enhanced_signal._detection_methods = detection_methods
                deduplicated.append(DeduplicatedSignal(
                    signal=enhanced_signal,
                    sources=sources,
                    detection_methods=detection_methods
                ))
            else:
                main_signal._sources = sources
                main_signal._detection_methods = detection_methods
                deduplicated.append(DeduplicatedSignal(
                    signal=main_signal,
                    sources=sources,
                    detection_methods=detection_methods
                ))

        return deduplicated

    def _calculate_importance(self, signal: SilentSignal) -> float:
        """
        计算信号重要性评分

        Args:
            signal: 沉默信号

        Returns:
            重要性评分 (0-1)
        """
        # 基础分数
        base_score = signal.confidence

        # 类型权重
        type_weights = {
            SignalType.TONE_TRANSITION: 0.8,
            SignalType.NEGATION: 0.85,
            SignalType.GAP: 0.75
        }
        type_weight = type_weights.get(signal.signal_type, 0.7)

        # 转折类型权重
        transition_weights = {
            TransitionType.REGRET: 0.95,       # 遗憾型最重要
            TransitionType.CONTRADICTION: 0.85,  # 矛盾型
            TransitionType.EVASION: 0.75,       # 回避型
            TransitionType.DOWNTONE: 0.7        # 淡化型
        }
        transition_weight = 1.0
        if signal.transition_type is not None:
            transition_weight = transition_weights.get(signal.transition_type, 1.0)

        # 关键词加权
        important_keywords = [
            "手术", "抢救", "ICU", "呼吸机", "透析", "输血",
            "抗感染", "化疗", "放疗", "用药", "剂量", "麻醉",
            "并发症", "感染", "出血", "死亡", "失误", "错误"
        ]
        keyword_boost = 0.0
        if any(kw in signal.context for kw in important_keywords):
            keyword_boost = 0.1

        # 综合评分
        importance = base_score * type_weight * transition_weight + keyword_boost
        return min(1.0, max(0.0, importance))

    def rank_signals(self, deduplicated_signals: List[DeduplicatedSignal]) -> List[RankedSignal]:
        """
        按置信度和重要性排序信号

        Args:
            deduplicated_signals: 去重后的信号列表

        Returns:
            排序后的信号列表
        """
        ranked = []
        for dedup_sig in deduplicated_signals:
            importance_score = self._calculate_importance(dedup_sig.signal)
            source_count = len(dedup_sig.detection_methods)

            ranked.append(RankedSignal(
                signal=dedup_sig.signal,
                importance_score=importance_score,
                source_count=source_count
            ))

        # 按重要性降序排序，相同重要性时按置信度降序
        ranked.sort(
            key=lambda x: (x.importance_score, x.signal.confidence),
            reverse=True
        )

        return ranked

    def generate_silent_signal_report(
        self,
        text: str,
        signals: List[SilentSignal] = None
    ) -> SilentSignalReport:
        """
        生成结构化沉默信号报告

        Args:
            text: 原始讨论文本
            signals: 预检测的信号列表（可选）

        Returns:
            沉默信号综合报告
        """
        # 如果没有提供信号，先检测
        if signals is None:
            signals = self.detect_all_signals(text)

        # 去重
        deduplicated = self.deduplicate_signals(signals, text)

        # 排序
        ranked = self.rank_signals(deduplicated)

        # 统计
        total = len(ranked)

        # 按类型统计
        by_type: Dict[str, int] = {}
        for r in ranked:
            type_name = r.signal.signal_type.value
            by_type[type_name] = by_type.get(type_name, 0) + 1

        # 按置信度分级
        by_confidence: Dict[str, List[SilentSignal]] = {
            "high": [],    # >= 0.8
            "medium": [],  # 0.6-0.8
            "low": []      # 0.5-0.6
        }
        for r in ranked:
            conf = r.signal.confidence
            if conf >= 0.8:
                by_confidence["high"].append(r.signal)
            elif conf >= 0.6:
                by_confidence["medium"].append(r.signal)
            else:
                by_confidence["low"].append(r.signal)

        # 生成摘要
        high_count = len(by_confidence["high"])
        multi_source_count = sum(1 for r in ranked if r.source_count > 1)

        summary_parts = []
        if total > 0:
            summary_parts.append(f"共检测到 {total} 条沉默信号")
            if high_count > 0:
                summary_parts.append(f"其中 {high_count} 条为高置信度（≥0.8）")
            if multi_source_count > 0:
                summary_parts.append(f"{multi_source_count} 条被多种方法同时检测到")
            if by_type:
                type_strs = [f"{k}:{v}条" for k, v in sorted(by_type.items())]
                summary_parts.append(f"类型分布：{'、'.join(type_strs)}")
        else:
            summary_parts.append("未检测到明显的沉默信号")

        summary = "；".join(summary_parts) + "。"

        return SilentSignalReport(
            total_signals=total,
            signals_by_type=by_type,
            signals_by_confidence=by_confidence,
            ranked_signals=ranked,
            summary=summary
        )

    def analyze(self, text: str) -> Tuple[List[SilentSignal], SilentSignalReport]:
        """
        完整分析文本，返回信号列表和报告

        Args:
            text: 死亡病例讨论文本

        Returns:
            (信号列表, 综合报告)
        """
        signals = self.detect_all_signals(text)
        report = self.generate_silent_signal_report(text, signals)
        return signals, report


def detect_silent_signals(text: str) -> List[SilentSignal]:
    """
    便捷函数：检测文本中所有沉默信号

    Args:
        text: 死亡病例讨论文本

    Returns:
        沉默信号列表
    """
    detector = SilentSignalDetector()
    return detector.detect_all_signals(text)


def analyze_silent_signals(text: str) -> SilentSignalReport:
    """
    便捷函数：分析文本中所有沉默信号并生成报告

    Args:
        text: 死亡病例讨论文本

    Returns:
        沉默信号综合报告
    """
    detector = SilentSignalDetector()
    return detector.generate_silent_signal_report(text)