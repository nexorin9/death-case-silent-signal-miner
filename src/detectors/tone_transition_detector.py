"""
语气转折检测器
从死亡病例讨论文本中检测语气转折词及其上下文，识别沉默信号
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple
from dataclasses import dataclass

from ..models.death_case import (
    SignalType,
    TransitionType,
    SilentSignal,
)
from ..preprocessors.text_cleaner import fast_extract_sentence


# 语气转折词库
TONE_TRANSITION_WORDS = {
    # 让步词：承认事实但后续有转折
    "concession": [
        "虽然", "尽管", "虽说", "固然", "诚然", "虽然说", "虽然如此",
        "尽管如此", "固然如此", "即便如此", "即便"
    ],
    # 转折词：直接转折，后文否定前文
    "contrast": [
        "但是", "可是", "然而", "不过", "只是", "倒", "却", "反而",
        "然而事实上", "但实际上", "不过实际上", "只是后来"
    ],
    # 遗憾词：表达未做到或本应做到
    "regret": [
        "本应", "本该", "本可以", "应该", "应当", "本该", "本可",
        "可惜", "遗憾的是", "遗憾", "悔恨", "懊悔", "后悔",
        "要是当初", "如果当时", "当初应该", "早知道"
    ],
    # 否定词：表示未发生或不存在
    "negation": [
        "没有", "未曾", "不曾", "未能", "未", "无", "非",
        "不需要", "不应该", "不必要", "不必", "不用",
        "没考虑", "未考虑", "未注意", "未发现", "未处理",
        "忽视", "忽略了", "忽略了", "忽略", "遗漏"
    ],
    # 回避词：绕开或淡化问题
    "evasion": [
        "这个", "那个", "不好说", "说不清", "不好讲", "不清楚",
        "难以判断", "不好评价", "暂时", "目前", "先",
        "这个情况", "那个问题", "也就", "就算"
    ],
    # 淡化词：减小问题的严重性
    "downtone": [
        "问题不大", "没什么", "不太严重", "还好", "还算好",
        "基本", "大致", "差不多", "略微", "稍微",
        "影响有限", "不致于", "不至于", "没什么大不了"
    ],
    # 矛盾词：前后表述存在逻辑矛盾
    "contradiction": [
        "一方面", "另一方面", "既", "又",
        "既想", "又要", "既想", "又不想",
        "一方面想", "另一方面又", "虽然", "但同时"
    ]
}


@dataclass
class TransitionMatch:
    """语气转折匹配结果"""
    word: str
    word_type: str
    position: int
    context_before: str
    context_after: str
    full_context: str
    sentence: str


class ToneTransitionDetector:
    """语气转折检测器"""

    def __init__(self, context_radius: int = 50):
        """
        初始化语气转折检测器

        Args:
            context_radius: 上下文半径（前后各取多少字符）
        """
        self.context_radius = context_radius
        self._build_word_patterns()

    def _build_word_patterns(self) -> None:
        """预编译所有语气词的Pattern"""
        self._patterns = {}
        for word_type, words in TONE_TRANSITION_WORDS.items():
            # 按长度降序排列，确保优先匹配长词
            sorted_words = sorted(words, key=len, reverse=True)
            pattern = '|'.join([re.escape(w) for w in sorted_words])
            self._patterns[word_type] = re.compile(pattern)

    def detect_transitions(self, text: str) -> List[TransitionMatch]:
        """
        扫描文本找出所有语气转折词及其上下文

        Args:
            text: 讨论文本

        Returns:
            语气转折匹配列表
        """
        matches = []
        text_lower = text

        for word_type, pattern in self._patterns.items():
            for match in pattern.finditer(text_lower):
                word = match.group()
                position = match.start()

                # 提取上下文
                context_before = text[max(0, position - self.context_radius):position]
                context_after = text[position + len(word):position + len(word) + self.context_radius]
                full_context = context_before + word + context_after

                # 提取完整句子
                sentence = self._extract_sentence(text, position)

                transition_match = TransitionMatch(
                    word=word,
                    word_type=word_type,
                    position=position,
                    context_before=context_before,
                    context_after=context_after,
                    full_context=full_context,
                    sentence=sentence
                )
                matches.append(transition_match)

        # 按位置排序
        matches.sort(key=lambda x: x.position)
        return matches

    def _extract_sentence(self, text: str, position: int) -> str:
        """提取包含position位置的完整句子（使用预编译正则优化）"""
        return fast_extract_sentence(text, position)

    def classify_transition_type(self, transition_match: TransitionMatch) -> TransitionType:
        """
        判断语气转折类型

        Args:
            transition_match: 语气转折匹配结果

        Returns:
            语气转折类型
        """
        word_type = transition_match.word_type
        word = transition_match.word

        # 让步型：虽然...，但...
        if word_type == "concession":
            # 检查后续是否有"但"、"却"、"但是"等
            if "但" in transition_match.context_after[:20] or "却" in transition_match.context_after[:20]:
                return TransitionType.CONTRADICTION
            return TransitionType.DOWNTONE

        # 遗憾型：本应、本该、应该
        if word_type == "regret":
            return TransitionType.REGRET

        # 否定型：没有、未
        if word_type == "negation":
            # 检查是否在表达"本应做但没做"
            regret_indicators = ["应该", "本应", "本该", "需要", "必须", "应当"]
            if any(ind in transition_match.context_before[-30:] for ind in regret_indicators):
                return TransitionType.REGRET
            return TransitionType.EVASION

        # 矛盾型
        if word_type == "contradiction":
            return TransitionType.CONTRADICTION

        # 淡化型
        if word_type == "downtone":
            return TransitionType.DOWNTONE

        # 回避型
        if word_type == "evasion":
            return TransitionType.EVASION

        # 转折词默认
        if word_type == "contrast":
            # 检查是否是重大问题被轻描淡写
            serious_words = ["死亡", "失误", "错误", "问题", "并发症", "事故"]
            if any(sw in transition_match.context_before for sw in serious_words):
                downtone_words = ["问题不大", "没什么", "还好", "基本"]
                if any(dw in transition_match.context_after[:30] for dw in downtone_words):
                    return TransitionType.DOWNTONE
            return TransitionType.CONTRADICTION

        return TransitionType.EVASION

    def analyze_transition_context(self, transition_match: TransitionMatch) -> str:
        """
        分析语气转折词周围的语境，判断是否存在隐含信号

        Args:
            transition_match: 语气转折匹配结果

        Returns:
            隐含信号描述
        """
        word = transition_match.word
        word_type = transition_match.word_type
        context_before = transition_match.context_before
        context_after = transition_match.context_after

        signals = []

        # 检查是否涉及医疗决策
        medical_decisions = ["手术", "用药", "治疗", "检查", "输血", "抢救", "ICU", "呼吸机", "透析"]
        decision_mentioned = any(d in context_before for d in medical_decisions)
        if decision_mentioned:
            signals.append("涉及医疗决策")

        # 检查是否涉及时间延误
        time_words = ["延误", "延迟", "推迟", "耽误", "晚了", "太迟", "错过"]
        if any(t in context_before + context_after for t in time_words):
            signals.append("涉及时间延误")

        # 检查是否涉及责任转移
        responsibility_words = ["家属", "患者", "当时", "客观", "条件"]
        if any(r in context_before for r in responsibility_words) and word_type == "negation":
            signals.append("可能存在责任转移倾向")

        # 检查是否涉及规范性讨论
        standard_words = ["应该", "本应", "按规定", "按照指南", "原则"]
        if any(s in context_before for s in standard_words) and word_type == "negation":
            signals.append("未按规定/指南执行")

        # 检查遗憾情绪强度
        if word_type == "regret":
            strong_regret = ["悔恨", "懊悔", "后悔", "早知道", "要是当初"]
            if any(sr in word for sr in strong_regret):
                signals.append("强烈遗憾情绪")

        # 生成隐含信号描述
        if signals:
            return " | ".join(signals)
        return "一般性语气转折"

    def transition_to_signal(self, transition_match: TransitionMatch) -> SilentSignal:
        """
        将语气转折转换为 SilentSignal 对象

        Args:
            transition_match: 语气转折匹配结果

        Returns:
            SilentSignal 对象
        """
        transition_type = self.classify_transition_type(transition_match)
        implication = self.analyze_transition_context(transition_match)

        # 根据转折类型生成推断理由
        reasoning_templates = {
            TransitionType.REGRET: f"使用'{transition_match.word}'表示对未做到事项的遗憾，暗示存在处置不当",
            TransitionType.EVASION: f"使用'{transition_match.word}'回避正面讨论，可能隐藏关键问题",
            TransitionType.CONTRADICTION: f"使用'{transition_match.word}'形成前后矛盾，揭示决策或判断偏差",
            TransitionType.DOWNTONE: f"使用'{transition_match.word}'淡化问题严重性，可能忽视潜在风险"
        }
        reasoning = reasoning_templates.get(transition_type, f"使用'{transition_match.word}'存在语气转折")

        # 计算置信度（基础0.6，根据词性和语境调整）
        confidence = 0.6
        if transition_match.word_type in ["regret", "contradiction"]:
            confidence += 0.15
        if any(w in transition_match.context_before[-50:] for w in ["应该", "本应", "本该"]):
            confidence += 0.1
        if len(transition_match.context_after) < 10:
            confidence -= 0.1  # 后续内容太少，置信度降低

        return SilentSignal(
            signal_type=SignalType.TONE_TRANSITION,
            content=transition_match.word,
            implication=implication,
            confidence=min(0.95, max(0.3, confidence)),
            reasoning=reasoning,
            context=transition_match.full_context,
            transition_type=transition_type
        )

    def detect_all(self, text: str) -> List[SilentSignal]:
        """
        检测文本中所有语气转折信号

        Args:
            text: 讨论文本

        Returns:
            SilentSignal 列表
        """
        matches = self.detect_transitions(text)
        signals = [self.transition_to_signal(m) for m in matches]
        return signals


def detect_tone_transitions(text: str) -> List[SilentSignal]:
    """
    便捷函数：检测文本中所有语气转折信号

    Args:
        text: 讨论文本

    Returns:
        SilentSignal 列表
    """
    detector = ToneTransitionDetector()
    return detector.detect_all(text)
