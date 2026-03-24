"""
否定语境分析器
从死亡病例讨论文本中检测否定词及其周围语境，识别被否定的信息和"本应讨论但被跳过"的环节
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple
from dataclasses import dataclass

from ..models.death_case import (
    SignalType,
    SilentSignal,
)
from ..preprocessors.text_cleaner import fast_extract_sentence


# 否定词库
NEGATION_WORDS = {
    # 简单否定词：没有、未曾、不曾
    "simple": [
        "没有", "未曾", "不曾", "未", "无", "非",
        "没有进行", "未进行", "未开展", "未实施",
        "未做任何", "什么都没做", "什么都没有"
    ],
    # 能力否定词：不能、无法、不会
    "ability": [
        "不能", "无法", "不会", "不可能", "不得",
        "无力", "无能力", "无法进行", "不能进行"
    ],
    # 必要否定词：不需要、不必要、不必、不应该
    "necessity": [
        "不需要", "不必要", "不必", "不应该", "不该",
        "没必要", "无需", "用不着", "不必进行"
    ],
    # 考虑否定词：没考虑、未考虑、未注意、未发现
    "consideration": [
        "没考虑", "未考虑", "未注意", "未发现", "未察觉",
        "未重视", "忽视", "忽略了", "忽略", "遗漏",
        "没想到", "未想到", "没注意到", "未留意"
    ],
    # 计划否定词：没有计划、未计划、未打算
    "planning": [
        "没有计划", "未计划", "未打算", "没有打算",
        "未做任何计划", "没有做相应准备"
    ],
    # 行动否定词：没有做、未做、未实施
    "action": [
        "没有做", "未做", "未实施", "没有实施",
        "没有采取", "未采取", "没有进行", "未进行"
    ],
    # 评估否定词：没有评估、未评估
    "assessment": [
        "没有评估", "未评估", "未进行评估", "没有做任何评估",
        "未进行任何评估"
    ],
    # 沟通否定词：没有沟通、未沟通、没有告知
    "communication": [
        "没有沟通", "未沟通", "没有告知", "未告知",
        "没有通知", "未通知", "没有说明", "未说明"
    ],
    # 知情否定词：不知情、不了解、不清楚
    "awareness": [
        "不知情", "不了解", "不清楚", "不知道",
        "未掌握", "没掌握", "不掌握"
    ],
    # 意愿否定词：不想、不愿、不肯
    "willingness": [
        "不想", "不愿", "不肯", "不愿意", "不肯能"
    ]
}

# 医疗标准环节关键词（用于检测"应该讨论但被跳过"的环节）
STANDARD_CARE_STEPS = {
    "admission_assessment": ["入院评估", "入院查体", "入院检查", "初步评估"],
    "diagnosis_basis": ["诊断依据", "诊断标准", "鉴别诊断", "确诊依据"],
    "treatment_plan": ["治疗方案", "治疗计划", "治疗策略", "治疗目标"],
    "surgical_indications": ["手术指征", "手术时机", "手术方案", "手术风险"],
    "complication_prevention": ["并发症预防", "并发症", "预防措施", "预防方案"],
    "nursing_assessment": ["护理评估", "护理计划", "护理措施", "护理级别"],
    "family_communication": ["家属沟通", "知情同意", "告知", "家属意见"],
    "death_analysis": ["死亡原因", "死因分析", "死亡讨论", "死亡病例"],
    "lesson_learned": ["教训总结", "经验教训", "改进措施", "整改", "反思"],
    "medication_review": ["用药审查", "用药分析", "药物选择", "用药合理性"],
    "vital_signs_monitoring": ["生命体征", "监测", "监护", "观察指标"],
    "lab_results_review": ["检验结果", "实验室检查", "检查结果", "结果回报"]
}

# 遗憾型否定指示词（"本应...但没有..."模式）
REGRET_INDICATORS = [
    "应该", "本应", "本该", "需要", "必须", "应当",
    "理应", "理当", "按理", "按说", "按规矩",
    "按规定", "按指南", "按流程", "按原则"
]


@dataclass
class NegationMatch:
    """否定词匹配结果"""
    word: str
    word_type: str
    position: int
    context_before: str
    context_after: str
    full_context: str
    sentence: str
    scope: str  # "local" or "global"
    negated_content: str  # 被否定的具体内容


class NegationDetector:
    """否定语境检测器"""

    def __init__(self, context_radius: int = 50):
        """
        初始化否定语境检测器

        Args:
            context_radius: 上下文半径（前后各取多少字符）
        """
        self.context_radius = context_radius
        self._build_word_patterns()

    def _build_word_patterns(self) -> None:
        """预编译所有否定词的Pattern（按类型）"""
        self._patterns = {}
        for word_type, words in NEGATION_WORDS.items():
            # 按长度降序排列，确保优先匹配长词
            sorted_words = sorted(words, key=len, reverse=True)
            pattern = '|'.join([re.escape(w) for w in sorted_words])
            self._patterns[word_type] = re.compile(pattern)

        # 构建一个全局模式，按长度降序排列，用于去重
        all_words_with_type = []
        for word_type, words in NEGATION_WORDS.items():
            for word in words:
                all_words_with_type.append((word, word_type))
        # 长词优先
        all_words_with_type.sort(key=lambda x: len(x[0]), reverse=True)
        global_pattern = '|'.join([re.escape(w) for w, _ in all_words_with_type])
        self._global_pattern = re.compile(global_pattern)
        self._word_type_map = {w: t for w, t in all_words_with_type}

    def detect_negations(self, text: str) -> List[NegationMatch]:
        """
        扫描文本找出所有否定词及其周围语境（去重：长词优先）

        Args:
            text: 讨论文本

        Returns:
            否定词匹配列表
        """
        matches = []
        used_positions = set()  # 记录已匹配的位置，避免短词覆盖长词

        # 使用全局模式按长度顺序匹配
        all_matches = []
        for match in self._global_pattern.finditer(text):
            word = match.group()
            position = match.start()
            end_pos = position + len(word)
            all_matches.append((position, end_pos, word))

        # 按匹配长度降序排序（确保长词优先）
        all_matches.sort(key=lambda x: len(x[2]), reverse=True)

        for position, end_pos, word in all_matches:
            # 跳过已被长词覆盖的位置
            covered = False
            for used_start, used_end in used_positions:
                if position >= used_start and end_pos <= used_end:
                    covered = True
                    break
            if covered:
                continue

            used_positions.add((position, end_pos))
            word_type = self._word_type_map.get(word, "unknown")

            # 提取上下文
            context_before = text[max(0, position - self.context_radius):position]
            context_after = text[position + len(word):position + len(word) + self.context_radius]
            full_context = context_before + word + context_after

            # 提取完整句子
            sentence = self._extract_sentence(text, position)

            # 判断否定范围
            scope = self._analyze_negation_scope(text, position, word)

            # 提取被否定的内容
            negated_content = self._extract_negated_content(
                text, position, word, context_before, context_after
            )

            negation_match = NegationMatch(
                word=word,
                word_type=word_type,
                position=position,
                context_before=context_before,
                context_after=context_after,
                full_context=full_context,
                sentence=sentence,
                scope=scope,
                negated_content=negated_content
            )
            matches.append(negation_match)

        # 按位置排序
        matches.sort(key=lambda x: x.position)
        return matches

    def _extract_sentence(self, text: str, position: int) -> str:
        """提取包含position位置的完整句子（使用预编译正则优化）"""
        return fast_extract_sentence(text, position)

    def _analyze_negation_scope(self, text: str, position: int, word: str) -> str:
        """
        判断否定词的作用范围（全局/局部）

        全局否定：否定词出现在句首，或否定词后内容很短
        局部否定：否定词出现在句中，修饰特定内容
        """
        # 提取否定词后的内容
        after_text = text[position + len(word):]

        # 检查是否在句首（前面有句号、换行或开头）
        is_sentence_start = False
        for i in range(position - 1, -1, -1):
            if text[i] in '。！？\n':
                is_sentence_start = True
                break
            if text[i] not in ' \t':
                break

        # 否定词后内容很短，倾向于全局否定
        if len(after_text.strip()) < 10:
            return "global"

        # 句首否定，倾向于全局否定
        if is_sentence_start:
            return "global"

        return "local"

    def _extract_negated_content(
        self,
        text: str,
        position: int,
        word: str,
        context_before: str,
        context_after: str
    ) -> str:
        """
        提取被否定的具体内容

        例如：「没有考虑患者年龄」→ 否定内容为「考虑患者年龄」
        """
        after_text = context_after

        # 定义"应该"模式的结构
        # 模式1: [应该/本应/需要] + [动词] + [宾语] + "但" + 没有 + [动词]
        # 模式2: "没有" + [动词] + [宾语]

        # 提取否定词后面的内容作为被否定内容
        # 向前查找可能的被否定内容（在简单否定的情况下）
        if word in ["没有", "未曾", "不曾", "未", "无"]:
            # 向前找到"应该"类词，取其后的内容
            for indicator in REGRET_INDICATORS:
                indicator_pos = context_before.rfind(indicator)
                if indicator_pos != -1:
                    # 找到了"应该"类词，被否定内容从"应该"之后到当前位置
                    return context_before[indicator_pos + len(indicator):] + word

        # 直接取否定词后的内容
        # 寻找下一个标点或动词短语边界
        negated_parts = []

        # 常见动词模式（否定词后的动作）
        action_verbs = [
            "考虑", "注意", "发现", "评估", "检查", "做",
            "进行", "实施", "采取", "沟通", "告知", "通知",
            "计划", "准备", "讨论", "分析", "审查", "监测"
        ]

        for verb in action_verbs:
            if after_text.startswith(verb):
                # 提取动词及其后的宾语
                rest = after_text[len(verb):]
                # 取到下一个标点或取固定长度
                end_idx = len(rest)
                for punct in '。！？、，；：':
                    p = rest.find(punct)
                    if p != -1:
                        end_idx = min(end_idx, p)
                negated_parts.append(verb + rest[:end_idx])
                break

        if negated_parts:
            return ''.join(negated_parts)

        # 回退：取否定词后20个字符
        return after_text[:20].strip()

    def detect_missing_consideration(self, negation_match: NegationMatch) -> Optional[str]:
        """
        识别"本应讨论但被否定跳过"的环节

        Args:
            negation_match: 否定词匹配结果

        Returns:
            缺失环节描述，如果不属于缺失考虑类型则返回None
        """
        context = negation_match.context_before + negation_match.context_after
        sentence = negation_match.sentence

        # 检测是否属于"应该...但没有..."模式
        has_regret_indicator = any(
            indicator in negation_match.context_before[-50:]
            for indicator in REGRET_INDICATORS
        )

        if not has_regret_indicator:
            # 检查是否涉及标准医疗环节
            for step_type, keywords in STANDARD_CARE_STEPS.items():
                for keyword in keywords:
                    if keyword in sentence:
                        return f"未按标准流程进行【{keyword}】"
            return None

        # 分析具体缺失的环节
        missing_steps = []

        # 入院评估相关
        if any(k in context for k in ["入院", "收治", "接诊"]):
            if any(k in negation_match.context_after for k in ["评估", "查体", "检查"]):
                missing_steps.append("入院评估")

        # 诊断相关
        if any(k in context for k in ["诊断", "确诊", "判断"]):
            if negation_match.word_type in ["consideration", "action"]:
                missing_steps.append("诊断依据讨论")

        # 治疗方案相关
        if any(k in context for k in ["治疗", "用药", "手术", "方案"]):
            if negation_match.word_type in ["consideration", "planning"]:
                missing_steps.append("治疗方案充分讨论")

        # 并发症相关
        if any(k in context for k in ["并发症", "风险", "预防"]):
            missing_steps.append("并发症预防措施讨论")

        # 家属沟通相关
        if any(k in context for k in ["家属", "知情", "同意", "告知"]):
            missing_steps.append("家属沟通与知情同意")

        # 用药相关
        if any(k in context for k in ["用药", "药物", "抗生素"]):
            missing_steps.append("用药合理性分析")

        if missing_steps:
            return "；".join(missing_steps)
        return None

    def _analyze_negation_implication(self, negation_match: NegationMatch) -> str:
        """
        分析否定语境的隐含意义

        Args:
            negation_match: 否定词匹配结果

        Returns:
            隐含信号描述
        """
        word = negation_match.word
        word_type = negation_match.word_type
        context_before = negation_match.context_before
        context_after = negation_match.context_after

        implications = []

        # 检查否定类型
        if word_type == "consideration":
            implications.append("未考虑/忽略")
        elif word_type == "action":
            implications.append("未实施/未做")
        elif word_type == "planning":
            implications.append("未计划/无准备")
        elif word_type == "assessment":
            implications.append("未评估")
        elif word_type == "communication":
            implications.append("未沟通/未告知")
        elif word_type == "necessity":
            implications.append("认为不必要")
        elif word_type == "awareness":
            implications.append("不知情/不了解")

        # 检查是否涉及关键医疗环节
        medical_keywords = [
            "手术", "用药", "输血", "检查", "ICU", "抢救",
            "呼吸机", "透析", "化疗", "放疗", "抗感染"
        ]
        if any(k in context_before for k in medical_keywords):
            implications.append("涉及关键医疗决策")

        # 检查是否有遗憾指示词（"应该...但没有..."）
        if any(ind in context_before[-50:] for ind in REGRET_INDICATORS):
            implications.append("本应讨论但被跳过")

        # 检查是否涉及责任转移
        responsibility_words = ["家属", "患者", "当时", "客观", "条件限制"]
        if any(r in context_before for r in responsibility_words) and word_type in ["action", "consideration"]:
            implications.append("可能存在责任转移倾向")

        if implications:
            return " | ".join(implications)
        return "一般性否定陈述"

    def negation_to_signal(self, negation_match: NegationMatch) -> SilentSignal:
        """
        将否定语境转换为 SilentSignal 对象

        Args:
            negation_match: 否定词匹配结果

        Returns:
            SilentSignal 对象
        """
        # 分析隐含意义
        implication = self._analyze_negation_implication(negation_match)

        # 检测是否属于"缺失考虑"类型
        missing_consideration = self.detect_missing_consideration(negation_match)
        if missing_consideration:
            implication = f"【缺失考虑】{missing_consideration}"

        # 生成推断理由
        reasoning_templates = {
            "consideration": f"使用'{negation_match.word}'表示未考虑/忽略，暗示可能存在决策疏忽",
            "action": f"使用'{negation_match.word}'表示未实施/未做，可能遗漏关键步骤",
            "planning": f"使用'{negation_match.word}'表示无计划/无准备，暗示流程不规范",
            "assessment": f"使用'{negation_match.word}'表示未评估，可能影响判断准确性",
            "communication": f"使用'{negation_match.word}'表示未沟通/未告知，可能存在知情同意问题",
            "necessity": f"使用'{negation_match.word}'表示认为不必要，可能存在认知偏差",
            "awareness": f"使用'{negation_match.word}'表示不知情，可能影响决策质量",
            "ability": f"使用'{negation_match.word}'表示能力不足或条件限制",
            "willingness": f"使用'{negation_match.word}'表示主观意愿缺失"
        }
        reasoning = reasoning_templates.get(
            negation_match.word_type,
            f"使用'{negation_match.word}'表示否定态度"
        )

        # 计算置信度（基础0.6，根据语境调整）
        confidence = 0.6

        # 否定词类型置信度调整
        if negation_match.word_type in ["consideration", "planning"]:
            confidence += 0.15

        # 涉及医疗关键环节
        medical_keywords = ["手术", "用药", "输血", "ICU", "抢救", "呼吸机"]
        if any(k in negation_match.context_before for k in medical_keywords):
            confidence += 0.1

        # "本应...但没有"模式
        if any(ind in negation_match.context_before[-50:] for ind in REGRET_INDICATORS):
            confidence += 0.1

        # 否定范围：全局否定置信度略低（可能过于绝对）
        if negation_match.scope == "global":
            confidence -= 0.05

        # 上下文内容太少
        if len(negation_match.context_after) < 10:
            confidence -= 0.1

        return SilentSignal(
            signal_type=SignalType.NEGATION,
            content=negation_match.word,
            implication=implication,
            confidence=min(0.95, max(0.3, confidence)),
            reasoning=reasoning,
            context=negation_match.full_context,
            transition_type=None  # NEGATION类型不使用transition_type
        )

    def detect_all(self, text: str) -> List[SilentSignal]:
        """
        检测文本中所有否定语境信号

        Args:
            text: 讨论文本

        Returns:
            SilentSignal 列表
        """
        matches = self.detect_negations(text)
        signals = [self.negation_to_signal(m) for m in matches]
        return signals


def detect_negations(text: str) -> List[SilentSignal]:
    """
    便捷函数：检测文本中所有否定语境信号

    Args:
        text: 讨论文本

    Returns:
        SilentSignal 列表
    """
    detector = NegationDetector()
    return detector.detect_all(text)