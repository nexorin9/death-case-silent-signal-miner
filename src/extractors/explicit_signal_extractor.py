"""
显式信号提取模块
从死亡病例讨论文本中提取显式信号：决策步骤、治疗选择、时间节点
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple
from dataclasses import dataclass

from src.models.death_case import ExplicitSignal, SignalType


# 治疗决策关键词
DECISION_KEYWORDS = {
    # 手术相关
    r"手术": ["急诊手术", "择期手术", "开腹手术", "腹腔镜手术", "介入手术", "穿刺手术", "手术", "术式", "外科"],
    r"保守治疗": ["保守治疗", "药物治疗", "内科治疗"],
    r"放疗": ["放疗", "放射治疗", "射线"],
    r"化疗": ["化疗", "化学治疗", "靶向治疗", "免疫治疗"],
    r"转科": ["转科", "转入", "转出", "转院"],
    r"放弃": ["放弃治疗", "放弃", "停止治疗", "自动出院", "家属放弃"],
    r"呼吸机": ["呼吸机", "机械通气", "气管插管", "有创通气", "无创通气"],
    r"ICU": ["ICU", "重症医学科", "重症监护", "危重症"],
    r"心肺复苏": ["心肺复苏", "胸外按压", "除颤", "复苏"],
    r"输血": ["输血", "成分输血", "备血"],
    r"透析": ["透析", "血液透析", "CRRT", "连续性肾脏替代"],
    r"抗感染": ["抗感染", "抗生素", "抗菌药物", "抗真菌", "抗病毒"],
    r"营养支持": ["营养支持", "肠内营养", "肠外营养", "鼻饲", "胃管"],
}

# 时间节点关键词
TIME_POINT_KEYWORDS = {
    r"入院": ["入院", "住院", "入科"],
    r"发病": ["发病", "起病", "症状出现"],
    r"确诊": ["确诊", "明确诊断", "诊断为"],
    r"手术时间": ["手术", "术中", "术后"],
    r"恶化": ["病情恶化", "恶化", "加重", "进展"],
    r"抢救": ["抢救", "急救", "紧急处理"],
    r"死亡": ["死亡", "去世", "死亡时间", "宣告临床死亡"],
    r"出院": ["出院", "自动出院", "好转出院"],
}

# 并发症关键词
COMPLICATION_KEYWORDS = {
    r"出血": ["出血", "消化道出血", "腹腔出血", "颅内出血", "咯血"],
    r"感染": ["感染", "肺部感染", "腹腔感染", "切口感染", "败血症", "脓毒症"],
    r"栓塞": ["栓塞", "肺栓塞", "脑栓塞", "下肢静脉血栓", "血栓"],
    r"穿孔": ["穿孔", "消化道穿孔", "胃肠穿孔"],
    r"梗阻": ["梗阻", "肠梗阻", "胆道梗阻", "尿路梗阻"],
    r"器官衰竭": ["器官衰竭", "心力衰竭", "呼吸衰竭", "肝衰竭", "肾衰竭", "多器官功能障碍", "MODS"],
    r"休克": ["休克", "感染性休克", "低血容量性休克", "心源性休克"],
    r"心律失常": ["心律失常", "室颤", "室速", "房颤", "心脏骤停"],
}

# 结局关键词
OUTCOME_KEYWORDS = {
    r"死亡": ["死亡", "去世", "抢救无效", "临床死亡"],
    r"好转": ["好转", "症状改善", "病情稳定", "生命体征平稳"],
    r"痊愈": ["痊愈", "治愈", "康复", "好转出院"],
    r"后遗症": ["后遗症", "并发症", "遗留", "残疾"],
    r"植物状态": ["植物状态", "植物人", "持续性昏迷"],
}

# 治疗选择模式（用于提取替代方案讨论）
TREATMENT_PATTERNS = [
    r"选择了(.+?)而非(.+?)",
    r"采用(.+?)治疗(?!方案|选择)",
    r"替代方案[是为]?(.+?)",
    r"考虑过(.+?)方案",
    r"本可以(.+?)但",
    r"没有采用(.+?)方案",
]


@dataclass
class ExtractionMatch:
    """提取匹配结果"""
    keyword: str
    matched_text: str
    context: str
    position: int
    confidence: float = 1.0


class ExplicitSignalExtractor:
    """显式信号提取器"""

    def __init__(self):
        self._compile_regexes()

    def _compile_regexes(self):
        """预编译正则表达式"""
        pass

    def extract_decisions(self, text: str) -> List[ExplicitSignal]:
        """提取治疗决策"""
        signals = []

        # 预处理：去除发言标签
        text_clean = self._remove_speaker_tags(text)

        for category, keywords in DECISION_KEYWORDS.items():
            for keyword in keywords:
                # 使用更宽松的匹配
                pattern = re.escape(keyword)
                for match in re.finditer(pattern, text_clean):
                    start = max(0, match.start() - 50)
                    end = min(len(text_clean), match.end() + 50)
                    context = text_clean[start:end]

                    signal = ExplicitSignal(
                        signal_type=SignalType.DECISION,
                        content=keyword,
                        context=context,
                        confidence=0.9,
                        time_point=None
                    )
                    signals.append(signal)

        return self._deduplicate_signals(signals)

    def extract_treatment_choices(self, text: str) -> List[ExplicitSignal]:
        """提取治疗选择和替代方案讨论"""
        signals = []

        text_clean = self._remove_speaker_tags(text)

        # 匹配治疗选择模式
        for pattern in TREATMENT_PATTERNS:
            for match in re.finditer(pattern, text_clean):
                start = max(0, match.start() - 30)
                end = min(len(text_clean), match.end() + 30)
                context = text_clean[start:end]

                signal = ExplicitSignal(
                    signal_type=SignalType.TREATMENT,
                    content=match.group(0),
                    context=context,
                    confidence=0.85,
                    time_point=None
                )
                signals.append(signal)

        # 提取治疗方案讨论
        treatment_patterns = [
            r"方案[是为]?(.+?)[，,]",
            r"治疗方案[是为]?(.+?)[，,]",
            r"采用(.+?)治疗",
            r"使用(.+?)药物",
            r"给予(.+?)处理",
        ]

        for pattern in treatment_patterns:
            for match in re.finditer(pattern, text_clean):
                content = match.group(1) if match.groups() else match.group(0)
                if len(content) > 2:  # 过滤太短的内容
                    start = max(0, match.start() - 30)
                    end = min(len(text_clean), match.end() + 30)
                    context = text_clean[start:end]

                    signal = ExplicitSignal(
                        signal_type=SignalType.TREATMENT,
                        content=content.strip(),
                        context=context,
                        confidence=0.8,
                        time_point=None
                    )
                    signals.append(signal)

        return self._deduplicate_signals(signals)

    def extract_time_points(self, text: str) -> List[ExplicitSignal]:
        """提取关键时间节点"""
        signals = []

        text_clean = self._remove_speaker_tags(text)

        # 提取带时间的时间节点，如 "入院后3天"、"术后第2天"
        time_pattern = r"(入院|术后|发病后?|确诊后?|抢救后?|死亡前?|出院后?)([\d一二三四五六七八九十]+)(天|日|小时|周|月)"
        for match in re.finditer(time_pattern, text_clean):
            time_point = match.group(0)
            start = max(0, match.start() - 50)
            end = min(len(text_clean), match.end() + 50)
            context = text_clean[start:end]

            signal = ExplicitSignal(
                signal_type=SignalType.TIME_POINT,
                content=time_point,
                context=context,
                confidence=0.95,
                time_point=time_point
            )
            signals.append(signal)

        # 提取关键词时间节点
        for category, keywords in TIME_POINT_KEYWORDS.items():
            for keyword in keywords:
                pattern = re.escape(keyword)
                for match in re.finditer(pattern, text_clean):
                    # 避免与上面的时间模式重复
                    if not any(keyword in s.content for s in signals):
                        start = max(0, match.start() - 50)
                        end = min(len(text_clean), match.end() + 50)
                        context = text_clean[start:end]

                        signal = ExplicitSignal(
                            signal_type=SignalType.TIME_POINT,
                            content=keyword,
                            context=context,
                            confidence=0.85,
                            time_point=None
                        )
                        signals.append(signal)

        return self._deduplicate_signals(signals)

    def extract_complications(self, text: str) -> List[ExplicitSignal]:
        """提取并发症描述"""
        signals = []

        text_clean = self._remove_speaker_tags(text)

        for category, keywords in COMPLICATION_KEYWORDS.items():
            for keyword in keywords:
                pattern = re.escape(keyword)
                for match in re.finditer(pattern, text_clean):
                    start = max(0, match.start() - 50)
                    end = min(len(text_clean), match.end() + 50)
                    context = text_clean[start:end]

                    signal = ExplicitSignal(
                        signal_type=SignalType.COMPLICATION,
                        content=keyword,
                        context=context,
                        confidence=0.9,
                        time_point=None
                    )
                    signals.append(signal)

        return self._deduplicate_signals(signals)

    def extract_outcomes(self, text: str) -> List[ExplicitSignal]:
        """提取患者结局描述"""
        signals = []

        text_clean = self._remove_speaker_tags(text)

        for category, keywords in OUTCOME_KEYWORDS.items():
            for keyword in keywords:
                pattern = re.escape(keyword)
                for match in re.finditer(pattern, text_clean):
                    start = max(0, match.start() - 50)
                    end = min(len(text_clean), match.end() + 50)
                    context = text_clean[start:end]

                    signal = ExplicitSignal(
                        signal_type=SignalType.OUTCOME,
                        content=keyword,
                        context=context,
                        confidence=0.95,
                        time_point=None
                    )
                    signals.append(signal)

        return self._deduplicate_signals(signals)

    def extract_all(self, text: str) -> List[ExplicitSignal]:
        """提取所有显式信号"""
        all_signals = []
        all_signals.extend(self.extract_decisions(text))
        all_signals.extend(self.extract_treatment_choices(text))
        all_signals.extend(self.extract_time_points(text))
        all_signals.extend(self.extract_complications(text))
        all_signals.extend(self.extract_outcomes(text))
        return self._deduplicate_signals(all_signals)

    def _remove_speaker_tags(self, text: str) -> str:
        """去除发言标签，如"医生A："、"主任："等"""
        # 去除常见的发言标签
        patterns = [
            r"[\u4e00-\u9fa5]{2,4}[A-Z][：:]\s*",  # 医生A：、主任：
            r"发言[人者]?[：:]\s*",
            r"讨论[人者]?[：:]\s*",
            r"记录[人者]?[：:]\s*",
        ]
        result = text
        for pattern in patterns:
            result = re.sub(pattern, "", result)
        return result

    def _deduplicate_signals(self, signals: List[ExplicitSignal]) -> List[ExplicitSignal]:
        """去除重复信号"""
        seen = set()
        unique_signals = []
        for signal in signals:
            key = (signal.signal_type, signal.content, signal.context[:20])
            if key not in seen:
                seen.add(key)
                unique_signals.append(signal)
        return unique_signals


# 便捷函数
def extract_explicit_signals(text: str) -> List[ExplicitSignal]:
    """提取所有显式信号"""
    extractor = ExplicitSignalExtractor()
    return extractor.extract_all(text)


if __name__ == "__main__":
    # 简单的测试
    test_text = """
    死亡病例讨论记录

    医生A：患者入院后完善检查，确诊为胃癌晚期。
    主任：建议行胃癌根治术，但患者家属拒绝手术，要求保守治疗。
    医生B：入院后第3天患者出现肺部感染，给予抗感染治疗。
    医生C：术后第2天患者病情恶化，出现消化道出血，给予输血治疗。
    主任：考虑过介入止血方案，但没有采用。最终抢救无效，患者死亡。

    讨论时间：2024年1月15日
    参与人：主任、医生A、医生B、医生C
    """

    extractor = ExplicitSignalExtractor()

    print("=" * 50)
    print("决策信号：")
    for s in extractor.extract_decisions(test_text):
        print(f"  - {s.content} (置信度: {s.confidence})")

    print("\n治疗选择：")
    for s in extractor.extract_treatment_choices(test_text):
        print(f"  - {s.content}")

    print("\n时间节点：")
    for s in extractor.extract_time_points(test_text):
        print(f"  - {s.content} (时间点: {s.time_point})")

    print("\n并发症：")
    for s in extractor.extract_complications(test_text):
        print(f"  - {s.content}")

    print("\n结局：")
    for s in extractor.extract_outcomes(test_text):
        print(f"  - {s.content}")

    print("\n全部信号：")
    for s in extractor.extract_all(test_text):
        print(f"  [{s.signal_type.value}] {s.content}")
