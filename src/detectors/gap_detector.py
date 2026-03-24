"""
空白环节识别器
识别死亡病例讨论中跳过的关键环节（应该有但没有讨论的内容）
"""

from __future__ import annotations

import re
from typing import List, Optional, Dict
from dataclasses import dataclass, field

from ..models.death_case import (
    SignalType,
    SilentSignal,
)


# 死亡病例讨论标准环节 Checklist
# 这些是死亡病例讨论中应当覆盖的关键环节
STANDARD_DISCUSSION_CHECKLIST = {
    "admission_assessment": {
        "name": "入院评估",
        "keywords": [
            "入院评估", "入院查体", "入院检查", "初步评估",
            "入科评估", "接诊评估", "入院时评估"
        ],
        "significance": "high",  # 高：入院评估是诊疗基础
        "related_risks": ["诊断风险", "流程风险"]
    },
    "diagnosis_basis": {
        "name": "诊断依据",
        "keywords": [
            "诊断依据", "诊断标准", "鉴别诊断", "确诊依据",
            "诊断过程", "检查结果", "检验结果", "影像学", "病理"
        ],
        "significance": "high",
        "related_risks": ["诊断风险"]
    },
    "treatment_plan": {
        "name": "治疗方案讨论",
        "keywords": [
            "治疗方案", "治疗计划", "治疗策略", "治疗目标",
            "治疗原则", "治疗经过", "治疗选择", "治疗决策"
        ],
        "significance": "high",
        "related_risks": ["治疗风险"]
    },
    "surgical_indications": {
        "name": "手术指征",
        "keywords": [
            "手术指征", "手术时机", "手术方案", "手术风险",
            "手术选择", "手术适应症", "手术必要性", "是否手术"
        ],
        "significance": "high",
        "related_risks": ["治疗风险"]
    },
    "complication_prevention": {
        "name": "并发症预防",
        "keywords": [
            "并发症预防", "并发症", "预防措施", "预防方案",
            "并发症处理", "风险预防", "不良事件"
        ],
        "significance": "medium",
        "related_risks": ["治疗风险", "流程风险"]
    },
    "nursing_assessment": {
        "name": "护理评估",
        "keywords": [
            "护理评估", "护理计划", "护理措施", "护理级别",
            "护理记录", "护理问题", "护理交接"
        ],
        "significance": "medium",
        "related_risks": ["流程风险"]
    },
    "family_communication": {
        "name": "家属沟通",
        "keywords": [
            "家属沟通", "知情同意", "告知", "家属意见",
            "谈话记录", "沟通记录", "病情交代", "预后告知"
        ],
        "significance": "high",
        "related_risks": ["沟通风险"]
    },
    "death_analysis": {
        "name": "死亡原因分析",
        "keywords": [
            "死亡原因", "死因分析", "死亡讨论", "死亡病例",
            "死亡时间", "死亡经过", "死亡经过", "死亡诊断"
        ],
        "significance": "high",
        "related_risks": ["诊断风险"]
    },
    "lesson_learned": {
        "name": "教训总结",
        "keywords": [
            "教训总结", "经验教训", "改进措施", "整改",
            "反思", "总结", "不足之处", "改进方向", "下次改进"
        ],
        "significance": "medium",
        "related_risks": ["流程风险"]
    },
    "medication_review": {
        "name": "用药审查",
        "keywords": [
            "用药审查", "用药分析", "药物选择", "用药合理性",
            "抗生素", "用药方案", "药物调整", "用药目的"
        ],
        "significance": "medium",
        "related_risks": ["治疗风险"]
    },
    "vital_signs_monitoring": {
        "name": "生命体征监测",
        "keywords": [
            "生命体征", "监测", "监护", "观察指标",
            "血压", "心率", "呼吸", "体温", "血氧", "意识"
        ],
        "significance": "medium",
        "related_risks": ["流程风险"]
    },
    "rescue_process": {
        "name": "抢救过程",
        "keywords": [
            "抢救", "心肺复苏", "除颤", "气管插管", "呼吸机",
            "抢救记录", "抢救措施", "抢救用药", "抢救时机"
        ],
        "significance": "high",
        "related_risks": ["治疗风险", "流程风险"]
    }
}


# 组合关键词：用于识别某些环节被组合提及的情况
COMBINATION_KEYWORDS = {
    "diagnosis_treatment": ["诊治", "诊疗", "诊断治疗"],
    "rescue_nursing": ["抢救护理", "急救护理"],
    "communication_informed": ["知情", "告知同意"]
}


@dataclass
class GapMatch:
    """空白环节匹配结果"""
    gap_type: str  # 环节类型，如 "admission_assessment"
    gap_name: str  # 环节名称，如 "入院评估"
    significance: str  # "high", "medium", "low"
    related_risks: List[str]  # 相关风险类型
    evidence: str  # 证据：文本中已有的相关内容（如果有）
    context: str  # 上下文


class GapDetector:
    """空白环节检测器"""

    def __init__(self, context_radius: int = 50):
        """
        初始化空白环节检测器

        Args:
            context_radius: 上下文半径（用于提取周围文本）
        """
        self.context_radius = context_radius
        self._build_keyword_patterns()

    def _build_keyword_patterns(self) -> None:
        """预编译所有关键词的Pattern"""
        self._patterns = {}
        for gap_type, gap_info in STANDARD_DISCUSSION_CHECKLIST.items():
            keywords = gap_info["keywords"]
            # 按长度降序排列，确保优先匹配长词
            sorted_keywords = sorted(keywords, key=len, reverse=True)
            pattern = '|'.join([re.escape(k) for k in sorted_keywords])
            self._patterns[gap_type] = re.compile(pattern)

    def _find_keyword_context(self, text: str, keyword: str, position: int) -> str:
        """提取关键词周围的上下文"""
        context_before = text[max(0, position - self.context_radius):position]
        context_after = text[position + len(keyword):position + len(keyword) + self.context_radius]
        return context_before + keyword + context_after

    def detect_gaps(self, text: str) -> List[GapMatch]:
        """
        对比标准环节和实际讨论内容，识别缺失环节

        Args:
            text: 死亡病例讨论文本

        Returns:
            空白环节列表
        """
        gaps = []

        # 遍历所有标准环节，检测文本中是否覆盖
        for gap_type, gap_info in STANDARD_DISCUSSION_CHECKLIST.items():
            pattern = self._patterns.get(gap_type)
            if pattern is None:
                continue

            # 直接用合并后的pattern搜索（已优化：避免重复search调用）
            match = pattern.search(text)

            # 如果该环节未在文本中提及，记录为空白
            if not match:
                gap_match = GapMatch(
                    gap_type=gap_type,
                    gap_name=gap_info["name"],
                    significance=gap_info["significance"],
                    related_risks=gap_info["related_risks"],
                    evidence="",
                    context=""
                )
                gaps.append(gap_match)

        return gaps

    def assess_gap_significance(self, gap_match: GapMatch) -> str:
        """
        评估缺失环节的重要性

        Args:
            gap_match: 空白环节匹配结果

        Returns:
            重要性等级: "high", "medium", "low"
        """
        return gap_match.significance

    def infer_gap_implication(self, gap_match: GapMatch, full_text: str = "") -> str:
        """
        基于缺失环节推断可能的沉默信号

        Args:
            gap_match: 空白环节匹配结果
            full_text: 完整讨论文本（用于分析上下文）

        Returns:
            推断的隐含信号描述
        """
        gap_type = gap_match.gap_type
        gap_name = gap_match.gap_name
        implications = []

        # 根据环节类型推断具体含义
        gap_implications = {
            "admission_assessment": "入院评估缺失，可能影响后续诊断的准确性和治疗方案的制定",
            "diagnosis_basis": "诊断依据不充分，鉴别诊断讨论不足，可能导致误诊或漏诊",
            "treatment_plan": "治疗方案讨论不充分，未能全面评估各种治疗选择的利弊",
            "surgical_indications": "手术指征讨论不明确，未充分评估手术必要性和风险",
            "complication_prevention": "并发症预防措施未讨论，可能增加患者风险",
            "nursing_assessment": "护理评估缺失，可能影响患者整体照护质量",
            "family_communication": "家属沟通记录缺失，知情同意程序可能不完整",
            "death_analysis": "死亡原因分析不深入，未能明确真正的致死原因",
            "lesson_learned": "教训总结缺失，无法为未来改进提供依据",
            "medication_review": "用药审查缺失，药物选择和剂量可能存在不合理之处",
            "vital_signs_monitoring": "生命体征监测记录不完整，无法评估病情变化趋势",
            "rescue_process": "抢救过程描述不完整，关键时间节点和处理措施不清晰"
        }

        if gap_type in gap_implications:
            implications.append(gap_implications[gap_type])

        # 检查是否存在相关联的上下文信号
        if full_text:
            # 检查是否有"遗憾型"表达（暗示本应讨论但未讨论）
            regret_patterns = ["应该", "本应", "本该", "需要", "按规定", "按流程"]
            if any(pattern in full_text for pattern in regret_patterns):
                implications.append("讨论中提到'应该'类词汇，暗示部分环节未按规范执行")

            # 检查是否有责任转移倾向
            responsibility_words = ["家属", "患者", "当时", "客观", "条件限制"]
            if any(word in full_text for word in responsibility_words):
                implications.append("存在责任转移倾向，可能掩盖真实问题")

        # 高风险环节额外提示
        if gap_match.significance == "high":
            implications.append("【高风险】该环节缺失可能直接影响患者安全或医疗质量")

        return " | ".join(implications) if implications else "一般性环节缺失"

    def gap_to_signal(self, gap_match: GapMatch, full_text: str = "") -> SilentSignal:
        """
        将空白环节转换为 SilentSignal 对象

        Args:
            gap_match: 空白环节匹配结果
            full_text: 完整讨论文本（用于分析上下文）

        Returns:
            SilentSignal 对象
        """
        # 推断隐含信号
        implication = self.infer_gap_implication(gap_match, full_text)

        # 生成推断理由
        significance_label = {
            "high": "高",
            "medium": "中",
            "low": "低"
        }.get(gap_match.significance, "中")

        reasoning = (
            f"【{gap_match.gap_name}】为死亡病例讨论的标准环节（共12项检查清单），"
            f"该环节在讨论中未被提及或讨论不充分（重要性：{significance_label}）。"
            f"缺失原因可能包括：讨论时被忽略、为省时而跳过、或确实不存在相关问题。"
            f"需结合具体语境判断是否为真正隐患。"
        )

        # 计算置信度
        confidence = 0.5  # 基础置信度

        # 高重要性环节，置信度提升
        if gap_match.significance == "high":
            confidence += 0.2
        elif gap_match.significance == "medium":
            confidence += 0.1

        # 关联到高风险医疗行为时，置信度提升
        high_risk_keywords = ["手术", "抢救", "用药", "输血", "ICU", "呼吸机"]
        if any(keyword in gap_match.gap_name for keyword in high_risk_keywords):
            confidence += 0.1

        # 如果讨论中出现了"应该/本应"等词但没有覆盖该环节，置信度提升
        if full_text:
            if any(word in full_text for word in ["应该", "本应", "本该", "按规定", "按流程"]):
                confidence += 0.1

        return SilentSignal(
            signal_type=SignalType.GAP,
            content=f"[空白环节] {gap_match.gap_name}",
            implication=implication,
            confidence=min(0.9, max(0.3, confidence)),
            reasoning=reasoning,
            context=gap_match.context or f"标准环节检查清单：{gap_match.gap_name}",
            transition_type=None  # GAP类型不使用transition_type
        )

    def detect_all(self, text: str) -> List[SilentSignal]:
        """
        检测文本中所有空白环节信号

        Args:
            text: 讨论文本

        Returns:
            SilentSignal 列表
        """
        gaps = self.detect_gaps(text)
        signals = [self.gap_to_signal(gap, text) for gap in gaps]
        return signals

    def get_checklist_coverage(self, text: str) -> Dict[str, bool]:
        """
        获取标准环节覆盖情况

        Args:
            text: 讨论文本

        Returns:
            字典，key为环节类型，value为是否覆盖
        """
        coverage = {}
        for gap_type in STANDARD_DISCUSSION_CHECKLIST.keys():
            pattern = self._patterns.get(gap_type)
            if pattern:
                coverage[gap_type] = bool(pattern.search(text))
            else:
                coverage[gap_type] = False
        return coverage


def detect_gaps(text: str) -> List[SilentSignal]:
    """
    便捷函数：检测文本中所有空白环节信号

    Args:
        text: 讨论文本

    Returns:
        SilentSignal 列表
    """
    detector = GapDetector()
    return detector.detect_all(text)