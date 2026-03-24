"""
规则引擎降级推断模块
当LLM API不可用时，使用规则引擎基于沉默信号推断隐含风险
"""

from __future__ import annotations

from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field

from ..models.death_case import (
    SilentSignal,
    ExplicitSignal,
    ImplicitRisk,
    RiskType,
    RiskLevel,
    TransitionType,
    SignalType,
)


@dataclass
class RiskRule:
    """风险推断规则"""
    rule_id: str
    description: str
    signal_types: List[SignalType]  # 适用的信号类型
    risk_type: RiskType
    risk_description: str
    suggestion: str
    # 可选字段（带默认值）
    transition_types: Optional[List[TransitionType]] = None
    keyword_in_content: Optional[List[str]] = None
    keyword_in_implication: Optional[List[str]] = None
    keyword_in_context: Optional[List[str]] = None
    min_confidence: float = 0.0
    base_confidence: float = 0.5
    risk_level: RiskLevel = RiskLevel.MEDIUM


# 风险推断规则库
RISK_RULES: List[RiskRule] = [
    # ========== 语气转折类规则 ==========

    # 遗憾型语气 + 手术相关 → 手术决策风险
    RiskRule(
        rule_id="REGRET_SURGERY",
        description="遗憾型语气转折涉及手术决策",
        signal_types=[SignalType.TONE_TRANSITION],
        transition_types=[TransitionType.REGRET],
        keyword_in_content=["手术", "术式", "外科", "介入", "麻醉"],
        min_confidence=0.5,
        risk_type=RiskType.TREATMENT,
        risk_description="手术决策可能存在不当或延误",
        suggestion="建议复盘手术时机和方案选择依据",
        base_confidence=0.7,
        risk_level=RiskLevel.HIGH
    ),

    # 遗憾型语气 + 用药相关 → 用药风险
    RiskRule(
        rule_id="REGRET_MEDICATION",
        description="遗憾型语气转折涉及用药决策",
        signal_types=[SignalType.TONE_TRANSITION],
        transition_types=[TransitionType.REGRET],
        keyword_in_content=["用药", "药物", "抗生素", "化疗", "剂量", "输液"],
        min_confidence=0.5,
        risk_type=RiskType.TREATMENT,
        risk_description="用药方案可能存在不当",
        suggestion="建议审查用药合理性及剂量调整",
        base_confidence=0.7,
        risk_level=RiskLevel.MEDIUM
    ),

    # 遗憾型语气 + 诊断相关 → 诊断风险
    RiskRule(
        rule_id="REGRET_DIAGNOSIS",
        description="遗憾型语气转折涉及诊断决策",
        signal_types=[SignalType.TONE_TRANSITION],
        transition_types=[TransitionType.REGRET],
        keyword_in_content=["诊断", "检查", "检验", "影像", "病理", "筛查"],
        min_confidence=0.5,
        risk_type=RiskType.DIAGNOSTIC,
        risk_description="诊断可能存在延误或遗漏",
        suggestion="建议复盘诊断依据和检查时机",
        base_confidence=0.65,
        risk_level=RiskLevel.MEDIUM
    ),

    # 矛盾型语气 + 涉及医疗决策 → 决策风险
    RiskRule(
        rule_id="CONTRADICTION_MEDICAL",
        description="矛盾型语气转折涉及医疗决策",
        signal_types=[SignalType.TONE_TRANSITION],
        transition_types=[TransitionType.CONTRADICTION],
        keyword_in_context=["手术", "治疗", "用药", "检查", "ICU", "抢救"],
        min_confidence=0.5,
        risk_type=RiskType.TREATMENT,
        risk_description="医疗决策存在前后矛盾",
        suggestion="建议梳理决策逻辑，明确取舍依据",
        base_confidence=0.6,
        risk_level=RiskLevel.MEDIUM
    ),

    # 淡化型语气 + 涉及死亡/并发症 → 严重问题被淡化
    RiskRule(
        rule_id="DOWNTONE_SERIOUS",
        description="淡化型语气转折涉及严重事件",
        signal_types=[SignalType.TONE_TRANSITION],
        transition_types=[TransitionType.DOWNTONE],
        keyword_in_context=["死亡", "并发症", "事故", "失误", "错误", "问题"],
        min_confidence=0.5,
        risk_type=RiskType.PROCESS,
        risk_description="严重问题可能被淡化处理",
        suggestion="建议正视问题，全面评估影响",
        base_confidence=0.65,
        risk_level=RiskLevel.HIGH
    ),

    # 回避型语气 + 涉及关键环节 → 流程风险
    RiskRule(
        rule_id="EVASION_KEY_STEP",
        description="回避型语气转折涉及关键环节",
        signal_types=[SignalType.TONE_TRANSITION],
        transition_types=[TransitionType.EVASION],
        keyword_in_context=["会诊", "转科", "抢救", "手术", "评估", "沟通"],
        min_confidence=0.5,
        risk_type=RiskType.PROCESS,
        risk_description="关键环节讨论被回避",
        suggestion="建议补充该环节的充分讨论",
        base_confidence=0.55,
        risk_level=RiskLevel.MEDIUM
    ),

    # ========== 否定语境类规则 ==========

    # 否定语境 + 考虑类否定 + 医疗关键环节 → 决策疏忽
    RiskRule(
        rule_id="NEGATION_CONSIDERATION_MEDICAL",
        description="考虑类否定词涉及医疗关键环节",
        signal_types=[SignalType.NEGATION],
        keyword_in_implication=["未考虑", "忽略", "忽视"],
        keyword_in_context=["手术", "用药", "ICU", "抢救", "检查", "会诊"],
        min_confidence=0.5,
        risk_type=RiskType.TREATMENT,
        risk_description="关键决策前未充分考虑相关因素",
        suggestion="建议复盘决策前的考量是否全面",
        base_confidence=0.65,
        risk_level=RiskLevel.HIGH
    ),

    # 否定语境 + 行动类否定 + 计划类关键词 → 流程缺失
    RiskRule(
        rule_id="NEGATION_ACTION_PLAN",
        description="行动类否定词涉及计划类内容",
        signal_types=[SignalType.NEGATION],
        keyword_in_implication=["未做", "未实施", "没有做"],
        keyword_in_context=["计划", "准备", "预案", "方案"],
        min_confidence=0.5,
        risk_type=RiskType.PROCESS,
        risk_description="应有准备或计划未实施",
        suggestion="建议完善应急预案和准备流程",
        base_confidence=0.6,
        risk_level=RiskLevel.MEDIUM
    ),

    # 否定语境 + 评估类否定 → 评估不足
    RiskRule(
        rule_id="NEGATION_ASSESSMENT",
        description="评估类否定词出现",
        signal_types=[SignalType.NEGATION],
        keyword_in_implication=["未评估", "没有评估"],
        min_confidence=0.5,
        risk_type=RiskType.DIAGNOSTIC,
        risk_description="关键评估未进行",
        suggestion="建议补充相关评估",
        base_confidence=0.6,
        risk_level=RiskLevel.MEDIUM
    ),

    # 否定语境 + 沟通类否定 → 沟通风险
    RiskRule(
        rule_id="NEGATION_COMMUNICATION",
        description="沟通类否定词出现",
        signal_types=[SignalType.NEGATION],
        keyword_in_implication=["未沟通", "未告知", "没有告知"],
        keyword_in_context=["家属", "知情", "同意", "签字"],
        min_confidence=0.5,
        risk_type=RiskType.COMMUNICATION,
        risk_description="可能存在知情同意不充分",
        suggestion="建议完善医患沟通记录",
        base_confidence=0.7,
        risk_level=RiskLevel.HIGH
    ),

    # 否定语境 + 涉及死亡原因 → 死因分析不充分
    RiskRule(
        rule_id="NEGATION_DEATH_ANALYSIS",
        description="否定语境涉及死亡原因分析",
        signal_types=[SignalType.NEGATION],
        keyword_in_context=["死亡", "死因", "原因"],
        min_confidence=0.5,
        risk_type=RiskType.PROCESS,
        risk_description="死亡原因讨论可能不充分",
        suggestion="建议深入分析死亡原因",
        base_confidence=0.55,
        risk_level=RiskLevel.MEDIUM
    ),

    # ========== 空白环节类规则 ==========

    # 空白环节 + 手术指征 → 手术指征讨论不足
    RiskRule(
        rule_id="GAP_SURGICAL_INDICATION",
        description="空白环节涉及手术指征",
        signal_types=[SignalType.GAP],
        keyword_in_context=["手术指征", "手术时机", "手术方案"],
        min_confidence=0.5,
        risk_type=RiskType.TREATMENT,
        risk_description="手术指征讨论不充分",
        suggestion="建议补充手术指征分析",
        base_confidence=0.65,
        risk_level=RiskLevel.HIGH
    ),

    # 空白环节 + 并发症预防 → 并发症预防讨论不足
    RiskRule(
        rule_id="GAP_COMPLICATION",
        description="空白环节涉及并发症预防",
        signal_types=[SignalType.GAP],
        keyword_in_context=["并发症", "预防", "风险"],
        min_confidence=0.5,
        risk_type=RiskType.TREATMENT,
        risk_description="并发症预防讨论不充分",
        suggestion="建议补充并发症预防措施分析",
        base_confidence=0.6,
        risk_level=RiskLevel.MEDIUM
    ),

    # 空白环节 + 护理评估 → 护理评估缺失
    RiskRule(
        rule_id="GAP_NURSING",
        description="空白环节涉及护理评估",
        signal_types=[SignalType.GAP],
        keyword_in_context=["护理", "监护", "观察"],
        min_confidence=0.5,
        risk_type=RiskType.PROCESS,
        risk_description="护理评估讨论不充分",
        suggestion="建议补充护理评估讨论",
        base_confidence=0.55,
        risk_level=RiskLevel.LOW
    ),

    # 空白环节 + 教训总结 → 总结缺失
    RiskRule(
        rule_id="GAP_LESSON",
        description="空白环节涉及教训总结",
        signal_types=[SignalType.GAP],
        keyword_in_context=["教训", "总结", "反思", "改进", "整改"],
        min_confidence=0.5,
        risk_type=RiskType.PROCESS,
        risk_description="经验教训总结不充分",
        suggestion="建议加强教训总结和改进措施",
        base_confidence=0.5,
        risk_level=RiskLevel.LOW
    ),

    # ========== 通用规则 ==========

    # 高置信度信号 + 涉及关键医疗 → 高风险
    RiskRule(
        rule_id="HIGH_CONF_MEDICAL",
        description="高置信度沉默信号涉及关键医疗",
        signal_types=[SignalType.TONE_TRANSITION, SignalType.NEGATION, SignalType.GAP],
        keyword_in_context=["手术", "ICU", "抢救", "呼吸机", "透析", "化疗"],
        min_confidence=0.75,
        risk_type=RiskType.TREATMENT,
        risk_description="涉及关键医疗措施，存在较高风险",
        suggestion="建议重点复盘相关医疗决策",
        base_confidence=0.7,
        risk_level=RiskLevel.HIGH
    ),

    # 多信号类型组合 → 风险叠加
    RiskRule(
        rule_id="MULTI_SIGNAL",
        description="多种沉默信号类型同时出现",
        signal_types=[SignalType.TONE_TRANSITION, SignalType.NEGATION, SignalType.GAP],
        min_confidence=0.6,
        risk_type=RiskType.PROCESS,
        risk_description="多类型信号叠加，提示综合风险",
        suggestion="建议系统性复盘整个诊疗过程",
        base_confidence=0.6,
        risk_level=RiskLevel.MEDIUM
    ),
]


@dataclass
class RuleMatch:
    """规则匹配结果"""
    rule: RiskRule
    matched_signal: SilentSignal
    confidence: float
    match_details: str


class RuleBasedInferencer:
    """基于规则的风险推断器（LLM降级方案）"""

    def __init__(self, rules: Optional[List[RiskRule]] = None):
        """
        初始化规则推断器

        Args:
            rules: 自定义规则列表，若为None则使用默认规则库
        """
        self.rules = rules or RISK_RULES

    def _check_signal_type_match(self, signal: SilentSignal, rule: RiskRule) -> bool:
        """检查信号类型是否匹配规则"""
        return signal.signal_type in rule.signal_types

    def _check_transition_type_match(self, signal: SilentSignal, rule: RiskRule) -> bool:
        """检查语气转折类型是否匹配规则"""
        if rule.transition_types is None:
            return True
        return signal.transition_type in rule.transition_types

    def _check_keyword_match(
        self,
        text: str,
        keywords: Optional[List[str]]
    ) -> bool:
        """检查文本是否包含关键词"""
        if not keywords:
            return True
        return any(kw in text for kw in keywords)

    def _calculate_match_confidence(
        self,
        signal: SilentSignal,
        rule: RiskRule
    ) -> Tuple[bool, float, str]:
        """
        计算规则匹配的置信度

        Returns:
            (是否匹配, 置信度, 匹配详情)
        """
        if signal.confidence < rule.min_confidence:
            return False, 0.0, ""

        # 基础置信度
        confidence = rule.base_confidence

        # 根据信号置信度调整
        confidence = confidence * 0.5 + signal.confidence * 0.5

        # 关键词匹配加成
        match_details_parts = []

        if rule.keyword_in_content:
            if self._check_keyword_match(signal.content, rule.keyword_in_content):
                confidence += 0.1
                match_details_parts.append(f"内容含关键词: {rule.keyword_in_content}")

        if rule.keyword_in_implication:
            if self._check_keyword_match(signal.implication, rule.keyword_in_implication):
                confidence += 0.15
                match_details_parts.append(f"隐含意义含关键词: {rule.keyword_in_implication}")

        if rule.keyword_in_context:
            if self._check_keyword_match(signal.context, rule.keyword_in_context):
                confidence += 0.1
                match_details_parts.append(f"上下文含关键词: {rule.keyword_in_context}")

        # 高置信度信号加成
        if signal.confidence >= 0.8:
            confidence += 0.1
            match_details_parts.append("高置信度信号")

        # 多关键词匹配加成
        keyword_match_count = 0
        if rule.keyword_in_content and self._check_keyword_match(signal.content, rule.keyword_in_content):
            keyword_match_count += 1
        if rule.keyword_in_implication and self._check_keyword_match(signal.implication, rule.keyword_in_implication):
            keyword_match_count += 1
        if rule.keyword_in_context and self._check_keyword_match(signal.context, rule.keyword_in_context):
            keyword_match_count += 1

        if keyword_match_count >= 2:
            confidence += 0.1
            match_details_parts.append(f"多关键词匹配({keyword_match_count})")

        # 限制置信度范围
        confidence = min(0.95, confidence)

        match_details = "; ".join(match_details_parts) if match_details_parts else "基础匹配"
        return True, round(confidence, 2), match_details

    def apply_rules(
        self,
        signals: List[SilentSignal],
        explicit_signals: Optional[List[ExplicitSignal]] = None
    ) -> List[RuleMatch]:
        """
        遍历沉默信号，应用规则推断风险

        Args:
            signals: 沉默信号列表
            explicit_signals: 显式信号列表（可选，用于辅助判断）

        Returns:
            规则匹配结果列表
        """
        matches: List[RuleMatch] = []

        for signal in signals:
            for rule in self.rules:
                # 检查基础条件
                if not self._check_signal_type_match(signal, rule):
                    continue

                if not self._check_transition_type_match(signal, rule):
                    continue

                # 计算匹配置信度
                is_match, confidence, match_details = self._calculate_match_confidence(signal, rule)

                if is_match and confidence > 0:
                    rule_match = RuleMatch(
                        rule=rule,
                        matched_signal=signal,
                        confidence=confidence,
                        match_details=match_details
                    )
                    matches.append(rule_match)

        # 按置信度排序
        matches.sort(key=lambda x: x.confidence, reverse=True)
        return matches

    def _deduplicate_risks(
        self,
        risks: List[ImplicitRisk]
    ) -> List[ImplicitRisk]:
        """去除重复的风险"""
        seen: Dict[Tuple[str, str], int] = {}
        unique_risks: List[ImplicitRisk] = []

        for risk in risks:
            key = (risk.risk_type.value, risk.description)
            if key not in seen:
                seen[key] = len(unique_risks)
                unique_risks.append(risk)
            else:
                # 如果已存在，取置信度更高的
                existing = unique_risks[seen[key]]
                if risk.confidence > existing.confidence:
                    unique_risks[seen[key]] = risk

        return unique_risks

    def _determine_risk_level(
        self,
        confidence: float,
        rule_match_count: int,
        has_high_confidence_signal: bool
    ) -> RiskLevel:
        """判断风险等级"""
        if has_high_confidence_signal and rule_match_count >= 2:
            return RiskLevel.HIGH

        if confidence >= 0.75 or rule_match_count >= 2:
            return RiskLevel.MEDIUM

        return RiskLevel.LOW

    def generate_rule_based_report(
        self,
        signals: List[SilentSignal],
        explicit_signals: Optional[List[ExplicitSignal]] = None,
        case_id: str = "UNKNOWN"
    ) -> List[ImplicitRisk]:
        """
        生成基于规则的隐含风险报告

        Args:
            signals: 沉默信号列表
            explicit_signals: 显式信号列表
            case_id: 病例ID

        Returns:
            隐含风险列表
        """
        # 应用规则
        rule_matches = self.apply_rules(signals, explicit_signals)

        if not rule_matches:
            return []

        # 按风险类型分组，同一组内按置信度排序
        risks_by_type: Dict[RiskType, List[Tuple[RuleMatch, ImplicitRisk]]] = {}

        for match in rule_matches:
            # 构建证据列表
            evidence = [
                f"[{match.matched_signal.signal_type.value}] {match.matched_signal.implication}"
            ]

            # 创建隐含风险
            risk = ImplicitRisk(
                risk_type=match.rule.risk_type,
                description=match.rule.risk_description,
                evidence=evidence,
                confidence=match.confidence,
                risk_level=match.rule.risk_level,
                suggestion=match.rule.suggestion
            )

            if match.rule.risk_type not in risks_by_type:
                risks_by_type[match.rule.risk_type] = []
            risks_by_type[match.rule.risk_type].append((match, risk))

        # 合并同一类型的风险
        merged_risks: List[ImplicitRisk] = []

        for risk_type, type_matches in risks_by_type.items():
            # 找出最高置信度的风险
            type_matches.sort(key=lambda x: x[1].confidence, reverse=True)
            best_match = type_matches[0]

            # 合并证据
            all_evidence = best_match[1].evidence.copy()
            for match, risk in type_matches[1:]:
                for evidence_item in risk.evidence:
                    if evidence_item not in all_evidence:
                        all_evidence.append(evidence_item)

            # 合并置信度（取最高值）
            max_confidence = max(risk.confidence for _, risk in type_matches)

            # 判断综合风险等级
            has_high_conf = any(match.matched_signal.confidence >= 0.75 for match, _ in type_matches)
            risk_level = self._determine_risk_level(
                max_confidence,
                len(type_matches),
                has_high_conf
            )

            merged_risk = ImplicitRisk(
                risk_type=risk_type,
                description=best_match[1].description,
                evidence=all_evidence,
                confidence=max_confidence,
                risk_level=risk_level,
                suggestion=best_match[1].suggestion
            )
            merged_risks.append(merged_risk)

        # 去重
        merged_risks = self._deduplicate_risks(merged_risks)

        # 按置信度排序
        merged_risks.sort(key=lambda x: x.confidence, reverse=True)

        return merged_risks

    def infer_from_signals(
        self,
        explicit_signals: List[ExplicitSignal],
        silent_signals: List[SilentSignal],
        case_id: str = "UNKNOWN",
        discussion_text: str = ""
    ) -> List[ImplicitRisk]:
        """
        基于信号列表推断隐含风险（规则引擎版本）

        Args:
            explicit_signals: 显式信号列表
            silent_signals: 沉默信号列表
            case_id: 病例ID
            discussion_text: 原始讨论文本

        Returns:
            隐含风险列表
        """
        if not silent_signals:
            return []

        return self.generate_rule_based_report(
            signals=silent_signals,
            explicit_signals=explicit_signals,
            case_id=case_id
        )

    def infer(
        self,
        context: "InferenceContext"
    ) -> List[ImplicitRisk]:
        """
        统一推理接口

        Args:
            context: 推理上下文

        Returns:
            隐含风险列表
        """
        return self.infer_from_signals(
            explicit_signals=context.explicit_signals,
            silent_signals=context.silent_signals,
            case_id=context.case_id,
            discussion_text=context.discussion_text
        )


def infer_risks_rule_based(
    explicit_signals: List[ExplicitSignal],
    silent_signals: List[SilentSignal],
    case_id: str = "UNKNOWN"
) -> List[ImplicitRisk]:
    """
    便捷函数：基于规则推断隐含风险

    Args:
        explicit_signals: 显式信号列表
        silent_signals: 沉默信号列表
        case_id: 病例ID

    Returns:
        隐含风险列表
    """
    inferrer = RuleBasedInferencer()
    return inferrer.infer_from_signals(
        explicit_signals=explicit_signals,
        silent_signals=silent_signals,
        case_id=case_id,
    )


# ============================================================================
# 测试代码
# ============================================================================

if __name__ == "__main__":
    # 模拟数据测试
    print("=" * 60)
    print("规则引擎降级推断器 - 测试")
    print("=" * 60)

    # 创建测试沉默信号
    test_signals = [
        SilentSignal(
            signal_type=SignalType.TONE_TRANSITION,
            content="本应",
            implication="涉及医疗决策 | 强烈遗憾情绪",
            confidence=0.8,
            reasoning="使用'本应'表示对未做到事项的遗憾",
            context="患者年龄较大，本应充分评估手术风险，但由于情况紧急直接进行了手术",
            transition_type=TransitionType.REGRET
        ),
        SilentSignal(
            signal_type=SignalType.NEGATION,
            content="没有考虑",
            implication="未考虑/忽略 | 涉及关键医疗决策",
            confidence=0.75,
            reasoning="使用'没有考虑'表示未考虑/忽略",
            context="术前没有考虑患者肾功能，可能存在用药风险",
            transition_type=None
        ),
        SilentSignal(
            signal_type=SignalType.GAP,
            content="",
            implication="【缺失考虑】未按标准流程进行【手术指征】",
            confidence=0.6,
            reasoning="空白环节检测",
            context="讨论中对手术指征的分析不够充分",
            transition_type=None
        ),
    ]

    # 创建测试显式信号
    test_explicit_signals = [
        ExplicitSignal(
            signal_type=SignalType.DECISION,
            content="急诊开腹手术",
            context="因肠梗阻导致肠坏死，急诊行开腹手术",
            confidence=1.0,
            time_point="2024-01-15 02:30"
        ),
    ]

    # 使用规则引擎推断
    inferrer = RuleBasedInferencer()
    risks = inferrer.infer_from_signals(
        explicit_signals=test_explicit_signals,
        silent_signals=test_signals,
        case_id="TEST_CASE_001"
    )

    print(f"\n检测到 {len(risks)} 个隐含风险：\n")

    for i, risk in enumerate(risks, 1):
        print(f"风险 {i}:")
        print(f"  类型: {risk.risk_type.value}")
        print(f"  描述: {risk.description}")
        print(f"  置信度: {risk.confidence:.2f}")
        print(f"  等级: {risk.risk_level.value}")
        print(f"  建议: {risk.suggestion}")
        print(f"  证据:")
        for ev in risk.evidence:
            print(f"    - {ev}")
        print()

    print("=" * 60)
    print("测试完成")
    print("=" * 60)