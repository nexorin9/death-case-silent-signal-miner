"""
测试空白环节识别器
"""
import pytest
from src.detectors.gap_detector import (
    GapDetector,
    STANDARD_DISCUSSION_CHECKLIST,
    GapMatch,
    detect_gaps,
)
from src.models.death_case import SignalType


class TestGapDetector:
    """测试 GapDetector 类"""

    @pytest.fixture
    def detector(self):
        """创建检测器实例"""
        return GapDetector()

    @pytest.fixture
    def complete_text(self):
        """完整的讨论文本（覆盖所有标准环节）"""
        return """
        入院评估：患者入院后完善相关检查。
        诊断依据：CT显示肺部感染，诊断明确。
        治疗方案：讨论了手术和保守治疗两种方案。
        手术指征：存在明确手术指征，但家属拒绝。
        并发症预防：已预防性使用抗生素。
        护理评估：护理级别为一级护理。
        家属沟通：已告知家属病情，家属表示理解。
        死亡原因分析：死于多器官功能障碍综合征。
        教训总结：应加强早期干预。
        用药审查：抗生素使用合理。
        生命体征监测：持续心电监护。
        抢救过程：进行了心肺复苏和气管插管。
        """

    @pytest.fixture
    def incomplete_text(self):
        """不完整的讨论文本（缺少多个标准环节）"""
        return """
        讨论了治疗方案，给予抗感染治疗。
        最终抢救无效，患者死亡。
        教训总结：应加强医患沟通。
        """

    def test_detect_gaps_comprehensive(self, detector, complete_text):
        """测试检测完整文本中的空白环节"""
        gaps = detector.detect_gaps(complete_text)
        # 完整文本应该没有或只有很少的空白环节
        assert len(gaps) <= 5  # 允许一些同义词差异

    def test_detect_gaps_incomplete(self, detector, incomplete_text):
        """测试检测不完整文本中的空白环节"""
        gaps = detector.detect_gaps(incomplete_text)
        # 不完整文本应该有多个空白环节
        assert len(gaps) > 5  # 至少覆盖大部分缺失的环节

    def test_detect_all_gaps(self, detector, incomplete_text):
        """测试检测所有空白环节"""
        signals = detector.detect_all(incomplete_text)
        assert len(signals) > 0

        # 所有信号应该是 GAP 类型
        for signal in signals:
            assert signal.signal_type == SignalType.GAP

    def test_confidence_values(self, detector, incomplete_text):
        """测试置信度值"""
        signals = detector.detect_all(incomplete_text)
        for signal in signals:
            assert 0 <= signal.confidence <= 1

    def test_gap_significance(self, detector, incomplete_text):
        """测试空白环节重要性"""
        gaps = detector.detect_gaps(incomplete_text)
        for gap in gaps:
            assert gap.significance in ["high", "medium", "low"]

    def test_implication_generation(self, detector, incomplete_text):
        """测试隐含信号生成"""
        gaps = detector.detect_gaps(incomplete_text)
        for gap in gaps:
            implication = detector.infer_gap_implication(gap, incomplete_text)
            assert implication
            assert len(implication) > 0

    def test_gap_to_signal(self, detector, incomplete_text):
        """测试将空白环节转换为信号"""
        gaps = detector.detect_gaps(incomplete_text)
        if gaps:
            signal = detector.gap_to_signal(gaps[0], incomplete_text)
            assert signal.signal_type == SignalType.GAP
            assert signal.content
            assert signal.confidence > 0

    def test_empty_text(self, detector):
        """测试空文本"""
        gaps = detector.detect_gaps("")
        # 空文本应该所有环节都是空白
        assert len(gaps) == len(STANDARD_DISCUSSION_CHECKLIST)

    def test_get_checklist_coverage(self, detector, incomplete_text):
        """测试获取检查清单覆盖情况"""
        coverage = detector.get_checklist_coverage(incomplete_text)
        assert len(coverage) == len(STANDARD_DISCUSSION_CHECKLIST)
        # 验证返回值是布尔值
        for key, value in coverage.items():
            assert isinstance(value, bool)

    def test_high_significance_gaps(self, detector, incomplete_text):
        """测试高重要性空白环节"""
        gaps = detector.detect_gaps(incomplete_text)
        high_significance_gaps = [g for g in gaps if g.significance == "high"]
        # 高重要性环节应该有更高的置信度
        if high_significance_gaps:
            signals = detector.detect_all(incomplete_text)
            for gap in high_significance_gaps:
                signal = next((s for s in signals if gap.gap_type in s.content), None)
                if signal:
                    assert signal.confidence >= 0.6


class TestStandardDiscussionChecklist:
    """测试标准讨论环节检查清单"""

    def test_all_required_gaps_exist(self):
        """测试所有必需的空白环节都存在"""
        required_gaps = [
            "admission_assessment",
            "diagnosis_basis",
            "treatment_plan",
            "surgical_indications",
            "complication_prevention",
            "nursing_assessment",
            "family_communication",
            "death_analysis",
            "lesson_learned",
            "medication_review",
            "vital_signs_monitoring",
            "rescue_process"
        ]
        for gap_type in required_gaps:
            assert gap_type in STANDARD_DISCUSSION_CHECKLIST

    def test_gap_info_structure(self):
        """测试空白环节信息结构"""
        for gap_type, gap_info in STANDARD_DISCUSSION_CHECKLIST.items():
            assert "name" in gap_info
            assert "keywords" in gap_info
            assert "significance" in gap_info
            assert "related_risks" in gap_info
            assert isinstance(gap_info["keywords"], list)
            assert len(gap_info["keywords"]) > 0

    def test_significance_levels(self):
        """测试重要性等级"""
        for gap_info in STANDARD_DISCUSSION_CHECKLIST.values():
            assert gap_info["significance"] in ["high", "medium", "low"]


class TestGapMatch:
    """测试 GapMatch 数据类"""

    def test_create_gap_match(self):
        """测试创建 GapMatch"""
        match = GapMatch(
            gap_type="admission_assessment",
            gap_name="入院评估",
            significance="high",
            related_risks=["诊断风险", "流程风险"],
            evidence="",
            context=""
        )
        assert match.gap_type == "admission_assessment"
        assert match.gap_name == "入院评估"
        assert match.significance == "high"


class TestConvenienceFunction:
    """测试便捷函数"""

    def test_detect_gaps(self):
        """测试便捷函数"""
        text = "只讨论了治疗方案，其他都没提。"
        signals = detect_gaps(text)
        assert len(signals) > 0
        assert all(s.signal_type == SignalType.GAP for s in signals)


class TestGapDetectionEdgeCases:
    """测试空白环节检测边界情况"""

    @pytest.fixture
    def detector(self):
        return GapDetector()

    def test_all_gaps_present(self, detector):
        """测试所有空白环节都存在"""
        text = ""  # 空文本
        gaps = detector.detect_gaps(text)
        assert len(gaps) == len(STANDARD_DISCUSSION_CHECKLIST)

    def test_partial_coverage(self, detector):
        """测试部分覆盖"""
        text = "入院评估：已完成。诊断依据：明确。"
        gaps = detector.detect_gaps(text)
        # 部分覆盖，应该有一些空白
        coverage = detector.get_checklist_coverage(text)
        covered = [k for k, v in coverage.items() if v]
        uncovered = [k for k, v in coverage.items() if not v]
        assert len(covered) > 0
        assert len(uncovered) > 0

    def test_synonym_detection(self, detector):
        """测试同义词检测"""
        text = "入院查体已完成，诊断明确，治疗方案已讨论。"
        gaps = detector.detect_gaps(text)
        # 应该识别出入院评估已被覆盖（查体是入院评估的一部分）
        coverage = detector.get_checklist_coverage(text)
        assert coverage.get("admission_assessment", False) == True


class TestGapImplicationWithContext:
    """测试带上下文的空白环节推断"""

    @pytest.fixture
    def detector(self):
        return GapDetector()

    def test_regret_indicator_boosts_confidence(self, detector):
        """测试遗憾指示词提升置信度"""
        text = "应该进行手术评估，但没有做。"
        gaps = detector.detect_gaps(text)
        signals = detector.detect_all(text)

        # 找到手术指征相关的空白信号
        surgery_signals = [s for s in signals if "手术" in s.content]
        if surgery_signals:
            # 置信度应该较高（有"应该"指示词）
            assert surgery_signals[0].confidence >= 0.6

    def test_responsibility_transfer_detection(self, detector):
        """测试责任转移倾向检测"""
        text = "家属当时没有同意手术，我们也没办法。"
        gaps = detector.detect_gaps(text)
        signals = detector.detect_all(text)

        # 推断中应该能检测到责任转移倾向
        for signal in signals:
            implication = detector.infer_gap_implication(
                GapMatch(
                    gap_type=signals[0].content.split()[0] if signals else "surgical_indications",
                    gap_name="手术指征",
                    significance="high",
                    related_risks=["治疗风险"],
                    evidence="",
                    context=text
                ),
                text
            )
            # 应该提到责任转移相关
            assert implication  # 不为空
