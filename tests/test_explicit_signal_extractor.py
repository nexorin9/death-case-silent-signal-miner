"""
测试显式信号提取模块
"""
import pytest
from src.extractors.explicit_signal_extractor import (
    ExplicitSignalExtractor,
    extract_explicit_signals,
)
from src.models.death_case import SignalType


class TestExplicitSignalExtractor:
    """测试 ExplicitSignalExtractor 类"""

    @pytest.fixture
    def extractor(self):
        """创建提取器实例"""
        return ExplicitSignalExtractor()

    @pytest.fixture
    def sample_text(self):
        """死亡病例讨论样例文本"""
        return """
        死亡病例讨论记录

        医生A：患者入院后完善检查，确诊为胃癌晚期。
        主任：建议行胃癌根治术，但患者家属拒绝手术，要求保守治疗。
        医生B：入院后第3天患者出现肺部感染，给予抗感染治疗。
        医生C：术后第2天患者病情恶化，出现消化道出血，给予输血治疗。
        主任：考虑过介入止血方案，但没有采用。最终抢救无效，患者死亡。

        讨论时间：2024年1月15日
        参与人：主任、医生A、医生B、医生C
        """

    @pytest.fixture
    def decision_text(self):
        """包含多种决策的文本"""
        return """
        主任：建议行急诊手术，但患者家属拒绝。
        医生A：同意保守治疗，给予抗感染药物治疗。
        医生B：转入ICU进行监护治疗。
        医生C：给予呼吸机辅助通气。
        医生D：进行心肺复苏，最终抢救无效。
        """

    def test_extract_decisions(self, extractor, sample_text):
        """测试提取治疗决策"""
        signals = extractor.extract_decisions(sample_text)
        assert len(signals) > 0
        for signal in signals:
            assert signal.signal_type == SignalType.DECISION
            assert signal.content  # 内容不为空
            assert signal.confidence > 0

    def test_extract_decisions_keywords(self, extractor, decision_text):
        """测试决策关键词提取"""
        signals = extractor.extract_decisions(decision_text)
        contents = [s.content for s in signals]
        # 应该能提取到手术、保守治疗、抗感染、ICU、呼吸机、心肺复苏等
        assert any("手术" in c or "手术" in c for c in contents)
        assert len(signals) >= 3  # 至少3个决策

    def test_extract_treatment_choices(self, extractor, sample_text):
        """测试提取治疗选择"""
        signals = extractor.extract_treatment_choices(sample_text)
        # 检查返回的是否都是 TREATMENT 类型
        for signal in signals:
            assert signal.signal_type == SignalType.TREATMENT

    def test_extract_time_points(self, extractor, sample_text):
        """测试提取时间节点"""
        signals = extractor.extract_time_points(sample_text)
        assert len(signals) > 0
        for signal in signals:
            assert signal.signal_type == SignalType.TIME_POINT
        # 应该能提取到 "入院后第3天" 和 "术后第2天"
        contents = [s.content for s in signals]
        assert any("入院" in c for c in contents)

    def test_extract_complications(self, extractor, sample_text):
        """测试提取并发症"""
        signals = extractor.extract_complications(sample_text)
        assert len(signals) > 0
        for signal in signals:
            assert signal.signal_type == SignalType.COMPLICATION
        # 应该能提取到肺部感染、消化道出血
        contents = [s.content for s in signals]
        assert any("感染" in c for c in contents)
        assert any("出血" in c for c in contents)

    def test_extract_outcomes(self, extractor, sample_text):
        """测试提取患者结局"""
        signals = extractor.extract_outcomes(sample_text)
        assert len(signals) > 0
        for signal in signals:
            assert signal.signal_type == SignalType.OUTCOME
        # 应该能提取到死亡
        contents = [s.content for s in signals]
        assert any("死亡" in c for c in contents)

    def test_extract_all(self, extractor, sample_text):
        """测试提取所有显式信号"""
        signals = extractor.extract_all(sample_text)
        assert len(signals) > 0

        # 验证不同类型的信号都存在
        signal_types = {s.signal_type for s in signals}
        assert SignalType.DECISION in signal_types
        assert SignalType.TIME_POINT in signal_types
        assert SignalType.COMPLICATION in signal_types
        assert SignalType.OUTCOME in signal_types

    def test_deduplication(self, extractor, decision_text):
        """测试去重功能"""
        signals = extractor.extract_decisions(decision_text)
        # 检查是否有重复信号
        seen = set()
        for signal in signals:
            key = (signal.signal_type, signal.content, signal.context[:20])
            assert key not in seen, f"发现重复信号: {key}"
            seen.add(key)

    def test_empty_text(self, extractor):
        """测试空文本"""
        signals = extractor.extract_decisions("")
        assert signals == []
        signals = extractor.extract_all("")
        assert signals == []

    def test_context_extraction(self, extractor, sample_text):
        """测试上下文提取"""
        signals = extractor.extract_decisions(sample_text)
        for signal in signals:
            assert signal.context  # 上下文不为空
            assert len(signal.context) > 0
            # 关键词应该在上下文中
            assert signal.content in signal.context or signal.content in sample_text

    def test_confidence_values(self, extractor, sample_text):
        """测试置信度值"""
        signals = extractor.extract_all(sample_text)
        for signal in signals:
            assert 0 <= signal.confidence <= 1

    def test_convenience_function(self, sample_text):
        """测试便捷函数"""
        signals = extract_explicit_signals(sample_text)
        assert len(signals) > 0
        # 验证便捷函数返回的结果与类方法一致
        extractor = ExplicitSignalExtractor()
        class_signals = extractor.extract_all(sample_text)
        assert len(signals) == len(class_signals)


class TestDecisionExtraction:
    """测试决策提取的具体场景"""

    @pytest.fixture
    def extractor(self):
        return ExplicitSignalExtractor()

    def test_surgery_decision(self, extractor):
        """测试手术决策提取"""
        text = "建议行手术治疗，但患者家属拒绝。"
        signals = extractor.extract_decisions(text)
        # 应该能提取到手术相关关键词
        assert len(signals) > 0

    def test_conservative_treatment(self, extractor):
        """测试保守治疗决策提取"""
        text = "要求保守治疗，给予抗感染药物治疗。"
        signals = extractor.extract_decisions(text)
        contents = [s.content for s in signals]
        assert any("保守治疗" in c or "抗感染" in c or "药物" in c for c in contents)

    def test_icu_decision(self, extractor):
        """测试ICU决策提取"""
        text = "转入ICU进行监护治疗。"
        signals = extractor.extract_decisions(text)
        assert any("ICU" in s.content or "重症" in s.content for s in signals)

    def test_ventilator_decision(self, extractor):
        """测试呼吸机决策提取"""
        text = "给予呼吸机辅助通气。"
        signals = extractor.extract_decisions(text)
        assert any("呼吸机" in s.content or "通气" in s.content for s in signals)

    def test_blood_transfusion(self, extractor):
        """测试输血决策提取"""
        text = "给予输血治疗。"
        signals = extractor.extract_decisions(text)
        assert any("输血" in s.content for s in signals)
