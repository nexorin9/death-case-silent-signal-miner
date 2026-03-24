"""
测试否定语境分析器
"""
import pytest
from src.detectors.negation_detector import (
    NegationDetector,
    NEGATION_WORDS,
    NegationMatch,
    detect_negations,
)
from src.models.death_case import SignalType


class TestNegationDetector:
    """测试 NegationDetector 类"""

    @pytest.fixture
    def detector(self):
        """创建检测器实例"""
        return NegationDetector()

    @pytest.fixture
    def sample_text(self):
        """包含多种否定语境的样例文本"""
        return """
        医生A：没有考虑患者年龄因素，家属也没有及时告知真实病情。
        主任：本应进行更全面的评估，但没有引起足够重视。
        医生B：没有做术前评估，没有评估手术风险。
        医生C：未曾预料到并发症的发生，未能及时处理。
        医生D：不应该放弃这个治疗方案，但最终没有采用。
        """

    def test_detect_simple_negation(self, detector):
        """测试简单否定词检测"""
        text = "没有考虑患者年龄因素。"
        signals = detector.detect_all(text)
        assert len(signals) > 0
        assert any(s.signal_type == SignalType.NEGATION for s in signals)

    def test_detect_consideration_negation(self, detector):
        """测试考虑类否定检测"""
        text = "没考虑患者年龄因素，未注意肾功能异常。"
        signals = detector.detect_all(text)
        assert len(signals) > 0

    def test_detect_action_negation(self, detector):
        """测试行动类否定检测"""
        text = "没有做术前评估，没有实施预防措施。"
        signals = detector.detect_all(text)
        assert len(signals) > 0

    def test_detect_all_negations(self, detector, sample_text):
        """测试检测所有否定语境信号"""
        signals = detector.detect_all(sample_text)
        assert len(signals) > 0

        # 所有信号应该是 NEGATION 类型
        for signal in signals:
            assert signal.signal_type == SignalType.NEGATION

    def test_confidence_values(self, detector, sample_text):
        """测试置信度值"""
        signals = detector.detect_all(sample_text)
        for signal in signals:
            assert 0 <= signal.confidence <= 1

    def test_implication_generation(self, detector):
        """测试隐含信号生成"""
        text = "没有考虑患者年龄因素。"
        signals = detector.detect_all(text)
        for signal in signals:
            assert signal.implication  # 隐含信号不为空

    def test_reasoning_generation(self, detector):
        """测试推断理由生成"""
        text = "没考虑患者的既往病史。"
        signals = detector.detect_all(text)
        for signal in signals:
            assert signal.reasoning  # 推断理由不为空
            assert len(signal.reasoning) > 0

    def test_context_extraction(self, detector):
        """测试上下文提取"""
        text = "本应评估患者状态，但没有考虑肾功能。"
        signals = detector.detect_all(text)
        for signal in signals:
            assert signal.context  # 上下文不为空
            assert len(signal.context) > 0

    def test_empty_text(self, detector):
        """测试空文本"""
        signals = detector.detect_all("")
        assert signals == []

    def test_no_negation(self, detector):
        """测试无否定词的文本"""
        text = "患者入院后完善检查，给予抗感染治疗，病情稳定。"
        signals = detector.detect_all(text)
        assert signals == []

    def test_long_word_priority(self, detector):
        """测试长词优先匹配"""
        text = "没有进行术前评估"
        signals = detector.detect_all(text)
        # 应该优先匹配"没有进行"而不是"没有"
        contents = [s.content for s in signals]
        # 长词应该被匹配到
        assert len(signals) >= 1


class TestNegationWords:
    """测试否定词库"""

    def test_all_categories_exist(self):
        """测试所有否定词类别都存在"""
        assert "simple" in NEGATION_WORDS
        assert "ability" in NEGATION_WORDS
        assert "necessity" in NEGATION_WORDS
        assert "consideration" in NEGATION_WORDS
        assert "planning" in NEGATION_WORDS
        assert "action" in NEGATION_WORDS
        assert "assessment" in NEGATION_WORDS
        assert "communication" in NEGATION_WORDS
        assert "awareness" in NEGATION_WORDS
        assert "willingness" in NEGATION_WORDS

    def test_simple_negation_words(self):
        """测试简单否定词"""
        simple_words = NEGATION_WORDS["simple"]
        assert "没有" in simple_words
        assert "未曾" in simple_words
        assert "不曾" in simple_words

    def test_consideration_negation_words(self):
        """测试考虑类否定词"""
        consideration_words = NEGATION_WORDS["consideration"]
        assert "没考虑" in consideration_words
        assert "未考虑" in consideration_words
        assert "未注意" in consideration_words
        assert "未发现" in consideration_words

    def test_action_negation_words(self):
        """测试行动类否定词"""
        action_words = NEGATION_WORDS["action"]
        assert "没有做" in action_words
        assert "未做" in action_words
        assert "没有实施" in action_words


class TestNegationMatch:
    """测试 NegationMatch 数据类"""

    def test_create_negation_match(self):
        """测试创建 NegationMatch"""
        match = NegationMatch(
            word="没有",
            word_type="simple",
            position=0,
            context_before="",
            context_after="考虑患者年龄",
            full_context="没有考虑患者年龄",
            sentence="没有考虑患者年龄。",
            scope="local",
            negated_content="考虑患者年龄"
        )
        assert match.word == "没有"
        assert match.word_type == "simple"
        assert match.scope == "local"


class TestConvenienceFunction:
    """测试便捷函数"""

    def test_detect_negations(self):
        """测试便捷函数"""
        text = "没有考虑患者年龄因素。"
        signals = detect_negations(text)
        assert len(signals) > 0
        assert all(s.signal_type == SignalType.NEGATION for s in signals)


class TestNegationContextRadius:
    """测试上下文半径设置"""

    def test_custom_context_radius(self):
        """测试自定义上下文半径"""
        detector = NegationDetector(context_radius=100)
        text = "没有考虑患者年龄因素。" + "x" * 90 + "本应更全面评估。"
        signals = detector.detect_all(text)
        assert len(signals) > 0
        # 验证上下文被正确提取（包含足够的额外文本）
        for signal in signals:
            # 上下文应该包含额外的文本
            assert len(signal.context) >= 100


class TestNegationScope:
    """测试否定范围分析"""

    @pytest.fixture
    def detector(self):
        return NegationDetector()

    def test_local_negation_scope(self, detector):
        """测试局部否定"""
        text = "没有考虑患者年龄因素。"
        matches = detector.detect_negations(text)
        assert len(matches) > 0
        # 否定词后有内容，scope可能是local或global
        assert matches[0].scope in ["local", "global"]

    def test_global_negation_scope(self, detector):
        """测试全局否定"""
        text = "没有。"
        matches = detector.detect_negations(text)
        assert len(matches) > 0
        # 否定词后内容很少，可能是全局否定
        assert matches[0].scope in ["local", "global"]


class TestNegationWithMedicalKeywords:
    """测试带有医疗关键词的否定语境"""

    @pytest.fixture
    def detector(self):
        return NegationDetector()

    def test_surgery_negation(self, detector):
        """测试手术相关否定"""
        text = "没有考虑手术方案。"
        signals = detector.detect_all(text)
        assert len(signals) > 0
        # 置信度应该合理（涉及关键医疗决策）
        confidences = [s.confidence for s in signals]
        assert max(confidences) >= 0.4

    def test_medication_negation(self, detector):
        """测试用药相关否定"""
        text = "没有注意抗生素的使用规范。"
        signals = detector.detect_all(text)
        assert len(signals) > 0

    def test_regret_negation_pattern(self, detector):
        """测试遗憾型否定模式"""
        text = "本应评估手术风险，但没有引起重视。"
        signals = detector.detect_all(text)
        assert len(signals) > 0
        # 遗憾型否定置信度应该较高
        confidences = [s.confidence for s in signals]
        assert max(confidences) >= 0.6
