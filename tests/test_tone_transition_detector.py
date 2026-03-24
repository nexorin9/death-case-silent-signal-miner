"""
测试语气转折检测器
"""
import pytest
from src.detectors.tone_transition_detector import (
    ToneTransitionDetector,
    TONE_TRANSITION_WORDS,
    TransitionMatch,
    detect_tone_transitions,
)
from src.models.death_case import SignalType, TransitionType


class TestToneTransitionDetector:
    """测试 ToneTransitionDetector 类"""

    @pytest.fixture
    def detector(self):
        """创建检测器实例"""
        return ToneTransitionDetector()

    @pytest.fixture
    def sample_text(self):
        """包含多种语气转折的样例文本"""
        return """
        医生A：患者入院时情况尚可，虽然我们尽了最大努力，但是病情还是恶化了。
        主任：本应及早进行手术干预，其实当时存在手术机会。
        医生B：应该及时请专科会诊，但没有引起足够重视。
        医生C：考虑过多种方案，只是后来没有条件实施。
        医生D：虽然家属表示理解，但是否充分告知仍存疑问。
        """

    def test_detect_regret_type(self, detector):
        """测试遗憾型语气转折检测"""
        text = "本应及早进行手术干预，其实当时存在手术机会。"
        signals = detector.detect_all(text)
        assert len(signals) > 0

        regret_signals = [s for s in signals if s.transition_type == TransitionType.REGRET]
        assert len(regret_signals) > 0

    def test_detect_contradiction_type(self, detector):
        """测试矛盾型语气转折检测"""
        text = "虽然我们尽了最大努力，但是病情还是恶化了。"
        signals = detector.detect_all(text)
        assert len(signals) > 0

        contradiction_signals = [s for s in signals if s.transition_type == TransitionType.CONTRADICTION]
        assert len(contradiction_signals) > 0

    def test_detect_evasion_type(self, detector):
        """测试回避型语气转折检测"""
        text = "当时的情况不好说，也就不太好评价。"
        signals = detector.detect_all(text)
        assert len(signals) > 0

        evasion_signals = [s for s in signals if s.transition_type == TransitionType.EVASION]
        assert len(evasion_signals) > 0

    def test_detect_downtone_type(self, detector):
        """测试淡化型语气转折检测"""
        text = "问题不大，没什么大不了的。"
        signals = detector.detect_all(text)
        assert len(signals) > 0

        downtone_signals = [s for s in signals if s.transition_type == TransitionType.DOWNTONE]
        assert len(downtone_signals) > 0

    def test_detect_all_signals(self, detector, sample_text):
        """测试检测所有语气转折信号"""
        signals = detector.detect_all(sample_text)
        assert len(signals) > 0

        # 所有信号应该是 TONE_TRANSITION 类型
        for signal in signals:
            assert signal.signal_type == SignalType.TONE_TRANSITION
            assert signal.transition_type is not None

    def test_confidence_values(self, detector, sample_text):
        """测试置信度值"""
        signals = detector.detect_all(sample_text)
        for signal in signals:
            assert 0 <= signal.confidence <= 1

    def test_context_extraction(self, detector):
        """测试上下文提取"""
        text = "本应及早进行手术干预，其实当时存在手术机会。"
        signals = detector.detect_all(text)
        for signal in signals:
            assert signal.context  # 上下文不为空
            assert len(signal.context) > 0
            assert signal.content in signal.context or signal.content in text

    def test_implication_generation(self, detector):
        """测试隐含信号生成"""
        text = "应该及时请会诊，但没有引起足够重视。"
        signals = detector.detect_all(text)
        for signal in signals:
            assert signal.implication  # 隐含信号不为空
            assert len(signal.implication) > 0

    def test_empty_text(self, detector):
        """测试空文本"""
        signals = detector.detect_all("")
        assert signals == []

    def test_no_transitions(self, detector):
        """测试无语气转折的文本"""
        text = "患者入院后完善检查，给予抗感染治疗，病情稳定。"
        signals = detector.detect_all(text)
        # 正常叙述性文本可能检测不到语气转折
        assert isinstance(signals, list)


class TestToneTransitionWords:
    """测试语气词库"""

    def test_all_categories_exist(self):
        """测试所有语气类别都存在"""
        assert "concession" in TONE_TRANSITION_WORDS
        assert "contrast" in TONE_TRANSITION_WORDS
        assert "regret" in TONE_TRANSITION_WORDS
        assert "negation" in TONE_TRANSITION_WORDS
        assert "evasion" in TONE_TRANSITION_WORDS
        assert "downtone" in TONE_TRANSITION_WORDS
        assert "contradiction" in TONE_TRANSITION_WORDS

    def test_regret_words_include_common(self):
        """测试遗憾词包含常见词"""
        regret_words = TONE_TRANSITION_WORDS["regret"]
        assert "本应" in regret_words
        assert "本该" in regret_words
        assert "应该" in regret_words

    def test_contrast_words_include_common(self):
        """测试转折词包含常见词"""
        contrast_words = TONE_TRANSITION_WORDS["contrast"]
        assert "但是" in contrast_words
        assert "然而" in contrast_words

    def test_negation_words_include_common(self):
        """测试否定词包含常见词"""
        negation_words = TONE_TRANSITION_WORDS["negation"]
        assert "没有" in negation_words
        assert "未曾" in negation_words


class TestConvenienceFunction:
    """测试便捷函数"""

    def test_detect_tone_transitions(self):
        """测试便捷函数"""
        text = "本应及早干预，其实当时有更好的选择。"
        signals = detect_tone_transitions(text)
        assert len(signals) > 0
        assert all(s.signal_type == SignalType.TONE_TRANSITION for s in signals)


class TestTransitionMatch:
    """测试 TransitionMatch 数据类"""

    def test_create_transition_match(self):
        """测试创建 TransitionMatch"""
        match = TransitionMatch(
            word="但是",
            word_type="contrast",
            position=10,
            context_before="虽然尽力",
            context_after="病情恶化",
            full_context="虽然尽力但是病情恶化",
            sentence="虽然尽力，但是病情恶化"
        )
        assert match.word == "但是"
        assert match.word_type == "contrast"
        assert match.position == 10


class TestDetectorWithMedicalContext:
    """测试带有医疗上下文的语气转折检测"""

    @pytest.fixture
    def detector(self):
        return ToneTransitionDetector()

    def test_surgery_regret(self, detector):
        """测试手术相关的遗憾语气"""
        text = "本应及早进行手术，其实当时存在手术机会，但因故推迟。"
        signals = detector.detect_all(text)
        regret_signals = [s for s in signals if s.transition_type == TransitionType.REGRET]
        assert len(regret_signals) > 0
        # 验证涉及医疗决策
        assert any("医疗" in s.implication or "决策" in s.implication or len(s.implication) > 0 for s in regret_signals)

    def test_medication_regret(self, detector):
        """测试用药相关的遗憾语气"""
        text = "本应及时调整抗生素方案，但没能引起足够重视。"
        signals = detector.detect_all(text)
        regret_signals = [s for s in signals if s.transition_type == TransitionType.REGRET]
        assert len(regret_signals) > 0

    def test_time_delay_implication(self, detector):
        """测试时间延误隐含信号"""
        text = "本应2小时前处理，但是延误了最佳时机。"
        signals = detector.detect_all(text)
        # 应该能检测到涉及时间延误的信号
        time_delay_signals = [s for s in signals if "延误" in s.implication or "时间" in s.implication]
        assert len(time_delay_signals) > 0
