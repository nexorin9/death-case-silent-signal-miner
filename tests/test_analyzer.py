"""
测试主分析引擎
"""
import pytest
from src.analyzer import (
    DeathCaseAnalyzer,
    AnalysisStats,
    analyze_death_case,
    analyze_death_case_file,
)
from src.models.death_case import DeathCaseDiscussion, PatientInfo, Participant


class TestDeathCaseAnalyzer:
    """测试 DeathCaseAnalyzer 类"""

    @pytest.fixture
    def analyzer(self):
        """创建分析器实例（使用规则引擎）"""
        return DeathCaseAnalyzer(use_llm=False)

    @pytest.fixture
    def sample_text(self):
        """死亡病例讨论样例文本"""
        return """
        死亡病例讨论记录

        医生A：患者入院后完善检查，确诊为胃癌晚期。
        主任：建议行胃癌根治术，但患者家属拒绝手术，要求保守治疗。
        医生B：入院后第3天患者出现肺部感染，给予抗感染治疗。
        医生C：术后第2天患者病情恶化，出现消化道出血，给予输血治疗。
        主任：考虑过介入止血方案，但没有采用。本应及早手术，其实当时存在机会。
        医生D：应该及时请会诊，但没有引起足够重视。最终抢救无效，患者死亡。

        讨论时间：2024年1月15日
        参与人：主任、医生A、医生B、医生C、医生D
        """

    def test_analyze_string_input(self, analyzer, sample_text):
        """测试字符串输入分析"""
        report = analyzer.analyze(sample_text, case_id="test_001")
        assert report  # 报告不为空
        assert len(report) > 0

    def test_analyze_dict_input(self, analyzer):
        """测试字典输入分析"""
        input_dict = {
            "case_id": "test_002",
            "discussion_text": "患者入院后确诊为肺癌，给予化疗。本应早期干预，其实当时有机会手术。"
        }
        report = analyzer.analyze(input_dict)
        assert report

    def test_analyze_death_case_object(self, analyzer, sample_text):
        """测试 DeathCaseDiscussion 对象输入"""
        death_case = DeathCaseDiscussion(
            case_id="test_003",
            discussion_text=sample_text,
        )
        report = analyzer.analyze(death_case)
        assert report

    def test_analyze_return_report_object(self, analyzer, sample_text):
        """测试返回报告对象"""
        report_obj = analyzer.analyze(
            sample_text,
            case_id="test_004",
            return_report_object=True
        )
        assert hasattr(report_obj, 'case_id')
        assert hasattr(report_obj, 'explicit_signals')
        assert hasattr(report_obj, 'silent_signals')
        assert hasattr(report_obj, 'implicit_risks')

    def test_analyze_with_markdown_format(self, analyzer, sample_text):
        """测试 Markdown 格式输出"""
        report = analyzer.analyze(
            sample_text,
            case_id="test_005",
            output_format="markdown"
        )
        assert "#" in report or "死亡" in report or "病例" in report

    def test_analyze_with_json_format(self, analyzer, sample_text):
        """测试 JSON 格式输出"""
        report = analyzer.analyze(
            sample_text,
            case_id="test_006",
            output_format="json"
        )
        assert '"case_id"' in report or 'case_id' in report

    def test_analyze_with_html_format(self, analyzer, sample_text):
        """测试 HTML 格式输出"""
        report = analyzer.analyze(
            sample_text,
            case_id="test_007",
            output_format="html"
        )
        assert "<" in report and ">" in report

    def test_batch_analysis(self, analyzer, sample_text):
        """测试批量分析"""
        inputs = [
            {"case_id": "batch_001", "discussion_text": sample_text},
            {"case_id": "batch_002", "discussion_text": sample_text},
        ]
        results = analyzer.analyze_batch(inputs)
        assert len(results) == 2

    def test_get_stats(self, analyzer, sample_text):
        """测试获取统计信息"""
        analyzer.reset_stats()
        analyzer.analyze(sample_text, case_id="stat_test")
        stats = analyzer.get_stats()
        assert stats.total_processed == 1
        assert stats.total_explicit_signals >= 0
        assert stats.total_silent_signals >= 0

    def test_reset_stats(self, analyzer, sample_text):
        """测试重置统计信息"""
        analyzer.analyze(sample_text, case_id="reset_test")
        analyzer.reset_stats()
        stats = analyzer.get_stats()
        assert stats.total_processed == 0

    def test_invalid_input_type(self, analyzer):
        """测试无效输入类型"""
        with pytest.raises(ValueError):
            analyzer.analyze(12345)  # 不支持的类型

    def test_missing_discussion_text(self, analyzer):
        """测试缺少 discussion_text"""
        with pytest.raises(ValueError):
            analyzer.analyze({"case_id": "test"})  # 缺少 discussion_text

    def test_analyze_with_summary(self, analyzer, sample_text):
        """测试分析并返回摘要"""
        report_str, summary = analyzer.analyze_with_summary(
            sample_text,
            case_id="summary_test"
        )
        assert report_str
        assert summary


class TestAnalysisStats:
    """测试 AnalysisStats 数据类"""

    def test_create_stats(self):
        """测试创建统计对象"""
        stats = AnalysisStats()
        assert stats.total_processed == 0
        assert stats.total_explicit_signals == 0
        assert stats.total_silent_signals == 0
        assert stats.total_implicit_risks == 0

    def test_stats_with_values(self):
        """测试带值的统计对象"""
        stats = AnalysisStats(
            total_processed=5,
            total_explicit_signals=20,
            total_silent_signals=15,
            total_implicit_risks=3,
            high_risk_count=2,
            medium_risk_count=1,
            low_risk_count=0
        )
        assert stats.total_processed == 5
        assert stats.total_explicit_signals == 20


class TestConvenienceFunctions:
    """测试便捷函数"""

    def test_analyze_death_case(self):
        """测试 analyze_death_case 便捷函数"""
        text = "患者入院后确诊，给予治疗。本应早期干预。"
        report = analyze_death_case(text, case_id="convenience_test")
        assert report
        assert len(report) > 0


class TestAnalyzerWithDifferentConfidenceThresholds:
    """测试不同置信度阈值的分析"""

    @pytest.fixture
    def sample_text(self):
        return """
        医生A：患者入院后完善检查。
        主任：本应及早手术，但延误了。
        医生B：虽然尽力了，但是情况还是恶化了。
        """

    def test_confidence_threshold_high(self, sample_text):
        """测试高置信度阈值"""
        analyzer = DeathCaseAnalyzer(use_llm=False, confidence_threshold=0.8)
        report_obj = analyzer.analyze(
            sample_text,
            case_id="high_threshold",
            return_report_object=True
        )
        # 高置信度阈值应该过滤掉低置信度信号
        # 但至少应该有信号
        assert report_obj is not None

    def test_confidence_threshold_low(self, sample_text):
        """测试低置信度阈值"""
        analyzer = DeathCaseAnalyzer(use_llm=False, confidence_threshold=0.3)
        report_obj = analyzer.analyze(
            sample_text,
            case_id="low_threshold",
            return_report_object=True
        )
        assert report_obj is not None


class TestAnalyzerErrorHandling:
    """测试分析器的错误处理"""

    @pytest.fixture
    def analyzer(self):
        return DeathCaseAnalyzer(use_llm=False)

    def test_empty_text_handling(self, analyzer):
        """测试空文本处理"""
        # 空文本会导致验证错误，这是预期行为
        with pytest.raises(Exception):
            analyzer.analyze(
                "",
                case_id="empty_test",
                return_report_object=True
            )

    def test_malformed_dict_handling(self, analyzer):
        """测试格式错误的字典处理"""
        with pytest.raises(ValueError):
            analyzer.analyze({"invalid": "data"})


class TestAnalyzerWithPatientInfo:
    """测试带患者信息的分析"""

    @pytest.fixture
    def analyzer(self):
        return DeathCaseAnalyzer(use_llm=False)

    @pytest.fixture
    def sample_text(self):
        return """
        死亡病例讨论记录
        医生A：患者入院后完善检查，确诊为胃癌晚期。
        主任：建议行手术，但家属拒绝。最终抢救无效，患者死亡。
        """

    def test_analyze_with_patient_info(self, analyzer, sample_text):
        """测试带患者信息的分析"""
        patient_info = PatientInfo(
            age=65,
            gender="男",
            admission_diagnosis="胃癌晚期",
            department="肿瘤科"
        )
        participants = [
            Participant(name="主任", role="主持人", department="肿瘤科"),
            Participant(name="医生A", role="主治医师", department="肿瘤科"),
        ]
        death_case = DeathCaseDiscussion(
            case_id="patient_info_test",
            discussion_text=sample_text,
            patient_info=patient_info,
            participants=participants,
        )
        report = analyzer.analyze(death_case)
        assert report
