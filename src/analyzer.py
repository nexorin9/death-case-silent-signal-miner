"""
死亡病例沉默信号分析引擎
整合所有模块，提供统一的分析入口
"""

from __future__ import annotations

import os
from typing import List, Optional, Dict, Any, Union
from dataclasses import dataclass, field
from datetime import datetime

from .models.death_case import (
    DeathCaseDiscussion,
    DeathCaseSilentReport,
    ExplicitSignal,
    SilentSignal,
    ImplicitRisk,
    PatientInfo,
    Participant,
)
from .preprocessors import clean_text, read_pdf_auto
from .extractors import ExplicitSignalExtractor
from .detectors import SilentSignalDetector, SilentSignalReport
from .inference import (
    LLMConfig,
    RiskInferencer,
    RuleBasedInferencer,
    InferenceContext,
)
from .reports import (
    generate_silent_report,
    format_as_markdown,
    format_as_json,
    format_as_html,
    generate_executive_summary,
    ReportGenerator,
)


@dataclass
class AnalysisStats:
    """分析统计信息"""
    total_processed: int = 0
    total_explicit_signals: int = 0
    total_silent_signals: int = 0
    total_implicit_risks: int = 0
    high_risk_count: int = 0
    medium_risk_count: int = 0
    low_risk_count: int = 0
    risk_level_distribution: Dict[str, int] = field(default_factory=dict)
    signal_type_distribution: Dict[str, int] = field(default_factory=dict)
    last_analyzed_time: Optional[str] = None


class DeathCaseAnalyzer:
    """
    死亡病例沉默信号分析引擎

    整合所有模块，提供统一的分析入口：
    - 文本预处理（清洗、PDF读取）
    - 显式信号提取
    - 沉默信号检测（语气转折、否定语境、空白环节）
    - 隐含风险推断（LLM/规则引擎）
    - 报告生成
    """

    def __init__(
        self,
        use_llm: bool = True,
        llm_config: Optional[LLMConfig] = None,
        confidence_threshold: float = 0.5,
        output_format: str = "markdown",
    ):
        """
        初始化分析引擎

        Args:
            use_llm: 是否使用LLM进行风险推断（False则使用规则引擎）
            llm_config: LLM配置（API类型、密钥、模型等）
            confidence_threshold: 沉默信号置信度阈值
            output_format: 默认输出格式 ("markdown", "json", "html")
        """
        self.use_llm = use_llm
        self.llm_config = llm_config
        self.confidence_threshold = confidence_threshold
        self.output_format = output_format

        # 初始化各模块
        self.explicit_extractor = ExplicitSignalExtractor()
        self.silent_detector = SilentSignalDetector(
            confidence_threshold=confidence_threshold
        )

        # 初始化推断器
        if use_llm and llm_config:
            self.risk_inferencer = RiskInferencer(config=llm_config)
        else:
            self.risk_inferencer = RuleBasedInferencer()

        self.report_generator = ReportGenerator(output_format=output_format)

        # 统计信息
        self._stats = AnalysisStats()

    def _preprocess_text(self, text: str) -> str:
        """
        预处理文本

        Args:
            text: 原始文本

        Returns:
            清洗后的文本
        """
        # 清洗文本
        cleaned = clean_text(text)
        return cleaned

    def _preprocess_file(self, file_path: str) -> str:
        """
        从文件读取并预处理文本

        Args:
            file_path: 文件路径（支持.txt, .pdf）

        Returns:
            提取并清洗后的文本
        """
        ext = os.path.splitext(file_path.lower())[1]

        if ext == '.pdf':
            text = read_pdf_auto(file_path)
        elif ext == '.txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
        else:
            raise ValueError(f"不支持的文件类型: {ext}")

        return self._preprocess_text(text)

    def _infer_risks(
        self,
        case_id: str,
        explicit_signals: List[ExplicitSignal],
        silent_signals: List[SilentSignal],
        discussion_text: str,
    ) -> List[ImplicitRisk]:
        """
        推断隐含风险

        Args:
            case_id: 病例ID
            explicit_signals: 显式信号列表
            silent_signals: 沉默信号列表
            discussion_text: 原始讨论文本

        Returns:
            隐含风险列表
        """
        # 构建推理上下文
        context = InferenceContext(
            case_id=case_id,
            explicit_signals=explicit_signals,
            silent_signals=silent_signals,
            discussion_text=discussion_text,
        )

        # 进行推理
        if self.use_llm and isinstance(self.risk_inferencer, RiskInferencer):
            try:
                risks = self.risk_inferencer.infer_from_signals(
                    explicit_signals=explicit_signals,
                    silent_signals=silent_signals,
                )
                # 如果LLM返回空结果，降级到规则引擎
                if not risks:
                    risks = self._fallback_to_rules(explicit_signals, silent_signals)
                return risks
            except Exception:
                # LLM调用失败，降级到规则引擎
                return self._fallback_to_rules(explicit_signals, silent_signals)
        else:
            return self._fallback_to_rules(explicit_signals, silent_signals)

    def _fallback_to_rules(
        self,
        explicit_signals: List[ExplicitSignal],
        silent_signals: List[SilentSignal],
    ) -> List[ImplicitRisk]:
        """
        使用规则引擎推断风险（降级方案）

        Args:
            explicit_signals: 显式信号列表
            silent_signals: 沉默信号列表

        Returns:
            隐含风险列表
        """
        if isinstance(self.risk_inferencer, RuleBasedInferencer):
            return self.risk_inferencer.infer_from_signals(
                explicit_signals=explicit_signals,
                silent_signals=silent_signals,
            )
        else:
            # 如果当前不是规则引擎，创建一个新的
            rule_inferencer = RuleBasedInferencer()
            return rule_inferencer.infer_from_signals(
                explicit_signals=explicit_signals,
                silent_signals=silent_signals,
            )

    def analyze(
        self,
        input_data: Union[str, DeathCaseDiscussion, Dict],
        case_id: Optional[str] = None,
        output_format: Optional[str] = None,
        return_report_object: bool = False,
    ) -> Union[str, DeathCaseSilentReport, Dict]:
        """
        分析死亡病例讨论文本

        Args:
            input_data: 输入数据（文本字符串、DeathCaseDiscussion对象、或包含文本的字典）
            case_id: 病例ID（如果input_data是字符串，需要提供）
            output_format: 输出格式（None则使用默认值）
            return_report_object: 是否返回报告对象（True则返回DeathCaseSilentReport）

        Returns:
            分析报告（格式由output_format决定），或如果return_report_object=True则返回报告对象
        """
        # 解析输入数据
        if isinstance(input_data, str):
            discussion_text = self._preprocess_text(input_data)
            if not case_id:
                case_id = f"case_{datetime.now().strftime('%Y%m%d%H%M%S')}"
            death_case = DeathCaseDiscussion(
                case_id=case_id,
                discussion_text=discussion_text,
            )
        elif isinstance(input_data, DeathCaseDiscussion):
            death_case = input_data
            case_id = death_case.case_id
            death_case.discussion_text = self._preprocess_text(death_case.discussion_text)
        elif isinstance(input_data, dict):
            # 尝试从字典创建DeathCaseDiscussion
            if 'discussion_text' in input_data:
                discussion_text = self._preprocess_text(input_data['discussion_text'])
            else:
                raise ValueError("字典必须包含 'discussion_text' 字段")
            case_id = input_data.get('case_id', case_id or f"case_{datetime.now().strftime('%Y%m%d%H%M%S')}")

            # 构建PatientInfo和Participants（如果有）
            patient_info = PatientInfo()
            if 'patient_info' in input_data:
                patient_info = PatientInfo(**input_data['patient_info'])

            participants = []
            if 'participants' in input_data:
                participants = [Participant(**p) for p in input_data['participants']]

            death_case = DeathCaseDiscussion(
                case_id=case_id,
                discussion_text=discussion_text,
                patient_info=patient_info,
                participants=participants,
                discussion_date=input_data.get('discussion_date'),
            )
        else:
            raise ValueError(f"不支持的输入类型: {type(input_data)}")

        # 提取显式信号
        explicit_signals = self.explicit_extractor.extract_all(death_case.discussion_text)

        # 检测沉默信号
        silent_signals = self.silent_detector.detect_all_signals(death_case.discussion_text)

        # 推断隐含风险
        implicit_risks = self._infer_risks(
            case_id=death_case.case_id,
            explicit_signals=explicit_signals,
            silent_signals=silent_signals,
            discussion_text=death_case.discussion_text,
        )

        # 生成报告
        report = generate_silent_report(
            case_id=death_case.case_id,
            explicit_signals=explicit_signals,
            silent_signals=silent_signals,
            implicit_risks=implicit_risks,
            discussion_text=death_case.discussion_text,
        )

        # 更新统计信息
        self._update_stats(report)

        # 根据返回类型决定返回值
        if return_report_object:
            return report

        # 格式化输出
        fmt = output_format or self.output_format
        if fmt == "json":
            return format_as_json(report)
        elif fmt == "html":
            return format_as_html(report)
        else:
            return format_as_markdown(report)

    def analyze_file(
        self,
        file_path: str,
        output_format: Optional[str] = None,
        return_report_object: bool = False,
    ) -> Union[str, DeathCaseSilentReport, Dict]:
        """
        分析死亡病例讨论文件

        Args:
            file_path: 文件路径（支持.txt, .pdf）
            output_format: 输出格式
            return_report_object: 是否返回报告对象

        Returns:
            分析报告
        """
        # 读取并预处理文件
        discussion_text = self._preprocess_file(file_path)

        # 从文件名生成case_id
        case_id = os.path.splitext(os.path.basename(file_path))[0]

        return self.analyze(
            input_data=discussion_text,
            case_id=case_id,
            output_format=output_format,
            return_report_object=return_report_object,
        )

    def analyze_batch(
        self,
        inputs: List[Union[str, DeathCaseDiscussion, Dict]],
        case_ids: Optional[List[str]] = None,
        output_format: Optional[str] = None,
        return_report_objects: bool = False,
    ) -> List[Union[str, DeathCaseSilentReport, Dict]]:
        """
        批量分析多份死亡病例讨论

        Args:
            inputs: 输入数据列表
            case_ids: 病例ID列表（与inputs一一对应）
            output_format: 输出格式
            return_report_objects: 是否返回报告对象列表

        Returns:
            分析报告列表
        """
        results = []

        for i, input_data in enumerate(inputs):
            case_id = None
            if case_ids and i < len(case_ids):
                case_id = case_ids[i]

            try:
                result = self.analyze(
                    input_data=input_data,
                    case_id=case_id,
                    output_format=output_format,
                    return_report_object=return_report_objects,
                )
                results.append(result)
            except Exception as e:
                # 如果单个分析失败，记录错误并继续
                error_msg = f"分析失败: {str(e)}"
                if return_report_objects:
                    # 返回一个包含错误信息的报告对象
                    error_report = DeathCaseSilentReport(
                        case_id=case_id or f"case_{i}",
                        summary=f"分析失败: {str(e)}",
                    )
                    results.append(error_report)
                else:
                    results.append(f"错误: {error_msg}")

        return results

    def get_stats(self) -> AnalysisStats:
        """
        获取分析统计信息

        Returns:
            分析统计信息对象
        """
        return self._stats

    def _update_stats(self, report: DeathCaseSilentReport) -> None:
        """
        更新内部统计信息

        Args:
            report: 分析报告
        """
        self._stats.total_processed += 1
        self._stats.total_explicit_signals += report.total_explicit
        self._stats.total_silent_signals += report.total_silent
        self._stats.total_implicit_risks += report.total_risks
        self._stats.last_analyzed_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 统计风险等级分布
        for risk in report.implicit_risks:
            level = risk.risk_level.value
            self._stats.risk_level_distribution[level] = \
                self._stats.risk_level_distribution.get(level, 0) + 1

            if level == "HIGH":
                self._stats.high_risk_count += 1
            elif level == "MEDIUM":
                self._stats.medium_risk_count += 1
            elif level == "LOW":
                self._stats.low_risk_count += 1

        # 统计信号类型分布
        for signal in report.silent_signals:
            signal_type = signal.signal_type.value
            self._stats.signal_type_distribution[signal_type] = \
                self._stats.signal_type_distribution.get(signal_type, 0) + 1

    def reset_stats(self) -> None:
        """重置统计信息"""
        self._stats = AnalysisStats()

    def analyze_with_summary(
        self,
        input_data: Union[str, DeathCaseDiscussion, Dict],
        case_id: Optional[str] = None,
        output_format: Optional[str] = None,
    ) -> tuple:
        """
        分析并返回报告和执行摘要

        Args:
            input_data: 输入数据
            case_id: 病例ID
            output_format: 输出格式

        Returns:
            (报告字符串, 执行摘要字符串)
        """
        report = self.analyze(
            input_data=input_data,
            case_id=case_id,
            output_format=output_format,
            return_report_object=True,
        )

        summary = generate_executive_summary(report)

        # 根据格式生成报告字符串
        fmt = output_format or self.output_format
        if fmt == "json":
            report_str = format_as_json(report)
        elif fmt == "html":
            report_str = format_as_html(report)
        else:
            report_str = format_as_markdown(report)

        return report_str, summary


# 便捷函数

def analyze_death_case(
    text: str,
    case_id: Optional[str] = None,
    use_llm: bool = False,
    output_format: str = "markdown",
) -> str:
    """
    便捷函数：分析死亡病例讨论文本

    Args:
        text: 死亡病例讨论文本
        case_id: 病例ID
        use_llm: 是否使用LLM
        output_format: 输出格式

    Returns:
        分析报告
    """
    analyzer = DeathCaseAnalyzer(use_llm=use_llm)
    return analyzer.analyze(
        input_data=text,
        case_id=case_id,
        output_format=output_format,
    )


def analyze_death_case_file(
    file_path: str,
    use_llm: bool = False,
    output_format: str = "markdown",
) -> str:
    """
    便捷函数：分析死亡病例讨论文件

    Args:
        file_path: 文件路径
        use_llm: 是否使用LLM
        output_format: 输出格式

    Returns:
        分析报告
    """
    analyzer = DeathCaseAnalyzer(use_llm=use_llm)
    return analyzer.analyze_file(
        file_path=file_path,
        output_format=output_format,
    )