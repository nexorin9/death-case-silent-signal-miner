"""
死亡病例讨论数据模型
定义 DeathCaseDiscussion、ExplicitSignal、SilentSignal、ImplicitRisk、DeathCaseSilentReport
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional, List
from pydantic import BaseModel, Field, field_validator


class SignalType(str, Enum):
    """信号类型枚举"""
    # 显式信号类型
    DECISION = "DECISION"               # 治疗决策
    TREATMENT = "TREATMENT"             # 治疗选择
    TIME_POINT = "TIME_POINT"           # 时间节点
    COMPLICATION = "COMPLICATION"       # 并发症
    OUTCOME = "OUTCOME"                 # 患者结局
    # 沉默信号类型
    TONE_TRANSITION = "TONE_TRANSITION" # 语气转折
    NEGATION = "NEGATION"               # 否定语境
    GAP = "GAP"                         # 空白环节


class TransitionType(str, Enum):
    """语气转折类型"""
    REGRET = "REGRET"       # 遗憾型：本来应该...
    EVASION = "EVASION"     # 回避型：没有正面讨论...
    CONTRADICTION = "CONTRADICTION"  # 矛盾型：说了...但又...
    DOWNTONE = "DOWNTONE"   # 淡化型：虽然...但问题不大


class RiskType(str, Enum):
    """隐含风险类型"""
    DIAGNOSTIC = "DIAGNOSTIC"       # 诊断风险
    TREATMENT = "TREATMENT"         # 治疗风险
    COMMUNICATION = "COMMUNICATION" # 沟通风险
    PROCESS = "PROCESS"             # 流程风险


class RiskLevel(str, Enum):
    """风险等级"""
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class PatientInfo(BaseModel):
    """患者基本信息"""
    age: Optional[int] = Field(None, description="年龄")
    gender: Optional[str] = Field(None, description="性别")
    admission_diagnosis: Optional[str] = Field(None, description="入院诊断")
    department: Optional[str] = Field(None, description="科室")


class Participant(BaseModel):
    """讨论参与人"""
    name: Optional[str] = Field(None, description="姓名")
    role: Optional[str] = Field(None, description="角色（主任/主治/住院等）")
    department: Optional[str] = Field(None, description="科室")


class DeathCaseDiscussion(BaseModel):
    """死亡病例讨论记录"""
    case_id: str = Field(..., description="病例唯一标识")
    patient_info: PatientInfo = Field(default_factory=PatientInfo, description="患者信息")
    discussion_text: str = Field(..., description="讨论文本内容")
    discussion_date: Optional[str] = Field(None, description="讨论日期")
    participants: List[Participant] = Field(default_factory=list, description="参与人列表")

    @field_validator("case_id")
    @classmethod
    def case_id_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("case_id 不能为空")
        return v.strip()

    @field_validator("discussion_text")
    @classmethod
    def discussion_text_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("discussion_text 不能为空")
        return v


class ExplicitSignal(BaseModel):
    """显式信号：直接从文本中明确提取的信号"""
    signal_type: SignalType = Field(..., description="信号类型")
    content: str = Field(..., description="信号内容")
    context: str = Field(..., description="上下文（周围文本）")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="置信度")
    time_point: Optional[str] = Field(None, description="关联时间节点")

    @field_validator("confidence")
    @classmethod
    def confidence_range(cls, v: float) -> float:
        return max(0.0, min(1.0, v))


class SilentSignal(BaseModel):
    """沉默信号：从语气转折、否定语境、空白环节中推断的隐含信号"""
    signal_type: SignalType = Field(..., description="信号类型")
    content: str = Field(..., description="原始表述")
    implication: str = Field(..., description="隐含意义/推断含义")
    confidence: float = Field(default=0.5, ge=0.0, le=1.0, description="推断置信度")
    reasoning: str = Field(..., description="推断理由")
    context: str = Field(..., description="上下文（周围文本）")
    transition_type: Optional[TransitionType] = Field(None, description="语气转折类型（针对语气转折信号）")

    @field_validator("confidence")
    @classmethod
    def confidence_range(cls, v: float) -> float:
        return max(0.0, min(1.0, v))


class ImplicitRisk(BaseModel):
    """隐含风险：基于沉默信号推断的潜在风险"""
    risk_type: RiskType = Field(..., description="风险类型")
    description: str = Field(..., description="风险描述")
    evidence: List[str] = Field(default_factory=list, description="支持证据（沉默信号列表）")
    confidence: float = Field(default=0.5, ge=0.0, le=1.0, description="推断置信度")
    risk_level: RiskLevel = Field(default=RiskLevel.MEDIUM, description="风险等级")
    suggestion: str = Field(..., description="改进建议")

    @field_validator("confidence")
    @classmethod
    def confidence_range(cls, v: float) -> float:
        return max(0.0, min(1.0, v))


class DeathCaseSilentReport(BaseModel):
    """死亡病例『沉默的证词』综合报告"""
    case_id: str = Field(..., description="病例唯一标识")
    report_date: str = Field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"), description="报告生成时间")
    explicit_signals: List[ExplicitSignal] = Field(default_factory=list, description="显式信号列表")
    silent_signals: List[SilentSignal] = Field(default_factory=list, description="沉默信号列表")
    implicit_risks: List[ImplicitRisk] = Field(default_factory=list, description="隐含风险列表")
    summary: str = Field(default="", description="总结")
    total_explicit: int = Field(default=0, description="显式信号总数")
    total_silent: int = Field(default=0, description="沉默信号总数")
    total_risks: int = Field(default=0, description="隐含风险总数")

    @field_validator("summary")
    @classmethod
    def summary_not_empty(cls, v: str) -> str:
        return v or ""

    def build_summary(self) -> str:
        """自动构建总结"""
        parts = []
        if self.total_explicit > 0:
            parts.append(f"发现 {self.total_explicit} 条显式信号")
        if self.total_silent > 0:
            parts.append(f"推断 {self.total_silent} 条沉默信号")
        if self.total_risks > 0:
            high_risks = sum(1 for r in self.implicit_risks if r.risk_level == RiskLevel.HIGH)
            parts.append(f"识别 {self.total_risks} 项隐含风险（其中 {high_risks} 项为高风险）")
        if not parts:
            return "未检测到明显信号"
        return "；".join(parts) + "。"
