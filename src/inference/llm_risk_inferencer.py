"""
LLM隐含风险推断模块
基于沉默信号和显式信号，使用LLM推断潜在的隐含风险
"""

from __future__ import annotations

import json
import os
import re
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field

from ..models.death_case import (
    SilentSignal,
    ExplicitSignal,
    ImplicitRisk,
    RiskType,
    RiskLevel,
)


@dataclass
class LLMConfig:
    """LLM配置"""
    api_type: str = "openai"  # openai / azure / local
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    model: str = "gpt-3.5-turbo"
    max_tokens: int = 2048
    temperature: float = 0.3
    timeout: int = 60


@dataclass
class InferenceContext:
    """推理上下文"""
    case_id: str
    explicit_signals: List[ExplicitSignal] = field(default_factory=list)
    silent_signals: List[SilentSignal] = field(default_factory=list)
    discussion_text: str = ""


class RiskInferencer:
    """LLM隐含风险推断器"""

    def __init__(self, config: Optional[LLMConfig] = None):
        """
        初始化推断器

        Args:
            config: LLM配置，若为None则从环境变量读取
        """
        self.config = config or self._load_config_from_env()
        self._available = self._check_availability()

    def _load_config_from_env(self) -> LLMConfig:
        """从环境变量加载LLM配置"""
        api_type = os.getenv("LLM_API_TYPE", "openai")
        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
        api_base = os.getenv("OPENAI_API_BASE") or os.getenv("LLM_API_BASE")
        model = os.getenv("LLM_MODEL", "gpt-3.5-turbo")

        return LLMConfig(
            api_type=api_type,
            api_key=api_key,
            api_base=api_base,
            model=model,
        )

    def _check_availability(self) -> bool:
        """检查LLM是否可用"""
        if self.config.api_type == "local":
            return True  # local模式假设可用
        return bool(self.config.api_key)

    def build_prompt(self, context: InferenceContext) -> str:
        """
        构建LLM推理提示词

        Args:
            context: 推理上下文（包含显式信号、沉默信号）

        Returns:
            格式化后的提示词
        """
        # 构建显式信号描述
        explicit_section = ""
        if context.explicit_signals:
            explicit_lines = []
            for i, sig in enumerate(context.explicit_signals, 1):
                sig_type = sig.signal_type.value
                explicit_lines.append(
                    f"{i}. [{sig_type}] {sig.content}\n   上下文：{sig.context}"
                )
            explicit_section = "【显式信号】\n" + "\n".join(explicit_lines)
        else:
            explicit_section = "【显式信号】\n（无）"

        # 构建沉默信号描述
        silent_section = ""
        if context.silent_signals:
            silent_lines = []
            for i, sig in enumerate(context.silent_signals, 1):
                sig_type = sig.signal_type.value
                trans_type = sig.transition_type.value if sig.transition_type else "N/A"
                silent_lines.append(
                    f"{i}. [{sig_type}/{trans_type}] {sig.content}\n"
                    f"   隐含意义：{sig.implication}\n"
                    f"   推断理由：{sig.reasoning}\n"
                    f"   置信度：{sig.confidence:.2f}\n"
                    f"   上下文：{sig.context}"
                )
            silent_section = "【沉默信号】\n" + "\n".join(silent_lines)
        else:
            silent_section = "【沉默信号】\n（无）"

        prompt = f"""你是医院死亡病例质控分析助手，负责从死亡病例讨论记录中推断潜在的隐含风险。

## 任务说明
基于以下显式信号（直接提及的内容）和沉默信号（语气转折、否定语境、空白环节），推断病历讨论中可能存在的隐含风险。

风险类型包括：
- DIAGNOSTIC（诊断风险）：诊断延误、诊断错误、漏诊等
- TREATMENT（治疗风险）：治疗方案不当、用药风险、手术风险等
- COMMUNICATION（沟通风险）：医患沟通不足、家属告知不全等
- PROCESS（流程风险）：流程缺陷、会诊延误、交接班问题等

## 输入信息

{explicit_section}

{silent_section}

## 输出要求

请以JSON数组格式输出推断结果，每条风险包含以下字段：
- risk_type: 风险类型（DIAGNOSTIC/TREATMENT/COMMUNICATION/PROCESS）
- description: 风险描述（50字以内）
- evidence: 支持证据（引用沉默信号内容，用列表）
- confidence: 置信度（0.0-1.0）
- risk_level: 风险等级（HIGH/MEDIUM/LOW）
- suggestion: 改进建议（30字以内）

输出格式示例：
```json
[
  {{
    "risk_type": "TREATMENT",
    "description": "抗感染方案未充分考虑患者肾功能",
    "evidence": ["沉默信号：本应调整剂量但未调整"],
    "confidence": 0.75,
    "risk_level": "MEDIUM",
    "suggestion": "建议用药前评估肾功能，调整剂量"
  }}
]
```

请仅输出JSON数组，不要包含其他文字说明。"""
        return prompt

    def call_llm(self, prompt: str) -> Tuple[bool, str]:
        """
        调用LLM API进行推理

        Args:
            prompt: 提示词

        Returns:
            (是否成功, 响应内容或错误信息)
        """
        if not self._available:
            return False, "LLM API未配置或不可用"

        if self.config.api_type == "openai":
            return self._call_openai(prompt)
        elif self.config.api_type == "azure":
            return self._call_azure(prompt)
        elif self.config.api_type == "local":
            return self._call_local(prompt)
        else:
            return False, f"不支持的API类型: {self.config.api_type}"

    def _call_openai(self, prompt: str) -> Tuple[bool, str]:
        """调用OpenAI兼容API"""
        try:
            import openai
        except ImportError:
            return False, "openai库未安装，请运行: pip install openai"

        try:
            client_params = {
                "api_key": self.config.api_key,
                "max_tokens": self.config.max_tokens,
                "temperature": self.config.temperature,
                "timeout": self.config.timeout,
            }
            if self.config.api_base:
                client_params["base_url"] = self.config.api_base

            client = openai.OpenAI(**client_params)

            response = client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": "你是一个严谨的医疗风险分析助手。"},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
            )

            content = response.choices[0].message.content
            return True, content

        except openai.APIError as e:
            return False, f"OpenAI API错误: {str(e)}"
        except Exception as e:
            return False, f"调用失败: {str(e)}"

    def _call_azure(self, prompt: str) -> Tuple[bool, str]:
        """调用Azure OpenAI API"""
        try:
            import openai
        except ImportError:
            return False, "openai库未安装，请运行: pip install openai"

        try:
            client = openai.AzureOpenAI(
                api_key=self.config.api_key,
                api_version="2024-02-01",
                azure_endpoint=self.config.api_base or "",
                timeout=self.config.timeout,
            )

            response = client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": "你是一个严谨的医疗风险分析助手。"},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
            )

            content = response.choices[0].message.content
            return True, content

        except Exception as e:
            return False, f"Azure API调用失败: {str(e)}"

    def _call_local(self, prompt: str) -> Tuple[bool, str]:
        """调用本地LLM服务（如Ollama）"""
        try:
            import requests
        except ImportError:
            return False, "requests库未安装，请运行: pip install requests"

        try:
            base_url = self.config.api_base or "http://localhost:11434"
            url = f"{base_url}/api/generate"

            response = requests.post(
                url,
                json={
                    "model": self.config.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": self.config.temperature,
                        "num_predict": self.config.max_tokens,
                    }
                },
                timeout=self.config.timeout,
            )

            if response.status_code == 200:
                result = response.json()
                content = result.get("response", "")
                return True, content
            else:
                return False, f"本地LLM返回错误: {response.status_code}"

        except requests.exceptions.Timeout:
            return False, "本地LLM请求超时"
        except Exception as e:
            return False, f"本地LLM调用失败: {str(e)}"

    def parse_llm_response(self, response: str) -> List[Dict[str, Any]]:
        """
        解析LLM输出，提取隐含风险列表

        Args:
            response: LLM原始输出

        Returns:
            风险字典列表
        """
        # 尝试提取JSON数组
        json_str = self._extract_json(response)
        if not json_str:
            return []

        try:
            risks = json.loads(json_str)
            if isinstance(risks, list):
                return risks
            return []
        except json.JSONDecodeError:
            # 尝试修复常见JSON问题
            fixed = self._fix_json(json_str)
            try:
                risks = json.loads(fixed)
                if isinstance(risks, list):
                    return risks
                return []
            except json.JSONDecodeError:
                return []

    def _extract_json(self, text: str) -> Optional[str]:
        """从文本中提取JSON数组"""
        # 尝试匹配 ```json ... ``` 块
        match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
        if match:
            return match.group(1).strip()

        # 尝试直接匹配 [ 开头到 ] 结尾
        match = re.search(r'(\[\s*\{[\s\S]*\}\s*\])', text)
        if match:
            return match.group(1).strip()

        return None

    def _fix_json(self, json_str: str) -> str:
        """修复常见JSON格式问题"""
        # 移除尾部逗号
        json_str = re.sub(r',\s*\}', '}', json_str)
        json_str = re.sub(r',\s*\]', ']', json_str)

        # 修复单引号为双引号
        # 先处理已经用双引号包裹的值中的单引号问题
        json_str = re.sub(r"'([^']*?)'", r'"\1"', json_str)

        return json_str

    def infer_risk_type(self, description: str) -> RiskType:
        """
        判断风险类型

        Args:
            description: 风险描述

        Returns:
            风险类型
        """
        # 关键词映射
        keyword_map = {
            RiskType.DIAGNOSTIC: [
                "诊断", "漏诊", "误诊", "检查", "检验", "影像",
                "病理", "筛查", "鉴别诊断", "依据不足"
            ],
            RiskType.TREATMENT: [
                "治疗", "用药", "剂量", "手术", "麻醉", "输血",
                "抗感染", "化疗", "放疗", "抢救", "方案", "医嘱"
            ],
            RiskType.COMMUNICATION: [
                "沟通", "告知", "知情", "家属", "同意", "解释",
                "说明", "谈话", "签字"
            ],
            RiskType.PROCESS: [
                "流程", "会诊", "转科", "交接", "记录", "报告",
                "审批", "审核", "延误", "超时", "值班"
            ],
        }

        # 统计各类型关键词匹配数
        scores: Dict[RiskType, int] = {rt: 0 for rt in RiskType}

        for risk_type, keywords in keyword_map.items():
            for kw in keywords:
                if kw in description:
                    scores[risk_type] += 1

        # 返回得分最高的类型
        if max(scores.values()) == 0:
            return RiskType.PROCESS  # 默认返回流程风险

        return max(scores, key=scores.get)

    def calculate_confidence(
        self,
        signal_confidences: List[float],
        multi_signal_agreement: bool = False
    ) -> float:
        """
        基于沉默信号的置信度计算风险推断置信度

        Args:
            signal_confidences: 相关沉默信号的置信度列表
            multi_signal_agreement: 是否有多个信号一致

        Returns:
            推断置信度 (0.0-1.0)
        """
        if not signal_confidences:
            return 0.3

        # 基础置信度：信号置信度的加权平均
        base_confidence = sum(signal_confidences) / len(signal_confidences)

        # 如果有多个信号一致，提升置信度
        boost = 0.0
        if multi_signal_agreement and len(signal_confidences) > 1:
            # 检查置信度是否相近（方差小）
            mean = base_confidence
            variance = sum((c - mean) ** 2 for c in signal_confidences) / len(signal_confidences)
            if variance < 0.05:  # 方差小，说明一致
                boost = 0.1

        # 最终置信度
        confidence = min(0.95, base_confidence * 0.8 + 0.2 + boost)
        return round(confidence, 2)

    def determine_risk_level(
        self,
        confidence: float,
        signal_count: int,
        has_high_confidence_signal: bool
    ) -> RiskLevel:
        """
        判断风险等级

        Args:
            confidence: 推断置信度
            signal_count: 相关信号数量
            has_high_confidence_signal: 是否有高置信度沉默信号

        Returns:
            风险等级
        """
        # 高置信度信号 + 多信号支持 = 高风险
        if has_high_confidence_signal and signal_count >= 2:
            return RiskLevel.HIGH

        # 高置信度 或 多信号 = 中风险
        if confidence >= 0.75 or signal_count >= 2:
            return RiskLevel.MEDIUM

        return RiskLevel.LOW

    def infer_from_signals(
        self,
        explicit_signals: List[ExplicitSignal],
        silent_signals: List[SilentSignal],
        case_id: str = "UNKNOWN",
        discussion_text: str = ""
    ) -> List[ImplicitRisk]:
        """
        基于信号列表推断隐含风险

        Args:
            explicit_signals: 显式信号列表
            silent_signals: 沉默信号列表
            case_id: 病例ID
            discussion_text: 原始讨论文本

        Returns:
            隐含风险列表
        """
        # 构建上下文
        context = InferenceContext(
            case_id=case_id,
            explicit_signals=explicit_signals,
            silent_signals=silent_signals,
            discussion_text=discussion_text,
        )

        # 构建提示词
        prompt = self.build_prompt(context)

        # 调用LLM
        success, response = self.call_llm(prompt)
        if not success:
            # LLM不可用，返回空列表，由规则引擎降级处理
            return []

        # 解析响应
        risk_dicts = self.parse_llm_response(response)
        if not risk_dicts:
            return []

        # 转换为ImplicitRisk对象
        risks = []
        for rd in risk_dicts:
            try:
                risk_type = self.infer_risk_type(rd.get("description", ""))
                evidence = rd.get("evidence", [])
                confidences = [s.confidence for s in silent_signals if
                               any(e in s.content or e in s.implication for e in evidence)]

                confidence = rd.get("confidence", 0.5)
                risk_level_str = rd.get("risk_level", "MEDIUM")
                try:
                    risk_level = RiskLevel[risk_level_str.upper()]
                except (KeyError, AttributeError):
                    risk_level = self.determine_risk_level(
                        confidence,
                        len(silent_signals),
                        any(s.confidence >= 0.8 for s in silent_signals)
                    )

                risk = ImplicitRisk(
                    risk_type=risk_type,
                    description=rd.get("description", ""),
                    evidence=evidence,
                    confidence=confidence,
                    risk_level=risk_level,
                    suggestion=rd.get("suggestion", ""),
                )
                risks.append(risk)
            except Exception:
                # 单条解析失败不影响其他条
                continue

        return risks

    def infer(self, context: InferenceContext) -> List[ImplicitRisk]:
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
            discussion_text=context.discussion_text,
        )


def infer_risks(
    explicit_signals: List[ExplicitSignal],
    silent_signals: List[SilentSignal],
    case_id: str = "UNKNOWN",
    config: Optional[LLMConfig] = None
) -> List[ImplicitRisk]:
    """
    便捷函数：基于信号推断隐含风险

    Args:
        explicit_signals: 显式信号列表
        silent_signals: 沉默信号列表
        case_id: 病例ID
        config: LLM配置

    Returns:
        隐含风险列表
    """
    inferrer = RiskInferencer(config)
    return inferrer.infer_from_signals(
        explicit_signals=explicit_signals,
        silent_signals=silent_signals,
        case_id=case_id,
    )
