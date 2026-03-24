# 死亡病例沉默信号挖掘器

Death Case Silent Signal Miner - 从死亡病例讨论记录中挖掘隐含风险信号。

## 项目背景

在死亡病例讨论中，医生们常常会使用语气转折词（"虽然"、"但是"、"本应"等）来表达一些**没有明说但隐含**的风险信息和决策教训。这些"沉默的信号"往往蕴含着宝贵的临床经验，但传统的质控方式难以系统性地捕获和分析这些信息。

本工具通过 NLP/LLM 技术，系统性地分析死亡病例讨论文本，自动提取：
- **显式信号**：治疗决策、用药选择、手术指征等直接陈述
- **沉默信号**：语气转折、否定语境、空白环节等隐含信息
- **隐含风险**：基于沉默信号推断的潜在风险和建议

## 功能特性

- **PDF/文本读取**：支持从 PDF 文件或纯文本中提取死亡病例讨论记录
- **显式信号提取**：自动识别讨论中的决策步骤、治疗选择、时间节点
- **沉默信号检测**：
  - 语气转折词检测（遗憾型、回避型、矛盾型、淡化型）
  - 否定语境分析（本应讨论但被跳过的事项）
  - 空白环节识别（应该有但未讨论的标准环节）
- **隐含风险推断**：基于沉默信号推断潜在风险，支持 LLM 和规则引擎两种模式
- **多格式报告**：生成 Markdown/JSON/HTML 格式的结构化报告

## 技术栈

- Python 3.9+
- pdfplumber（PDF 文本提取）
- jieba（中文分词）
- sklearn（文本处理）
- openai / 兼容 LLM API（隐含风险推断）
- Flask（Web 界面）

## 安装

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 命令行分析单文件

```bash
# 分析文本文件
python -m src.cli.cli --input data/sample_cases/sample_case_01.txt --output ./reports

# 分析 PDF 文件
python -m src.cli.cli --input case.pdf --output ./reports

# 批量分析整个目录
python -m src.cli.cli --input data/sample_cases/ --output ./reports --batch
```

### 2. Python API 使用

```python
from src.analyzer import DeathCaseAnalyzer

# 初始化分析器（使用规则引擎，不依赖 LLM）
analyzer = DeathCaseAnalyzer(use_llm=False)

# 分析文本
report = analyzer.analyze("死亡病例讨论文本内容")
print(report.summary)

# 分析文件
report = analyzer.analyze_file("path/to/case.txt")
print(report.summary)

# 批量分析
reports = analyzer.analyze_batch(["case1.txt", "case2.txt"])
for r in reports:
    print(r.summary)
```

### 3. Web 界面

```bash
# 启动 Web 服务
python web/app.py

# 访问 http://localhost:5000
```

### 4. LLM 增强分析（可选）

```bash
# 使用 OpenAI LLM 进行风险推断
python -m src.cli.cli --input case.txt --llm openai --api-key YOUR_API_KEY

# 使用本地 LLM（如 Ollama）
python -m src.cli.cli --input case.txt --llm local --model ollama/llama3
```

## 命令行参数

```
用法: death-signal-miner [选项]

死亡病例沉默信号挖掘器 - 从死亡病例讨论记录中挖掘隐含风险信号

必需参数:
  -i, --input PATH          输入文件路径（.txt 或 .pdf）或目录路径

可选参数:
  -o, --output DIR          输出目录路径（默认: ./output）
  -f, --format FORMAT       输出格式: markdown/json/html（默认: markdown）
  -b, --batch               批量处理模式
  -c, --confidence FLOAT    沉默信号置信度阈值（默认: 0.5）
  -v, --verbose             显示详细输出
  --stats                    分析完成后显示统计信息

LLM 相关参数:
  --llm TYPE                LLM API 类型: openai/azure/local/none（默认: none）
  --api-key KEY             API 密钥
  --model NAME              模型名称（默认: gpt-4）
  --base-url URL            API 基础 URL（用于 Azure 或自托管 API）
  --api-version VERSION     API 版本（用于 Azure OpenAI）

示例:
  # 分析单个文本文件
  python -m src.cli.cli --input case1.txt --output ./reports

  # 批量分析目录
  python -m src.cli.cli --input ./cases --batch --output ./reports

  # 使用 JSON 格式输出
  python -m src.cli.cli --input case1.txt --format json --output ./reports

  # 使用 LLM 进行风险推断
  python -m src.cli.cli --input case1.txt --llm openai --api-key YOUR_KEY

  # 使用本地 LLM
  python -m src.cli.cli --input case1.txt --llm local --model ollama/llama3
```

## 输出报告示例

分析完成后，生成的结构化报告包含以下部分：

### Markdown 格式报告示例

```markdown
# 死亡病例『沉默的证词』分析报告

**病例ID**: case_001
**生成时间**: 2026-03-24 10:30

---

## 执行摘要

发现 5 条显式信号；推断 12 条沉默信号；识别 3 项隐含风险（其中 2 项高风险、1 项中风险）。

## 统计概览

- 显式信号: 5 条
- 沉默信号: 12 条
- 隐含风险: 3 项
  - 高风险: 2 项
  - 中风险: 1 项

---

## 隐含风险详情

### 1. 🔴 高风险: 涉及关键医疗措施，存在较高风险

- **风险类型**: TREATMENT
- **置信度**: 0.95
- **改进建议**: 建议重点复盘相关医疗决策
- **支持证据**:
  - [TONE_TRANSITION] 涉及医疗决策
  - [GAP] 手术指征讨论不明确

---

## 沉默信号详情

### 1. [语气转折] 本应

- **隐含意义**: 涉及医疗决策
- **置信度**: 0.85
- **推断理由**: 使用'本应'表示对未做到事项的遗憾，暗示存在处置不当
- **上下文**: ...我觉得本应该请外科会诊的，但是当时考虑到患者年龄较大...
- **语气转折类型**: 遗憾型（本来应该...）

---

## 显式信号详情

### 治疗决策 (2 条)

**1. 手术**
- 上下文: ...就没有进行手术探查
- 置信度: 0.90

**2. 急诊PCI**
- 上下文: 心内科会诊后建议急诊PCI
- 置信度: 0.90

---

*本报告由死亡病例沉默信号挖掘器自动生成*
```

## 项目结构

```
death-case-silent-signal-miner/
├── README.md
├── requirements.txt
├── .gitignore
├── buymeacoffee.png
├── src/
│   ├── __init__.py
│   ├── analyzer.py           # 主分析引擎
│   ├── models/               # 数据模型
│   │   ├── __init__.py
│   │   └── death_case.py     # DeathCaseDiscussion, SilentSignal, ImplicitRisk 等
│   ├── preprocessors/        # 文本预处理
│   │   ├── __init__.py
│   │   ├── text_cleaner.py   # 文本清洗、分句
│   │   └── pdf_reader.py     # PDF 读取
│   ├── extractors/           # 显式信号提取
│   │   ├── __init__.py
│   │   └── explicit_signal_extractor.py
│   ├── detectors/            # 沉默信号检测
│   │   ├── __init__.py
│   │   ├── tone_transition_detector.py   # 语气转折检测
│   │   ├── negation_detector.py          # 否定语境分析
│   │   ├── gap_detector.py                # 空白环节识别
│   │   └── silent_signal_detector.py      # 综合检测器
│   ├── inference/             # 隐含风险推断
│   │   ├── __init__.py
│   │   ├── llm_risk_inferencer.py         # LLM 推断
│   │   └── rule_based_inferencer.py       # 规则引擎推断
│   ├── reports/              # 报告生成
│   │   ├── __init__.py
│   │   └── report_generator.py
│   └── cli/                  # 命令行工具
│       ├── __init__.py
│       └── cli.py
├── web/                      # Web 界面
│   ├── app.py
│   └── templates/
│       └── index.html
├── data/
│   └── sample_cases/         # 示例数据
│       ├── sample_case_01.txt ~ sample_case_10.txt
│       └── ground_truth.json
└── tests/                    # 单元测试
    ├── test_tone_transition_detector.py
    ├── test_negation_detector.py
    ├── test_gap_detector.py
    ├── test_explicit_signal_extractor.py
    └── test_analyzer.py
```

## 开发指南

### 如何扩展检测规则

项目采用模块化设计，方便扩展新的检测规则。

#### 1. 添加新的语气转折词

编辑 `src/detectors/tone_transition_detector.py` 中的 `TONE_TRANSITION_WORDS` 字典：

```python
TONE_TRANSITION_WORDS = {
    "concession": [
        "虽然", "尽管", "虽说", "固然", "诚然",
        # 添加新的让步词
        "就是说", "即便如此",
    ],
    "regret": [
        "本应", "本该", "本可以", "应该",
        # 添加新的遗憾词
        "悔不当初", "追悔莫及",
    ],
    # ... 其他类别
}
```

#### 2. 添加新的否定词

编辑 `src/detectors/negation_detector.py` 中的 `NEGATION_WORDS` 字典：

```python
NEGATION_WORDS = {
    "strong_negation": [
        "没有", "未曾", "不曾", "未能",
        # 添加新的强否定词
        "压根没有", "完全没有",
    ],
    "weak_negation": [
        "不太", "不怎么", "不怎么",
        # 添加新的弱否定词
        "似乎没有", "好像没",
    ],
}
```

#### 3. 添加新的空白环节

编辑 `src/detectors/gap_detector.py` 中的 `STANDARD_CHECKLIST`：

```python
STANDARD_CHECKLIST = [
    # 现有环节...
    "入院评估",
    "诊断依据",
    "治疗方案讨论",
    # 添加新环节
    "营养评估",
    "康复计划",
    "随访安排",
]
```

#### 4. 自定义风险推断规则

编辑 `src/inference/rule_based_inferencer.py` 中的规则库：

```python
RISK_RULES = [
    {
        "condition": lambda s: s.signal_type == SignalType.TONE_TRANSITION
                              and s.transition_type == TransitionType.REGRET
                              and "手术" in s.context,
        "risk_type": RiskType.TREATMENT,
        "risk_level": RiskLevel.HIGH,
        "suggestion": "建议复盘手术决策过程",
    },
    # 添加新规则
    {
        "condition": lambda s: s.signal_type == SignalType.NEGATION
                              and "用药" in s.context,
        "risk_type": RiskType.TREATMENT,
        "risk_level": RiskLevel.MEDIUM,
        "suggestion": "建议审查用药合理性",
    },
]
```

### 运行测试

```bash
# 运行所有测试
pytest

# 运行特定测试
pytest tests/test_tone_transition_detector.py -v

# 带覆盖率
pytest --cov=src tests/
```

### 性能基准测试

```bash
python benchmark.py
```

## 常见问题

### Q: 分析结果不准确怎么办？

A: 可以通过以下方式优化：
1. 调整置信度阈值：`--confidence 0.3` 降低阈值可检测更多信号
2. 扩展关键词库：参考「开发指南」添加领域特定的词汇
3. 使用 LLM 推断：`--llm openai --api-key YOUR_KEY` 可获得更智能的推断

### Q: 支持 PDF 扫描件吗？

A: 支持。需要安装 OCR 依赖（tesseract），或在预处理阶段手动转换为文本。

### Q: 如何处理大量文件？

A: 使用批量模式：
```bash
python -m src.cli.cli --input ./cases/ --batch --output ./reports --stats
```

### Q: LLM API 不可用时会怎样？

A: 系统会自动降级到规则引擎模式，确保分析仍能完成。

### Q: 如何只获取执行摘要？

```python
from src.reports import generate_executive_summary

summary = generate_executive_summary(report)
print(summary)
```

## 适用场景

- 质控科：发现死亡讨论中被忽略的教训
- 教学培训：培训年轻医生的临床决策能力
- 病案管理：规范化死亡病例讨论记录
- 持续改进：积累临床经验，支持质量改进

## 注意事项

- 本工具仅作为辅助分析工具，最终判断需由专业人士做出
- 分析结果仅供参考，不作为医疗决策依据
- 请确保输入数据已进行适当脱敏处理

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
