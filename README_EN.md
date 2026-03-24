# Death Case Silent Signal Miner

Death Case Silent Signal Miner - Mining implicit risk signals from death case discussion records.

## Project Background

During death case discussions, doctors frequently use tone transition words ("although," "but," "should have," etc.) to express **unspoken but implicit** risk information and decision lessons. These "silent signals" often contain valuable clinical experience, but traditional quality control methods are unable to systematically capture and analyze this information.

This tool uses NLP/LLM technology to systematically analyze death case discussion texts and automatically extracts:
- **Explicit signals**: Treatment decisions, medication choices, surgical indications, and other direct statements
- **Silent signals**: Tone transitions, negation contexts, missing steps, and other implicit information
- **Implicit risks**: Potential risks and suggestions inferred from silent signals

## Features

- **PDF/Text reading**: Extract death case discussion records from PDF files or plain text
- **Explicit signal extraction**: Automatically identify decision steps, treatment choices, and time points in discussions
- **Silent signal detection**:
  - Tone transition word detection (regret type, avoidance type, contradiction type, downplaying type)
  - Negation context analysis (topics that should have been discussed but were skipped)
  - Missing step identification (standard steps that should have been discussed but weren't)
- **Implicit risk inference**: Infer potential risks based on silent signals, supporting both LLM and rule engine modes
- **Multi-format reports**: Generate structured reports in Markdown/JSON/HTML formats

## Tech Stack

- Python 3.9+
- pdfplumber (PDF text extraction)
- jieba (Chinese word segmentation)
- sklearn (text processing)
- openai / compatible LLM API (implicit risk inference)
- Flask (Web interface)

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. CLI - Analyze a single file

```bash
# Analyze text file
python -m src.cli.cli --input data/sample_cases/sample_case_01.txt --output ./reports

# Analyze PDF file
python -m src.cli.cli --input case.pdf --output ./reports

# Batch analyze entire directory
python -m src.cli.cli --input data/sample_cases/ --output ./reports --batch
```

### 2. Python API Usage

```python
from src.analyzer import DeathCaseAnalyzer

# Initialize analyzer (using rule engine, no LLM dependency)
analyzer = DeathCaseAnalyzer(use_llm=False)

# Analyze text
report = analyzer.analyze("Death case discussion text content")
print(report.summary)

# Analyze file
report = analyzer.analyze_file("path/to/case.txt")
print(report.summary)

# Batch analyze
reports = analyzer.analyze_batch(["case1.txt", "case2.txt"])
for r in reports:
    print(r.summary)
```

### 3. Web Interface

```bash
# Start web service
python web/app.py

# Access http://localhost:5000
```

### 4. LLM Enhanced Analysis (Optional)

```bash
# Use OpenAI LLM for risk inference
python -m src.cli.cli --input case.txt --llm openai --api-key YOUR_API_KEY

# Use local LLM (e.g., Ollama)
python -m src.cli.cli --input case.txt --llm local --model ollama/llama3
```

## CLI Arguments

```
Usage: death-signal-miner [options]

Death Case Silent Signal Miner - Mining implicit risk signals from death case discussion records

Required arguments:
  -i, --input PATH          Input file path (.txt or .pdf) or directory path

Optional arguments:
  -o, --output DIR         Output directory path (default: ./output)
  -f, --format FORMAT      Output format: markdown/json/html (default: markdown)
  -b, --batch              Batch processing mode
  -c, --confidence FLOAT  Silent signal confidence threshold (default: 0.5)
  -v, --verbose            Show detailed output
  --stats                   Show statistics after analysis

LLM related arguments:
  --llm TYPE                LLM API type: openai/azure/local/none (default: none)
  --api-key KEY             API key
  --model NAME              Model name (default: gpt-4)
  --base-url URL            API base URL (for Azure or self-hosted API)
  --api-version VERSION     API version (for Azure OpenAI)

Examples:
  # Analyze single text file
  python -m src.cli.cli --input case1.txt --output ./reports

  # Batch analyze directory
  python -m src.cli.cli --input ./cases --batch --output ./reports

  # Output in JSON format
  python -m src.cli.cli --input case1.txt --format json --output ./reports

  # Use LLM for risk inference
  python -m src.cli.cli --input case1.txt --llm openai --api-key YOUR_KEY

  # Use local LLM
  python -m src.cli.cli --input case1.txt --llm local --model ollama/llama3
```

## Output Report Example

After analysis, the generated structured report contains the following sections:

### Markdown Format Report Example

```markdown
# Death Case 'Silent Testimony' Analysis Report

**Case ID**: case_001
**Generated at**: 2026-03-24 10:30

---

## Executive Summary

Found 5 explicit signals; inferred 12 silent signals; identified 3 implicit risks (2 high-risk, 1 medium-risk).

## Statistics Overview

- Explicit signals: 5
- Silent signals: 12
- Implicit risks: 3
  - High risk: 2
  - Medium risk: 1

---

## Implicit Risk Details

### 1. 🔴 High Risk: Involving key medical measures, with elevated risk

- **Risk type**: TREATMENT
- **Confidence**: 0.95
- **Improvement suggestion**: Recommend focusing on reviewing related medical decisions
- **Supporting evidence**:
  - [TONE_TRANSITION] Involving medical decisions
  - [GAP] Surgical indication discussion unclear

---

## Silent Signal Details

### 1. [Tone Transition] 本应

- **Implicit meaning**: Involving medical decisions
- **Confidence**: 0.85
- **Inference reason**: Use of '本应' indicates regret over something not done, implying possible improper handling
- **Context**: ...我觉得本应该请外科会诊的，但是当时考虑到患者年龄较大...
- **Tone transition type**: Regret type (should have...)

---

## Explicit Signal Details

### Treatment Decisions (2)

**1. Surgery**
- Context: ...就没有进行手术探查
- Confidence: 0.90

**2. Emergency PCI**
- Context: 心内科会诊后建议急诊PCI
- Confidence: 0.90

---

*This report was automatically generated by Death Case Silent Signal Miner*
```

## Project Structure

```
death-case-silent-signal-miner/
├── README.md
├── requirements.txt
├── .gitignore
├── buymeacoffee.png
├── src/
│   ├── __init__.py
│   ├── analyzer.py           # Main analysis engine
│   ├── models/               # Data models
│   │   ├── __init__.py
│   │   └── death_case.py     # DeathCaseDiscussion, SilentSignal, ImplicitRisk, etc.
│   ├── preprocessors/        # Text preprocessing
│   │   ├── __init__.py
│   │   ├── text_cleaner.py   # Text cleaning, sentence splitting
│   │   └── pdf_reader.py     # PDF reading
│   ├── extractors/           # Explicit signal extraction
│   │   ├── __init__.py
│   │   └── explicit_signal_extractor.py
│   ├── detectors/            # Silent signal detection
│   │   ├── __init__.py
│   │   ├── tone_transition_detector.py   # Tone transition detection
│   │   ├── negation_detector.py          # Negation context analysis
│   │   ├── gap_detector.py                # Missing step identification
│   │   └── silent_signal_detector.py      # Combined detector
│   ├── inference/             # Implicit risk inference
│   │   ├── __init__.py
│   │   ├── llm_risk_inferencer.py         # LLM inference
│   │   └── rule_based_inferencer.py       # Rule engine inference
│   ├── reports/              # Report generation
│   │   ├── __init__.py
│   │   └── report_generator.py
│   └── cli/                  # CLI tool
│       ├── __init__.py
│       └── cli.py
├── web/                      # Web interface
│   ├── app.py
│   └── templates/
│       └── index.html
├── data/
│   └── sample_cases/         # Sample data
│       ├── sample_case_01.txt ~ sample_case_10.txt
│       └── ground_truth.json
└── tests/                    # Unit tests
    ├── test_tone_transition_detector.py
    ├── test_negation_detector.py
    ├── test_gap_detector.py
    ├── test_explicit_signal_extractor.py
    └── test_analyzer.py
```

## Development Guide

### How to Extend Detection Rules

The project uses a modular design for easy extension of new detection rules.

#### 1. Adding New Tone Transition Words

Edit the `TONE_TRANSITION_WORDS` dictionary in `src/detectors/tone_transition_detector.py`:

```python
TONE_TRANSITION_WORDS = {
    "concession": [
        "虽然", "尽管", "虽说", "固然", "诚然",
        # Add new concession words
        "就是说", "即便如此",
    ],
    "regret": [
        "本应", "本该", "本可以", "应该",
        # Add new regret words
        "悔不当初", "追悔莫及",
    ],
    # ... other categories
}
```

#### 2. Adding New Negation Words

Edit the `NEGATION_WORDS` dictionary in `src/detectors/negation_detector.py`:

```python
NEGATION_WORDS = {
    "strong_negation": [
        "没有", "未曾", "不曾", "未能",
        # Add new strong negation words
        "压根没有", "完全没有",
    ],
    "weak_negation": [
        "不太", "不怎么", "不怎么",
        # Add new weak negation words
        "似乎没有", "好像没",
    ],
}
```

#### 3. Adding New Missing Steps

Edit `STANDARD_CHECKLIST` in `src/detectors/gap_detector.py`:

```python
STANDARD_CHECKLIST = [
    # Existing steps...
    "入院评估",
    "诊断依据",
    "治疗方案讨论",
    # Add new steps
    "营养评估",
    "康复计划",
    "随访安排",
]
```

#### 4. Customizing Risk Inference Rules

Edit the rule base in `src/inference/rule_based_inferencer.py`:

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
    # Add new rules
    {
        "condition": lambda s: s.signal_type == SignalType.NEGATION
                              and "用药" in s.context,
        "risk_type": RiskType.TREATMENT,
        "risk_level": RiskLevel.MEDIUM,
        "suggestion": "建议审查用药合理性",
    },
]
```

### Running Tests

```bash
# Run all tests
pytest

# Run specific test
pytest tests/test_tone_transition_detector.py -v

# With coverage
pytest --cov=src tests/
```

### Benchmark

```bash
python benchmark.py
```

## FAQ

### Q: What if analysis results are inaccurate?

A: You can optimize in the following ways:
1. Adjust confidence threshold: `--confidence 0.3` lowers the threshold to detect more signals
2. Extend keyword library: Refer to 'Development Guide' to add domain-specific vocabulary
3. Use LLM inference: `--llm openai --api-key YOUR_KEY` provides smarter inference

### Q: Does it support scanned PDFs?

A: Yes. You need to install OCR dependencies (tesseract), or manually convert to text in the preprocessing stage.

### Q: How to process large numbers of files?

A: Use batch mode:
```bash
python -m src.cli.cli --input ./cases/ --batch --output ./reports --stats
```

### Q: What happens when LLM API is unavailable?

A: The system automatically falls back to rule engine mode to ensure analysis can still complete.

### Q: How to get only the executive summary?

```python
from src.reports import generate_executive_summary

summary = generate_executive_summary(report)
print(summary)
```

## Use Cases

- Quality Control Department: Discover ignored lessons in death case discussions
- Teaching & Training: Train young doctors' clinical decision-making abilities
- Medical Record Management: Standardize death case discussion record-keeping
- Continuous Improvement: Accumulate clinical experience, support quality improvement

## Notes

- This tool is only an auxiliary analysis tool; final judgment must be made by professionals
- Analysis results are for reference only and should not be used as a basis for medical decisions
- Please ensure input data has been properly de-identified

---

## Support the Author

If you find this project helpful, feel free to buy me a coffee!
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| Currency | Address |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
