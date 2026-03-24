"""
性能基准测试脚本
测量各模块性能并输出对比报告
"""

import time
import os
import sys

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.preprocessors.text_cleaner import (
    clean_text, split_sentences, fast_extract_sentence, remove_redundant_speaker_tags
)
from src.extractors.explicit_signal_extractor import ExplicitSignalExtractor
from src.detectors.tone_transition_detector import ToneTransitionDetector
from src.detectors.negation_detector import NegationDetector
from src.detectors.gap_detector import GapDetector
from src.detectors.silent_signal_detector import SilentSignalDetector
from src.analyzer import DeathCaseAnalyzer


# 测试用的大文本样本（模拟真实死亡病例讨论记录，约10KB）
SAMPLE_TEXT = """
张某某，男性，78岁，因"反复腹痛伴黑便2周"入院。

入院评估：患者2周前无明显诱因出现上腹部疼痛，呈持续性钝痛，伴有黑便，每日1-2次，自服"胃药"症状无明显缓解。

诊断依据：入院后行胃镜检查示胃窦部溃疡样病变，病理回报为腺癌。腹部CT示肝脏多发转移瘤，腹腔淋巴结肿大。肿瘤标志物CEA、CA199明显升高。

治疗方案讨论：患者家属表示放弃手术治疗的意愿。经科室讨论，认为患者肿瘤已属晚期，手术无法根治，但可以考虑姑息性手术改善生活质量。

手术指征：虽然患者有手术指征，但是考虑到肿瘤已经转移，全身状况较差，手术风险较高。

并发症预防：本应进行详细的术前评估，但是当时由于病床紧张，未能进行全面的心肺功能评估。

护理评估：患者一般状况较差，卧床时间较长，但是护理记录显示有定期翻身。

家属沟通：虽然医生已经告知家属病情，但是在家属强烈要求下，我们没有进行更深入的沟通。

死亡原因分析：患者最终因多器官功能衰竭死亡。但是实际上，如果当初能够更积极地进行营养支持，可能结果会不同。

教训总结：本应进行更全面的评估，但是当时大家都忙于处理其他患者，忽略了这个患者的营养状况。

用药审查：没有进行用药审查，直接按照既往习惯用药。

生命体征监测：生命体征监测基本正常，但是没有注意到血糖的变化。

抢救过程：抢救过程中，虽然及时进行了心肺复苏，但是气管插管延误了5分钟。

遗憾：本应该早点发现血糖问题，但是当时只关注了肿瘤本身，忽略了全身状况的监测。

可惜：如果当时能够更早地进行营养支持，患者可能不会这么快衰竭。

早知道：早知道会这样，我们就会提前请营养科会诊。

虽然医生尽了最大努力，但是由于客观条件限制，部分工作未能做到位。

没有进行全面评估可能是导致这一结果的原因之一。

按道理应该做详细的术前检查，但是由于时间关系没有做。

相关规定要求进行多学科会诊，但是当时没有执行。

本应按照指南进行营养支持，但实际没有执行到位。

其实当时已经发现了问题，但是由于各种原因没有及时处理。

只是后来病情恶化太快，来不及反应。

当时的情况比较复杂，牵扯到多个科室的协调问题。

不好说当时的选择是否正确，因为indsight is always 20/20。

本应该召开死亡病例讨论，但是当时由于各种原因没有组织。

虽然进行了抢救，但是最终结果仍然不尽如人意。

应该承认，我们在某些环节确实存在不足。

"""

# 更大的文本样本（用于测试大文本处理）
LARGE_TEXT = SAMPLE_TEXT * 10  # 约100KB


def time_func(func, *args, iterations=100, **kwargs):
    """测量函数执行时间"""
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        times.append(end - start)
    return {
        'min': min(times) * 1000,  # ms
        'max': max(times) * 1000,
        'avg': sum(times) / len(times) * 1000,
        'result': result
    }


def benchmark_preprocessors():
    """基准测试：文本预处理模块"""
    print("\n" + "=" * 60)
    print("文本预处理模块性能测试")
    print("=" * 60)

    # 测试 clean_text
    print("\n1. clean_text()")
    result = time_func(clean_text, SAMPLE_TEXT, iterations=1000)
    print(f"   最小: {result['min']:.3f} ms")
    print(f"   最大: {result['max']:.3f} ms")
    print(f"   平均: {result['avg']:.3f} ms")

    # 测试 split_sentences
    print("\n2. split_sentences()")
    cleaned = clean_text(SAMPLE_TEXT)
    result = time_func(split_sentences, cleaned, iterations=1000)
    print(f"   句子数: {len(result['result'])}")
    print(f"   最小: {result['min']:.3f} ms")
    print(f"   最大: {result['max']:.3f} ms")
    print(f"   平均: {result['avg']:.3f} ms")

    # 测试 fast_extract_sentence
    print("\n3. fast_extract_sentence()")
    result = time_func(fast_extract_sentence, SAMPLE_TEXT, 500, iterations=1000)
    print(f"   最小: {result['min']:.3f} ms")
    print(f"   最大: {result['max']:.3f} ms")
    print(f"   平均: {result['avg']:.3f} ms")

    # 测试大文本处理
    print("\n4. 大文本处理 (100KB)")
    result = time_func(clean_text, LARGE_TEXT, iterations=100)
    print(f"   最小: {result['min']:.3f} ms")
    print(f"   最大: {result['max']:.3f} ms")
    print(f"   平均: {result['avg']:.3f} ms")


def benchmark_detectors():
    """基准测试：检测器模块"""
    print("\n" + "=" * 60)
    print("检测器模块性能测试")
    print("=" * 60)

    cleaned = clean_text(SAMPLE_TEXT)

    # 语气转折检测器
    print("\n1. ToneTransitionDetector")
    detector = ToneTransitionDetector()
    result = time_func(detector.detect_all, cleaned, iterations=100)
    print(f"   信号数: {len(result['result'])}")
    print(f"   最小: {result['min']:.3f} ms")
    print(f"   最大: {result['max']:.3f} ms")
    print(f"   平均: {result['avg']:.3f} ms")

    # 否定语境检测器
    print("\n2. NegationDetector")
    detector = NegationDetector()
    result = time_func(detector.detect_all, cleaned, iterations=100)
    print(f"   信号数: {len(result['result'])}")
    print(f"   最小: {result['min']:.3f} ms")
    print(f"   最大: {result['max']:.3f} ms")
    print(f"   平均: {result['avg']:.3f} ms")

    # 空白环节检测器
    print("\n3. GapDetector")
    detector = GapDetector()
    result = time_func(detector.detect_all, cleaned, iterations=100)
    print(f"   信号数: {len(result['result'])}")
    print(f"   最小: {result['min']:.3f} ms")
    print(f"   最大: {result['max']:.3f} ms")
    print(f"   平均: {result['avg']:.3f} ms")

    # 综合检测器
    print("\n4. SilentSignalDetector (综合)")
    detector = SilentSignalDetector()
    result = time_func(detector.detect_all_signals, cleaned, iterations=100)
    print(f"   信号数: {len(result['result'])}")
    print(f"   最小: {result['min']:.3f} ms")
    print(f"   最大: {result['max']:.3f} ms")
    print(f"   平均: {result['avg']:.3f} ms")


def benchmark_analyzer():
    """基准测试：完整分析引擎"""
    print("\n" + "=" * 60)
    print("完整分析引擎性能测试")
    print("=" * 60)

    analyzer = DeathCaseAnalyzer(use_llm=False)

    # 单次分析
    print("\n1. 单次完整分析 (小文本)")
    result = time_func(analyzer.analyze, SAMPLE_TEXT, return_report_object=True, iterations=50)
    report = result['result']
    print(f"   显式信号: {report.total_explicit}")
    print(f"   沉默信号: {report.total_silent}")
    print(f"   隐含风险: {report.total_risks}")
    print(f"   最小: {result['min']:.3f} ms")
    print(f"   最大: {result['max']:.3f} ms")
    print(f"   平均: {result['avg']:.3f} ms")

    # 大文本分析
    print("\n2. 单次完整分析 (大文本 - 100KB)")
    result = time_func(analyzer.analyze, LARGE_TEXT, return_report_object=True, iterations=20)
    report = result['result']
    print(f"   显式信号: {report.total_explicit}")
    print(f"   沉默信号: {report.total_silent}")
    print(f"   隐含风险: {report.total_risks}")
    print(f"   最小: {result['min']:.3f} ms")
    print(f"   最大: {result['max']:.3f} ms")
    print(f"   平均: {result['avg']:.3f} ms")

    # 批量分析
    print("\n3. 批量分析 (10份)")
    texts = [SAMPLE_TEXT] * 10
    start = time.perf_counter()
    for text in texts:
        analyzer.analyze(text)
    end = time.perf_counter()
    elapsed = (end - start) * 1000
    print(f"   总耗时: {elapsed:.3f} ms")
    print(f"   平均每份: {elapsed / 10:.3f} ms")


def benchmark_real_files(data_dir):
    """基准测试：真实文件分析"""
    print("\n" + "=" * 60)
    print("真实文件分析性能测试")
    print("=" * 60)

    if not os.path.exists(data_dir):
        print(f"数据目录不存在: {data_dir}")
        return

    files = []
    for ext in ['*.txt', '*.pdf']:
        files.extend([os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(ext)])

    if not files:
        print("未找到测试文件")
        return

    print(f"\n找到 {len(files)} 个文件")

    analyzer = DeathCaseAnalyzer(use_llm=False)

    total_time = 0
    for filepath in files:
        start = time.perf_counter()
        analyzer.analyze_file(filepath)
        end = time.perf_counter()
        elapsed = (end - start) * 1000
        total_time += elapsed
        print(f"   {os.path.basename(filepath)}: {elapsed:.3f} ms")

    print(f"\n总耗时: {total_time:.3f} ms")
    print(f"平均每份: {total_time / len(files):.3f} ms")


def run_all():
    """运行所有基准测试"""
    print("=" * 60)
    print("死亡病例沉默信号挖掘器 - 性能基准测试")
    print("=" * 60)

    benchmark_preprocessors()
    benchmark_detectors()
    benchmark_analyzer()

    # 测试真实文件
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'sample_cases')
    if os.path.exists(data_dir):
        benchmark_real_files(data_dir)

    print("\n" + "=" * 60)
    print("性能测试完成")
    print("=" * 60)


if __name__ == "__main__":
    run_all()
