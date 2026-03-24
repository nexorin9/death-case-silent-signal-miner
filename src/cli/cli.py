"""
死亡病例沉默信号挖掘器 - 命令行工具
支持单文件分析和批量分析
"""

from __future__ import annotations

import argparse
import os
import sys
import glob
from pathlib import Path
from typing import List, Optional

from ..analyzer import DeathCaseAnalyzer
from ..inference import LLMConfig


def create_parser() -> argparse.ArgumentParser:
    """创建命令行参数解析器"""
    parser = argparse.ArgumentParser(
        prog="death-signal-miner",
        description="死亡病例沉默信号挖掘器 - 从死亡病例讨论记录中挖掘隐含风险信号",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 分析单个文本文件
  python -m src.cli.cli --input case1.txt --output ./reports

  # 分析单个PDF文件
  python -m src.cli.cli --input case1.pdf --output ./reports

  # 批量分析目录下的所有文件
  python -m src.cli.cli --input ./cases --batch --output ./reports

  # 使用JSON格式输出
  python -m src.cli.cli --input case1.txt --format json --output ./reports

  # 使用HTML格式输出
  python -m src.cli.cli --input case1.txt --format html --output ./reports

  # 使用LLM进行风险推断
  python -m src.cli.cli --input case1.txt --llm openai --api-key YOUR_KEY

  # 使用本地LLM
  python -m src.cli.cli --input case1.txt --llm local --model ollama/llama3
        """
    )

    # 输入参数
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "-i", "--input",
        dest="input_path",
        help="输入文件路径（.txt 或 .pdf）或目录路径"
    )

    parser.add_argument(
        "-o", "--output",
        dest="output_dir",
        default="./output",
        help="输出目录路径（默认: ./output）"
    )

    parser.add_argument(
        "-f", "--format",
        dest="output_format",
        choices=["markdown", "json", "html"],
        default="markdown",
        help="输出格式（默认: markdown）"
    )

    parser.add_argument(
        "-b", "--batch",
        dest="batch_mode",
        action="store_true",
        help="批量处理模式（当 input 是目录时自动启用）"
    )

    # LLM 相关参数
    parser.add_argument(
        "--llm",
        dest="llm_type",
        choices=["openai", "azure", "local", "none"],
        default="none",
        help="LLM API 类型（默认: none，使用规则引擎）"
    )

    parser.add_argument(
        "--api-key",
        dest="api_key",
        help="API 密钥（OpenAI 或 Azure）"
    )

    parser.add_argument(
        "--model",
        dest="model_name",
        default="gpt-4",
        help="模型名称（默认: gpt-4）"
    )

    parser.add_argument(
        "--base-url",
        dest="base_url",
        help="API 基础 URL（用于 Azure 或自托管 API）"
    )

    parser.add_argument(
        "--api-version",
        dest="api_version",
        help="API 版本（用于 Azure OpenAI）"
    )

    # 其他参数
    parser.add_argument(
        "-c", "--confidence",
        dest="confidence_threshold",
        type=float,
        default=0.5,
        help="沉默信号置信度阈值（默认: 0.5）"
    )

    parser.add_argument(
        "-v", "--verbose",
        dest="verbose",
        action="store_true",
        help="显示详细输出"
    )

    parser.add_argument(
        "--stats",
        dest="show_stats",
        action="store_true",
        help="分析完成后显示统计信息"
    )

    return parser


def get_input_files(input_path: str, batch_mode: bool) -> List[str]:
    """
    获取输入文件列表

    Args:
        input_path: 输入路径
        batch_mode: 是否批量模式

    Returns:
        文件路径列表
    """
    path = Path(input_path)

    if path.is_file():
        return [str(path.absolute())]
    elif path.is_dir():
        # 收集目录下所有支持的文件
        files = []
        for ext in ['*.txt', '*.pdf']:
            files.extend([str(f.absolute()) for f in path.glob(ext)])
        return sorted(files)
    else:
        # 尝试作为 glob 模式处理
        files = glob.glob(input_path)
        if files:
            return sorted(files)
        raise FileNotFoundError(f"输入路径不存在: {input_path}")


def get_output_path(
    input_file: str,
    output_dir: str,
    output_format: str
) -> str:
    """
    生成输出文件路径

    Args:
        input_file: 输入文件路径
        output_dir: 输出目录
        output_format: 输出格式

    Returns:
        输出文件路径
    """
    # 获取输入文件的 basename（不含扩展名）
    input_basename = os.path.splitext(os.path.basename(input_file))[0]

    # 根据格式确定扩展名
    ext_map = {
        "markdown": ".md",
        "json": ".json",
        "html": ".html"
    }
    ext = ext_map.get(output_format, ".md")

    # 生成输出文件名
    output_filename = f"{input_basename}_report{ext}"

    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    return os.path.join(output_dir, output_filename)


def write_output(output_path: str, content: str) -> None:
    """
    写入输出文件

    Args:
        output_path: 输出文件路径
        content: 输出内容
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(content)


def print_verbose(message: str, verbose: bool) -> None:
    """打印详细信息"""
    if verbose:
        print(f"[VERBOSE] {message}")


def print_progress(
    current: int,
    total: int,
    input_file: str,
    verbose: bool
) -> None:
    """打印进度信息"""
    filename = os.path.basename(input_file)
    print(f"[{current}/{total}] 正在分析: {filename}")


def analyze_single_file(
    analyzer: DeathCaseAnalyzer,
    input_file: str,
    output_dir: str,
    output_format: str,
    verbose: bool
) -> tuple:
    """
    分析单个文件

    Returns:
        (success: bool, message: str, output_path: Optional[str])
    """
    try:
        print_verbose(f"读取文件: {input_file}", verbose)

        # 生成输出路径
        output_path = get_output_path(input_file, output_dir, output_format)

        # 分析文件
        print_verbose(f"开始分析...", verbose)
        report = analyzer.analyze_file(
            file_path=input_file,
            output_format=output_format,
            return_report_object=False
        )

        # 写入输出
        write_output(output_path, report)

        return True, f"分析完成: {output_path}", output_path

    except FileNotFoundError as e:
        return False, f"文件未找到: {e}", None
    except Exception as e:
        return False, f"分析失败: {e}", None


def analyze_batch(
    analyzer: DeathCaseAnalyzer,
    input_files: List[str],
    output_dir: str,
    output_format: str,
    verbose: bool
) -> tuple:
    """
    批量分析文件

    Returns:
        (success_count: int, fail_count: int, errors: List[str])
    """
    total = len(input_files)
    success_count = 0
    fail_count = 0
    errors = []

    print(f"\n开始批量分析: 共 {total} 个文件\n")

    for i, input_file in enumerate(input_files, 1):
        print_progress(i, total, input_file, verbose)

        success, message, output_path = analyze_single_file(
            analyzer, input_file, output_dir, output_format, verbose
        )

        if success:
            success_count += 1
            print(f"  ✓ {message}")
        else:
            fail_count += 1
            errors.append(f"{input_file}: {message}")
            print(f"  ✗ {message}")

    return success_count, fail_count, errors


def print_stats(analyzer: DeathCaseAnalyzer) -> None:
    """打印分析统计信息"""
    stats = analyzer.get_stats()

    print("\n" + "=" * 50)
    print("分析统计")
    print("=" * 50)
    print(f"总处理数量:     {stats.total_processed}")
    print(f"显式信号总数:   {stats.total_explicit_signals}")
    print(f"沉默信号总数:   {stats.total_silent_signals}")
    print(f"隐含风险总数:   {stats.total_implicit_risks}")
    print(f"高风险数量:     {stats.high_risk_count}")
    print(f"中风险数量:     {stats.medium_risk_count}")
    print(f"低风险数量:     {stats.low_risk_count}")

    if stats.signal_type_distribution:
        print("\n信号类型分布:")
        for signal_type, count in sorted(stats.signal_type_distribution.items()):
            print(f"  {signal_type}: {count}")

    if stats.risk_level_distribution:
        print("\n风险等级分布:")
        for level, count in sorted(stats.risk_level_distribution.items()):
            print(f"  {level}: {count}")

    if stats.last_analyzed_time:
        print(f"\n最后分析时间:   {stats.last_analyzed_time}")

    print("=" * 50)


def build_llm_config(args) -> Optional[LLMConfig]:
    """
    根据命令行参数构建 LLM 配置

    Returns:
        LLMConfig 对象，或 None（如果不需要 LLM）
    """
    if args.llm_type == "none":
        return None

    config = LLMConfig(
        api_type=args.llm_type,
        api_key=args.api_key or os.environ.get("OPENAI_API_KEY", ""),
        model=args.model_name,
        base_url=args.base_url,
        api_version=args.api_version,
    )

    return config


def main(argv: Optional[List[str]] = None) -> int:
    """
    命令行工具主函数

    Args:
        argv: 命令行参数列表（用于测试）

    Returns:
        退出码（0=成功，1=失败）
    """
    parser = create_parser()
    args = parser.parse_args(argv)

    # 检查批量模式
    batch_mode = args.batch_mode
    input_path = Path(args.input_path)

    # 如果输入是目录，自动启用批量模式
    if input_path.is_dir() and not batch_mode:
        batch_mode = True
        print(f"[提示] 输入是目录，自动启用批量模式")

    try:
        # 构建 LLM 配置
        llm_config = build_llm_config(args)
        use_llm = args.llm_type != "none" and llm_config is not None

        # 初始化分析引擎
        print_verbose(f"初始化分析引擎 (use_llm={use_llm})", args.verbose)
        analyzer = DeathCaseAnalyzer(
            use_llm=use_llm,
            llm_config=llm_config,
            confidence_threshold=args.confidence_threshold,
            output_format=args.output_format,
        )

        # 获取输入文件列表
        input_files = get_input_files(args.input_path, batch_mode)

        if not input_files:
            print("错误: 未找到任何支持的文件（.txt 或 .pdf）")
            return 1

        # 分析
        if batch_mode or len(input_files) > 1:
            success_count, fail_count, errors = analyze_batch(
                analyzer=analyzer,
                input_files=input_files,
                output_dir=args.output_dir,
                output_format=args.output_format,
                verbose=args.verbose
            )

            print(f"\n批量分析完成: 成功 {success_count}, 失败 {fail_count}")

            if errors:
                print("\n失败列表:")
                for error in errors:
                    print(f"  - {error}")

        else:
            # 单文件分析
            success, message, output_path = analyze_single_file(
                analyzer=analyzer,
                input_file=input_files[0],
                output_dir=args.output_dir,
                output_format=args.output_format,
                verbose=args.verbose
            )

            if success:
                print(f"✓ {message}")
            else:
                print(f"✗ {message}")
                return 1

        # 显示统计信息
        if args.show_stats:
            print_stats(analyzer)

        return 0

    except FileNotFoundError as e:
        print(f"错误: {e}")
        return 1
    except Exception as e:
        print(f"错误: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())