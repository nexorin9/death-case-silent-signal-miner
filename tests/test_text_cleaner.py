"""
测试文本预处理模块
"""
import pytest
from src.preprocessors.text_cleaner import (
    clean_text,
    split_sentences,
    extract_numeric_context,
    remove_redundant_speaker_tags,
    normalize_whitespace,
)


class TestCleanText:
    """测试 clean_text 函数"""

    def test_remove_zero_width_characters(self):
        """测试去除零宽字符"""
        text = "Hello\u200b\u200fWorld"
        result = clean_text(text)
        assert "\u200b" not in result
        assert "\u200f" not in result
        assert "HelloWorld" in result

    def test_normalize_newlines(self):
        """测试规范化换行符"""
        text = "Line1\r\nLine2\rLine3\nLine4"
        result = clean_text(text)
        # 所有换行符应统一为\n
        assert "\r" not in result
        # 但保留换行
        assert "\n" in result

    def test_merge_excessive_whitespace(self):
        """测试合并多余空白"""
        text = "Hello    World\n\n\n\nLine"
        result = clean_text(text)
        # 多个空格应合并为一个
        assert "    " not in result
        # 多个换行应压缩为两个
        assert result.count("\n\n\n") == 0

    def test_strip_leading_trailing_whitespace(self):
        """测试去除首尾空白"""
        text = "   Hello World   "
        result = clean_text(text)
        assert result.startswith("Hello")
        assert result.endswith("World")

    def test_empty_string(self):
        """测试空字符串"""
        result = clean_text("")
        assert result == ""

    def test_none_input(self):
        """测试 None 输入"""
        result = clean_text(None)
        assert result == ""

    def test_preserve_chinese_and_punctuation(self):
        """测试保留中文和常用标点"""
        text = "这是一个测试。包含中文、标点！还有数字123和英文ABC。"
        result = clean_text(text)
        assert "这是" in result
        assert "。" in result
        assert "、" in result
        assert "123" in result
        assert "ABC" in result


class TestSplitSentences:
    """测试 split_sentences 函数"""

    def test_split_by_chinese_punctuation(self):
        """测试按中文标点分句"""
        text = "第一句。第二句！第三句？"
        result = split_sentences(text)
        assert len(result) == 3
        assert "第一句" in result[0]
        assert "第二句" in result[1]
        assert "第三句" in result[2]

    def test_split_by_newline(self):
        """测试按换行分句"""
        text = "第一句\n第二句\n第三句"
        result = split_sentences(text)
        assert len(result) == 3

    def test_empty_string(self):
        """测试空字符串"""
        result = split_sentences("")
        assert result == []

    def test_none_input(self):
        """测试 None 输入"""
        result = split_sentences(None)
        assert result == []

    def test_no_sentence_enders(self):
        """测试没有句末标点"""
        text = "只有一个句子没有标点"
        result = split_sentences(text)
        assert len(result) == 1
        assert "只有一个句子没有标点" in result[0]

    def test_multiple_consecutive_punctuation(self):
        """测试连续标点"""
        text = "句子1！？；\n句子2"
        result = split_sentences(text)
        assert len(result) == 2

    def test_filter_empty_sentences(self):
        """测试过滤空句子"""
        text = "第一句。   。第三句"
        result = split_sentences(text)
        assert len(result) == 2


class TestExtractNumericContext:
    """测试 extract_numeric_context 函数"""

    def test_extract_within_bounds(self):
        """测试正常提取上下文"""
        text = "这是前文这是前文这是前文关键词这是后文这是后文这是后文"
        position = text.index("关键词")
        result = extract_numeric_context(text, position, window=5)
        assert "关键词" in result
        assert len(result) <= 10  # window*2

    def test_extract_at_start(self):
        """测试在文本开头提取"""
        text = "关键词后文后文后文"
        position = 0
        result = extract_numeric_context(text, position, window=5)
        assert "关键词" in result
        assert "后文" in result

    def test_extract_at_end(self):
        """测试在文本末尾提取"""
        text = "前文前文前文关键词"
        position = len("前文前文前文关键词") - len("关键词")
        result = extract_numeric_context(text, position, window=5)
        assert "前文" in result
        assert "关键词" in result


class TestRemoveRedundantSpeakerTags:
    """测试 remove_redundant_speaker_tags 函数"""

    def test_remove_chinese_name_with_colon(self):
        """测试去除中文名字+冒号格式"""
        text = "医生A：患者情况稳定。主任：同意上述意见。"
        result = remove_redundant_speaker_tags(text)
        assert "医生A" not in result
        assert "主任" not in result
        assert "患者情况稳定" in result

    def test_remove_speaker_patterns(self):
        """测试去除发言标签"""
        text = "发言人1：讨论内容。发言人2：更多内容。"
        result = remove_redundant_speaker_tags(text)
        assert "发言人1" not in result
        assert "发言人2" not in result

    def test_preserve_normal_text(self):
        """测试保留正常文本"""
        text = "这是正常的医疗讨论内容，不包含发言标签。"
        result = remove_redundant_speaker_tags(text)
        assert text == result


class TestNormalizeWhitespace:
    """测试 normalize_whitespace 函数"""

    def test_merge_spaces(self):
        """测试合并空格"""
        text = "Hello    World"
        result = normalize_whitespace(text)
        assert result == "Hello World"

    def test_remove_tabs(self):
        """测试去除制表符"""
        text = "Hello\tWorld"
        result = normalize_whitespace(text)
        assert "\t" not in result
        assert "Hello World" in result

    def test_strip_leading_trailing(self):
        """测试去除首尾空白"""
        text = "   Hello World   "
        result = normalize_whitespace(text)
        assert result == "Hello World"
