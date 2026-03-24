"""
PDF读取模块：处理文本PDF和扫描件PDF
"""
import os
from typing import Optional, List
import logging

# 尝试导入 pdfplumber，如果不可用则使用替代方案
try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False

# 尝试导入 OCR 库
try:
    import pytesseract
    from PIL import Image
    PYTESSERACT_AVAILABLE = True
except ImportError:
    PYTESSERACT_AVAILABLE = False

logger = logging.getLogger(__name__)


class PDFReadError(Exception):
    """PDF读取异常"""
    pass


class FileNotFoundError_(PDFReadError):
    """文件不存在异常"""
    pass


class EmptyFileError(PDFReadError):
    """空文件异常"""
    pass


class OCRNotAvailableError(PDFReadError):
    """OCR不可用异常"""
    pass


def read_pdf(file_path: str) -> str:
    """
    读取PDF文件并提取文本

    Args:
        file_path: PDF文件路径

    Returns:
        提取的文本内容

    Raises:
        FileNotFoundError_: 文件不存在
        EmptyFileError: 文件为空
        PDFReadError: PDF读取失败
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError_(f"文件不存在: {file_path}")

    if not PDFPLUMBER_AVAILABLE:
        raise PDFReadError("pdfplumber 未安装，请运行: pip install pdfplumber")

    try:
        text_parts: List[str] = []

        with pdfplumber.open(file_path) as pdf:
            if len(pdf.pages) == 0:
                raise EmptyFileError(f"PDF文件为空: {file_path}")

            for page_num, page in enumerate(pdf.pages, 1):
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)

        if not text_parts:
            raise EmptyFileError(f"无法从PDF提取文本: {file_path}")

        return "\n\n".join(text_parts)

    except FileNotFoundError_:
        raise
    except EmptyFileError:
        raise
    except Exception as e:
        raise PDFReadError(f"读取PDF失败: {file_path}, 错误: {str(e)}")


def extract_from_image_pdf(file_path: str, lang: str = 'chi_sim+eng') -> str:
    """
    处理扫描件PDF（需要OCR）

    Args:
        file_path: PDF文件路径
        lang: OCR语言选项，默认简体中文+英文

    Returns:
        OCR识别的文本内容

    Raises:
        FileNotFoundError_: 文件不存在
        OCRNotAvailableError: OCR不可用
        PDFReadError: OCR处理失败
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError_(f"文件不存在: {file_path}")

    if not PYTESSERACT_AVAILABLE:
        raise OCRNotAvailableError(
            "pytesseract 或 Pillow 未安装，扫描件PDF需要OCR支持。"
            "请运行: pip install pytesseract pillow"
        )

    if not PDFPLUMBER_AVAILABLE:
        raise PDFReadError("pdfplumber 未安装，请运行: pip install pdfplumber")

    try:
        text_parts: List[str] = []

        with pdfplumber.open(file_path) as pdf:
            if len(pdf.pages) == 0:
                raise EmptyFileError(f"PDF文件为空: {file_path}")

            for page_num, page in enumerate(pdf.pages, 1):
                # 将PDF页面转换为图像
                page_image = page.to_image(resolution=300)
                pil_image = page_image.original

                # 使用OCR识别文本
                page_text = pytesseract.image_to_string(pil_image, lang=lang)
                if page_text:
                    text_parts.append(page_text)

        if not text_parts:
            logger.warning(f"OCR未能从PDF提取到文本: {file_path}")
            return ""

        return "\n\n".join(text_parts)

    except FileNotFoundError_:
        raise
    except OCRNotAvailableError:
        raise
    except Exception as e:
        raise PDFReadError(f"OCR处理PDF失败: {file_path}, 错误: {str(e)}")


def is_scanned_pdf(file_path: str) -> bool:
    """
    检测PDF是否为扫描件（通过检查文本层是否为空）

    Args:
        file_path: PDF文件路径

    Returns:
        True if 扫描件, False if 文本PDF
    """
    if not PDFPLUMBER_AVAILABLE:
        return False

    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text and text.strip():
                    return False
        return True
    except Exception:
        return False


def read_pdf_auto(file_path: str, lang: str = 'chi_sim+eng') -> str:
    """
    自动判断PDF类型并提取文本（文本PDF或扫描件）

    Args:
        file_path: PDF文件路径
        lang: OCR语言选项

    Returns:
        提取的文本内容
    """
    if is_scanned_pdf(file_path):
        logger.info(f"检测到扫描件PDF，开始OCR: {file_path}")
        return extract_from_image_pdf(file_path, lang)
    else:
        logger.info(f"检测到文本PDF，直接提取: {file_path}")
        return read_pdf(file_path)


def get_pdf_info(file_path: str) -> dict:
    """
    获取PDF文件信息

    Args:
        file_path: PDF文件路径

    Returns:
        包含页数、大小等信息的字典
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError_(f"文件不存在: {file_path}")

    info = {
        'file_path': file_path,
        'file_size': os.path.getsize(file_path),
        'is_scanned': False,
        'page_count': 0,
    }

    if PDFPLUMBER_AVAILABLE:
        try:
            with pdfplumber.open(file_path) as pdf:
                info['page_count'] = len(pdf.pages)
                info['is_scanned'] = is_scanned_pdf(file_path)
        except Exception as e:
            logger.warning(f"获取PDF信息失败: {e}")

    return info
