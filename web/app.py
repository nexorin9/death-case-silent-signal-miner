"""
死亡病例沉默信号挖掘器 - Web界面
提供基于Flask的Web服务，支持上传死亡病例讨论文本/PDF并展示分析结果
"""

from __future__ import annotations

import os
import uuid
import json
from datetime import datetime
from typing import Optional

from flask import Flask, request, jsonify, render_template, send_file, redirect, url_for
from werkzeug.utils import secure_filename

# 添加项目根目录到路径
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.analyzer import DeathCaseAnalyzer
from src.reports import format_as_markdown, format_as_json, format_as_html


# 创建Flask应用
app = Flask(__name__,
            template_folder='templates',
            static_folder='static')

# 配置
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 最大16MB
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'
app.config['ALLOWED_EXTENSIONS'] = {'txt', 'pdf'}

# 确保上传和输出目录存在
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# 初始化分析器（使用规则引擎，不依赖LLM）
analyzer = DeathCaseAnalyzer(use_llm=False, output_format='html')


def allowed_file(filename: str) -> bool:
    """检查文件扩展名是否允许"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def get_file_extension(filename: str) -> str:
    """获取文件扩展名"""
    return filename.rsplit('.', 1)[1].lower() if '.' in filename else ''


@app.route('/')
def index():
    """首页 - 上传和分析页面"""
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    """处理文件上传并分析"""
    try:
        # 检查是否有文件
        if 'file' not in request.files:
            return jsonify({'error': '没有文件上传'}), 400

        file = request.files['file']

        # 检查文件名是否为空
        if file.filename == '':
            return jsonify({'error': '没有选择文件'}), 400

        # 检查文件类型
        if not allowed_file(file.filename):
            return jsonify({'error': '不支持的文件类型，仅支持 .txt 和 .pdf'}), 400

        # 生成唯一ID
        case_id = f"case_{uuid.uuid4().hex[:8]}"

        # 保存文件
        filename = secure_filename(file.filename)
        ext = get_file_extension(filename)
        saved_filename = f"{case_id}.{ext}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], saved_filename)
        file.save(filepath)

        # 分析文件
        try:
            report = analyzer.analyze_file(filepath, return_report_object=True)
        except Exception as e:
            return jsonify({'error': f'分析失败: {str(e)}'}), 500

        # 获取格式参数
        output_format = request.form.get('format', 'html')

        # 生成报告
        if output_format == 'json':
            report_content = format_as_json(report)
            report_filename = f"{case_id}_report.json"
        elif output_format == 'markdown':
            report_content = format_as_markdown(report)
            report_filename = f"{case_id}_report.md"
        else:
            report_content = format_as_html(report)
            report_filename = f"{case_id}_report.html"

        # 保存报告
        report_filepath = os.path.join(app.config['OUTPUT_FOLDER'], report_filename)
        with open(report_filepath, 'w', encoding='utf-8') as f:
            f.write(report_content)

        # 返回结果
        return jsonify({
            'success': True,
            'case_id': case_id,
            'report_format': output_format,
            'report_filename': report_filename,
            'report_content': report_content,
            'stats': {
                'explicit_signals': report.total_explicit,
                'silent_signals': report.total_silent,
                'implicit_risks': report.total_risks,
            },
            'summary': report.summary,
        })

    except Exception as e:
        return jsonify({'error': f'服务器错误: {str(e)}'}), 500


@app.route('/analyze_text', methods=['POST'])
def analyze_text():
    """直接分析文本内容"""
    try:
        data = request.get_json()

        if not data or 'text' not in data:
            return jsonify({'error': '没有提供文本内容'}), 400

        text = data['text']
        if not text.strip():
            return jsonify({'error': '文本内容为空'}), 400

        case_id = data.get('case_id', f"case_{uuid.uuid4().hex[:8]}")
        output_format = data.get('format', 'html')

        # 分析文本
        try:
            report = analyzer.analyze(
                input_data=text,
                case_id=case_id,
                return_report_object=True,
            )
        except Exception as e:
            return jsonify({'error': f'分析失败: {str(e)}'}), 500

        # 生成报告
        if output_format == 'json':
            report_content = format_as_json(report)
            report_filename = f"{case_id}_report.json"
        elif output_format == 'markdown':
            report_content = format_as_markdown(report)
            report_filename = f"{case_id}_report.md"
        else:
            report_content = format_as_html(report)
            report_filename = f"{case_id}_report.html"

        # 保存报告
        report_filepath = os.path.join(app.config['OUTPUT_FOLDER'], report_filename)
        with open(report_filepath, 'w', encoding='utf-8') as f:
            f.write(report_content)

        # 返回结果
        return jsonify({
            'success': True,
            'case_id': case_id,
            'report_format': output_format,
            'report_filename': report_filename,
            'report_content': report_content,
            'stats': {
                'explicit_signals': report.total_explicit,
                'silent_signals': report.total_silent,
                'implicit_risks': report.total_risks,
            },
            'summary': report.summary,
        })

    except Exception as e:
        return jsonify({'error': f'服务器错误: {str(e)}'}), 500


@app.route('/download/<filename>')
def download_report(filename: str):
    """下载报告文件"""
    try:
        # 安全检查
        filename = secure_filename(filename)
        filepath = os.path.join(app.config['OUTPUT_FOLDER'], filename)

        if not os.path.exists(filepath):
            return jsonify({'error': '文件不存在'}), 404

        # 根据文件扩展名确定MIME类型
        ext = filename.rsplit('.', 1)[1].lower() if '.' in filename else ''
        if ext == 'json':
            mimetype = 'application/json'
        elif ext == 'md':
            mimetype = 'text/markdown'
        else:
            mimetype = 'text/html'

        return send_file(
            filepath,
            mimetype=mimetype,
            as_attachment=True,
            download_name=filename,
        )
    except Exception as e:
        return jsonify({'error': f'下载失败: {str(e)}'}), 500


@app.route('/history')
def history():
    """查看历史分析记录"""
    try:
        files = []
        for filename in os.listdir(app.config['OUTPUT_FOLDER']):
            filepath = os.path.join(app.config['OUTPUT_FOLDER'], filename)
            if os.path.isfile(filepath):
                stat = os.stat(filepath)
                files.append({
                    'filename': filename,
                    'size': stat.st_size,
                    'modified': datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M:%S'),
                })

        # 按修改时间排序
        files.sort(key=lambda x: x['modified'], reverse=True)

        return jsonify({
            'success': True,
            'files': files,
        })
    except Exception as e:
        return jsonify({'error': f'获取历史记录失败: {str(e)}'}), 500


@app.route('/health')
def health():
    """健康检查"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    })


if __name__ == '__main__':
    # 运行开发服务器
    app.run(host='0.0.0.0', port=5000, debug=True)