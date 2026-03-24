"""
Web服务启动脚本
支持通过命令行参数配置端口和调试模式
"""

import os
import sys

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from web.app import app


def main():
    import argparse

    parser = argparse.ArgumentParser(description='死亡病例沉默信号挖掘器 - Web服务')
    parser.add_argument('--host', default='0.0.0.0', help='服务地址 (默认: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=5000, help='端口号 (默认: 5000)')
    parser.add_argument('--debug', action='store_true', help='启用调试模式')

    args = parser.parse_args()

    print(f"启动死亡病例沉默信号挖掘器 Web服务...")
    print(f"访问地址: http://{args.host}:{args.port}")
    print(f"调试模式: {'开启' if args.debug else '关闭'}")

    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == '__main__':
    main()