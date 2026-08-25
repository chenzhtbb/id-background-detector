import argparse

import uvicorn

from app import app


def main():
    parser = argparse.ArgumentParser(description='证件照背景检测服务（调试模式）')
    parser.add_argument('--host', default='127.0.0.1', help='监听地址')
    parser.add_argument('--port', type=int, default=8300, help='监听端口')
    parser.add_argument('--reload', action='store_true', help='代码变更自动重启')
    args = parser.parse_args()

    uvicorn.run(app, host=args.host, port=args.port, reload=args.reload)


if __name__ == '__main__':
    main()
