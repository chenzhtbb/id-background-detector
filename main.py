import argparse
import os

import uvicorn

from app import app

DEFAULT_PORT = 8300


def main():
    parser = argparse.ArgumentParser(description='证件照背景检测服务')
    parser.add_argument('--host', default=os.environ.get('HOST', '0.0.0.0'),
                        help='监听地址')
    parser.add_argument('--port', type=int,
                        default=int(os.environ.get('PORT', DEFAULT_PORT)),
                        help='监听端口')
    args = parser.parse_args()

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == '__main__':
    main()
