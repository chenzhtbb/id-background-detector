import os

import gunicorn.app.base

from app import app

DEFAULT_PORT = 8300


class StandaloneApplication(gunicorn.app.base.BaseApplication):
    def __init__(self, app, options=None):
        self.options = options or {}
        self.application = app
        super().__init__()

    def load_config(self):
        for key, value in self.options.items():
            self.cfg.set(key.lower(), value)

    def load(self):
        return self.application


def main():
    workers = int(os.environ.get('WORKERS', max(1, os.cpu_count() or 1)))
    host = os.environ.get('HOST', '0.0.0.0')
    port = int(os.environ.get('PORT', DEFAULT_PORT))
    StandaloneApplication(
        app,
        {
            'bind': f'{host}:{port}',
            'workers': workers,
            'worker_class': 'uvicorn.workers.UvicornWorker',
            'accesslog': None,
            'errorlog': '-',
            'loglevel': 'error',
        },
    ).run()


if __name__ == '__main__':
    main()
