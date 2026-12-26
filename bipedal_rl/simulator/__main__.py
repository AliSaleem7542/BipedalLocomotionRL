"""python -m bipedal_rl.simulator [--port 8000]"""
import argparse

import torch
from aiohttp import web

from .server import build

parser = argparse.ArgumentParser(description="Live 3D simulator of the trained robot.")
parser.add_argument("--port", type=int, default=8000)
args = parser.parse_args()

torch.set_num_threads(1)


async def app():
    return build().app()


print(f"Open http://localhost:{args.port} in a browser. Ctrl+C stops.", flush=True)
web.run_app(app(), host="127.0.0.1", port=args.port, print=None)
