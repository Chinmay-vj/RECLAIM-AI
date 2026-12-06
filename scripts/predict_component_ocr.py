"""Run local component OCR with the isolated Paddle Python interpreter."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reclaim_ai.ocr_contract import REQUEST, RESPONSE, canonical, error, validate, worker_failure, write_json
from reclaim_ai.ocr_worker_client import CONFIG, OCRWorker, load_settings, validate_settings


def deny_network(*args, **kwargs):
    raise RuntimeError("The OCR worker is offline")


def peak_memory(device):
    if device == "gpu:0":
        import paddle
        return int(paddle.device.cuda.max_memory_allocated(0))
    return None


def serve(settings, source, emit):
    from reclaim_ai.ocr_pipeline import InitializationError, OCRPipeline

    pipeline = None
    with ExitStack() as stack:
        for name in ("connect", "connect_ex"):
            stack.enter_context(patch.object(socket.socket, name, deny_network))
        stack.enter_context(patch.object(socket, "getaddrinfo", deny_network))
        try:
            while line := source.readline(settings["max_message_bytes"] + 1):
                if len(line) > settings["max_message_bytes"] or not line.endswith(b"\n"):
                    emit(worker_failure("", error("request_limit", "OCR request exceeds framing limit")))
                    break
                request_id = ""
                try:
                    request = json.loads(line)
                    if isinstance(request, dict) and isinstance(request.get("request_id"), str):
                        request_id = request["request_id"]
                    validate(request, REQUEST)
                except ValueError as exc:
                    emit(worker_failure(request_id, error("invalid_request", exc)))
                    continue
                try:
                    if pipeline is None:
                        pipeline = OCRPipeline(settings)
                    response = pipeline.process(request, progress=lambda message: print(message, file=sys.stderr, flush=True),
                                                peak_memory=lambda: peak_memory(settings["device"]))
                except InitializationError as exc:
                    response = worker_failure(request_id, error("initialization_error", exc))
                    emit(response)
                    break
                except Exception as exc:
                    code = "initialization_error" if pipeline is None else "invalid_request_or_worker_error"
                    response = worker_failure(request_id, error(code, exc))
                emit(response)
        finally:
            if pipeline is not None:
                pipeline.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crops", nargs="*", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--device", choices=("cpu", "gpu:0"))
    parser.add_argument("--mode", choices=("rotation", "adaptive"))
    parser.add_argument("--ocr-python")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker-settings", help=argparse.SUPPRESS)
    args = parser.parse_args()
    settings = validate_settings(json.loads(args.worker_settings)) if args.worker_settings else load_settings(args.config)
    if args.device:
        settings["device"] = args.device
    if args.mode:
        settings["mode"] = args.mode
    if args.ocr_python:
        settings["ocr_python"] = args.ocr_python
    if args.no_cache:
        settings["cache"]["enabled"] = False
    if not args.worker_settings and not args.crops:
        parser.error("provide one or more crop paths")
    if not args.worker_settings:
        jobs = [{"id": str(i), "path": str(path.resolve()), "crop_box": None, "crop_size": None,
                 "source_size": None} for i, path in enumerate(args.crops)]
        with OCRWorker(settings) as worker:
            response = worker.run(jobs)
        if args.output:
            write_json(args.output, response)
        sys.stdout.buffer.write(canonical(response) + b"\n")
        sys.stdout.buffer.flush()
        return 0 if response["status"] == "ok" else 2
    # Reserve a separate descriptor for the protocol. Python and native diagnostic output
    # can then share stderr even if a backend prints to its default stdout.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as wire:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        def emit(response):
            validate(response, RESPONSE)
            message = canonical(response) + b"\n"
            if len(message) > settings["max_message_bytes"]:
                message = canonical(worker_failure(response["request_id"],
                    error("response_limit", "OCR output exceeded the configured response limit"))) + b"\n"
            if args.output:
                write_json(args.output, json.loads(message))
            wire.write(message)
            wire.flush()
        serve(settings, sys.stdin.buffer, emit)


if __name__ == "__main__":
    raise SystemExit(main())
