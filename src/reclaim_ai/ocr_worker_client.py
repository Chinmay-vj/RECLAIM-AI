"""Main-environment client for the local PaddleOCR JSON-lines worker."""

from copy import deepcopy
import json
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Lock, Thread
from uuid import uuid4

import yaml

from .ocr_contract import ROOT, REQUEST, RESPONSE, VERSION, canonical, error, validate, worker_failure

CONFIG = ROOT / "configs/ocr_pipeline.yaml"


def load_settings(path=CONFIG):
    return validate_settings(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def validate_settings(settings):
    if settings["schema_version"] != VERSION or settings["device"] not in ("cpu", "gpu:0"):
        raise ValueError("Unsupported OCR settings version or device")
    if settings["mode"] not in ("rotation", "adaptive"):
        raise ValueError("Use rotation or adaptive OCR")
    for key, lower, upper in (
        ("max_crops", 1, 512), ("max_candidates", 4, 6), ("max_dimension", 1, 2048),
        ("max_pixels", 1, 2097152), ("timeout_seconds", 1, 3600),
        ("max_message_bytes", 4096, 67108864), ("max_regions_per_candidate", 1, 1024),
        ("max_crop_file_bytes", 1024, 67108864),
    ):
        if type(settings[key]) is not int or not lower <= settings[key] <= upper:
            raise ValueError(f"OCR setting {key} must be an integer in [{lower}, {upper}]")
    cache = settings["cache"]
    if (type(cache["enabled"]) is not bool or type(settings["cpu_fallback"]) is not bool
            or not isinstance(settings["ocr_python"], str) or not isinstance(cache["directory"], str)):
        raise ValueError("Invalid OCR interpreter, fallback or cache configuration")
    if (type(cache["max_entries"]) is not int or not 1 <= cache["max_entries"] <= 100000
            or type(cache["max_bytes"]) is not int or not 4096 <= cache["max_bytes"] <= 1073741824):
        raise ValueError("Invalid OCR cache limits")
    return settings


class OCRWorker:
    """Reuse one worker process across sequential requests with a hard per-request timeout."""

    def __init__(self, settings, *, command=None):
        self.settings = validate_settings(deepcopy(settings))
        self.command = command
        self.process = None
        self.transport = None
        self.messages = None
        self.replies = None
        self.lock = Lock()
        self.starts = 0
        self.fallback_from = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def start(self):
        command = self.command or [
            self.settings["ocr_python"], "-u", str(ROOT / "scripts/predict_component_ocr.py"),
            "--worker-settings", canonical(self.settings).decode("ascii"),
        ]
        self.process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=None, bufsize=-1)
        self.messages, self.replies = Queue(maxsize=1), Queue(maxsize=1)
        self.transport = Thread(target=self._transport,
                                args=(self.process, self.messages, self.replies), daemon=True)
        self.transport.start()
        self.starts += 1

    def _transport(self, process, messages, replies):
        while (payload := messages.get()) is not None:
            try:
                process.stdin.write(payload)
                process.stdin.flush()
                line = process.stdout.readline(self.settings["max_message_bytes"] + 1)
                if not line or not line.endswith(b"\n") or len(line) > self.settings["max_message_bytes"]:
                    raise ValueError("Worker disconnected or exceeded its response limit")
                response = json.loads(line)
                validate(response, RESPONSE)
                replies.put(response)
            except (OSError, ValueError) as exc:
                replies.put(error("worker_protocol_error", exc))
                return

    def close(self, *, force=False):
        if self.process is None:
            return
        process = self.process
        if not force and process.poll() is None:
            self.messages.put(None)
            if self.transport.is_alive():
                self.transport.join(timeout=.2)
            if not self.transport.is_alive():
                process.stdin.close()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                force = True
        if force and process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        # Wake an idle transport when the subprocess has already exited.
        if self.transport.is_alive() and self.messages.empty():
            self.messages.put_nowait(None)
        self.transport.join(timeout=1)
        process.stdin.close()
        process.stdout.close()
        self.process = None

    def _request(self, request):
        request_id = request["request_id"]
        try:
            if self.process is None:
                self.start()
            payload = canonical(request) + b"\n"
            if len(payload) > self.settings["max_message_bytes"]:
                return worker_failure(request_id, error("request_limit", "OCR request exceeds message size limit"))
            self.messages.put_nowait(payload)
            response = self.replies.get(timeout=self.settings["timeout_seconds"])
        except Empty:
            self.close(force=True)
            return worker_failure(request_id, error("worker_timeout", "OCR worker exceeded the request timeout"))
        except OSError as exc:
            self.close(force=True)
            return worker_failure(request_id, error("worker_start_error", exc))
        if "code" in response:
            self.close(force=True)
            return worker_failure(request_id, response)
        expected = [job["id"] for job in request["jobs"]]
        actual = [row["id"] for row in response["results"]]
        failed = response["status"] == "error"
        if (response["request_id"] != request_id
                or failed and (actual or response["error"] is None)
                or not failed and (actual != expected or response["error"] is not None
                                   or any(response[key] is None for key in ("execution", "metrics", "cache")))):
            self.close(force=True)
            return worker_failure(request_id, error("worker_protocol_error", "Response does not match the request"))
        return response

    def run(self, jobs):
        request = {"schema_version": VERSION, "request_id": uuid4().hex, "jobs": jobs}
        validate(request, REQUEST)
        if len(jobs) > self.settings["max_crops"] or len({job["id"] for job in jobs}) != len(jobs):
            return worker_failure(request["request_id"], error("request_limit", "Too many jobs or duplicate identifiers"))
        with self.lock:
            response = self._request(request)
            if (response["error"] and response["error"]["code"] == "initialization_error"
                    and self.settings["device"] == "gpu:0" and self.settings["cpu_fallback"] and self.command is None):
                self.close(force=True)
                self.fallback_from = "gpu:0"
                self.settings["device"] = "cpu"
                response = self._request(request)
            if self.fallback_from and response["execution"] is not None:
                response["execution"]["fallback_from"] = self.fallback_from
            return response
