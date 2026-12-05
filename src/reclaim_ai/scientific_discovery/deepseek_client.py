"""Ollama chat integration. Only final content is passed to the validator."""

import time
from urllib.parse import urlsplit

from .providers.base import RequestFailure


class DeepSeekClient:
    def __init__(self, transport, options):
        self.transport = transport
        self.options = options
        self.endpoint = options["endpoint"].rstrip("/")
        parsed = urlsplit(self.endpoint)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username or parsed.password or parsed.query or parsed.fragment):
            raise ValueError("Invalid Ollama endpoint")
        self.model = options["model"]
        self.metrics = []
        self.model_digest = None
        self.model_checked = False

    def check_model(self):
        self.transport.logger.info("DeepSeek checking model availability")
        tags = self.transport.request("ollama", self.endpoint + "/api/tags", policy=self.options)
        models = tags.get("models")
        if not isinstance(models, list):
            raise RequestFailure("invalid Ollama model listing")
        match = next((tag for tag in models if isinstance(tag, dict)
                      and self.model in (tag.get("name"), tag.get("model"))), None)
        if match is None:
            raise RequestFailure("configured Ollama model unavailable")
        self.model_digest = match.get("digest")
        self.model_checked = True
        return self.model_digest

    def generate(self, prompt, validate, *, response_format="json"):
        if not self.model_checked:
            self.check_model()
        options = self.options
        payload = {
            "model": self.model, "stream": False, "think": options["think"],
            "format": response_format, "keep_alive": 0 if options["unload"] else "5m",
            "options": {key: options[key] for key in ("num_ctx", "num_predict", "temperature")},
            "messages": [{"role": "user", "content": prompt}],
        }
        self.transport.logger.info("DeepSeek inference started")
        start = time.monotonic()
        data = self.transport.request("ollama", self.endpoint + "/api/chat", payload=payload,
                                      policy=options)
        stats = {
            "seconds": round(time.monotonic() - start, 3), "tokens": data.get("eval_count"),
            "prompt_tokens": data.get("prompt_eval_count"),
            "inference_seconds": (data["eval_duration"] / 1e9 if isinstance(data.get("eval_duration"), int) else None),
        }
        self.metrics.append(stats)
        self.transport.logger.info("DeepSeek response %s", stats)
        if data.get("done") is not True or data.get("done_reason") != "stop":
            raise RequestFailure("DeepSeek truncated or did not complete normally")
        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise RequestFailure("DeepSeek returned empty final content")
        try:
            return validate(content)
        except (ValueError, TypeError) as exc:
            raise RequestFailure("DeepSeek returned invalid structured output") from exc

