"""Test a real OpenAI-compatible server, such as vLLM with several adapters."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from adapterwall.types import Reply, Request

LOCAL = {"localhost", "127.0.0.1", "::1"}


class HttpTarget:
    unit = "seconds"
    can_reset = False

    def __init__(
        self,
        url: str,
        adapters: dict[str, str],
        keys: dict[str, str] | None = None,
        own_server: bool = False,
    ) -> None:
        """``adapters`` maps our names to the server's model names; ``keys`` holds API keys."""
        parts = urllib.parse.urlsplit(url)
        if parts.scheme not in ("http", "https"):
            raise ValueError("the server address must start with http:// or https://")
        if parts.hostname not in LOCAL and not own_server:
            raise ValueError(
                "this is not a local server. Test only servers you run yourself, "
                "and confirm it with --i-run-this-server"
            )
        self.url = url.rstrip("/") + "/v1/completions"
        self.adapters, self.keys = adapters, keys or {}

    def reset(self) -> None:
        raise NotImplementedError

    def _send(self, r: Request) -> Reply:
        body = {
            "model": self.adapters[r.adapter],
            "prompt": r.prompt,
            "max_tokens": r.max_tokens,
            "temperature": 0,
            "stream": True,
        }
        headers = {"Content-Type": "application/json"}
        if r.tenant in self.keys:
            headers["Authorization"] = f"Bearer {self.keys[r.tenant]}"
        request = urllib.request.Request(self.url, json.dumps(body).encode(), headers)
        start, first, text = time.perf_counter(), None, []
        with urllib.request.urlopen(request, timeout=300) as reply:
            for line in reply:
                if not line.startswith(b"data:") or b"[DONE]" in line:
                    continue
                first = first or time.perf_counter() - start
                choices = json.loads(line[5:]).get("choices") or [{}]
                text.append(choices[0].get("text") or "")
        if first is None:
            raise RuntimeError("the server sent no tokens")
        return Reply("".join(text), first)

    def run(self, requests: list[Request]) -> list[Reply]:
        if any(r.reload for r in requests):
            raise ValueError("reloading adapters over HTTP is not supported")
        replies: dict[int, Reply] = {}
        errors: list[Exception] = []
        start = time.perf_counter()

        def work(i: int, r: Request) -> None:
            time.sleep(max(0.0, r.at - (time.perf_counter() - start)))
            try:
                replies[i] = self._send(r)
            except (OSError, RuntimeError, ValueError) as error:
                errors.append(error)

        threads = [threading.Thread(target=work, args=x) for x in enumerate(requests)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise RuntimeError(f"{len(errors)} requests failed; the first error: {errors[0]}")
        return [replies[i] for i in range(len(requests))]
