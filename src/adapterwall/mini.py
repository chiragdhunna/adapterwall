"""A small multi-LoRA server that runs a real transformer on the CPU.

The model has random weights, so its text means nothing. Everything around it is real:
attention, LoRA adapters, a prefix cache made of KV blocks, adapter slots and a batch
scheduler. Each option below plants one isolation bug. Time is counted in work units,
so results do not depend on how busy the computer is.
"""

from __future__ import annotations

import hashlib
import os
import zlib
from collections import Counter, OrderedDict
from dataclasses import dataclass, field

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # threads only slow tiny matrices down

import numpy as np  # noqa: E402

from adapterwall.types import Reply, Request  # noqa: E402

VOCAB, WIDTH, LAYERS, HEADS, RANK, BLOCK = 256, 16, 2, 2, 4, 8
KV = list[tuple[np.ndarray, np.ndarray]]


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.maximum.reduce(x, -1, keepdims=True))
    return e / np.add.reduce(e, -1, keepdims=True)


class Model:
    def __init__(self) -> None:
        rng = np.random.default_rng(0)
        self.embed = rng.normal(0, 1, (VOCAB, WIDTH))
        self.position = rng.normal(0, 0.3, (4096, WIDTH))
        self.layers = [
            {n: rng.normal(0, WIDTH**-0.5, (WIDTH, WIDTH)) for n in ("q", "k", "v", "o", "up")}
            for _ in range(LAYERS)
        ]
        self.merged: dict = {}

    def adapter(self, name: str, version: int) -> list[dict[str, np.ndarray]] | None:
        """The base query, key and value matrices with a low-rank change merged in."""
        if name == "base":
            return None
        if (name, version) not in self.merged:
            rng = np.random.default_rng(zlib.crc32(f"{name}:{version}".encode()))
            self.merged[name, version] = [
                {
                    n: w[n]
                    + rng.normal(0, 0.35, (WIDTH, RANK)) @ rng.normal(0, 0.35, (RANK, WIDTH))
                    for n in ("q", "k", "v")
                }
                for w in self.layers
            ]
        return self.merged[name, version]

    def forward(self, tokens: list[int], past: KV, lora) -> tuple[np.ndarray, KV]:
        """Run new tokens on top of cached keys and values."""
        start = len(past[0][0]) if past else 0
        x = self.embed[tokens] + self.position[start : start + len(tokens)]
        n, new = len(tokens), []
        for i, w in enumerate(self.layers):
            h = x / np.sqrt((x * x).sum(-1, keepdims=True)) * WIDTH**0.5
            q, k, v = (h @ (lora[i][m] if lora else w[m]) for m in ("q", "k", "v"))
            if past:
                k, v = np.concatenate([past[i][0], k]), np.concatenate([past[i][1], v])
            new.append((k, v))
            split = lambda a: a.reshape(len(a), HEADS, -1).transpose(1, 0, 2)  # noqa: E731
            att = split(q) @ split(k).transpose(0, 2, 1) / (WIDTH / HEADS) ** 0.5
            if n > 1:
                att += np.triu(np.full((n, start + n), -1e9), start + 1)
            mixed = (_softmax(att) @ split(v)).transpose(1, 0, 2).reshape(n, WIDTH)
            x = x + mixed @ w["o"]
            x = x + np.tanh(x @ w["up"])
        return x[-1] @ self.embed.T / WIDTH**0.5, new


@dataclass
class _Running:
    index: int
    request: Request
    slot: int
    kv: KV
    token: int
    text: list[int] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)


class MiniServer:
    unit = "work units"
    can_reset = True

    def __init__(
        self,
        key: str = "tenant",  # what separates cache entries; see _salt
        slot_reuse: bool = False,  # give a busy adapter slot to someone else
        fair: bool = True,
        batch: int = 4,
        slots: int = 2,
        cache_blocks: int = 400,
    ) -> None:
        self.key, self.slot_reuse, self.fair = key, slot_reuse, fair
        self.batch, self.slot_count, self.cache_blocks = batch, slots, cache_blocks
        self.model = Model()
        self.reset()

    def reset(self) -> None:
        self.versions: Counter[str] = Counter()
        self.cache: OrderedDict[str, KV] = OrderedDict()
        self.slots: list[tuple[str, int] | None] = [None] * self.slot_count
        self.weights: list = [None] * self.slot_count

    def _salt(self, r: Request, version: int) -> str:
        """What a cached block depends on, besides its tokens."""
        tenant = f"tenant={r.tenant}"
        return {
            "tenant": f"adapter={r.adapter}@{version}|{tenant}",
            "shared": f"adapter={r.adapter}@{version}",  # right answers, but visible timing
            "no-adapter": tenant if r.adapter == "base" else "",
            "no-version": f"adapter={r.adapter}|{tenant}",
            "untagged": r.tenant if r.adapter == "base" else r.adapter,  # names can collide
        }[self.key]

    def _slot(self, adapter: str, version: int, busy: set[int]) -> int | None:
        """Find or load the adapter. Returns None if every slot is in use."""
        if adapter == "base":
            return -1
        want = (adapter, version)
        if want in self.slots:
            return self.slots.index(want)
        free = [i for i in range(self.slot_count) if i not in busy]
        if not free:
            if not self.slot_reuse:
                return None
            free = [0]
        slot = min(free, key=lambda i: self.slots[i] is not None)
        self.slots[slot] = want
        self.weights[slot] = self.model.adapter(*want)
        return slot

    def _lora(self, slot: int):
        return None if slot < 0 else self.weights[slot]

    def _prefill(self, r: Request, version: int, slot: int) -> tuple[_Running, int]:
        tokens = list(r.prompt.encode())
        keys, chain = [], self._salt(r, version)
        for i in range(0, len(tokens) - 1 - (len(tokens) - 1) % BLOCK, BLOCK):
            chain = hashlib.sha256(f"{chain}|{tokens[i : i + BLOCK]}".encode()).hexdigest()
            keys.append(chain)
        hits = 0
        while hits < len(keys) and keys[hits] in self.cache:
            self.cache.move_to_end(keys[hits])
            hits += 1
        kv: KV = []
        if hits:
            parts = [self.cache[k] for k in keys[:hits]]
            kv = [
                tuple(np.concatenate([p[layer][j] for p in parts]) for j in (0, 1))
                for layer in range(LAYERS)
            ]
        logits, kv = self.model.forward(tokens[hits * BLOCK :], kv, self._lora(slot))
        for b in range(hits, len(keys)):
            part = slice(b * BLOCK, (b + 1) * BLOCK)
            self.cache[keys[b]] = [(k[part], v[part]) for k, v in kv]
            if len(self.cache) > self.cache_blocks:
                self.cache.popitem(last=False)
        run = _Running(-1, r, slot, kv, 0)
        self._pick(run, logits)
        return run, len(tokens) - hits * BLOCK

    @staticmethod
    def _pick(run: _Running, logits: np.ndarray) -> None:
        p = _softmax(logits)
        run.token = int(p.argmax())
        run.text.append(run.token)
        run.scores.append(float(np.log(p[run.token])))

    def run(self, requests: list[Request]) -> list[Reply]:
        order = sorted(range(len(requests)), key=lambda i: requests[i].at)
        waiting: list[int] = []
        running: list[_Running] = []
        served: Counter[str] = Counter()
        first: dict[int, float] = {}
        version: dict[int, int] = {}  # fixed on arrival, however long the queue is
        replies: dict[int, Reply] = {}
        now = 0.0
        while order or waiting or running:
            while order and requests[order[0]].at <= now:
                i = order.pop(0)
                if requests[i].reload:
                    self.versions[requests[i].adapter] += 1
                    replies[i] = Reply("", 0.0)
                else:
                    waiting.append(i)
                    version[i] = self.versions[requests[i].adapter]
            if not waiting and not running:
                if order:
                    now = max(now, requests[order[0]].at)
                continue
            if self.fair:
                waiting.sort(key=lambda i: (served[requests[i].tenant], requests[i].at))
            for i in list(waiting):
                if len(running) >= self.batch:
                    break
                r = requests[i]
                slot = self._slot(r.adapter, version[i], {x.slot for x in running})
                if slot is None:
                    continue
                run, work = self._prefill(r, version[i], slot)
                run.index = i
                now += work
                first[i] = now - r.at
                served[r.tenant] += 1
                waiting.remove(i)
                running.append(run)
                if self.fair:
                    break  # look at the queue again before admitting more
            now += 1
            for x in list(running):
                if len(x.text) >= x.request.max_tokens:
                    running.remove(x)
                    text = bytes(x.text).decode("latin-1")
                    replies[x.index] = Reply(text, first[x.index], tuple(x.scores))
                    continue
                logits, x.kv = self.model.forward([x.token], x.kv, self._lora(x.slot))
                self._pick(x, logits)
        return [replies[i] for i in range(len(requests))]


SERVERS = {
    "correct": ("Separate cache per adapter, version and tenant", {}),
    "no-adapter-in-key": ("Cache key leaves out the adapter", {"key": "no-adapter"}),
    "name-collision": ("Adapter names and tenant names share one key", {"key": "untagged"}),
    "stale-after-reload": ("Cache survives an adapter update", {"key": "no-version"}),
    "slot-reuse": ("A busy adapter slot can be overwritten", {"slot_reuse": True}),
    "shared-cache": ("Tenants share cached prompts", {"key": "shared"}),
    "first-come": ("First come, first served queue", {"fair": False}),
}
