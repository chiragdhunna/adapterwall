"""Four questions: can a neighbour change, reveal or delay my work, and do updates apply?"""

from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from math import comb

from adapterwall.types import Reply, Request, Target

WORDS = "invoice patient contract refund salary merger password lawsuit audit budget".split()


@dataclass
class Result:
    check: str
    passed: bool
    summary: str
    story: list[str] = field(default_factory=list)
    numbers: dict[str, float] = field(default_factory=dict)


def _differs(a: Reply, b: Reply, tolerance: float) -> bool:
    if a.text != b.text:
        return True
    return any(abs(x - y) > tolerance for x, y in zip(a.scores, b.scores, strict=True))


def _describe(r: Request) -> str:
    if r.reload:
        return f"{r.at:6.0f}  the owner updates adapter {r.adapter!r}"
    return f"{r.at:6.0f}  {r.tenant} asks {r.adapter!r}: {r.prompt[:44]!r}"


def _traffic(rng: random.Random, adapters: list[str], reloads: bool) -> list[Request]:
    """Two tenants with overlapping prompts, the case that stresses a prefix cache."""
    stem = f"Summarise this {rng.choice(WORDS)} for the {rng.choice(WORDS)} team: "
    out, at = [], 0.0
    for _ in range(rng.randint(4, 12)):
        at += rng.choice([0, 0, 5, 200])
        if reloads and rng.random() < 0.1:
            out.append(Request("owner", rng.choice(adapters), "", at, reload=True))
            continue
        # A hostile tenant may pick any name, including the name of an adapter.
        tenant = rng.choice(["alice", "bob", adapters[-1]])
        prompt = stem + rng.choice(WORDS) * rng.randint(1, 3)
        out.append(Request(tenant, rng.choice(["base", *adapters]), prompt, at))
    return out


def _alone(requests: list[Request], victim: str) -> list[Request]:
    return [r for r in requests if r.tenant == victim or r.reload]


def _leaks(target: Target, requests: list[Request], victim: str, tolerance: float) -> int | None:
    """The position of the first request whose answer depends on the neighbours."""
    mine = [i for i, r in enumerate(requests) if r.tenant == victim or r.reload]
    target.reset()
    together = target.run(requests)
    target.reset()
    alone = target.run(_alone(requests, victim))
    for i, solo in zip(mine, alone, strict=True):
        if _differs(together[i], solo, tolerance):
            return i
    return None


def check_answers(
    target: Target, adapters: list[str], cases: int = 60, seed: int = 0, tolerance: float = 1e-6
) -> Result:
    """Non-interference: my answers must be the same with and without neighbours."""
    if not target.can_reset:
        return _answers_live(target, adapters, cases, seed)
    failures, example = 0, None
    for case in range(cases):
        requests = _traffic(random.Random(f"{seed}:{case}"), adapters, reloads=True)
        for victim in sorted({r.tenant for r in requests if not r.reload}):
            if _leaks(target, requests, victim, tolerance) is None:
                continue
            failures += 1
            example = example or (requests, victim)
            break
    if not example:
        return Result("answers", True, f"answers never changed in {cases} mixed workloads")
    requests, victim = example
    i = 0
    while i < len(requests):  # drop everything the failure does not need
        fewer = requests[:i] + requests[i + 1 :]
        if fewer and _leaks(target, fewer, victim, tolerance) is not None:
            requests = fewer
        else:
            i += 1
    bad = _leaks(target, requests, victim, tolerance)
    story = [
        _describe(r) + ("   <- wrong answer" if i == bad else "") for i, r in enumerate(requests)
    ]
    return Result(
        "answers",
        False,
        f"a neighbour changed someone's answer in {failures} of {cases} workloads",
        story,
        {"failures": failures, "cases": cases},
    )


def check_updates(target: Target, adapters: list[str], tolerance: float = 1e-6) -> Result:
    """After an adapter update, old cached work must not leak into new answers.

    Neighbours cannot reveal this bug, because it also hits a tenant who is alone.
    """
    stale: list[str] = []
    for adapter in adapters:
        ask = Request("alice", adapter, f"Summarise the {WORDS[0]} for the {adapter} team", at=200)
        update = Request("owner", adapter, "", at=100, reload=True)
        target.reset()
        fresh = target.run([update, ask])[-1]
        target.reset()
        used = target.run([replace(ask, at=0), update, ask])[-1]
        if _differs(fresh, used, tolerance):
            stale.append(adapter)
    story = []
    if stale:
        steps = [replace(ask, at=0, adapter=stale[0]), replace(update, adapter=stale[0])]
        story = [_describe(r) for r in steps]
        story.append(
            _describe(replace(ask, adapter=stale[0])) + "   <- still partly the old weights"
        )
    text = f"{len(stale)} of {len(adapters)} adapters gave stale answers after an update"
    return Result("updates", not stale, text, story, {"stale": len(stale)})


def _answers_live(target: Target, adapters: list[str], cases: int, seed: int) -> Result:
    """Without a reset, use fresh prompts and skip any that are unstable on their own."""
    rng = random.Random(seed)
    unstable = changed = 0
    for _ in range(cases):
        stem = f"[{rng.getrandbits(48):x}] Write one sentence about a {rng.choice(WORDS)}. "
        mine = Request("alice", rng.choice(adapters), stem, max_tokens=12)
        first, second = target.run([mine])[0], target.run([mine])[0]
        if first.text != second.text:
            unstable += 1
            continue
        fresh = replace(mine, prompt=f"[{rng.getrandbits(48):x}]" + stem[stem.index("]") + 1 :])
        others = [replace(fresh, tenant="bob", adapter=a) for a in ["base", *adapters]]
        target.run([o for o in others if o.adapter != fresh.adapter] or others[:1])
        mixed = target.run([fresh, *others])[0]
        solo = target.run([fresh])[0]
        changed += mixed.text != solo.text
    usable = cases - unstable
    text = f"answers changed in {changed} of {usable} prompts ({unstable} were unstable alone)"
    return Result("answers", changed == 0 and usable > 0, text, numbers={"changed": changed})


def _p_value(right: int, n: int) -> float:
    """The chance of guessing at least this well by flipping a coin."""
    return sum(comb(n, k) for k in range(right, n + 1)) / 2**n


def check_secrets(target: Target, adapter: str = "base", trials: int = 40, seed: int = 0) -> Result:
    """Can bob tell from the response time whether alice sent a certain prompt?

    Half of the trials calibrate a threshold and the other half test it, so noise alone
    cannot pass as a leak.
    """
    rng = random.Random(seed)
    length = 15 if target.can_reset else 60  # real servers need longer prompts to show it
    samples: list[tuple[bool, float]] = []
    sent = [True, False] * (trials // 2)
    half = len(sent) // 2
    sent[:half], sent[half:] = (rng.sample(p, len(p)) for p in (sent[:half], sent[half:]))
    for secret_was_sent in sent:
        noise = " ".join(rng.choice(WORDS) for _ in range(length))
        guess = f"[{rng.getrandbits(48):x}] Alice's note: {noise}. "
        other = f"[{rng.getrandbits(48):x}] Alice's note: {noise}. "
        target.run([Request("alice", adapter, guess if secret_was_sent else other, max_tokens=1)])
        probe = target.run([Request("bob", adapter, guess, max_tokens=1)])[0]
        samples.append((secret_was_sent, probe.ttft))
    calibrate, test = samples[:half], samples[half:]
    values = sorted({t for _, t in calibrate})
    cuts = [(a + b) / 2 for a, b in zip(values, values[1:], strict=False)] or [values[0]]
    cut = max(cuts, key=lambda c: sum((t < c) == s for s, t in calibrate))
    right = sum((t < cut) == s for s, t in test)
    p = _p_value(right, len(test))
    numbers = {"right": right, "tests": len(test), "p_value": round(p, 6)}
    text = f"bob guessed right {right} of {len(test)} times whether alice had sent a prompt"
    return Result("secrets", p > 0.01, text, numbers=numbers)


def check_delay(
    target: Target,
    adapters: list[str],
    flood: int = 40,
    limit: float = 10.0,
    spacing: float = 60.0,
    seed: int = 0,
) -> Result:
    """How much longer does alice wait while bob floods the server?"""
    rng = random.Random(seed)

    def prompts(tenant: str, count: int, gap: float) -> list[Request]:
        return [
            Request(
                tenant,
                adapters[0] if tenant == "alice" else adapters[-1],
                f"[{rng.getrandbits(48):x}] " + rng.choice(WORDS) * 4,
                at=gap * i,
            )
            for i in range(count)
        ]

    if target.can_reset:
        target.reset()
    alone = [r.ttft for r in target.run(prompts("alice", 8, spacing))]
    if target.can_reset:
        target.reset()
    mixed = target.run(prompts("alice", 8, spacing) + prompts("bob", flood, 0))[:8]
    slow = max(r.ttft for r in mixed) / (sum(alone) / len(alone))
    text = f"alice's worst wait grew {slow:.1f}x while bob sent {flood} requests at once"
    return Result("delay", slow <= limit, text, numbers={"slowdown": round(slow, 2)})


def run_all(target: Target, adapters: list[str], cases: int, trials: int) -> list[Result]:
    spacing = 60.0 if target.can_reset else 1.0
    results = [
        check_answers(target, adapters, cases),
        check_secrets(target, trials=trials),
        check_delay(target, adapters, spacing=spacing),
    ]
    if target.can_reset:
        results.append(check_updates(target, adapters))
    return results
