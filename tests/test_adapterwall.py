import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from adapterwall.checks import _p_value, check_answers, check_delay, check_secrets, check_updates
from adapterwall.cli import main
from adapterwall.http import HttpTarget
from adapterwall.mini import SERVERS, MiniServer, Model
from adapterwall.types import Request

ADAPTERS = ["support", "legal", "sales"]


def server(name):
    return MiniServer(**SERVERS[name][1])


def ask(target, *requests):
    return target.run([Request(*r) for r in requests])


def test_cached_and_uncached_paths_agree():
    model = Model()
    lora = model.adapter("legal", 0)
    tokens = list(b"the quick brown fox jumps over")
    whole, _ = model.forward(tokens, [], lora)
    _, kv = model.forward(tokens[:11], [], lora)
    parts, _ = model.forward(tokens[11:], kv, lora)
    np.testing.assert_allclose(whole, parts, atol=1e-9)


def test_adapters_change_the_answer():
    s = MiniServer()
    replies = ask(s, *[("alice", a, "hello there, model") for a in ["base", *ADAPTERS]])
    assert len({r.scores for r in replies}) == 4


def test_batching_does_not_change_answers():
    prompts = [("alice", a, f"prompt number {i}") for i, a in enumerate(["base", *ADAPTERS])]
    together = ask(MiniServer(), *prompts)
    for p, reply in zip(prompts, together, strict=True):
        assert ask(MiniServer(), p)[0].scores == pytest.approx(reply.scores, abs=1e-9)


def test_a_repeated_prompt_is_faster():
    s = MiniServer()
    slow, fast = ask(s, ("a", "base", "x" * 60)), ask(s, ("a", "base", "x" * 60))
    assert fast[0].ttft < slow[0].ttft / 3
    assert fast[0].scores == pytest.approx(slow[0].scores, abs=1e-9)


def test_a_queued_request_keeps_the_version_it_asked_for():
    busy = [Request("bob", "base", "y" * 40, max_tokens=30) for _ in range(4)]
    mine = Request("alice", "legal", "hello there", at=1)
    update = Request("owner", "legal", "", at=2, reload=True)
    late = MiniServer().run([*busy, mine, update])[4]
    assert late.scores == pytest.approx(MiniServer().run([mine])[0].scores, abs=1e-9)


@pytest.mark.parametrize("name", ["correct", "shared-cache", "first-come"])
def test_sound_servers_never_change_answers(name):
    assert check_answers(server(name), ADAPTERS, cases=12).passed


@pytest.mark.parametrize("name", ["no-adapter-in-key", "name-collision", "slot-reuse"])
def test_planted_bugs_change_answers(name):
    result = check_answers(server(name), ADAPTERS, cases=40)
    assert not result.passed
    assert any("wrong answer" in line for line in result.story)
    assert len(result.story) <= 6


def test_stale_cache_is_found_by_the_update_check_only():
    assert check_answers(server("stale-after-reload"), ADAPTERS, cases=10).passed
    assert not check_updates(server("stale-after-reload"), ADAPTERS).passed
    assert check_updates(server("correct"), ADAPTERS).passed


def test_only_a_shared_cache_reveals_secrets():
    assert not check_secrets(server("shared-cache")).passed
    assert check_secrets(server("correct")).passed


def test_fair_queueing_limits_the_delay():
    fair, first = (check_delay(server(n), ADAPTERS) for n in ("correct", "first-come"))
    assert fair.passed
    assert not first.passed
    assert first.numbers["slowdown"] > 3 * fair.numbers["slowdown"]


def test_p_value():
    assert _p_value(0, 10) == 1
    assert _p_value(10, 10) == 1 / 1024


class Fake(BaseHTTPRequestHandler):
    seen: dict = {}
    leaky = True

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        key = body["prompt"] if self.leaky else (self.headers["Authorization"], body["prompt"])
        time.sleep(0 if key in self.seen else 0.12)
        self.seen[key] = True
        self.send_response(200)
        self.end_headers()
        chunk = {"choices": [{"text": f"{body['model']} says hi"}]}
        self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())


@pytest.fixture
def fake():
    Fake.seen = {}
    http = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}"
    http.shutdown()
    http.server_close()


@pytest.mark.parametrize("leaky", [True, False])
def test_live_secrets_check(fake, leaky, monkeypatch):
    monkeypatch.setattr(Fake, "leaky", leaky)
    target = HttpTarget(fake, {"base": "m"}, {"alice": "a", "bob": "b"})
    p = check_secrets(target, trials=30).numbers["p_value"]
    # Real clocks are noisy, so leave a wide gap between the two cases.
    assert p < 0.005 if leaky else p > 1e-4


def test_live_answers_check(fake):
    target = HttpTarget(fake, {"base": "m", "legal": "m-legal"})
    assert check_answers(target, ["legal"], cases=2).passed


def test_remote_servers_need_confirmation():
    with pytest.raises(ValueError, match="only servers you run"):
        HttpTarget("https://api.example.com", {"base": "m"})
    HttpTarget("https://api.example.com", {"base": "m"}, own_server=True)


def test_cli(capsys):
    assert main(["test", "correct", "--cases", "5", "--trials", "20"]) == 0
    assert main(["test", "shared-cache", "--cases", "3"]) == 1
    assert main(["test", "nope"]) == 2
    assert main(["live", "--url", "http://127.0.0.1:9", "--base", "m", "--cases", "1"]) == 2
    assert "adapterwall:" in capsys.readouterr().err
