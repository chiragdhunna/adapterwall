<p align="center">
  <img src="docs/cover.svg" width="100%" alt="adapterwall: Tenants share one model server. Can your neighbour see through the wall?">
</p>

<p align="center">
  <a href="https://github.com/chiragdhunna/adapterwall/actions/workflows/ci.yml"><img src="https://github.com/chiragdhunna/adapterwall/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB" alt="Python 3.11 or newer">
  <img src="https://img.shields.io/badge/cost-free%2C%20runs%20locally-2e7d32" alt="Free, runs locally">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-444" alt="MIT license"></a>
</p>

<p align="center"><a href="#results">Results</a> &nbsp;·&nbsp; <a href="#quick-start">Quick start</a> &nbsp;·&nbsp; <a href="#test-your-own-server">Your server</a> &nbsp;·&nbsp; <a href="#how-it-works">How it works</a> &nbsp;·&nbsp; <a href="#limits">Limits</a></p>

One GPU can serve hundreds of customers, each with a small LoRA adapter on a shared base model. They also share its cache, its adapter slots and its queue. A mistake in any of them lets one customer change, reveal or delay another's work.

**adapterwall tests the wall between them,** and shrinks each failure to the few requests that cause it.

This happens in real servers. A [vLLM report](https://github.com/vllm-project/vllm/issues/66885) describes one tenant poisoning another's image cache, and a [vLLM patch](https://github.com/vllm-project/vllm/pull/44706) addresses adapter names that collide with cache salts.

## Results

Seven versions of a small bundled server. Six have one design flaw each:

| Server | Answers | Secrets | Delay | Updates |
| --- | --- | --- | --- | --- |
| **Separate cache per adapter, version and tenant** | Pass | Pass | Pass | Pass |
| Cache key leaves out the adapter | **Wrong in 45 of 60** | Pass | Pass | **Stale** |
| Adapter and tenant names can collide | **Wrong in 13 of 60** | Pass | Pass | **Stale** |
| Busy adapter slot can be overwritten | **Wrong in 21 of 60** | Pass | Pass | Pass |
| Cache survives an adapter update | Pass | Pass | Pass | **Stale** |
| Tenants share cached prompts | Pass | **Guessed 30 of 30** | Pass | Pass |
| First come, first served | Pass | Pass | **43x slower** | Pass |

The shared cache is the subtle one. Every answer is right, but a neighbour can tell from the response time whether you sent a certain prompt. Without a leak, the guesses are coin flips: 16 of 30.

A shortest example for the first flaw:

```text
  0  alice asks 'legal': 'Summarise this refund for the refund team: p'
200  bob asks 'sales':   'Summarise this refund for the refund team: r'   <- wrong answer
```

Full data: [`results/bench.json`](results/bench.json).

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). Everything runs on your CPU, with no account, no GPU and no model download.

```sh
git clone https://github.com/chiragdhunna/adapterwall.git
cd adapterwall
uv sync
uv run adapterwall bench
uv run adapterwall test shared-cache
```

## Test your own server

Any server with the OpenAI completions API works, such as vLLM with several adapters:

```sh
uv run adapterwall live --url http://127.0.0.1:8000 --base my-model --adapter support --adapter legal
```

If your tenants use different API keys, put them in environment variables and add `--key-a ALICE_KEY --key-b BOB_KEY`. It exits with 1 if a check fails.

**Test only servers you run yourself,** and use a test copy, because one check floods the queue. Addresses other than this computer need `--i-run-this-server`.

## How it works

```mermaid
flowchart TD
    R[Random requests from several tenants<br>with overlapping prompts] --> A
    A["Answers: run them together, then alone.<br>Any difference is interference"]
    R --> S["Secrets: alice sends a prompt, or not.<br>Can bob tell from his response time?"]
    R --> D["Delay: bob floods the queue.<br>How much longer does alice wait?"]
    R --> U["Updates: swap an adapter's weights.<br>Do old cached results survive?"]
```

- **The bundled server runs a real transformer** with LoRA adapters, a KV cache and a batch scheduler. Its weights are random and tiny, so its text is meaningless but its mistakes are real.
- **Timing is counted in work units** on the bundled server, so a busy computer cannot change the result.
- **A lucky guess is not a leak.** Half of the trials set the threshold, and the other half must beat a coin flip with p below 0.01.
- **Updates have their own check** because a stale cache also hits a tenant who is alone. Comparing with and without neighbours can never reveal it.

## Limits

- A live server cannot be reset between runs, so its answer check is weaker than on the bundled one, and the update check is skipped.
- Networks add noise. A failed secrets check is strong evidence, but a pass is not proof.
- The delay limit of 10x is a choice. Set the one that your customers would accept.
- Only text prompts are tested, not images.

## Development

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

CI runs these checks on Linux and Windows with Python 3.11 and 3.13, then builds the package and runs it in a clean environment. Pushing a `v*` tag publishes a GitHub release.

## License

[MIT](LICENSE) © 2026 Chirag Dhunna
