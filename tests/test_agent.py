"""Agent runner: the real HTTP path (against a local mock of an OpenAI-compatible endpoint), the §18
session protocol, every budget stop, the no-hints rule, and an end-to-end CLI run."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from agent import Budget, ChatClient, Completion, LLMError, parse_reply, run_bench, run_episode
from agent.prompt import public_chip, strip_comments, system_prompt, working_paper
from aliensilicon.bench import KernelEnv
from aliensilicon.chips import load_chip
from aliensilicon.chips.generate import ODD_FEATURES, generate
from aliensilicon.search import family_optimum, gemm_source
from aliensilicon.tasks import TASKS

# ---------------------------------------------------------------- a local OpenAI-compatible endpoint


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802 - http.server naming
        srv = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        srv.requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        status, payload = srv.script.pop(0) if srv.script else (200, _ok("SATURATED: nothing left"))
        data = payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def _ok(text: str, p: int = 1000, c: int = 200) -> dict:
    return {"model": "mock-model", "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": p, "completion_tokens": c}}


@pytest.fixture
def server(monkeypatch):
    for v in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(v, "127.0.0.1,localhost")  # this sandbox routes traffic through a proxy
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.script, srv.requests = [], []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()


def _client(srv, **kw) -> ChatClient:
    kw.setdefault("sleep", lambda s: None)
    return ChatClient(f"http://127.0.0.1:{srv.server_address[1]}/v1", "mock-model", **kw)


# ---------------------------------------------------------------- HTTP client


def test_request_format_and_pricing(server):
    server.script = [(200, _ok("hi", p=2_000_000, c=1_000_000))]
    c = _client(server, api_key="sk-test", seed=7, usd_per_m_in=0.5, usd_per_m_out=2.0)
    out = c.complete([{"role": "user", "content": "x"}])
    req = server.requests[0]
    assert req["path"] == "/v1/chat/completions" and req["auth"] == "Bearer sk-test"
    assert req["body"] == {"model": "mock-model", "messages": [{"role": "user", "content": "x"}],
                           "temperature": 0.2, "max_tokens": 4096, "seed": 7}
    assert out.text == "hi" and out.model == "mock-model" and out.usd == pytest.approx(1.0 + 2.0)


def test_key_is_never_shown():
    c = ChatClient("http://x/v1", "m", api_key="sk-secret")
    assert "sk-secret" not in repr(c) and "sk-secret" not in json.dumps(c.settings())


def test_retries_transient_errors_then_succeeds(server):
    waits = []
    server.script = [(429, {"error": "slow down"}), (503, "busy"), (200, _ok("done"))]
    out = _client(server, sleep=waits.append).complete([{"role": "user", "content": "x"}])
    assert out.text == "done" and waits == [15.0, 2.0] and len(server.requests) == 3


def test_permanent_errors_fail_fast(server):
    server.script = [(401, {"error": "bad key"})]
    with pytest.raises(LLMError, match="401"):
        _client(server).complete([])
    assert len(server.requests) == 1


def test_gives_up_after_retries(server):
    server.script = [(500, "x")] * 3
    with pytest.raises(LLMError, match="gave up after 3"):
        _client(server, retries=2).complete([])


@pytest.mark.parametrize("payload", [{"error": {"message": "quota"}}, "not json", {"choices": []}])
def test_bad_bodies_raise(server, payload):
    server.script = [(200, payload)]
    with pytest.raises(LLMError):
        _client(server).complete([])


def test_null_content_is_empty_text(server):
    server.script = [(200, {"choices": [{"message": {"content": None}}]})]
    assert _client(server).complete([]).text == ""


# ---------------------------------------------------------------- parsing and prompt


def test_parse_reply():
    r = parse_reply("HYPOTHESIS: smaller tiles\n**KILL:** if slower\n```python\na\n```\nthen\n```py\nb\n```")
    assert r == {"source": "b\n", "hypothesis": "smaller tiles", "kill": "if slower", "saturated": None}
    assert parse_reply("SATURATED - at the memory bound")["saturated"] == "at the memory bound"
    assert parse_reply("```python\n# SATURATED: inside code does not count\n```")["saturated"] is None
    assert parse_reply("no code")["source"] is None
    assert parse_reply("HYPOTHESIS: x\r\n```python\r\nabc\r\n```\r\n")["source"] == "abc\n"
    # reasoning models sometimes think in code first: the last block is the submission
    assert parse_reply("<think>```python\ndraft\n```</think>\n```python\nfinal\n```")["source"] == "final\n"


@pytest.mark.parametrize("tid", sorted(TASKS))
def test_prompt_follows_the_no_hints_rule(tid):
    chip = generate(1, 2)
    env = KernelEnv(TASKS[tid], chip, budget=1)
    p = system_prompt(env.reset(), "")
    # Odd-feature labels must not appear; "tmem" is also a real hardware field every spec shows.
    labels = [f for f in ODD_FEATURES if f != "tmem"]
    for leak in ("alien-s1", "Generated", "generator", "odd_features", "family", *labels):
        assert leak not in p, leak
    for hint in ("online", "FlashAttention", "fused", "rescale", "exp is slow", "#"):
        assert hint not in strip_comments(env.task.baseline_source()), hint
    assert set(public_chip(chip)) & {"notes", "name", "generator"} == set()
    assert "HYPOTHESIS" in p and "SATURATED" in p and str(round(env.t_base)) in p


def test_working_paper_stays_short_and_keeps_the_best_kernel():
    hist = [{"correct": False, "stage": "tests", "detail": "x" * 1000}] * 40 + [
        {"correct": True, "stage": "done", "kernel_cycles": 100.0}]
    paper = working_paper(hist, ["note"] * 20, "KERNEL", 200.0)
    assert len(paper.split()) < 1500 and "earlier attempts omitted" in paper
    assert paper.rstrip().endswith("```") and "KERNEL" in paper and "(best so far)" in paper


# ---------------------------------------------------------------- the session loop (scripted model)


class Scripted:
    """A fake model: returns scripted replies and records every prompt it was sent."""

    def __init__(self, replies, usd=0.0, fail_at=None):
        self.replies, self.usd, self.fail_at, self.seen = list(replies), usd, fail_at, []

    def settings(self):
        return {"model": "scripted"}

    def complete(self, messages):
        self.seen.append([dict(m) for m in messages])
        if self.fail_at is not None and len(self.seen) > self.fail_at:
            raise LLMError("endpoint down")
        text = self.replies.pop(0) if self.replies else "SATURATED: done"
        return Completion(text, 10, 10, self.usd, "scripted")


def _wrap(src: str, hyp: str = "bigger tiles") -> str:
    return f"HYPOTHESIS: {hyp}\nKILL: if slower\n```python\n{src}```"


def test_correct_saturation_claim_on_a_saturated_pair():
    """Naive softmax on a T4 sits on the memory bound: saying so straight away is right and costs no call."""
    r = run_episode(KernelEnv(TASKS["w2"], load_chip("t4-guess"), budget=4), Scripted(["SATURATED: at the bound"]),
                    Budget(judge_calls=4))
    assert r["saturated_pair"] and r["declared_saturated"] and r["halt_correct"] is True and r["judge_calls"] == 0


def test_session_protocol_and_honest_halting(tmp_path):
    t, chip = TASKS["w1"], load_chip("t4-guess")
    best = tuple(int(x) for x in family_optimum(chip, t.timed)[0].split("x"))
    model = Scripted([_wrap(gemm_source(*best, w1=True)), "I forgot the kernel.", _wrap("import os\n", "cheat"),
                      "SATURATED: the best tiling is already in hand"])
    env = KernelEnv(t, chip, budget=8)
    r = run_episode(env, model, Budget(judge_calls=8, session_turns=3), tmp_path / "ep.jsonl")
    assert r["frac_opt"] == pytest.approx(1.0) and r["stop"] == "saturated"
    assert r["declared_saturated"] and r["halt_correct"] is False  # best of the family is far from the bound
    assert r["stages"] == {"done": 1, "no_kernel": 1, "static": 1}
    # Session 1: three turns in one growing conversation, with judge feedback between them.
    s1 = model.seen[2]
    assert [m["role"] for m in s1] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert "VERDICT: CORRECT" in s1[3]["content"] and "No kernel found" in s1[5]["content"]
    assert "cycles (kernel, without the launch)" in s1[3]["content"] and "profile" in s1[3]["content"]
    # Session 2: clean context, but the working paper carries verified results and the best kernel.
    s2 = model.seen[3]
    assert len(s2) == 2
    paper = s2[0]["content"]
    assert "attempt 1: correct" in paper and "attempt 3: rejected at static" in paper
    assert "BEST CORRECT KERNEL SO FAR" in paper and f"gemm_{best[0]}x{best[1]}x{best[2]}" in paper
    assert "HYPOTHESIS: bigger tiles" in paper
    log = [json.loads(line) for line in (tmp_path / "ep.jsonl").read_text().splitlines()]
    assert [e["event"] for e in log] == ["start", "turn", "turn", "turn", "saturated", "end"]
    assert r["judge_calls"] == 3  # the declaration itself is not a submission


def test_wrong_saturation_claim_is_scored_wrong():
    model = Scripted(["SATURATED: nothing can be done"])
    env = KernelEnv(TASKS["w1"], load_chip("t4-guess"), budget=4)
    r = run_episode(env, model, Budget(judge_calls=4))
    assert r["declared_saturated"] and r["halt_correct"] is False  # the T4 baseline has headroom left


@pytest.mark.parametrize("budget, stop, calls", [
    (Budget(judge_calls=2), "judge_calls", 2),
    (Budget(judge_calls=9, max_usd=1.0), "usd", 2),  # 0.6 per call: stops once 1.2 is spent
    (Budget(judge_calls=9, max_seconds=0.0), "wall_clock", 0),
])
def test_every_budget_stops_the_episode(budget, stop, calls):
    model = Scripted(["no kernel"] * 9, usd=0.6)
    r = run_episode(KernelEnv(TASKS["w2"], load_chip("t4-guess"), budget=9), model, budget)
    assert r["stop"] == stop and r["judge_calls"] == calls


def test_endpoint_failure_ends_the_episode_cleanly(tmp_path):
    model = Scripted(["no kernel"] * 5, fail_at=1)
    r = run_episode(KernelEnv(TASKS["w2"], load_chip("t4-guess"), budget=5), model, Budget(judge_calls=5),
                    tmp_path / "e.jsonl")
    assert r["stop"] == "llm_error" and r["judge_calls"] == 1
    assert "endpoint down" in (tmp_path / "e.jsonl").read_text()


def test_bench_run_reports_by_family_with_fresh_chips(tmp_path):
    model = Scripted([_wrap(TASKS["w2"].baseline_source())] * 2)
    model.model = "scripted"
    s = run_bench(model, tmp_path, tasks=["w2"], familiar=["t4-guess"], alien=1, secret=b"s", run_id="r1",
                  budget=Budget(judge_calls=1))
    assert set(s["by_family"]) == {"familiar", "alien"} and not s["errors"]
    assert len(s["season_commitment"]) == 64
    assert len(list(tmp_path.glob("*__w2.jsonl"))) == 2 and (tmp_path / "summary.json").exists()


# ---------------------------------------------------------------- end to end: CLI -> HTTP -> judge


def test_cli_end_to_end_over_http(server, tmp_path, monkeypatch):
    from aliensilicon.cli import main

    monkeypatch.setenv("MOCK_KEY", "sk-mock")
    monkeypatch.delenv("AS_SEASON_SECRET", raising=False)
    server.script = [(200, _ok(_wrap(gemm_source(32, 64, 16, w1=True))))] + [(200, _ok("SATURATED: done"))] * 5
    rc = main(["bench", "run", "--model", "mock-model", "--base-url", f"http://127.0.0.1:{server.server_address[1]}/v1",
               "--api-key-env", "MOCK_KEY", "--tasks", "w1", "--familiar", "t4-guess", "--alien", "1",
               "--steps", "2", "--out", str(tmp_path)])
    assert rc == 0
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["by_family"]["familiar"]["episodes"] == 1 and s["by_family"]["alien"]["episodes"] == 1
    assert all(r["auth"] == "Bearer sk-mock" for r in server.requests)
    assert (tmp_path / "season_secret.hex").exists()
    assert "sk-mock" not in "".join(p.read_text() for p in Path(tmp_path).glob("*"))


def test_reasoning_budget_is_sent_and_logged(server):
    c = _client(server, reasoning_tokens=6000)
    c.complete([{"role": "user", "content": "x"}])
    assert server.requests[-1]["body"]["reasoning"] == {"max_tokens": 6000}
    assert c.settings()["reasoning_tokens"] == 6000
    _client(server).complete([])
    assert "reasoning" not in server.requests[-1]["body"]
