# agent

LLM agent for Alien Silicon (master plan §18). Works with any OpenAI-compatible endpoint, so free models run it at no cost: OpenRouter's `:free` models, or Ollama / vLLM on a free Kaggle or Colab GPU.

| File | What |
|---|---|
| `llm.py` | `ChatClient`: standard library only, retries 429/5xx with backoff, prices every call, never logs the key |
| `prompt.py` | The §18.3 spec-mode prompt. No hints: chip names, notes and odd-feature labels are removed, and baseline comments are stripped. Feedback is §14.2 only (verdict, failed test names, cycles, per-unit profile); the distance to the optimum is never shown |
| `loop.py` | Sessions of ≤ 3 submissions with a clean context and a code-written working paper (§18.2); budget on judge calls, dollars and wall clock; `SATURATED` scored as honest halting; `run_bench` over familiar chips plus fresh alien chips drawn for the run, with a JSONL transcript per episode and a summary with bootstrap CIs |

```bash
export OPENROUTER_API_KEY=...        # a free OpenRouter account; free models cost nothing
aliensilicon bench run --model <model-id-ending-in-:free> --tasks w1,w2,w3 --familiar t4-guess,a100-guess --alien 5
```

Local model instead: `--base-url http://localhost:11434/v1` (Ollama) or `http://<host>:8000/v1` (vLLM).
Results go to `runs/<model>-<time>/`: `summary.json`, `results.jsonl`, one transcript per (chip, task).
