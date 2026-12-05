"""LLM agent for Alien Silicon (master plan §18): an OpenAI-compatible chat client, the spec-mode
prompt, and the session loop over `aliensilicon.bench.KernelEnv`."""
from .llm import OPENROUTER, ChatClient, Completion, LLMError
from .loop import Budget, run_bench, run_episode, summarize
from .prompt import parse_reply, public_chip, system_prompt
