"""Deterministic critic used in place of an LLM verifier."""

from ple_harness.critic.engine import DEFAULT_CHECKERS, review

__all__ = ["DEFAULT_CHECKERS", "review"]
