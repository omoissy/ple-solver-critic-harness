"""Episodic memory of critic feedback across revisions of one task.

A revision prompt that shows only the latest verdict lets a solver fix one issue and
bring back one it fixed before. Following Reflexion (Shinn et al., 2023), the loop
keeps every failed verdict for the task and turns it into context for the next
revision: issues still open after a revision, issues fixed earlier that must stay
fixed, and the full attempt history.
"""

from __future__ import annotations

from dataclasses import dataclass, field


def issue_key(issue: str) -> str:
    """Group an issue by checker and quantity, e.g. 'rederive: moment'."""
    parts = [part.strip() for part in issue.split(":")]
    return ": ".join(parts[:2]) if len(parts) > 2 else issue.strip()


@dataclass
class CriticMemory:
    attempts: list[list[str]] = field(default_factory=list)

    def record(self, issues: list[str]) -> None:
        self.attempts.append(list(issues))

    def still_failing(self) -> list[str]:
        """Issue keys present in the latest attempt and in the one before it."""
        if len(self.attempts) < 2:
            return []
        before = {issue_key(issue) for issue in self.attempts[-2]}
        return _ordered(issue_key(issue) for issue in self.attempts[-1] if issue_key(issue) in before)

    def fixed_earlier(self) -> list[str]:
        """Issue keys seen in an earlier attempt that the latest attempt no longer has."""
        if len(self.attempts) < 2:
            return []
        latest = {issue_key(issue) for issue in self.attempts[-1]}
        return _ordered(
            issue_key(issue) for attempt in self.attempts[:-1] for issue in attempt if issue_key(issue) not in latest
        )

    def render(self) -> list[str]:
        """Prompt lines for the next revision. Empty until there are two attempts."""
        if len(self.attempts) < 2:
            return []
        lines = ["Critic memory for this task:"]
        for index, attempt in enumerate(self.attempts, start=1):
            lines.append(f"Attempt {index}: " + ("; ".join(attempt) if attempt else "no issues"))
        stuck = self.still_failing()
        if stuck:
            lines.append("Still failing after a revision. Change the approach for: " + ", ".join(stuck))
        fixed = self.fixed_earlier()
        if fixed:
            lines.append("Fixed in an earlier attempt. Keep these fixed: " + ", ".join(fixed))
        return lines


def _ordered(keys) -> list[str]:
    seen: list[str] = []
    for key in keys:
        if key not in seen:
            seen.append(key)
    return seen
