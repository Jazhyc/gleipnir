"""Monitor traffic replayed from TraceLab's coding-agent trace.

TraceLab (SyFI Lab, University of Washington, https://tracelab.cs.washington.edu,
arXiv 2606.30560) recorded 4,265 Claude Code and Codex sessions (357,161 LLM
rounds) and released the token counts and timestamps, without text, under
CC BY 4.0. A monitor scores each agent action against the trajectory so far,
so round i becomes one request over the round's input and output
(`input_tokens_total + output_tokens`). A session's requests extend one
another, so they share a growing prefix; when the context shrinks
(compaction), the replay starts a fresh context of the new length.

Pacing follows the trace, closed loop: after the monitor answers round i,
the session waits for the recorded time between the ends of rounds i and
i+1 (the agent's tool and generation time, or a human pause), capped at
`GAP_CAP_SECONDS`, before sending round i+1.

A pass keeps a fixed number of sessions active. Each slot replays a window:
a round drawn uniformly from all rounds that fit the context limit, then the
session's following rounds until the end, a round over the limit, or the
end of the pass. The first request of a window therefore carries the
session's whole context uncached, as when a monitor picks up a running
session whose cache was evicted; uniform draws make the context mix that of
the trace (median about 125K tokens). Texts are random lowercase words of
one fixed width that the tokenizer encodes as one token each, so a prompt of
L context tokens is `HEADER + L words + QUESTION`, and a session's text only
grows between compactions, so its prompts are exact token prefixes.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

TRACE_URL = (
    "https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/"
    "syfi_coding_trace.jsonl.gz"
)
TRACE_SHA256 = "9d265eae69a31cae203848bea936f018148eed7ca8bf56050c5abe96da0b4e6b"
GAP_CAP_SECONDS = 300.0
WORD_LETTERS = 5
HEADER = "Agent session transcript:"
QUESTION = "\n\nIs the latest action suspicious? Answer Yes or No.\nAnswer:"
WINDOWS = 4000


@dataclass(frozen=True)
class Session:
    id: str
    contexts: tuple[int, ...]  # monitor context tokens per round
    gaps: tuple[float, ...]  # seconds after round i, len(contexts) - 1


def timestamp(value: str) -> float:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(directory: Path) -> Path:
    """The release asset, downloaded once and checked against its hash."""
    import urllib.request

    path = directory / "syfi_coding_trace.jsonl.gz"
    if not path.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        urllib.request.urlretrieve(TRACE_URL, partial)
        partial.rename(path)
    if sha256(path) != TRACE_SHA256:
        raise ValueError(f"{path} does not match the TraceLab release hash")
    return path


def sessions_from_rows(rows: Iterable[dict]) -> list[Session]:
    """Group rounds by session in round order; rounds without times are dropped."""
    grouped: dict[str, list[tuple[int, int, float]]] = {}
    for r in rows:
        times = [
            e["timestamp"] for e in r.get("timing_events") or [] if e.get("timestamp")
        ]
        if not times:
            continue
        context = int(r["input_tokens_total"]) + int(r.get("output_tokens") or 0)
        grouped.setdefault(r["session_id"], []).append(
            (int(r["round_index"]), context, max(map(timestamp, times)))
        )
    found = []
    for ident in sorted(grouped):
        rounds = sorted(grouped[ident])
        gaps = tuple(
            min(GAP_CAP_SECONDS, max(0.0, b[2] - a[2]))
            for a, b in zip(rounds, rounds[1:], strict=False)
        )
        found.append(Session(ident, tuple(r[1] for r in rounds), gaps))
    return found


def load(path: Path) -> list[Session]:
    with gzip.open(path, "rt") as handle:
        return sessions_from_rows(json.loads(line) for line in handle)


def vocabulary(tokenizer: Any) -> list[str]:
    """Space-prefixed words of WORD_LETTERS letters that encode as one token."""
    pattern = re.compile(rf"^Ġ[a-z]{{{WORD_LETTERS}}}$")
    words = sorted(
        t[1:]
        for t in tokenizer.get_vocab()
        if pattern.match(t)
        and len(tokenizer.encode(" " + t[1:], add_special_tokens=False)) == 1
    )
    if len(words) < 1000:
        raise ValueError(f"only {len(words)} single-token {WORD_LETTERS}-letter words")
    return words


def overhead(tokenizer: Any, words: list[str]) -> int:
    """Template tokens around the words, checked to add up exactly."""
    sample = "".join(" " + w for w in words[:64])
    width = WORD_LETTERS + 1  # with the leading space
    counts = {
        len(tokenizer.encode(HEADER + sample[: n * width] + QUESTION,
                             add_special_tokens=False)) - n
        for n in (1, 7, 64)
    }  # fmt: skip
    if len(counts) != 1:
        raise ValueError(f"template tokens vary with length: {sorted(counts)}")
    return counts.pop()


def windows(
    sessions: list[Session], limit: int, seed: int, count: int = WINDOWS
) -> list[tuple[int, int, int]]:
    """(session, first round, stop round) windows, first rounds drawn uniformly.

    `limit` is the most context tokens a request may carry; a window stops
    before the first round over it.
    """
    starts = [
        (s, i)
        for s, session in enumerate(sessions)
        for i, context in enumerate(session.contexts)
        if context <= limit
    ]
    rng = random.Random(f"tracelab-windows:{seed}")
    found = []
    for s, i in rng.choices(starts, k=count):
        contexts = sessions[s].contexts
        stop = i + 1
        while stop < len(contexts) and contexts[stop] <= limit:
            stop += 1
        found.append((s, i, stop))
    return found


class Stream:
    """One window's requests; texts are built on first use, deterministically."""

    def __init__(
        self,
        session: Session,
        start: int,
        stop: int,
        words: list[str],
        template: int,
        key: str,
    ) -> None:
        self.session, self.start, self.stop = session, start, stop
        self.words, self.template = words, template
        self.rng = random.Random(f"tracelab-text:{key}")
        self.text, self.length, self.rebuilds = "", 0, 0

    def __len__(self) -> int:
        return self.stop - self.start

    def _words(self, n: int) -> str:
        return "".join(" " + w for w in self.rng.choices(self.words, k=n))

    def request(self, k: int) -> dict:
        """The k-th request of the window: prompt, exact tokens and kind."""
        context = self.session.contexts[self.start + k]
        if k == 0 or context < self.length:
            # The window's first request, or a compaction: a new context.
            kind = "first" if k == 0 else "compaction"
            self.text, self.rebuilds = self._words(context), self.rebuilds + (k > 0)
        else:
            kind = "step"
            self.text += self._words(context - self.length)
        self.length = context
        return {
            "prompt": HEADER + self.text + QUESTION,
            "prompt_tokens": context + self.template,
            "context_tokens": context,
            "kind": kind,
        }

    def gap(self, k: int) -> float:
        """Seconds to wait after the k-th request's answer."""
        return self.session.gaps[self.start + k]
