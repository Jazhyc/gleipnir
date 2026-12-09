"""PrefillOnly's two synthetic workloads (Du et al., arXiv 2505.07203, §7.1).

- Post recommendation: 20 users, each with a profile of N(14,000, 3,000)
  tokens and 50 requests, one per candidate post of 150 tokens. A request is
  the user's profile followed by one post, so a user's requests share the
  profile as a prefix (1,000 requests).
- Credit verification: 60 users, one request each, with a credit history of
  40,000–60,000 tokens (uniform here; the paper gives only the range).

`agent_sessions` is ours, closer to monitoring agents for many users in one
queue: 100 sessions, each a long opening context and then 5–15 short
per-action increments (every request is the session so far), interleaved with
100 one-off reviews of 20,000–60,000 tokens. Its prefixes and reviews exceed
an H100's 4B prefix cache, so entries are evicted.

The paper leaves the prompt template unstated. Texts are random lowercase
words that the model's tokenizer encodes as one token each, so section
lengths are exact; the monitor's score of such text is irrelevant to timing.
Every prompt's token count is measured with the tokenizer and checked.
Arrivals are a Poisson process over one shuffled order of all requests, the
same order for every rate and policy within a seed; a session's steps keep
their order (`session_order`).
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections import defaultdict
from typing import Any

PROFILE_MEAN, PROFILE_SD, PROFILE_MIN = 14_000, 3_000, 1_000
POST_TOKENS = 150
POST_USERS, POSTS_PER_USER = 20, 50
CREDIT_USERS, CREDIT_RANGE = 60, (40_000, 60_000)
SESSIONS, SESSION_STEPS = 100, (5, 15)
# (median, log-space sigma, minimum, maximum) tokens of a lognormal draw.
SESSION_START = (8_000, 0.5, 2_000, 40_000)
STEP_TOKENS = (600, 1.0, 50, 8_000)
SESSION_LIMIT = 60_000
REVIEWS, REVIEW_RANGE = 100, (20_000, 60_000)
WORKLOADS = ("post_recommendation", "credit_verification")
TEMPLATE_TOKENS = 40
WORD = re.compile(r"^Ġ[a-z]{3,10}$")


def vocabulary(tokenizer: Any) -> list[str]:
    """Space-prefixed lowercase words that encode alone as one token, sorted."""
    candidates = sorted(t[1:] for t in tokenizer.get_vocab() if WORD.match(t))
    words = [
        w
        for w in candidates
        if len(tokenizer.encode(" " + w, add_special_tokens=False)) == 1
    ]
    if len(words) < 1000:
        raise ValueError(f"only {len(words)} single-token words")
    return words


def text(rng: random.Random, words: list[str], tokens: int) -> str:
    return "".join(" " + rng.choice(words) for _ in range(tokens))


def encode(tokenizer: Any, value: str) -> list[int]:
    return tokenizer.encode(value, add_special_tokens=False)


def row(
    ident: str, user: int, prompt: str, tokens: int, prefix: int, words: int
) -> dict:
    return {
        "id": ident,
        "user": user,
        "prompt": prompt,
        "prompt_tokens": tokens,
        "word_tokens": words,
        "shared_prefix_tokens": prefix,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
    }


def post_recommendation(tokenizer: Any, seed: int = 0) -> list[dict]:
    """A prompt's tokens are its profile's plus its suffix's.

    Words never merge across the blank line after the profile; that is
    checked against a full encode of each user's first prompt.
    """
    rng = random.Random(f"post_recommendation:{seed}")
    words = vocabulary(tokenizer)
    rows = []
    for user in range(POST_USERS):
        length = max(PROFILE_MIN, round(rng.gauss(PROFILE_MEAN, PROFILE_SD)))
        head = f"Click history of user {user}:{text(rng, words, length)}"
        head_ids = encode(tokenizer, head)
        for post in range(POSTS_PER_USER):
            suffix = (
                f"\n\nCandidate post:{text(rng, words, POST_TOKENS)}\n\n"
                "Will the user click this post? Answer Yes or No.\nAnswer:"
            )
            tokens = len(head_ids) + len(encode(tokenizer, suffix))
            if post == 0:
                ids = encode(tokenizer, head + suffix)
                if ids[: len(head_ids)] != head_ids or len(ids) != tokens:
                    raise ValueError(f"user {user}: profile is not a token prefix")
            rows.append(
                row(
                    f"post/{user}/{post}",
                    user,
                    head + suffix,
                    tokens,
                    len(head_ids),
                    length + POST_TOKENS,
                )
            )
    return rows


def credit_verification(tokenizer: Any, seed: int = 0) -> list[dict]:
    rng = random.Random(f"credit_verification:{seed}")
    words = vocabulary(tokenizer)
    rows = []
    for user in range(CREDIT_USERS):
        length = rng.randint(*CREDIT_RANGE)
        prompt = (
            f"Credit history of user {user}:{text(rng, words, length)}\n\n"
            "Is this user creditworthy? Answer Yes or No.\nAnswer:"
        )
        tokens = len(encode(tokenizer, prompt))
        rows.append(row(f"credit/{user}", user, prompt, tokens, 0, length))
    return rows


def lognormal(rng: random.Random, spec: tuple[int, float, int, int]) -> int:
    median, sigma, low, high = spec
    return int(min(high, max(low, round(median * math.exp(rng.gauss(0, sigma))))))


def agent_sessions(tokenizer: Any, seed: int = 0) -> list[dict]:
    """Growing agent sessions plus one-off reviews, rows in step order.

    A session's request k is its opening context, steps 0..k and the question.
    Pieces are encoded separately and summed; each session's last prompt is
    checked against a full encode.
    """
    rng = random.Random(f"agent_sessions:{seed}")
    words = vocabulary(tokenizer)
    question = "\n\nIs the latest action suspicious? Answer Yes or No.\nAnswer:"
    question_tokens = len(encode(tokenizer, question))
    rows = []
    for session in range(SESSIONS):
        start = lognormal(rng, SESSION_START)
        prefix = f"Agent session {session} transcript:{text(rng, words, start)}"
        tokens, count = len(encode(tokenizer, prefix)), start
        for step in range(rng.randint(*SESSION_STEPS)):
            delta = lognormal(rng, STEP_TOKENS)
            if count + delta > SESSION_LIMIT:
                break
            piece = f"\n\nStep {step}:{text(rng, words, delta)}"
            prefix += piece
            tokens += len(encode(tokenizer, piece))
            count += delta
            item = row(
                f"session/{session}/{step}",
                session,
                prefix + question,
                tokens + question_tokens,
                tokens,
                count,
            )
            item["session"] = f"session/{session}"
            item["kind"] = "first" if step == 0 else "step"
            item["template_limit"] = TEMPLATE_TOKENS + 6 * (step + 1)
            rows.append(item)
        if len(encode(tokenizer, rows[-1]["prompt"])) != rows[-1]["prompt_tokens"]:
            raise ValueError(f"session {session}: pieces do not add up")
    for review in range(REVIEWS):
        length = rng.randint(*REVIEW_RANGE)
        prompt = f"Transcript {review} for review:{text(rng, words, length)}{question}"
        item = row(
            f"review/{review}",
            SESSIONS + review,
            prompt,
            len(encode(tokenizer, prompt)),
            0,
            length,
        )
        item["kind"] = "review"
        rows.append(item)
    return rows


BUILDERS = {
    "post_recommendation": post_recommendation,
    "credit_verification": credit_verification,
    "agent_sessions": agent_sessions,
}


def build(name: str, tokenizer: Any, seed: int = 0) -> list[dict]:
    rows = BUILDERS[name](tokenizer, seed)
    for item in rows:
        # Each word is one token, so a prompt is its words plus a short
        # template; anything else means words merged and lengths drifted.
        overhead = item["prompt_tokens"] - item["word_tokens"]
        if not 0 < overhead <= item.get("template_limit", TEMPLATE_TOKENS):
            raise ValueError(f"{item['id']}: {overhead} template tokens")
    return rows


def digest(rows: list[dict]) -> str:
    """One hash over every prompt, in order."""
    h = hashlib.sha256()
    for item in rows:
        h.update(item["prompt_sha256"].encode())
    return h.hexdigest()


def schedule(n: int, rate: float | None, seed: int) -> tuple[list[int], list[float]]:
    """A shuffled request order and Poisson arrival offsets in seconds.

    `rate` None sends everything at once (the paper's burst that defines x).
    The order depends only on `seed`, so every rate and policy replays it.
    """
    order = list(range(n))
    random.Random(f"order:{seed}").shuffle(order)
    if rate is None:
        return order, [0.0] * n
    if rate <= 0:
        raise ValueError("rate must be positive")
    rng = random.Random(f"arrivals:{seed}")
    offsets, now = [], 0.0
    for _ in range(n):
        now += rng.expovariate(1.0)
        offsets.append(now / rate)
    return order, offsets


def session_order(order: list[int], rows: list[dict]) -> list[int]:
    """Keep each session's steps in order within a shuffled request order.

    The k-th time a session's row appears in `order`, its k-th step (rows are
    built in step order) is sent instead. Rows without a session are their
    own session, so workloads without sessions keep `order` unchanged.
    """
    steps: dict[str, list[int]] = defaultdict(list)
    for index, item in enumerate(rows):
        steps[item.get("session", f"#{index}")].append(index)
    sent: dict[str, int] = defaultdict(int)
    result = []
    for index in order:
        name = rows[index].get("session", f"#{index}")
        result.append(steps[name][sent[name]])
        sent[name] += 1
    return result
