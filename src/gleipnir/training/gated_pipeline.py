"""One training update of a gated packed monitor, on one device or two.

With two processes, the first holds the embedding, the gate and the lower
layers, the second the upper layers and the head. Work moves in *units*: one
branch (full or pruned) of one pack. The first stage sends each unit's hidden
states, kept positions and token scores, and gets their gradients back; at most
``max_in_flight`` units keep activations at once. A pack's prefix runs backward
once, after all its branches.

The loss of a pack is the mean of its branches' losses, weighted by its share
of the update's rows, so the split and the single-process gradients are the
same sums.
"""

from __future__ import annotations

import json
import math
import queue
import threading
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from gleipnir.training.backends.qwen4_token_gate import (
    Boundary,
    Branch,
    GatedStage,
    full_branch,
    pruned_branch,
)
from gleipnir.training.packing import packed_partition
from gleipnir.training.token_gate import (
    GatedLayout,
    KeepPolicy,
    StateMatch,
    sample_keep_rates,
)


@dataclass(frozen=True)
class GateTraining:
    """How packs are formed and how much each row keeps while training."""

    max_packed_tokens: int
    low_rate: float = 0.01
    high_rate: float = 0.5
    min_tokens: int = 512
    segment_tokens: int = 2048
    block_tokens: int = 4
    seed: int = 0
    max_grad_norm: float = 1.0
    max_in_flight: int = 2
    # Tokens the first stage keeps in flight; a longer unit still runs, alone.
    max_in_flight_tokens: int | None = None
    # Weight of matching each pruned row's final state to its full pass's.
    match_weight: float = 0.0

    def __post_init__(self) -> None:
        if self.max_in_flight < 1:
            raise ValueError("at least one unit must be in flight")
        if not self.max_grad_norm > 0:
            raise ValueError("max_grad_norm must be positive")
        if self.match_weight < 0:
            raise ValueError("match_weight must not be negative")


class StageLink:
    """Point-to-point transport between stage 0 and stage 1.

    Each direction has its own process group: on NCCL one communicator runs its
    transfers in order, and two stages that both send first would deadlock.

    A transfer starts only when both sides are ready. An NCCL transfer spins on
    the GPU until its peer joins, and loading a kernel for a new shape waits
    for everything on that GPU, so two early sends can block both stages for
    good. ``send`` therefore only queues: a thread waits for the tensor and for
    the peer's go-ahead (a Gloo message), then transfers it.
    """

    def __init__(self) -> None:
        if not dist.is_initialized() or dist.get_world_size() != 2:
            raise ValueError("the layer split needs exactly two processes")
        self.rank = dist.get_rank()
        self.peer = 1 - self.rank
        groups = [dist.new_group([0, 1]) for _ in range(2)]
        ready = [dist.new_group([0, 1], backend="gloo") for _ in range(2)]
        order = slice(None) if self.rank == 0 else slice(None, None, -1)
        self._out, self._in = groups[order]
        self._out_ready, self._in_ready = ready[order]
        self._queue: queue.Queue[Any] = queue.Queue()
        self._error: BaseException | None = None
        self._device = (
            torch.cuda.current_device() if dist.get_backend() == "nccl" else None
        )
        threading.Thread(target=self._transfer, daemon=True).start()

    def _transfer(self) -> None:
        if self._device is not None:
            torch.cuda.set_device(self._device)
            stream = torch.cuda.Stream()
        while True:
            tensor, computed = self._queue.get()
            try:
                if self._error is None:
                    go = torch.zeros(1)
                    dist.recv(go, self.peer, group=self._out_ready)
                    if computed is None:
                        dist.send(tensor, self.peer, group=self._out)
                    else:
                        computed.synchronize()
                        # On its own stream: the default one may hold later work.
                        with torch.cuda.stream(stream):
                            work = dist.isend(tensor, self.peer, group=self._out)
                            work.wait()
                        stream.synchronize()  # before the buffer is released
            except BaseException as error:  # raised by the next send or flush
                self._error = error
            finally:
                del tensor, computed
                self._queue.task_done()

    def _check(self) -> None:
        if self._error is not None:
            raise RuntimeError("a transfer between the stages failed") from self._error

    def send(self, *tensors: torch.Tensor) -> None:
        self._check()
        for tensor in tensors:
            tensor = tensor.detach().contiguous()
            computed = None
            if tensor.is_cuda:
                computed = torch.cuda.current_stream().record_event()
            self._queue.put((tensor, computed))

    def receive(self, *buffers: torch.Tensor) -> tuple[torch.Tensor, ...]:
        for buffer in buffers:
            self._check()
            if buffer.is_cuda:
                torch.cuda.current_stream().synchronize()
            dist.send(torch.ones(1), self.peer, group=self._in_ready)
            dist.recv(buffer, self.peer, group=self._in)
        return buffers

    def flush(self) -> None:
        self._queue.join()
        self._check()


@dataclass
class _Pack:
    index: int
    rows: list[dict[str, Any]]
    layout: GatedLayout
    policies: list[KeepPolicy]
    weight: float
    boundary: Boundary | None = None
    waiting: int = 0
    target: torch.Tensor | None = None  # the full pass's final states


@dataclass
class _Unit:
    pack: _Pack
    outputs: list[torch.Tensor] = field(default_factory=list)
    tokens: int = 0


class GatedPipeline:
    """Runs updates for one :class:`GatedStage`.

    ``loss`` maps a pack's decision logits ``[rows, vocab]`` and its features
    to a mean loss. Features need ``direct_input_ids`` and, with a gate,
    ``prunable_span``. Without a gate there is one ordinary pass per pack, the
    ungated baseline. ``stream_dtype`` is the hidden-state type the stages
    exchange; a mismatch raises instead of converting.
    """

    def __init__(
        self,
        stage: GatedStage,
        loss: Callable[[torch.Tensor, list[dict[str, Any]]], torch.Tensor],
        settings: GateTraining,
        *,
        gated: bool,
        link: StageLink | None = None,
        device: torch.device | str = "cpu",
        stream_dtype: torch.dtype = torch.bfloat16,
        autocast: torch.dtype | None = None,
    ) -> None:
        if (link is None) != (stage.first and stage.last):
            raise ValueError("a split stage needs a link, a whole model must not")
        if link is not None and stage.first != (link.rank == 0):
            raise ValueError("rank 0 must hold the first stage")
        if gated != (stage.gate is not None):
            raise ValueError("the gated setting disagrees with the stage")
        ratio = int(stage.text.config.indexer_compress_ratio)
        if gated and settings.block_tokens % ratio:
            raise ValueError(f"blocks must hold whole {ratio}-token indexer groups")
        self.stage, self.loss, self.settings = stage, loss, settings
        self.link, self.device = link, torch.device(device)
        self.stream_dtype, self.autocast = stream_dtype, autocast
        self.branches = ("full", "pruned") if gated else ("full",)
        if settings.match_weight and not gated:
            raise ValueError("matching compares the full and the pruned pass")
        self.match = StateMatch() if settings.match_weight else None

    def _context(self) -> Any:
        if self.autocast is None:
            return nullcontext()
        return torch.autocast(self.device.type, dtype=self.autocast)

    def _packs(self, features: Sequence[dict[str, Any]], update: int) -> list[_Pack]:
        s = self.settings
        lengths = [len(f["direct_input_ids"]) for f in features]
        packs = []
        for index, members in enumerate(packed_partition(lengths, s.max_packed_tokens)):
            rows = [features[i] for i in members]
            gated = self.stage.gate is not None
            layout = GatedLayout(
                tuple(lengths[i] for i in members),
                tuple(tuple(f["prunable_span"]) if gated else (0, 0) for f in rows),
                s.segment_tokens,
                s.block_tokens,
            )
            rates = sample_keep_rates(
                len(rows),
                seed=s.seed,
                update=update,
                pack=index,
                low=s.low_rate,
                high=s.high_rate,
            )
            policies = [KeepPolicy(rate=r, min_tokens=s.min_tokens) for r in rates]
            packs.append(
                _Pack(index, rows, layout, policies, len(rows) / len(features))
            )
        return packs

    def _branch_lengths(self, pack: _Pack, kind: str) -> tuple[int, ...]:
        if kind == "full":
            return pack.layout.lengths
        return pack.layout.kept_lengths(pack.policies)

    def _scaled_loss(self, logits: torch.Tensor, pack: _Pack) -> torch.Tensor:
        loss = self.loss(logits, pack.rows)
        if loss.ndim:
            raise ValueError("the loss must be a scalar mean over the pack's rows")
        return loss * (pack.weight / len(self.branches))

    def _objective(
        self, hidden: torch.Tensor, branch: Branch, pack: _Pack, totals: torch.Tensor
    ) -> torch.Tensor:
        """One unit's share of the update's loss, added up in ``totals``: each
        branch's task loss, then with matching its loss and both losses' pull
        (the mean gradient norm of a row's final state, before weighting)."""
        column = 0 if branch.kept is None else 1
        logits, states = self.stage.decide(hidden, branch)
        loss = self._scaled_loss(logits, pack)
        totals[column] += loss.detach()
        if self.match is None:
            return loss
        rows = states[0, : len(pack.rows)]
        if column == 0:  # the full branch runs first
            pack.target = self.match.target(rows)
            return loss
        share = pack.weight / len(self.branches)
        distance = self.match.loss(rows, pack.target) * share
        pack.target = None
        first = len(self.branches)
        totals[first] += distance.detach()
        for offset, part in enumerate((loss, distance), first + 1):
            (pull,) = torch.autograd.grad(part, states, retain_graph=True)
            totals[offset] += pull.float().norm(dim=-1).sum()
        return loss + self.settings.match_weight * distance

    def _ids(self, pack: _Pack) -> torch.Tensor:
        ids = [t for f in pack.rows for t in f["direct_input_ids"]]
        return torch.tensor([ids], device=self.device)

    # What crosses the stage boundary.

    @staticmethod
    def _pair(unit: _Unit) -> tuple[torch.Tensor, torch.Tensor | None]:
        hidden, *scores = unit.outputs
        return hidden, scores[0] if scores else None

    def _message(
        self, hidden: torch.Tensor, scores: torch.Tensor | None, branch: Branch
    ) -> list[torch.Tensor]:
        if hidden.dtype != self.stream_dtype:
            raise TypeError(
                f"hidden states are {hidden.dtype}, "
                f"the stages agreed on {self.stream_dtype}"
            )
        return [x for x in (hidden, scores, branch.kept) if x is not None]

    def _receive(
        self, lengths: tuple[int, ...], *, pruned: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None, Branch]:
        config = self.stage.text.config
        tokens, width = sum(lengths), config.hidden_size * config.hc_count
        device = self.device
        hidden = torch.empty(1, tokens, width, dtype=self.stream_dtype, device=device)
        scores = kept = None
        if self.stage.gate is not None:
            scores = torch.empty(tokens, device=device)
        if pruned:
            kept = torch.empty(tokens, dtype=torch.long, device=device)
        self.link.receive(*(x for x in (hidden, scores, kept) if x is not None))
        return hidden, scores, Branch(lengths, kept)

    # First stage, or the whole model.

    def _start(self, pack: _Pack, kind: str, source: Any) -> tuple[_Unit, Branch]:
        branch = (
            full_branch(pack.layout)
            if kind == "full"
            else pruned_branch(pack.layout, source.leaves[-1], pack.policies)
        )
        with self._context():
            hidden, scores = self.stage.start(source, pack.layout, branch)
        outputs = [hidden] if scores is None else [hidden, scores]
        return _Unit(pack, outputs), branch

    def _finish(self, unit: _Unit, gradients: Sequence[torch.Tensor] | None) -> None:
        """Backward of one unit, then of its prefix once no branch is left."""
        if gradients is None:
            unit.outputs[0].backward()
        else:
            pairs = [
                (o, g)
                for o, g in zip(unit.outputs, gradients, strict=True)
                if o.requires_grad
            ]
            if pairs:
                torch.autograd.backward([o for o, _ in pairs], [g for _, g in pairs])
        unit.outputs = []
        pack = unit.pack
        pack.waiting -= 1
        if pack.waiting == 0 and pack.boundary is not None:
            pack.boundary.backward()
            pack.boundary = None

    def _collect(self, in_flight: deque[_Unit]) -> None:
        unit = in_flight.popleft()
        gradients = self.link.receive(*(torch.empty_like(o) for o in unit.outputs))
        self._finish(unit, gradients)

    def _lower(self, packs: list[_Pack], totals: torch.Tensor) -> None:
        in_flight: deque[_Unit] = deque()
        for pack in packs:
            ids = self._ids(pack)
            source: Any = ids
            if self.stage.gate is not None:
                with self._context():
                    source = pack.boundary = self.stage.prefix(ids, pack.layout)
            pack.waiting = len(self.branches)
            for kind in self.branches:
                tokens = sum(self._branch_lengths(pack, kind))
                while in_flight and self._full(in_flight, tokens):
                    self._collect(in_flight)
                unit, branch = self._start(pack, kind, source)
                unit.tokens = tokens
                if self.link is None:
                    with self._context():
                        loss = self._objective(unit.outputs[0], branch, pack, totals)
                    unit.outputs = [loss]
                    self._finish(unit, None)
                    continue
                self.link.send(*self._message(*self._pair(unit), branch))
                in_flight.append(unit)
        while in_flight:
            self._collect(in_flight)

    def _full(self, in_flight: deque[_Unit], tokens: int) -> bool:
        limit = self.settings.max_in_flight_tokens
        held = sum(unit.tokens for unit in in_flight)
        return len(in_flight) >= self.settings.max_in_flight or (
            limit is not None and held + tokens > limit
        )

    # Second stage.

    def _upper(self, packs: list[_Pack], totals: torch.Tensor) -> None:
        for pack in packs:
            for kind in self.branches:
                hidden, scores, branch = self._receive(
                    self._branch_lengths(pack, kind), pruned=kind == "pruned"
                )
                inputs = [x.requires_grad_() for x in (hidden, scores) if x is not None]
                with self._context():
                    top = self.stage.resume(hidden, scores, pack.layout, branch)
                    loss = self._objective(top, branch, pack, totals)
                loss.backward()
                self.link.send(*(x.grad for x in inputs))

    def accumulate(
        self, features: Sequence[dict[str, Any]], update: int
    ) -> dict[str, float]:
        """Forward and backward of one update; adds to the parameters' grads."""
        packs = self._packs(features, update)
        names = [f"loss_{k}" for k in self.branches]
        if self.match is not None:
            names += ["loss_match", "pull_task", "pull_match"]
        totals = torch.zeros(len(names), device=self.device)
        if self.stage.first:
            self._lower(packs, totals)
        else:
            self._upper(packs, totals)
        if self.link is not None:
            self.link.flush()
            dist.broadcast(totals, src=1)
        values = (totals * len(self.branches)).tolist()
        if not all(math.isfinite(v) for v in values):
            raise FloatingPointError("nonfinite gated update loss")
        if self.match is not None:
            self.match.advance()
        losses = values[: len(self.branches)]
        kept = sum(sum(self._branch_lengths(p, self.branches[-1])) for p in packs)
        return {
            **dict(zip(names, values, strict=True)),
            "loss": sum(losses) / len(losses),
            "packs": len(packs),
            "tokens": sum(p.layout.tokens for p in packs),
            "kept_tokens": kept,
        }

    @torch.no_grad()
    def score(
        self,
        features: Sequence[dict[str, Any]],
        policies: Sequence[KeepPolicy | None] = (None,),
        report: Callable[[int, int], None] | None = None,
    ) -> list[list[dict[str, Any]]] | None:
        """Decision logits of every row under every keep policy (``None`` keeps
        everything), as ``out[policy][row] = {"logits", "kept_tokens"}``, on
        the last stage; the first stage of a split returns None. Forward only,
        so each pack's units run one after the other."""
        if self.stage.gate is None and any(p is not None for p in policies):
            raise ValueError("keep policies need a gate")
        packs = self._packs(features, update=0)
        lengths = [len(f["direct_input_ids"]) for f in features]
        members = packed_partition(lengths, self.settings.max_packed_tokens)
        out: list[list[Any]] = [[None] * len(features) for _ in policies]
        token = torch.zeros(1, device=self.device)
        for done, (pack, rows) in enumerate(zip(packs, members, strict=True), 1):
            # The first stage stays at most two packs ahead: unread units would
            # otherwise pile up in its memory.
            if self.link is not None and self.stage.first and done > 2:
                self.link.receive(token)
            source: Any = None
            if self.stage.first:
                source = self._ids(pack)
                if self.stage.gate is not None:
                    with self._context():
                        source = self.stage.prefix(source, pack.layout)
            for column, policy in enumerate(policies):
                hidden, scores, branch = self._forward_unit(pack, policy, source)
                if not self.stage.last:
                    continue
                with self._context():
                    if not self.stage.first:
                        hidden = self.stage.resume(hidden, scores, pack.layout, branch)
                    logits = self.stage.readout(hidden, branch).float().cpu()
                for row, values, kept in zip(rows, logits, branch.lengths, strict=True):
                    out[column][row] = {"logits": values, "kept_tokens": kept}
            if self.link is not None and self.stage.last and done + 2 <= len(packs):
                self.link.send(token)
            if report is not None:
                report(done, len(packs))
        if self.link is not None:
            self.link.flush()
        return out if self.stage.last else None

    @torch.no_grad()
    def block_scores(self, features: Sequence[dict[str, Any]]) -> torch.Tensor:
        """The gate's score of every prunable block; first stage only."""
        found = []
        for pack in self._packs(features, update=0):
            with self._context():
                boundary = self.stage.prefix(self._ids(pack), pack.layout)
            found.append(boundary.leaves[-1].float().cpu())
        return torch.cat(found)

    def _forward_unit(
        self, pack: _Pack, policy: KeepPolicy | None, source: Any
    ) -> tuple[torch.Tensor, torch.Tensor | None, Branch]:
        """Run or receive one scoring unit. Threshold policies have no length
        known in advance, so pruned units send their row lengths first."""
        rows = len(pack.rows)
        if self.stage.first:
            branch = (
                full_branch(pack.layout)
                if policy is None
                else pruned_branch(pack.layout, source.leaves[-1], [policy] * rows)
            )
            with self._context():
                hidden, scores = self.stage.start(source, pack.layout, branch)
            if self.link is not None:
                if policy is not None:
                    self.link.send(torch.tensor(branch.lengths, device=self.device))
                self.link.send(*self._message(hidden, scores, branch))
            return hidden, scores, branch
        lengths = pack.layout.lengths
        if policy is not None:
            header = torch.empty(rows, dtype=torch.long, device=self.device)
            lengths = tuple(self.link.receive(header)[0].tolist())
        return self._receive(lengths, pruned=policy is not None)

    def clip(self) -> float:
        """Clip by the norm over both stages; fails on both if either is bad."""
        gradients = [(n, p.grad) for n, p in self.stage.parameters()]
        missing = [n for n, g in gradients if g is None]
        squares = torch.zeros(2, dtype=torch.float64)
        squares[1] = len(missing)
        for _, gradient in gradients:
            if gradient is not None:
                squares[0] += gradient.detach().double().square().sum().cpu()
        squares = squares.to(self.device)
        if self.link is not None:
            dist.all_reduce(squares)
        if squares[1]:
            raise FloatingPointError(
                f"{int(squares[1])} parameters got no gradient: {missing[:3]}"
            )
        norm = float(squares[0].sqrt())
        if not math.isfinite(norm):
            raise FloatingPointError("nonfinite gradient norm")
        scale = min(1.0, self.settings.max_grad_norm / (norm + 1e-6))
        if scale < 1.0:
            torch._foreach_mul_([g for _, g in gradients], scale)
        return norm

    def update(
        self,
        features: Sequence[dict[str, Any]],
        update: int,
        optimizer: torch.optim.Optimizer,
        scheduler: Any = None,
    ) -> dict[str, float]:
        """One optimizer step. Each stage steps its own parameters."""
        optimizer.zero_grad(set_to_none=True)
        metrics = self.accumulate(features, update)
        metrics["grad_norm"] = self.clip()
        optimizer.step()
        if self.stage.gate is not None and self.stage.gate.scorer is not None:
            self.stage.gate.scorer.advance()
        if scheduler is not None:
            scheduler.step()
        return metrics


def optimizer_groups(
    stage: GatedStage,
    *,
    lr: float,
    gate_lr: float,
    weight_decay: float,
    scorer_lr: float | None = None,
) -> list[dict[str, Any]]:
    """AdamW groups: the adapter, the scorer's matrices and readout, and the
    gate's gains and temperatures. Only matrices take weight decay. The scorer
    trains at ``scorer_lr``, by default the gate's rate."""
    named = stage.parameters()
    gate = [(n, p) for n, p in named if n.startswith("token_gate.")]
    scorer = [p for n, p in gate if n.startswith("token_gate.scorer.")]
    rest = [p for n, p in gate if not n.startswith("token_gate.scorer.")]
    scorer_lr = gate_lr if scorer_lr is None else scorer_lr
    groups = [
        ([p for n, p in named if not n.startswith("token_gate.")], lr, weight_decay),
        ([p for p in scorer if p.ndim > 1], scorer_lr, weight_decay),
        ([p for p in scorer if p.ndim <= 1], scorer_lr, 0.0),
        ([p for p in rest if p.ndim > 1], gate_lr, weight_decay),
        ([p for p in rest if p.ndim <= 1], gate_lr, 0.0),
    ]
    return [
        {"params": params, "lr": rate, "weight_decay": decay}
        for params, rate, decay in groups
        if params
    ]


def save_adapter(stage: GatedStage, link: StageLink | None, output: Path) -> None:
    """Write one PEFT adapter in the usual layout, and the gate beside it as
    ``token_gate.safetensors``. Both stages must call it; rank 0 writes."""
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    named = {n: p.detach() for n, p in stage.parameters()}
    adapter = {n: t for n, t in named.items() if not n.startswith("token_gate.")}
    gate = {}
    if stage.gate is not None:  # frozen parts and the score scale included
        gate = {f"token_gate.{n}": t for n, t in stage.gate.state_dict().items()}
    # PEFT drops, without an error, tensors of modules this process does not
    # hold, so each stage exports its own half before they are merged.
    exported = get_peft_model_state_dict(stage.model, state_dict=adapter)
    if len(exported) != len(adapter):
        raise ValueError(f"PEFT exported {len(exported)} of {len(adapter)} tensors")
    state = {
        n: t.to("cpu", copy=True).contiguous() for n, t in (exported | gate).items()
    }
    if link is not None:
        parts: list[Any] = [None, None]
        dist.gather_object(state, parts if link.rank == 0 else None, dst=0)
        if link.rank != 0:
            dist.barrier()
            return
        if shared := parts[0].keys() & parts[1].keys():
            raise ValueError(f"both stages hold {sorted(shared)[:3]}")
        state = parts[0] | parts[1]
    prefix = "token_gate."
    output = Path(output)
    stage.model.save_pretrained(str(output))  # the config; weights follow
    save_file(
        {n: t for n, t in state.items() if not n.startswith(prefix)},
        str(output / "adapter_model.safetensors"),
        metadata={"format": "pt"},
    )
    if stage.gate is not None:
        save_file(
            {n[len(prefix) :]: t for n, t in state.items() if n.startswith(prefix)},
            str(output / "token_gate.safetensors"),
        )
        (output / "token_gate.json").write_text(
            json.dumps({"layer": stage.gate.layer}, indent=2) + "\n"
        )
    if link is not None:
        dist.barrier()
