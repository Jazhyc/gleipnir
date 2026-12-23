"""Launch a compiled Triton kernel without rebuilding its cache key.

Triton prints a kernel's options to text on every launch to look the compiled
kernel up, and passes the launch through several Python layers; a prompt makes
about 87 such launches, 15 of them before the first layer. ``install`` replaces
``JITFunction.run`` with one that looks the kernel up by the argument types,
constants and options themselves and calls Triton's C launcher directly. The
argument types are still derived on every call, by Triton's own code, so the
same compiled kernel runs with the same arguments. Whatever is unusual (a first
launch, hooks, scratch memory) goes through Triton's own path.
"""

from __future__ import annotations

from typing import Any

_ABSENT = object()


def plain(launcher: Any) -> bool:
    """Whether a kernel needs nothing but the C launcher."""
    return not (
        launcher.gsan_enabled
        or launcher.global_scratch_size
        or launcher.profile_scratch_size
    )


def hooked(hook: Any) -> bool:
    """Whether a launch hook does anything: Triton's is an empty chain."""
    return hook is not None and bool(getattr(hook, "calls", True))


def install() -> None:
    from triton import knobs
    from triton.runtime import driver, jit

    stock = jit.JITFunction.run
    if getattr(stock, "gleipnir_stock", None) is not None:
        return
    runtime, active = knobs.runtime, driver.active

    def run(self, *args, grid, warmup, **kwargs):
        if (
            warmup
            or self.pre_run_hooks
            or hooked(runtime.launch_enter_hook)
            or hooked(runtime.launch_exit_hook)
            or runtime.add_stages_inspection_hook is not None
        ):
            return stock(self, *args, grid=grid, warmup=warmup, **kwargs)
        device = active.get_current_device()
        bound, specialization, options = self.device_caches[device][4](*args, **kwargs)
        # The text Triton looks up also tells apart equal values of other types.
        key = (
            device, runtime.debug, tuple(specialization), tuple(options.items()),
            tuple(map(type, options.values())),
        )  # fmt: skip
        launches = self.__dict__.setdefault("gleipnir_launches", {})
        try:
            found = launches.get(key)
        except TypeError:  # an option that cannot be hashed
            return stock(self, *args, grid=grid, warmup=warmup, **kwargs)
        if found is None:
            kernel = stock(self, *args, grid=grid, warmup=warmup, **kwargs)
            launcher = getattr(kernel, "_run", None)
            if isinstance(launcher, active.launcher_cls) and plain(launcher):
                launches[key] = (kernel, launcher)
            return kernel
        kernel, launcher = found
        for (name, _), (value, module) in self.used_global_vals.items():
            if module.get(name, _ABSENT) != value:
                return stock(self, *args, grid=grid, warmup=warmup, **kwargs)
        if callable(grid):
            grid = grid(bound)
        x, y, z = (*grid, 1, 1)[:3]
        launcher.launch(
            x, y, z, active.get_current_stream(device), kernel.function,
            launcher.launch_cooperative_grid, launcher.launch_pdl,
            kernel.packed_metadata, None, None, None, None, None,
            launcher.arg_annotations, launcher.kernel_signature, tuple(bound.values()),
        )  # fmt: skip
        return kernel

    run.gleipnir_stock = stock
    jit.JITFunction.run = run
    print("gleipnir: short Triton launches active", flush=True)


def check() -> None:
    """On a GPU: the same results as Triton's path, and the time per launch."""
    import time

    import torch
    import triton
    import triton.language as tl
    from triton.runtime import jit

    @triton.jit
    def add(x, y, out, n, scale: float, BLOCK: tl.constexpr, SIGN: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = i < n
        value = tl.load(x + i, mask=mask) + SIGN * scale * tl.load(y + i, mask=mask)
        tl.store(out + i, value, mask=mask)

    def results() -> list:
        out = []
        for dtype in (torch.float32, torch.float16):
            for n in (1, 16, 1000, 4096):
                for sign, block, warps in ((1, 64, 4), (-1, 64, 4), (-1, 128, 8)):
                    for offset in (0, 1):  # another alignment, another kernel
                        x = torch.arange(n + 1, device="cuda", dtype=dtype)[offset:]
                        y = torch.ones_like(x)
                        z = torch.zeros_like(x)
                        size = x.numel()
                        for _ in range(3):
                            add[(triton.cdiv(size, block),)](
                                x, y, z, size, 0.5, BLOCK=block, SIGN=sign,
                                num_warps=warps,
                            )  # fmt: skip
                        out.append(z.cpu())
        return out

    def per_launch(count: int = 5000) -> float:
        x = torch.ones(64, device="cuda")
        best = float("inf")
        for _ in range(5):
            torch.cuda.synchronize()
            before = time.perf_counter()
            for step in range(count):
                add[(1,)](x, x, x, 64, 0.0, BLOCK=64, SIGN=1, num_warps=4)
                if step % 200 == 199:  # keep the queue from filling
                    torch.cuda.synchronize()
            best = min(best, (time.perf_counter() - before) / count)
        return 1e6 * best

    expected, before = results(), per_launch()
    install()
    assert jit.JITFunction.run.gleipnir_stock is not None
    same = all(torch.equal(a, b) for a, b in zip(expected, results(), strict=True))
    used = len(add.__dict__.get("gleipnir_launches", {}))
    print({"same": same, "kernels": used, "us_stock": before, "us_short": per_launch()})
    raise SystemExit(not (same and used))


if __name__ == "__main__":
    check()
