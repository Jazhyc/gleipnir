from experiments.serving.qwen4_latency.patches import PATCHES, patched


def test_each_patch_edits_its_anchor_once() -> None:
    for patch in PATCHES.values():
        source = f"head\n{patch['anchor']}tail\n"
        edited = patched(source, patch)
        assert edited != source
        assert edited.startswith("head\n") and edited.endswith("tail\n")


def test_a_missing_anchor_is_refused() -> None:
    patch = PATCHES["gated_norm_strided_gate"]
    try:
        patched("no anchor here", patch)
    except ValueError:
        return
    raise AssertionError("a source without the anchor was patched")
