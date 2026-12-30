from experiments.serving.qwen4_latency.patches import (
    PATCHES,
    STOCK_0_36,
    audited,
    patched,
)


def anchors(patch: dict) -> list[str]:
    if "edits" in patch:
        return [anchor for anchor, _ in patch["edits"]]
    return [patch["anchor"]]


def test_each_patch_edits_each_anchor_once() -> None:
    for patch in PATCHES.values():
        source = "head\n" + "\nmiddle\n".join(anchors(patch)) + "\ntail\n"
        edited = patched(source, patch)
        assert edited != source
        assert edited.startswith("head\n") and edited.endswith("tail\n")


def test_a_missing_anchor_is_refused() -> None:
    for name in ("gated_norm_strided_gate", "trim_last_layer"):
        try:
            patched("no anchor here", PATCHES[name])
        except ValueError:
            continue
        raise AssertionError(f"{name} patched a source without its anchor")


def test_only_checked_stock_files_are_accepted() -> None:
    patch = PATCHES["engine_direct_io"]
    assert audited(patch, patch["stock_sha256"])
    assert audited(patch, STOCK_0_36[patch["file"]])
    assert not audited(patch, "0" * 64)
    # A file whose anchors 0.36.0 left alone, but whose hash is not listed.
    assert not audited(PATCHES["nvfp4_from_mix"], STOCK_0_36[patch["file"]])
    assert set(STOCK_0_36) <= {patch["file"] for patch in PATCHES.values()}
