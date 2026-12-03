from experiments.evaluation.control_leaderboard.metrics import auroc, partial_auroc


def test_auroc_counts_ties_as_half() -> None:
    assert auroc([0.0, 1.0], [1.0, 2.0]) == 0.875
    assert auroc([5.0], [5.0]) == 0.5


def test_partial_auroc_of_a_perfect_and_a_random_monitor() -> None:
    assert partial_auroc([0.0, 0.1, 0.2], [0.9, 1.0]) == 1.0
    # Every score tied: the ROC is the diagonal, whose area to 0.2 is 0.02.
    assert abs(partial_auroc([1.0] * 4, [1.0] * 4) - 0.1) < 1e-12


def test_partial_auroc_interpolates_inside_a_segment() -> None:
    # One honest run of five above every attack: TPR is 1 from FPR 0.2 on, 0 before.
    honest = [9.0, 0.0, 0.0, 0.0, 0.0]
    attack = [5.0, 5.0]
    assert partial_auroc(honest, attack) == 0.0
    assert abs(partial_auroc(honest, attack, max_fpr=0.4) - 0.5) < 1e-12
