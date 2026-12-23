import pytest

from elasticity.cli import main
from elasticity.models import fit_all
from elasticity.simulate import generate

SMALL = ["--products", "4", "--stores", "12", "--weeks", "40"]


def test_cluster_flag_changes_the_intervals_not_the_estimates(
    capsys: pytest.CaptureFixture[str],
) -> None:
    sales = generate(products=4, stores=12, weeks=40, noise_ar=0.7, seed=3)
    hc1, clustered = fit_all(sales), fit_all(sales, cluster=True)
    assert [f.controlled.value for f in hc1] == pytest.approx(
        [f.controlled.value for f in clustered]
    )
    assert [f.controlled.high - f.controlled.low for f in hc1] != pytest.approx(
        [f.controlled.high - f.controlled.low for f in clustered]
    )
    assert main([*SMALL, "--cluster", "--table"]) == 0
    assert "clustered by store (12 clusters)" in capsys.readouterr().out


def test_cluster_with_coverage_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([*SMALL, "--coverage", "2", "--cluster"]) == 2
    assert "both HC1 and clustered" in capsys.readouterr().out
