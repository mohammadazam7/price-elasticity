import numpy as np
import pytest

from elasticity.cli import main
from elasticity.models import fit_all, fit_product, naive_promo_lift, ols
from elasticity.simulate import generate


def test_ols_recovers_a_line_and_its_robust_errors_shrink_with_more_rows() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=4000)
    y = 1.5 - 2.0 * x + rng.normal(scale=0.1, size=4000)
    coef, se = ols(np.column_stack([np.ones_like(x), x]), y)
    assert coef == pytest.approx([1.5, -2.0], abs=0.01)
    _, se_small = ols(np.column_stack([np.ones(100), x[:100]]), y[:100])
    assert se[1] < se_small[1]
    with pytest.raises(ValueError, match="cannot fit"):
        ols(np.ones((2, 2)), np.ones(2))


def test_the_controlled_model_recovers_the_truth_and_the_naive_one_does_not() -> None:
    sales = generate(products=6, stores=20, weeks=104, seed=1)
    fits = fit_all(sales)
    for f in fits:
        assert abs(f.controlled.value - f.true_elasticity) < 0.35
        assert f.naive.value < f.true_elasticity - 0.5  # overstated by promotions
        assert f.promo_lift.value == pytest.approx(sales.true_promo_lift, rel=0.1)


def test_without_promotion_effects_the_naive_model_is_close_too() -> None:
    sales = generate(products=3, stores=20, weeks=104, promo_lift=1.0, busy_promo_bias=0.0)
    for f in fit_all(sales):
        assert abs(f.naive.value - f.true_elasticity) < 0.35


def test_the_naive_promotion_lift_mixes_in_the_price_cut() -> None:
    sales = generate(products=2, stores=20, weeks=104, seed=2)
    assert naive_promo_lift(sales, 0) > fit_product(sales, 0).promo_lift.value


def test_generate_and_the_command_refuse_bad_settings(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(ValueError, match="promo_share"):
        generate(promo_share=1.5)
    assert main(["--products", "0"]) == 2
    assert main(["--products", "3", "--stores", "10", "--weeks", "60", "--table"]) == 0
    out = capsys.readouterr().out
    assert "3 products." in out and out.strip().splitlines()[-1].split()[0] == "2"
