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


def test_clustered_errors_widen_when_a_shared_shock_hits_each_cluster() -> None:
    rng = np.random.default_rng(3)
    groups = np.repeat(np.arange(40), 50)
    x = rng.normal(size=40)[groups] + rng.normal(scale=0.2, size=groups.size)
    y = 2.0 * x + rng.normal(size=40)[groups] + rng.normal(scale=0.2, size=groups.size)
    design = np.column_stack([np.ones_like(x), x])
    _, plain = ols(design, y)
    _, clustered = ols(design, y, groups)
    assert clustered[1] > 3 * plain[1]
    with pytest.raises(ValueError, match="two clusters"):
        ols(design, y, np.zeros_like(groups))


def test_autocorrelated_noise_keeps_its_spread_and_is_refused_out_of_range() -> None:
    sales = generate(products=2, stores=10, weeks=104, noise_ar=0.8, seed=4)
    assert fit_all(sales, cluster=True)[0].controlled.covers(float(sales.true_elasticity[0]))
    with pytest.raises(ValueError, match="noise_ar"):
        generate(noise_ar=1.0)


def test_the_coverage_study_reports_both_kinds_of_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from elasticity.cli import coverage

    rows = coverage(seeds=2, noise_ar=0.5, products=3, stores=10, weeks=60)
    assert [name for name, _, _ in rows] == ["HC1", "clustered by store"]
    assert all(total == 6 and 0 <= hits <= 6 for _, hits, total in rows)
    args = ["--coverage", "1", "--products", "2", "--stores", "8", "--weeks", "60"]
    assert main(args) == 0
    assert capsys.readouterr().out.startswith("95% interval coverage")
    assert main(["--coverage", "1", "--noise-ar", "2"]) == 2


def test_substitute_pairs_share_promotions_and_bad_settings_are_refused() -> None:
    plain = generate(products=4, stores=10, weeks=52, seed=6)
    paired = generate(
        products=4, stores=10, weeks=52, cross_elasticity=0.6, joint_promo=1.0, seed=6
    )
    assert paired.true_cross_elasticity == 0.6 and plain.true_cross_elasticity == 0.0
    lead = (paired.product == 0) & paired.promotion
    partner_rows = (paired.product == 1) & np.isin(
        paired.store * 1000 + paired.week, (paired.store * 1000 + paired.week)[lead]
    )
    assert paired.promotion[partner_rows].all()  # joint_promo=1: every lead promotion is shared
    with pytest.raises(ValueError, match="even number"):
        generate(products=3, cross_elasticity=0.5)
    with pytest.raises(ValueError, match="substitutes"):
        generate(cross_elasticity=-0.1)


def test_the_partner_price_restores_the_promotion_lift_under_shared_promotions() -> None:
    from elasticity.models import fit_with_partner

    sales = generate(products=4, stores=20, weeks=104, cross_elasticity=0.6, joint_promo=0.8)
    own_only = fit_all(sales)
    for p in range(4):
        fit = fit_with_partner(sales, p)
        assert fit.cross.value == pytest.approx(0.6, abs=0.2)
        assert abs(fit.own.value - sales.true_elasticity[p]) < 0.35
        assert abs(fit.promo_lift.value - 1.4) < abs(own_only[p].promo_lift.value - 1.4)
    with pytest.raises(ValueError, match="no substitute pairs"):
        fit_with_partner(generate(products=2, stores=5, weeks=20), 0)
