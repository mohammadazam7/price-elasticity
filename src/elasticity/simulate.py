"""Weekly store sales where the true price elasticity is known.

Real retail data never tells you the right answer, so a method that looks plausible
can be badly wrong without anyone noticing. Here sales are generated from a constant
elasticity demand curve, so every estimate can be checked against the number that
produced the data:

    log(units) = a_product + a_store + season_week + elasticity * log(price)
                 + log(promo_lift) * on_promotion + noise

Two features of real promotions are built in on purpose. A promotion week usually
comes with a display or a flyer, which sells more on its own (``promo_lift``), and
retailers run more promotions in busy weeks (``busy_promo_bias``). Both push a naive
fit of units on price towards a larger elasticity than the true one, which is the
trap this project measures. All of it is synthetic and labelled as such.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Sales:
    product: np.ndarray  # int, per row
    store: np.ndarray  # int
    week: np.ndarray  # int
    price: np.ndarray  # float
    promotion: np.ndarray  # bool
    units: np.ndarray  # float, can be fractional: an expected demand with noise
    true_elasticity: np.ndarray  # one per product
    true_promo_lift: float
    season: np.ndarray  # log demand shift per week
    true_cross_elasticity: float = 0.0  # within each substitute pair


def generate(
    *,
    products: int = 20,
    stores: int = 30,
    weeks: int = 104,
    promo_share: float = 0.15,
    promo_lift: float = 1.4,
    busy_promo_bias: float = 2.0,
    noise: float = 0.25,
    noise_ar: float = 0.0,
    cross_elasticity: float = 0.0,
    joint_promo: float = 0.0,
    seed: int = 0,
) -> Sales:
    """One row per product, store and week.

    ``noise_ar`` makes the noise of each product in each store follow an AR(1) process
    over weeks with that coefficient, as real weekly sales do (a good week tends to
    follow a good week). The noise keeps the same overall spread.

    ``cross_elasticity`` above zero pairs products as substitutes (0 with 1, 2 with 3,
    and so on): each one's demand rises by that elasticity when its partner's price goes
    up. ``joint_promo`` is the chance that a promotion on one product of a pair also
    puts its partner on promotion that week, as category-wide promotions do.
    """
    if min(products, stores, weeks) < 1:
        raise ValueError("need at least one product, store and week")
    if not 0 < promo_share < 1:
        raise ValueError("promo_share must be between 0 and 1")
    if promo_lift <= 0:
        raise ValueError("promo_lift must be positive")
    if not -1 < noise_ar < 1:
        raise ValueError("noise_ar must be between -1 and 1")
    if cross_elasticity < 0:
        raise ValueError("cross_elasticity must be zero or positive (substitutes)")
    if cross_elasticity > 0 and products % 2:
        raise ValueError("substitute pairs need an even number of products")
    if not 0 <= joint_promo <= 1:
        raise ValueError("joint_promo must be between 0 and 1")
    rng = np.random.default_rng(seed)
    elasticity = rng.uniform(-3.0, -0.8, products)
    base_price = rng.uniform(2.0, 12.0, products)
    product_level = rng.normal(3.0, 0.5, products)
    store_level = rng.normal(0.0, 0.3, stores)
    t = np.arange(weeks)
    season = 0.25 * np.sin(2 * np.pi * t / 52) + np.where(t % 52 >= 47, 0.5, 0.0)

    grid = np.meshgrid(np.arange(products), np.arange(stores), t, indexing="ij")
    p, s, w = (axis.ravel() for axis in grid)
    # Promotions are likelier in busy weeks: odds scale with exp(bias * season).
    odds = promo_share / (1 - promo_share) * np.exp(busy_promo_bias * season[w])
    promotion = rng.random(p.size) < odds / (1 + odds)
    partner = (p ^ 1) * stores * weeks + s * weeks + w if cross_elasticity > 0 else None
    if partner is not None and joint_promo > 0:
        lead = p % 2 == 0
        joined = lead & promotion & (rng.random(p.size) < joint_promo)
        promotion[partner[joined]] = True
    discount = np.where(promotion, rng.uniform(0.15, 0.35, p.size), 0.0)
    shelf_noise = rng.uniform(0.95, 1.05, p.size)  # small everyday price differences
    price = base_price[p] * (1 - discount) * shelf_noise
    log_units = (
        product_level[p]
        + store_level[s]
        + season[w]
        + elasticity[p] * np.log(price / base_price[p])
        + np.log(promo_lift) * promotion
        + (
            cross_elasticity * np.log(price[partner] / base_price[p ^ 1])
            if partner is not None
            else 0.0
        )
        + _weekly_noise(rng, noise, noise_ar, products * stores, weeks)
    )
    return Sales(
        p,
        s,
        w,
        price,
        promotion,
        np.exp(log_units),
        elasticity,
        promo_lift,
        season,
        cross_elasticity,
    )


def _weekly_noise(
    rng: np.random.Generator, sd: float, ar: float, series: int, weeks: int
) -> np.ndarray:
    """``series`` AR(1) series of ``weeks`` values with stationary spread ``sd``, laid out
    in the same product, store, week order as the rows."""
    shocks = rng.normal(0, sd * np.sqrt(1 - ar**2), (series, weeks))
    out = np.empty((series, weeks))
    out[:, 0] = rng.normal(0, sd, series)
    for t in range(1, weeks):
        out[:, t] = ar * out[:, t - 1] + shocks[:, t]
    return out.ravel()
