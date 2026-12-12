# price-elasticity

How much do sales change when the price changes? In a log-log demand model that is
the elasticity, and it drives pricing and promotion decisions. The catch is that the
most common way to estimate it, regressing units on price, mixes the price effect
with everything that moves together with price cuts: the display or flyer that comes
with a promotion, and the busy weeks promotions are timed for.

This project measures that error on sales where the true answer is known, then shows
which model recovers it.

## Data

Synthetic and labelled as such: `elasticity.simulate.generate` makes weekly sales for
20 products in 30 stores over 104 weeks from a constant elasticity demand curve. Each
product's true elasticity is drawn between -3.0 and -0.8. Promotions cut the price by
15% to 35%, come with a display that sells 1.4 times as much on its own, and are more
likely in busy weeks (a yearly cycle plus a holiday peak). Real retail data has the
same structure but never tells you the right answer, which is why this starts here.

## Method

- **Naive:** log(units) on log(price), one regression per product.
- **Controlled:** adds a promotion flag and store and week fixed effects, so the price
  coefficient comes from price differences within the same store and week pattern.
- Both report 95% intervals from heteroskedasticity-robust (HC1) standard errors.
- The controlled model's promotion coefficient gives the display effect separately
  from the price cut, as a multiplier with its interval.

## First result

`elasticity` with the defaults above, seed 0:

| Model | Mean error (estimate minus truth) | Mean absolute error | 95% interval covers the truth |
|---|---|---|---|
| Naive | -1.27 | 1.27 | 0 of 20 products |
| Controlled | 0.00 | 0.11 | 17 of 20 products |

- **The naive model overstates every elasticity**, by 1.27 on average: a product whose
  true elasticity is -1.6 comes out at -2.9. Price cuts look far more powerful than
  they are, because the display and the busy weeks are credited to the price. Its
  intervals are narrow and miss the truth for all 20 products, so the error is not
  visible from the model's own output.
- **The controlled model recovers the truth** with no average bias. Its intervals
  cover the truth for 17 of 20 products against the 19 expected at 95%, a little low
  but within what 20 products can show.
- **Promotion lift.** The controlled model puts the display effect at 1.41x (true
  1.40x), with intervals covering the truth for 19 of 20 products. Comparing promotion
  weeks with other weeks gives 2.73x, which adds the price cut and the busy weeks to
  the display.

Run time is under a second on one CPU.

## Are the intervals honest?

One dataset says little about a 95% interval: 17 of 20 above could be bad luck or a
real problem. `elasticity --coverage 20` fits the controlled model on 20 generated
datasets (400 product fits) and counts how often the interval covers the truth, with
HC1 errors and with errors clustered by store. `--noise-ar 0.7` makes each store's
weekly noise persist from week to week, as real sales do.

| Weekly noise | HC1 | Clustered by store |
|---|---|---|
| Independent | 95.8% | 92.8% |
| AR(1), 0.7 | 95.2% | 95.5% |

- **The 17 of 20 above was bad luck.** Over 400 fits the HC1 intervals cover the truth
  95.8% of the time.
- **Persistent noise did not break HC1 here,** and clustering added nothing. The reason
  is in the data: promotions are drawn independently each week, so the price changes
  that identify the elasticity do not persist, and with store and week fixed effects
  the persistent part of the noise has little to correlate with. Clustering protects
  against prices and noise that both persist; this generator does not have that yet.
- **Clustering costs a little with 30 stores,** 92.8% where nothing needed fixing,
  because 30 clusters is a small number to estimate a covariance from.

## Substitutes and shared promotions

Products are rarely alone on the shelf. With `generate(cross_elasticity=0.6)` products
come in substitute pairs, each selling more when its partner's price goes up, and
`joint_promo=0.8` puts the partner on promotion too in 80% of promotion weeks, as a
category promotion would. Same 20 products, 30 stores and 104 weeks, seed 0:

| Model | Own elasticity, mean error | Promotion lift (true 1.40x) | Lift interval covers the truth |
|---|---|---|---|
| Controlled, own price only | -0.01 | 1.27x | 1 of 20 |
| Controlled plus partner's price (`fit_with_partner`) | 0.00 | 1.40x | 19 of 20 |

The own-price elasticity survives leaving the partner out; the promotion lift does
not. A shared promotion loses sales to the partner's discount, and the model without
the partner's price credits that loss to the promotion flag, so the display looks 10%
weaker than it is and the intervals miss the truth for 19 of 20 products. With the
partner's price in, the cross elasticity comes out at 0.60 on average (true 0.60) and
the lift is right again. With independent promotions (`joint_promo=0`) both models
agree.

## Run it

```bash
pip install -e ".[dev]"
elasticity --table
pytest
```

## Honest limits

- The data is synthetic and the controlled model has exactly the right form for it,
  so this shows the size of the naive error, not that the controlled model is right
  for real data. Real demand has substitution between products, stock-outs and
  pantry loading, none of which is simulated yet.
- Clustered errors are available (`fit_all(sales, cluster=True)`) but only tested
  against persistent noise, not against persistent prices; see the coverage section.
- Price variation outside promotions is small (plus or minus 5%), as it often is in
  real stores, which is what makes the naive model lean on promotions.
