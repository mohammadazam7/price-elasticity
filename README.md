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
- Errors are treated as independent across weeks; sales of one product in one store
  are correlated over time, so real intervals would need clustering.
- Price variation outside promotions is small (plus or minus 5%), as it often is in
  real stores, which is what makes the naive model lean on promotions.
