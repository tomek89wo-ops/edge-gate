# Optimise pure noise over a grid like this and the winner shows a Sharpe above 1 about six times in ten

*Every number below comes from [`examples/optimization_is_a_lottery.py`](../examples/optimization_is_a_lottery.py) (numpy only, a couple of minutes, fixed seed). Run it yourself, and run [`examples/test_optimization_demo.py`](../examples/test_optimization_demo.py) to see that the instrument behind it behaves.*

I fed 300 simulated three-year markets with **no edge at all** through an EA-style optimisation: 549 moving-average settings, best one kept. In **61 %** of them the winner showed an in-sample Sharpe ratio above 1. On the 227 days of history the optimiser never saw, the winning settings did what noise does: a median Sharpe of −0.02, positive in 49 % of markets. A coin flip.

None of this is new to people who know the multiple-testing literature (Bailey and López de Prado, White's Reality Check). The point is to show the size of the effect on the kind of grid an EA optimiser really uses, and what the standard checks, a hold-out and PBO, can and cannot tell you in this setting. Further down: what happens when a real effect *is* planted.

## The experiment

Take price series that contain nothing to find: independent daily returns with 1 % daily volatility. Run an EA-style optimisation on them: a moving-average crossover grid of 549 settings (183 fast/slow pairs, each long-only, short-only or both), with no transaction costs, which is generous to the strategy. Pick the setting with the best Sharpe ratio on the first 529 days (70 %). Look at it the way you would look at your own optimisation result, and then at the last 227 days (30 %, under a year) that the optimiser never saw.

Then repeat on markets where a real drift has been **planted**, at three strengths: a drift with mean zero that fades over weeks (an AR(1) with a half-life of about 34 days). That is the positive control. An instrument that cannot tell noise from a real effect is worthless, so it has to be shown to find one when one exists, and the table shows how large that effect has to be in this design.

## What came out

| What is really in the data | Trader who knew the drift: Sharpe | Winner, in-sample: median Sharpe / share above 1 | Winner, hold-out: median Sharpe / share above 0 | PBO (median) |
|---|---:|---:|---:|---:|
| Pure noise | 0.00 | 1.15 / 61 % | −0.02 / 49 % | 0.54 |
| Weak planted drift | 0.38 | 1.16 / 63 % | −0.08 / 47 % | 0.51 |
| Medium planted drift | 0.76 | 1.28 / 71 % | 0.08 / 52 % | 0.51 |
| Strong planted drift | 1.52 | 1.63 / 90 % | 0.37 / 62 % | 0.48 |

300 simulated markets per row, 756 daily bars each (529 in-sample, 227 hold-out). "Trader who knew the drift" is the Sharpe earned by someone who always knows the sign of the planted drift and holds one unit long or short: a yardstick for how large the planted effect is, not a ceiling. A moving-average system cannot earn all of such a drift, so the winner's hold-out Sharpe (0.37 for the strong drift) is far below the yardstick (1.52); I did not decompose the gap.

## What the table says

1. **In-sample, noise looks like a find.** The median winner on pure noise has a Sharpe of 1.15, and in 61 % of markets it is above 1. Nothing was there. The optimiser kept the best of 549 tries. Those tries overlap heavily (the mean absolute correlation between the daily returns of two settings is about 0.40 in the first simulated market), so 549 is a nominal count and the number of independent tries is smaller. It is still enough to push a noise winner above 1.
2. **An optimised in-sample Sharpe barely separates noise from a moderate real drift.** A winning Sharpe of about 1.2 is typical both of pure noise and of a drift worth 0.76 to a trader who knew it (medians 1.15 and 1.28; the share above 1 is 61 % and 71 %). Only the strong drift moves the in-sample picture clearly (1.63, 90 % above 1).
3. **The hold-out separates only big effects from noise here, and imperfectly.** On pure noise the winner's hold-out Sharpe is a coin flip (median −0.02, positive in 49 %). With the weak and the medium drift it is still a coin flip (47 % and 52 %). With 300 markets per row, one standard error on a share is about 3 points near 50 % (a 95 % interval is roughly ±6), so 47 % and 52 % are indistinguishable from 50 %, while 62 % is not: only the strong drift separates (median 0.37, positive in 62 %, so in 38 % of markets with this drift the winner's hold-out Sharpe is still zero or negative). With a 227-day hold-out, this check did not separate an effect worth a Sharpe of 0.76 to a trader who knew it from noise; I did not compute its power. Whether longer hold-outs or better-matched strategies would do better was not tested here.
4. **PBO measures selection, not existence.** It sits between 0.48 and 0.54 in every row, including the strong drift, and a PBO below 0.20 appeared in only 6 to 13 % of markets in any row. PBO is rank-based: it asks whether the in-sample winner stays ahead of its peers in the other half of the history, not whether any of them makes money. The tests confirm that it ignores an edge that every setting shares, but the planted drift is not such an edge (it has mean zero, changes sign over weeks, and different settings earn it with different signs), so that does not explain the table. Two possible reasons are that the drift does not persist from one 63-day block to its complementary half and that the grid follows it only partly; I tested neither. Pure noise gives 0.54 rather than exactly 0.5, probably because the in-sample and out-of-sample halves are complementary (a stretch that flatters one half is missing from the other); I did not test that either. Read PBO as "did picking the in-sample winner beat picking a setting at random from the same grid?", not as "is there an edge?": in the strong-drift row the winner's hold-out Sharpe is positive in 62 % of markets while PBO is still 0.48. It was designed to measure selection overfitting, and the tests show it behaving as designed on noise and on one clearly better setting.

So in this setting an honest verdict on a short backtest is often "cannot tell". Be wary of anyone whose verdict is always "yes", or always "no".

## What to check before you believe a backtest

1. **How many settings did you try?** The winner of 500 settings is not the same object as the winner of 5. If you cannot say how many variants you looked at, the Sharpe ratio on the screen cannot be interpreted.
2. **Is there a hold-out the optimiser never touched?** One that you looked at, then re-optimised, is no longer a hold-out.
3. **Probability of Backtest Overfitting** (the CSCV procedure of Bailey, Borwein, López de Prado and Zhu; 12 blocks and 924 splits in the script): about 0.5 means the in-sample winner did no better out of sample than a setting picked at random from the same grid. It does not say whether an edge exists (see point 4 above). The script includes a short implementation.
4. **How many independent trades is this?** Overlapping trades and signals that fire in clusters shrink the effective sample, and the p-values with it. Block-bootstrap at the holding period instead of resampling single points. In a separate example in this repository ([`examples/noise_sweep.py`](../examples/noise_sweep.py), not this demo), 41 of 60 runs of pure noise are called significant by the naive reading, and 29 of those dissolve once the test blocks at the horizon.
5. **Does the sign hold in both halves, and in every decade you have?** A result that appears only in the pooled sample, or that has faded in the most recent years, is a history lesson unless you can say why it should come back.
6. **Costs and slippage.** Re-run with spread and slippage a few times higher than you expect. If the result is gone, it was not tradeable at those costs.
7. **Does it depend on a handful of trades or one time window?** Remove the best five trades and re-compute. Break the result down by hour and by month.
8. **If there is live data, does it match the backtest on the same weeks?** Compare trade lists, not totals.

## How I work

For my own research probes I write the thresholds and success criteria down before the run and fingerprint the file with a hash. My rule for a verdict is a pre-written threshold plus a passed positive control (find a planted effect) and a passed negative one (stay silent on noise). This demo does not follow it: it was not preregistered, and its first version failed the positive control (it could not tell a planted drift from noise), so I changed the drift design and raised the sample from 100 to 300 markets. The drift strengths and the sample size were therefore chosen after seeing results; read the conclusions as conditional on this tuned design. "Not shown" is a legitimate result and is reported as such. The instrument itself (block bootstrap, Benjamini-Hochberg, partial correlation, split halves, decades) is in this repository (MIT, 28 tests for the instrument, plus the 6 for this demo). This is an independent research project, not a firm or a fund, and nothing here is investment advice.

## Limits of this demonstration

Simulated Gaussian markets with constant volatility, one strategy family, no costs, three years of daily bars, one deliberately simple drift design. The 549 settings are a nominal count: they overlap heavily. Fat tails and volatility clustering could change the picture in either direction; I have not tested them here. PBO has assumptions of its own: it ranks within the grid you supply, so it cannot see settings you did not try. The result describes what these checks can see of this planted drift through one strategy family in one window; it says nothing about how large real edges are. The shares in the table carry a standard error of about 3 points near 50 %. This is a statistical check, not a prediction of future results.
