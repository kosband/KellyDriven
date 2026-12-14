# Numerical code for "Kelly-Driven Equity Markets"

MATLAB code for the numerical methods in the Appendix: equity prices, price volatility and risk premia when investors learn about a drift that switches among two or three latent states, plus iso-premium contours, CRRA pricing with Merton hedging and market simulations. Empirical data come from public sources cited in the paper and are not included.

Requires MATLAB R2022a or later; earlier releases also need the Statistics and Machine Learning Toolbox (for `prctile` and `quantile`).

## Usage

```matlab
p  = setParams(0.06, [RESET], 0.082);                 % 2-state: sigB, reset, pLo
p3 = setParams([SIGB], [RESET], [PLO], -2, [KURT]);   % 3-state: + skew, kurt
p.quiet = false;                                       % print summary line
[value, meanRP] = value2S_FD_LCH(p);
e = simEndogRisk(p3);
```

`setParams(sigB, reset, pLo, skew, kurt)` fixes varLT = 0.015, mu = 0.02, timePref = 0.01 and CRRA = 2, and adds drift dispersion `sigD`, drift states `X` (ascending), their stationary probabilities `piX`, `skew`, `kurt` (3 states) and `quiet = true`. For 2 states `skew` is optional and overrides `pLo`. Giving `kurt` selects 3 states; `threePointDist` may then adjust `pLo` or `kurt` (with a warning) to respect moment bounds.

## Files

| File | Purpose |
|---|---|
| `setParams` | parameter struct, including drift states and probabilities |
| `twoPointDist`, `threePointDist` | drift distributions matching the target moments |
| `stationaryDist2S` | closed-form stationary distribution of 2-state beliefs on any increasing grid |
| `value2S_FD_LCH` | 2-state half-Kelly pricing in log-odds via Cole-Hopf; Newton |
| `value2S_FD` | 2-state half-Kelly pricing solved directly for Q on a uniform p grid |
| `value2S_FD_constRP` | 2-state pricing at a constant premium, given or self-consistent |
| `hedge2S` | 2-state CRRA pricing with Merton hedging; optionally the CRRA that hits a target premium |
| `value3S_FD_LCH` | 3-state half-Kelly pricing in sheared Lamperti log-odds via Cole-Hopf, with Richardson projection |
| `value3S_FD` | 3-state half-Kelly pricing solved directly for Q on a triangular grid |
| `isoPremiumContour2S`, `solveMonotone` | 2-state iso-premium contour: pLo giving a target premium at each reset rate |
| `simEndogRisk` | daily simulation of payouts, Bayesian tracking, prices and returns, with vol and VIX-proxy statistics |
| `skewReturns` | mean and std dev of annual-return skewness across samples |
| `varianceRate` | Lo-MacKinlay variance rates by holding period and slope-corrected long-term variance |

## Outputs

Pricing routines return `[value, meanRP]` with `meanRP` a decimal (0.055 = 550 bps). For 2 states `value` = `[prob, Q, vol, phi]` on a uniform grid in p = P(high drift), and `hedge2S` appends `rp` and `hedge`. For 3 states `value` = `[P1, P2, Q, vol, phi]` at the grid nodes (scattered for `value3S_FD_LCH`). Q is price/payout, vol is price volatility and phi gives stationary weights. With `quiet = false` each solver prints `[meanRP bps, mean vol %, RMS vol %, harmonic mean Q, mean Q]`.

`simEndogRisk` returns `e` with fields `params`, `value` (pricing grid used), `sim` (daily `div`, `E`, `V`, `Q`, `vol`, `ret`), `stats` (std and 5th percentile of rolling monthly vol, monthly autocorrelations of log rolling vol and log VIX proxy) and `vix` (vol of log VIX-proxy changes over 1 day and 1, 2, 4, 8, 16 months, its decay, monthly autocorrelation and that autocorrelation's std dev across 100-year histories).

## Notes

- Each model has a direct solver and a Lamperti/Cole-Hopf (LCH) solver. The direct solvers deliberately solve the untransformed equation, so their agreement checks both transformations. `value3S_FD_LCH` also prints a Richardson-projected meanRP;.`value3S_FD` falls about 2 bps short of it at the benchmark, and closing the gap requires a far finer grid and much longer run times.
- `value2S_FD_constRP(p, rp)` prices at premium rp; omit rp for the self-consistent constant premium CRRA x mean vol².
- `hedge2S(p, target)` adjusts CRRA until the mean premium equals target; `hedge2S(p)` prices at p.CRRA.
- `isoPremiumContour2S(sigB, target)` scans reset rates from 0.04 to 12, with other parameters at their `setParams` defaults.
- `simEndogRisk` simulates 40,000 years of 250 days without a fixed seed. Beliefs update by Bayes' rule on each day's payout, then switch regimes: the exact discrete-time filter, whose continuous limit is the paper's belief equation. Rolling vol uses a centered 21-day window. The VIX proxy is half the log of expected next-month variance given current beliefs, estimated in 1,000 equal-population bins of Q.
- `skewReturns(ret, 250, sampleYrs)` works on simulated or actual daily returns; set sampleYrs to the empirical history's length (for monthly returns pass days = 21 and sampleYrs in months).
- `varianceRate(div, days, sampleYrs)` gives statistics for holding periods of 1 to 50 years. `[stats, mdl] = varianceRate(simDiv, 250, sampleYrs, trueVR, obsPay)` fits the slope correction on simulated samples with known long-term variance trueVR and applies it to observed annual payout growth obsPay; sampleYrs should equal the observed history's length.

## Reproducing results

| Result | Call |
|---|---|
| [2-state benchmark] | `value2S_FD_LCH(setParams(0.06, [RESET], 0.082))` |
| [3-state benchmark] | `value3S_FD(setParams([SIGB], [RESET], [PLO], -2, [KURT]))` |
| [Table 2: vol and VIX statistics] | `e = simEndogRisk(p); e.stats, e.vix` |
| [Table 2: return skewness] | `skewReturns(e.sim.ret, 250, [SAMPLEYRS])` |
| [Iso-premium contour] | `isoPremiumContour2S(0.06, 0.055)` |
| [Long-term variance estimate] | `[~, mdl] = varianceRate(e.sim.div, 250, [SAMPLEYRS], p.varLT, obsPay)` |
| [Constant-premium comparison] | `value2S_FD_constRP(p, 0.055)` |
| [CRRA with hedging] | `hedge2S(p, 0.055)` |

## Contact
kent.osband@gmail.com
