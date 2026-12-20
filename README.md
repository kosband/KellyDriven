# Numerical code for "Kelly-Driven Equity Markets"

MATLAB code for the numerical methods in the Appendix; see https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6185899. It calculates equity prices, price volatility and risk premia when investors learn about a drift that switches among two or three latent states, plus iso-premium contours, CRRA pricing with Merton hedging, market simulations and the long-term payout variance estimate. Empirical data come from public sources cited in the paper and are not included; `loadDivEarnShiller` reads Shiller's `ie_data` spreadsheet as downloaded.

Requires MATLAB R2022a or later;  for releaseearlier releases also need the Statistics and Machine Learning Toolbox (for `prctile` and `quantile`). 

## Usage

```matlab
p  = setParams(0.06, [RESET], 0.082);                 % 2-state: sigB, reset, pLo
p3 = setParams([SIGB], [RESET], [PLO], -2, [KURT]);   % 3-state: + skew, kurt
p.quiet = false;                                       % print summary line
[value, meanRP] = value2S_FD_LCH(p);
e = simEndogRisk(p3);
spStats = rollVolMetrics(spRet, true);                % S&P daily log returns
[gDiv, gEarn] = loadDivEarnShiller('ie_data.xlsx');
mdl = varianceRate(gEarn);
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
| `simEndogRisk` | daily simulation of payouts, Bayesian tracking, prices and returns, with realized-vol statistics |
| `rollVolMetrics` | Table 2 statistics of rolling monthly realized vol, for simulated or actual daily returns |
| `volVIXproxy` | VIX proxy from simulated vol binned on Q; not used in the paper |
| `skewReturns` | mean and std dev of annual-return skewness across samples |
| `loadDivEarnShiller` | annual real log growth of S&P dividends and earnings from Shiller's monthly data |
| `varianceRate` | long-term payout variance estimate, corrected for sample-path wander and transitory noise |

## Outputs

Pricing routines return `[value, meanRP]` with `meanRP` a decimal (0.055 = 550 bps). For 2 states `value` = `[prob, Q, vol, phi]` on a uniform grid in p = P(high drift), and `hedge2S` appends `rp` and `hedge`. For 3 states `value` = `[P1, P2, Q, vol, phi]` at the grid nodes (scattered for `value3S_FD_LCH`). Q is price/payout, vol is price volatility and phi gives stationary weights. With `quiet = false` each solver prints `[meanRP bps, mean vol %, RMS vol %, harmonic mean Q, mean Q]`.

`simEndogRisk` returns `e` with fields `params`, `value` (pricing grid used), `sim` (daily `div`, `E`, `V`, `Q`, `vol`, `ret`), and `stats` from `rollVolMetrics(e.sim.ret)`.

`rollVolMetrics` returns `stats` with row 1 = [5th percentile, monthly autocorrelation of log RMV, median, share below 10%, 99.5th percentile] of rolling monthly realized vol RMV, and row 2 = std dev of row 1 across 98-year samples whenever there are at least two (always for `simEndogRisk`, never for the S&P record).

`varianceRate` returns `mdl.varLT` = [raw mean of VR(20–50), corrected estimate], plus the regression coefficients `beta`, noise sd per simulated varLT, relative RMS and median errors of simulated estimates, and `stats` = mean and std dev of simulated VR/varLT by holding period.

## Notes

- Each model has a direct solver and a Lamperti/Cole-Hopf (LCH) solver. The direct solvers deliberately solve the untransformed equation, so their agreement checks both transformations. `value3S_FD_LCH` also prints a Richardson-projected meanRP; `value3S_FD` falls about 2 bps short of it at the benchmark, and closing the gap requires a far finer grid and much longer run times.
- `value2S_FD_constRP(p, rp)` prices at premium rp; omit rp for the self-consistent constant premium CRRA x mean vol².
- `hedge2S(p, target)` adjusts CRRA until the mean premium equals target; `hedge2S(p)` prices at p.CRRA.
- `isoPremiumContour2S(sigB, target)` scans reset rates from 0.04 to 12, with other parameters at their `setParams` defaults.
- `simEndogRisk` simulates 40,000 years of 250 days without a fixed seed. Beliefs update by Bayes' rule on each day's payout, then switch regimes: the exact discrete-time filter, whose continuous limit is the paper's belief equation.
- `rollVolMetrics(ret, isSP, years)` uses a centered 21-day window, annualized by 250 days (252 if isSP is true, for S&P data); years (default 98) sets the sample length for row 2.
- `volVIXproxy(e.sim)` estimates half the log of expected next-month variance in 1,000 equal-population bins of Q. That is exact for 2 states, where Q is monotone in beliefs, but for 3 states it discards belief information and overstates persistence.
- `skewReturns(ret, 250, sampleYrs)` works on simulated or actual daily returns; set sampleYrs to the empirical history's length (for monthly returns pass days = 21 and sampleYrs in months).
- `loadDivEarnShiller(file)` takes December values, which are calendar-year totals (Shiller interpolates monthly figures linearly between December yearly figures before 1935 and between quarter-end 4-quarter totals since), deflated by each year's average CPI. Summing months would blend adjacent years. It prints knot checks confirming this; incomplete final years are dropped.
- `varianceRate(obsPay, isNoise)` computes Lo-MacKinlay variance rates of observed annual log growth obsPay and regresses true sqrt(varLT) on the level and slope of sqrt(VR) for holds of 20–50 years across 4,000 simulated 2-state histories for each varLT in 0.010–0.020, processed like the data (yearly averaging). With isNoise = true (default) each history adds year-specific level noise matching observed VR(1). Constants are set on its first line; no fixed seed.

## Reproducing results

| Result | Call |
|---|---|
| [2-state benchmark] | `value2S_FD_LCH(setParams(0.06, [RESET], 0.082))` |
| [3-state benchmark] | `value3S_FD(setParams([SIGB], [RESET], [PLO], -2, [KURT]))` |
| [Table 2: RMV statistics, model] | `e = simEndogRisk(p); e.stats` |
| [Table 2: RMV statistics, S&P 500] | `rollVolMetrics(spRet, true)` |
| [Table 2: return skewness] | `skewReturns(e.sim.ret, 250, [SAMPLEYRS])` |
| [Iso-premium contour] | `isoPremiumContour2S(0.06, 0.055)` |
| [Figure 6 data] | `[gDiv, gEarn, yrs] = loadDivEarnShiller('ie_data.xlsx')` |
| [Earnings varLT: 108 raw, ~170 without noise, ~138 with] | `varianceRate(gEarn, false)`, `varianceRate(gEarn)` |
| [Constant-premium comparison] | `value2S_FD_constRP(p, 0.055)` |
| [CRRA with hedging] | `hedge2S(p, 0.055)` |

The broad payout series in Section V is assembled from several sources and is not included; pass its annual log growth to `varianceRate` the same way.

## Contact
kent.osband@gmail.com
