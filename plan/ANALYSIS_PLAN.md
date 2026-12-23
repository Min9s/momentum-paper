# What Does Short-Horizon Momentum Know That Volatility Does Not?

Analysis plan, fixed before opening the data from January 2025 to September 2026.

- Author: Mingu Lee, University of Seoul
- Prepared: 23 December 2026
- Status of the later data: not downloaded and not opened for this study. Exposure in the author's other projects is listed in section 6.

## 1. Question

The return over the past 60 minutes may help forecast the next 60 minutes. How much of that help is already contained in ordinary volatility variables, and is any of it about direction?

## 2. Hypotheses

All three concern one-hour forecasts and use the scores defined in section 4.

| | Hypothesis | Supported if |
|---|---|---|
| a | With a HAR baseline plus hour of week, adding the past trend improves the variance forecast | lower bound of the interval for the size gain > 0 |
| b | The size gain is smaller with the strong baseline, which includes the past price range | lower bound of the interval for the reduction in the size gain > 0 |
| c | With the strong baseline, the direction signal is smaller than the smallest value that matters | upper bound of the interval for the sign-flipping part < 0.000718 |

**Interval level.** Each hypothesis uses a two-sided 98.33% interval (1 − 0.05/3). By the Bonferroni inequality, the three intervals jointly cover the true values with probability at least 95%, up to the accuracy of the bootstrap. The same intervals are used whether the hypotheses are reported one at a time or together. 95% intervals are shown for reference and decide nothing.

**Also reported.** The absorbed share, 1 − (size gain with the strong baseline) / (size gain with HAR plus hour of week), with its interval; it is interpreted only if (a) is supported. The same reduction and share starting from the plain HAR baseline. The size gain left in the strong baseline, compared with 1% of the baseline loss and described as below, above, or not separated from 1%. We will not claim that it is zero.

The slope of the next return, divided by the strong-baseline volatility forecast, on the trend, estimated directly in the later sample and expressed in basis points at a typical trend and at |z| = 2, with 98.33% intervals. It decides nothing. In 2022–24 it was −0.5 bp (−1.1 to 0.2) and −1.0 bp (−2.5 to 0.4). The slope is pooled over contract-hours, and the volatility forecast is v₁ in section 4. A typical trend is |z| = 0.905, the root mean square in 2022–24, and basis points use the 2022–24 median hourly volatility of 74.6 bp; both stay fixed. `scripts/13_slope.py` computes it from the saved scores after the decisions are made.

**What (a) cannot show.** In simulated data where the trend had no effect on later variance, adding it to a HAR baseline still gave a small gain (about 0.02 × 10⁻³), because it corrects noise in realised variance. That is under 1% of the 2022–24 estimate. Support for (a) means that the trend helps a HAR forecast, not that it causes volatility.

**What (b) cannot show.** The range and the downside share overlap with the trend. In simulated data where the trend truly raises later variance, the strong baseline absorbed about 40% of the size gain. Support for (b) therefore means that common volatility variables can stand in for the trend, not that the trend has no causal role.

**What (c) cannot show.** The sign-flipping part measures the direction signal in our own forecast, which is linear in the trend with one coefficient for all contracts. If that forecast is close to zero, (c) can hold even when a different model would find direction. Support for (c) therefore refers to this forecast, not to every possible one.

## 3. Data and exclusion rules

- **Source.** Binance USDT-margined perpetual futures, one-minute and daily bars from the public archive (data.binance.vision), checked against the published checksums.
- **Sample.** Hourly forecasts from 1 January 2025 to 30 September 2026. Coefficients are re-estimated each month on all earlier data since January 2021.
- **Contracts.** On the first day of each month, the 30 contracts with the highest median daily dollar volume over the previous 90 days. A contract must have at least 90 days of history and must have traded on the previous day. Contracts delisted later are included until their last trade. The lists cover every name in the archive, not only contracts trading today.
- **Excluded products.** Stablecoins, indices, metals and other commodities, currencies, and equity-linked contracts. The list was fixed from names and product types only (`config/excluded.json`). The run stops if it selects a contract that is not in the frozen name list (`config/known_names.json`).
- **Settled files.** Archive files whose names end in SETTLED are not used. Through 2024 they repeat the main files except for 17 contract-days. We have not checked this after 2024.
- **Missing data.** A forecast hour is dropped if more than 5% of minutes in the previous 24 hours, or in the previous week, have no trade. Gaps after the forecast time are never used to choose hours.
- **Trading that ends within the forecast hour.** The last traded price is used. The number of cases is reported, with results that leave them out.
- **Days possibly seen before.** Results are computed with and without 17 days (section 6). If any of the three decisions differs, the version without those days is the conclusion.

## 4. Models and scores

Let r be the next 60-minute log return and V its realised variance from overlapping five-minute returns. The trend is z = (past 60-minute return) / √(past 60-minute realised variance).

- **Baselines for log V,** estimated by least squares with contract-specific levels:
  - *HAR:* realised variance over the past hour, day and week.
  - *HAR plus hour of week:* adds 168 hour-of-week effects.
  - *Strong:* adds variance over 15 minutes and 4 hours; downside share and largest-move share over an hour and a day; past daily and weekly losses; Bitcoin and market-average variance; volume and trade count; and the price range over 1 hour, 4 hours and 1 day.
- **Trend added to the variance:** z² and z. **Trend added to the mean:** b × forecast volatility × z, with one common b and no intercept.
- **Size gain:** ½[log(v₀/v₁) + V(1/v₀ − 1/v₁)], where v₀ and v₁ are the variance forecasts without and with the trend. This is half the improvement in QLIKE.
- **Sign-flipping part:** rμ/v₁, where μ is the forecast mean. It changes sign when the future path is reflected around its starting price. Its expectation is zero if the future is symmetric given the past.
- **Smallest direction signal that matters:** 0.000718 = (2 bp / 74.6 bp)². This corresponds to an expected return of 2 bp per hour at the 2022–24 median hourly volatility. It will not be recomputed.
- **Inference:** average across contracts within each hour, then within each day; circular block bootstrap with seven-day blocks, 5,000 draws, percentile intervals, fixed seed.

**Robustness, not used for decisions:** blocks of 1, 14 and 28 days; without the hour with the largest score change; without hours that follow more than 3 no-trade minutes in the past hour; direction measured from one minute after the forecast; squared error of log variance; the strong baseline without the range; boosted trees.

**Exploratory, reported in an appendix:** forecast horizons of 15, 30, 120 and 240 minutes, and results by trend strength.

## 5. What has already been seen

The hypotheses were written **after** seeing the 2021–2024 results. The question, the smallest direction signal and the decision rules were also changed after seeing them. The original question was whether the trend predicts the direction or the size of the next move. The 2021–2024 results are exploratory.

Results for January 2022 to December 2024 (105 contracts, 782,896 contract-hours):

| Quantity | Estimate | 98.33% interval |
|---|---|---|
| (a) Size gain, HAR plus hour of week (×10³) | 3.35 | 1.25 to 6.19 |
| Same, share of baseline loss | 1.61% | 0.66% to 2.60% |
| Size gain, HAR (×10³) | 2.90 | 1.10 to 5.26 |
| Size gain left in the strong baseline (×10³) | 0.72 | −0.38 to 2.15 |
| Same, share of baseline loss | 0.37% | −0.19% to 1.06% |
| (b) Reduction from HAR plus hour of week (×10³) | 2.63 | 0.83 to 5.30 |
| Absorbed share, from HAR plus hour of week | 79% | 45% to 112% |
| Reduction from HAR (×10³) | 2.18 | 0.66 to 4.45 |
| Absorbed share, from HAR | 75% | 39% to 116% |
| (c) Sign-flipping part (×10³); threshold 0.718 | 0.023 | −0.003 to 0.050 |

- The largest single hour (FIL, 16 December 2022) supplies 44% of the size gain left in the strong baseline. Without it that gain is 0.21% of the loss.
- By year, (a) and (b) are supported in 2022 and 2024 but not in 2023, when both intervals include zero. (c) is supported every year.
- Gains are concentrated in strong trends. With the strong baseline, the size gain at other horizons is 0.52% of the loss at 15 minutes, 0.47% at 30, 0.18% at 120 and 0.14% at 240.
- In earlier barrier-hit forecasts for ten contracts, the trend variables lowered the Brier score by 0.00285. After adding the strong volatility variables to both models, the improvement was 0.00020. This was computed once.

Two data errors were corrected after results had been seen: hours during an exchange halt had been treated as normal trading, and the missing-data rule had used gaps later on the same day. Earlier results are kept in `results/before_halt_fix/` and `results/before_past_only_fix/`. An error in the scale of realised variance was found with simulated data before any market result was seen.

## 6. Prior exposure to the later period

- We found no record that this research programme opened market data from January 2025 to September 2026.
- Another project by the author used Deribit Bitcoin data on the first day of each month from June 2025 to February 2026, and possibly on other dates. We treat these 17 days as possibly seen: the first of each month from June 2025 to April 2026, and 26 September 2025, 26 December 2025, 14 February 2026, 27 March 2026, 28 August 2026 and 25 September 2026.
- October 2026 and later are outside the sample because other projects used parts of them.
- File names and product types after 2024 were read to check availability and fix the exclusion list.
- Public events and price news from 2025–2026 are known to the author. An AI system (Claude) helped with design and code and may have been trained on public information from the period. The sample is therefore unused by this study, not unknown.

## 7. Power

We drew 638-day samples from the 2022–24 daily scores in seven-day blocks, shifted them to the assumed effects, and applied the full decision rule 1,000 times.

| True effects | (a) | (b) | (c) | All three |
|---|---|---|---|---|
| 2022–24 estimates are true | >99% | 97% | 100% | 97% |
| Size effects are 75% of the estimates | 55% | 47% | 100% | 44% |
| Size effects are 50%; direction signal is half the threshold | 12% | 6% | 100% | 6% |
| No effect for (a) and (b); direction signal at the threshold (false support) | <1% | <1% | 1% | 0% |

Power is high if the 2022–24 estimates are true and **low if the true size effects are half as large**. The estimates come from data that also shaped the hypotheses, so smaller effects are plausible. The calculation keeps the variability fixed when the effect shrinks; if both shrink together, power is higher. Failure to support (a) or (b) will be reported as "not confirmed", not as evidence of no effect.

## 8. Opening procedure

One command downloads the data, selects contracts, estimates the models and writes the decisions:

    .venv/bin/python scripts/confirm.py --open --commit <GitHub address of the commit that contains this plan>

It refuses to run without the address of the current pushed commit, if the code differs from the manifest below, if there are uncommitted changes, or if scores already exist. Scores appear only at the end. An error before that prints its type and location only; it may be fixed, logged and committed as a dated amendment before running again. After scores appear nothing is changed: any later correction is reported next to the original result. Results will be reported whatever they show.

The command was rehearsed from start to finish with 2024 in place of the later sample. Its scores matched the 2024 part of the main analysis (largest difference 0).

**Where the plan is fixed.** This plan and the code are committed and pushed to the author's private GitHub repository before the later data are downloaded. The plan has not been submitted to any outside registry. While the repository is private, readers cannot check the timing themselves, and commit dates alone are not independent proof.

## 9. Code

- SHA-256 of the manifest `plan/CODE_SHA256.txt`: `522834aefc6c437054ff5b49bfbec65dfef2de4c09c9c64c57d7e62ffbd29225`
- The manifest lists the SHA-256 of every file that determines the result: `src/`, `scripts/confirm.py`, `config/` and `requirements.txt`. Python 3.12.0, macOS.
- One of these files, `scripts/confirm.py`, was changed after the first version of this plan. It now asks for a GitHub commit address and reads the manifest from `plan/`. Models, variables, thresholds and data rules are unchanged, and the 2024 rehearsal was repeated with identical scores.

```
854e41272330e2f04c0f6fb13b17faa8612c83e28e344b3674da58e1da661fc6  config/confirm.json
1cf0e7808f6381b37e1162dd999c9599fa67dd713205b8852b5c43629bbae9a4  config/excluded.json
30c3da35f8cd25f91c5c165fee2e13704e8ac269c18cfd229b3aa088f39cbf0b  config/known_names.json
073350293c9a7ab6538d962a77d5982b9bf953e5140aa9d9cec6c7f479f39ce9  requirements.txt
85846e1dfd9c45b780bca0b980915309af678cab5830738fec0d968a1e8b277b  scripts/confirm.py
e0150761e52e734e42b81a316f67792ea884ce2f87b05589b026c15e75f2451d  src/archive.py
7bc7e3d7ff63a0fd5437b189e5e58f3cadd910c4c45ffdb783be58310af3b325  src/decide.py
c1fde157d72fa018b343fc2fa22c69625d734c096e548f3ce615f6a8e134e969  src/inference.py
16b6a92c581ca309e2cbbd56e5b628f8407894ad7e89d73cd07e4809bf92b89c  src/model.py
fbbb2d3223539895d8b6a2cf0b88aa93d3fafbb75d6fb886fa139e56f4ed0d6f  src/panel.py
be74bf34eba4a36eef6a1c6ee875cb70f1830817693954851fa0d5262ab2411f  src/universe.py
```
