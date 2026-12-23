# What Does Short-Horizon Momentum Know That Volatility Does Not?

Mingu Lee, University of Seoul

**[Paper (PDF)](paper/momentum_volatility.pdf)** · [Korean summary, one page (PDF)](paper/summary_ko.pdf) · [Analysis plan](plan/ANALYSIS_PLAN.md)

The return over the past hour helps to forecast volatility over the next hour. This paper asks how much of that help is already in common volatility variables, and whether the past return also forecasts direction. It uses hourly forecasts for the 30 most traded Binance perpetual futures.

![Size gain from adding the trend to six volatility baselines](paper/figures/baselines.png)

*The gain from adding the past trend, as a share of the baseline's loss, for increasingly strong volatility baselines. Bars are 98.33% intervals. Hollow markers were added after the results were seen.*

## Results, January 2025–September 2026

1. The trend lowers the loss of a standard volatility model by 2.77%.
2. Richer volatility variables absorb 86% of that gain, or 63% without two days around the October 2025 crash. What remains is below 1% of the loss but not zero.
3. The direction signal in the forecast is smaller than the smallest size set in advance as meaningful.

The predictions and code were fixed on 2022–2024 data and the later sample was opened once. The plan was committed [before the results](https://github.com/Min9s/momentum-paper/commit/a31de182b37e0086b545f169dee7a837bf3cb69a), but it was not registered with an outside body.

## Run it

Python 3.12. The tests and the paper's figures and tables need no market data:

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
for t in tests/test_*.py; do .venv/bin/python "$t" || break; done
.venv/bin/python scripts/11_figures_and_tables.py
```

To start from the raw data, run `scripts/01` to `scripts/11` in order. This downloads about 10 GB from [data.binance.vision](https://data.binance.vision) into `data/`. `confirm.py` is the frozen test; it refuses to run a second time, so `07_repeat_confirmation.py` repeats it with the same functions.

| In the paper | Computed by | Saved in `results/` |
|---|---|---|
| Tables 1, 3, A.1, B.1 | `05`, `confirm.py`, `10` | `summary.json` |
| Figure 1 | `05`, `confirm.py`, `09`, `10` | `summary.json`, `confirmation/` |
| Table 2 | `06`, `confirm.py`, `09` | `2022_2024/`, `confirmation/` |
| Figure 2 | `confirm.py`, `09` | `confirmation/` |
| Figure 3 | `06`, `08`, `09`, `confirm.py` | `2022_2024/`, `confirmation/` |
| Appendix C | `appendix_barriers.py` (needs an earlier project that is not public) | `barriers.json` |
| Appendix D | `appendix_simulation.py` | `simulation.jsonl` |
| Appendix E | earlier versions, in the git history | `corrections.csv` |

`11_figures_and_tables.py` turns these files into every figure, table and number. The plan is kept as it was fixed, so it names some files by their old names: `scripts/13_slope.py` is now `08_direction_slope.py`, and the results before the two corrections are in the history.

## Cite

```bibtex
@unpublished{lee2026momentum,
  author = {Lee, Mingu},
  title  = {What Does Short-Horizon Momentum Know That Volatility Does Not?},
  note   = {University of Seoul},
  year   = {2026},
  url    = {https://github.com/Min9s/momentum-paper}
}
```

## License

The code is under the [MIT License](LICENSE); the text and figures of the paper are not covered by it.
