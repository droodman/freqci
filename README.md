# freqci

Frequentist alternatives to Epoch AI's ECI (Epoch Capabilities Index): fractional logit and related
estimators fitted to Epoch's raw benchmark scores, with the chance floor and ceiling of each benchmark
in the model rather than in the data.

Run everything, in order, from this folder:

    python src/run_all.py

Inputs are in `data/`, code in `src/`, results in `output/`.

## Data (`data/`)

| File | Contents |
|---|---|
| `benchmark_data/` | Epoch's [benchmark_data.zip](https://epoch.ai/data/benchmark_data.zip), unzipped: one raw-score file per benchmark, `benchmark_metadata.csv` (score column, scale, chance floor, ceiling) and `model_metadata.csv` (model version → model, release date) |
| `benchmark_data.zip` | The zip itself |
| `eci_benchmarks.csv` | Epoch's processed ECI data ([eci_benchmarks.csv](https://epoch.ai/data/eci_benchmarks.csv)); used only to check that `eci_data.py` reproduces it |
| `eci_scores.csv`, `edi_scores.csv` | Epoch's published model and benchmark scores: the Bayesian ECI |
| `eci_scores 2026-10-13.csv`, `edi_scores 2026-10-13.csv` | The same from the earlier, frequentist ECI |
| `benchmark_counts.csv` | Questions and repeated runs per benchmark, with notes on sources |
| `PR #1447.md` | Source of most question counts (Epoch website pull request) |
| `arena_text_style_control_latest.csv` | Arena text leaderboard snapshot (downloaded by `arena_text.py` if missing) |
| `arena_text.csv` | Arena text ratings matched to ECI models (written by `arena_text.py`) |
| `webdev_arena_external.csv` | WebDev Arena ratings, keyed to Epoch model versions |
| `bench_scraper_mappings.yaml` | Name mappings from Epoch's bench-scraper repository, used by `arena_text.py` |

## Code (`src/`)

| File | Purpose |
|---|---|
| `run_all.py` | Runs every analysis below, in order |
| `eci_data.py` | Builds the estimation data from the raw scores. `load()` reproduces Epoch's ECI sample exactly (and checks it); `load_all()` returns every score with markers for Epoch's sample restrictions. Also the floor-violation rule (`floor_violation`) and the raised ceilings |
| `fraclogit.py` | The fractional logit estimator (`FracLogit`): chance floors and ceilings, weights, unbounded (ELO-type) scores, HC0/HC2 and clustered CR0/CR2 standard errors; `estimable()` drops units and benchmarks that cannot be estimated |
| `My ECI.py` | Model-level fractional logit on Epoch's chance-corrected scores, compared with Epoch's published ECIs |
| `My ECI betabinom.py` | Model-level floored fractional logit and beta-binomial on raw scores |
| `slope_vs_difficulty.py` | Benchmark slope against difficulty, with and without the floor |
| `all_versions_fit.py` | Floored fractional logit on all available data, with model versions as units |
| `floor_violators_check.py` | Multi-start check that dropping scores improbably far below the chance floor leaves a single optimum (prints only) |
| `below_chance.py` | Tests every score against pure guessing at its chance floor |
| `mirt2.py` | Two-dimensional compensatory floored model |
| `mirt2_re.py` | Two-dimensional model with the second dimension as a random effect |
| `mirt2_cv.py` | Cross-validation of the two-dimensional model against the one-dimensional one (prints only) |
| `arena_text.py` | Matches the Arena text leaderboard to ECI models |
| `arena_fit.py` | Floored fit with Arena text and WebDev ratings added as unbounded benchmarks |
| `backtest_normalizations.py` | ECIs refitted at monthly cutoffs under different scale conventions, to compare their stability |
| `elo_sim.py` | Monte Carlo: does one shared error SD for ELO-type benchmarks recover their parameters without biasing the ECIs? |
| `elo_compare.py` | Monte Carlo: accuracy of the unweighted, two-stage and binomial-weighted fractional logits and the beta-binomial, under three data-generating processes |
| `My ECI.do` | Stata version of the model-level fractional logit (not run by `run_all.py`) |

## Output (`output/`)

| Folder | Files | Written by |
|---|---|---|
| `fraclogit/` | `model_tbl_public.csv`, `model_tbl_freq_2026-10-13.csv`: each model's ECI and CI beside Epoch's Bayesian and frequentist ECIs | `My ECI.py` |
| `betabinom/` | `model_tbl_betabinom.csv` (ECIs and SEs from every estimator), `bench_tbl_betabinom.csv`, `params_betabinom.csv`; `bench_tbl_slope_difficulty.csv` | `My ECI betabinom.py`; `slope_vs_difficulty.py` |
| `all_versions/` | `all_versions_eci.csv`: ECI, SE, release date and score count of every model version | `all_versions_fit.py` |
| `below_chance/` | `below_chance.csv`: every score on a benchmark with a chance floor, with p-values against pure guessing | `below_chance.py` |
| `mirt2/` | `model_tbl_mirt2.csv`, `bench_tbl_mirt2.csv`, `mirt2_theta.npy`; `model_tbl_mirt2_re.csv`, `bench_tbl_mirt2_re.csv`, `mirt2_re_cv.csv` | `mirt2.py`; `mirt2_re.py` |
| `arena/` | `model_tbl_arena.csv`: ECIs with and without the Arena benchmarks | `arena_fit.py` |
| `backtest/` | `eci_backtest.csv`: every model's ECI at every cutoff under every convention | `backtest_normalizations.py` |
| `elo/` | `elo_sim_results.csv`; `elo_compare_results.csv`, `elo_compare_reps.npz` (replication-level estimates) | `elo_sim.py`; `elo_compare.py` |

### Figures (`output/figures/`)

| Figures | Shows | Written by |
|---|---|---|
| `eci_vs_releasedate.png` | Model-level ECI against release date | `My ECI.py` |
| `eci_check_*`, `eci_ci_check_*`, `edi_check_*`, `myslope_check_*` (`_public`, `_freq_2026-10-13`) | Model ECIs, CI widths, benchmark difficulties and slopes against Epoch's Bayesian and frequentist ECIs | `My ECI.py` |
| `floored_vs_*`, `floored2s_vs_*`, `betabinom_vs_*`, `betabinom_nofloor_vs_*` | ECIs from the floored, two-stage floored and beta-binomial estimators against each other and against Epoch's ECIs | `My ECI betabinom.py` |
| `slope_vs_difficulty.png` | Benchmark slope against difficulty | `slope_vs_difficulty.py` |
| `all_versions_eci_vs_releasedate.png` | Version-level ECI against release date | `all_versions_fit.py` |
| `floored2s_arena_vs_*` | ECIs with the Arena benchmarks against those without, and against Epoch's ECI | `arena_fit.py` |
| `backtest_paths.png`, `backtest_drift.png`, `backtest_anchors.png` | Each model's ECI over refits; movement per refit; what each convention does to the others' anchors | `backtest_normalizations.py` |
