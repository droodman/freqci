# freqci

"freqci" = Frequentist Capability Index = Fast, Robust, Effervescent, Quotidian Capability Index = "freaky"

A variant of the ECI using the fractional logit model. In the preferred "floored fractional logit," guessing floors, as well as ceilings created by impossible benchmark tasks, are factored into the modeling rather than the data preparation.

AI-generated documentation follows

  
----

Run everything, in order, from this folder:

    python src/run_all.py

Inputs are in `data/`, code in `src/`, results in `output/`.

Models of the trend in these ECIs (a broken linear trend at o1-preview, a diffusion fitted to the frontier models, and the same for METR's AECI series of Anthropic models) are in a separate repository, eci-trends. It reads this repository's `output/betabinom/model_tbl_betabinom.csv` and `eci_flf_cov.csv`, `data/frontier_models.csv` and `data/eci_scores*.csv`, and imports `eci_data.py` and `all_versions_fit.py`.

## Data (`data/`)

| File | Contents |
|---|---|
| `benchmark_data/` | Epoch's [benchmark_data.zip](https://epoch.ai/data/benchmark_data.zip), unzipped: one raw-score file per benchmark, `benchmark_metadata.csv` (score column, scale, chance floor, ceiling) and `model_metadata.csv` (model version → model, release date) |
| `benchmark_data.zip` | The zip itself |
| `eci_benchmarks.csv` | Epoch's processed ECI data ([eci_benchmarks.csv](https://epoch.ai/data/eci_benchmarks.csv)); used only to check that `eci_data.py` reproduces it |
| `eci_scores.csv`, `edi_scores.csv` | Epoch's published model and benchmark scores: the Bayesian ECI |
| `eci_scores 2026-10-13.csv`, `edi_scores 2026-10-13.csv` | The same from the earlier, frequentist ECI |
| `benchmark_counts.csv` | Questions and repeated runs per benchmark, with notes on sources |
| `frontier_models.csv` | Hand-made list of frontier models, with a reason for each: the top general-purpose tier of OpenAI, Anthropic and Google at each release, one tier per company at a time (later updates of a model and lower tiers released beside a higher one are left out). Read by `eci_data.py` into the `frontier` marker, and by `frontier_feller.jl` in the eci-trends repository |
| `metr_frontier_models.csv` | The Anthropic models METR's AECI graph ([METR, 5 Nov 2026](https://metr.org/blog/2026-11-05-anthropic-ai-rd-acceleration-assessment/)) shows as frontier, by our name and METR's label (`metr_label`); internal-only snapshots without Epoch scores are left out. Read by `eci_data.py` into the `metr_frontier` marker |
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
| `fraclogit_jl/` | Julia version of `FracLogit` for bounded scores (`FracLogit.jl`: floors, ceilings, weights, HC0 or model-based standard errors; no unbounded scores, HC2 or clustering), a Julia project (`Project.toml`) and `example.jl`, which fits Epoch's sample (`example_data.csv`, from `eci_data.load()`): `julia --project=src/fraclogit_jl src/fraclogit_jl/example.jl`. Same estimates as `fraclogit.py` to 9e-8, in about 9 ms against 120 ms. Not run by `run_all.py` |
| `My ECI.py` | Model-level fractional logit on Epoch's chance-corrected scores, compared with Epoch's published ECIs |
| `My ECI betabinom.py` | Model-level floored fractional logit and beta-binomial on raw scores |
| `slope_vs_difficulty.py` | Benchmark slope against difficulty, with and without the floor |
| `link_sensitivity.py` | The unfloored and floored fractional logit refitted with probit, cauchit, complementary log-log and log-log links in place of the logit: how far each link's ECIs are from the logit's (correlations, RMS and mean absolute differences, by range of ECI) -> `output/link_sensitivity/` (not run by `run_all.py`) |
| `all_versions_fit.py` | Floored fractional logit on all available data, with model versions as units |
| `frontier_compare.py` | Monthly frontier from the model-level and version-level fits; difference, SE (joint sandwich across the two fits) and z |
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
| `betabinom/` | `model_tbl_betabinom.csv` (ECIs and SEs from every estimator), `eci_flf_cov.csv` (joint covariance of the floored fractional logit ECIs), `bench_tbl_betabinom.csv`, `params_betabinom.csv`; `bench_tbl_slope_difficulty.csv` | `My ECI betabinom.py`; `slope_vs_difficulty.py` |
| `all_versions/` | `all_versions_eci.csv`: ECI, SE, release date and score count of every model version; `frontier_compare.csv`: monthly frontier holders, ECIs, difference, SE and z | `all_versions_fit.py`, `frontier_compare.py` |
| `link_sensitivity/` | `eci_by_link.csv`: each model's ECI under the 5 links, unfloored and floored; `link_sensitivity.csv`: each link against the logit; `fits.csv`: convergence and quasi-log-likelihood of the 10 fits | `link_sensitivity.py` |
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
| `all_versions_eci_vs_releasedate.png` | Version-level ECI against release date; frontier models orange (highest-effort version) | `all_versions_fit.py` |
| `model_level_eci_vs_releasedate.png` | Model-level floored ECI (Epoch's sample) against release date, same axes; frontier models orange | `all_versions_fit.py` |
| `all_versions_frontier_eci_ci.png`, `model_level_frontier_eci_ci.png` | Frontier models only (version level: highest-effort version), ECI with 90% CI against release date, same axes | `all_versions_fit.py` |
| `frontier_model_vs_version.png` | Model- and version-level frontiers by month, and their difference with 95% CI | `frontier_compare.py` |
| `frontier_diff_pvalues.png` | Histogram of the monthly two-sided p-values for the frontier difference | `frontier_compare.py` |
| `floored2s_arena_vs_*` | ECIs with the Arena benchmarks against those without, and against Epoch's ECI | `arena_fit.py` |
| `backtest_paths.png`, `backtest_drift.png`, `backtest_anchors.png` | Each model's ECI over refits; movement per refit; what each convention does to the others' anchors | `backtest_normalizations.py` |
