# Stochastic aging dynamics reveal multimorbidity-driven functional turning points and scarring for early depression prevention

This repository contains Python code for the longitudinal analyses and figures in the accompanying manuscript. The primary cohorts are HRS, ELSA, SHARE, CHARLS and MHAS. KLoSA provides a separate external assessment using assistance items.

**Data access. No individual-level or raw cohort data are stored in this repository.** Cohort data-use agreements govern access. Each investigator must obtain the appropriate releases and authorization from the data custodians. The repository also excludes fitted models, aggregate result tables and rendered figures.

- [Health and Retirement Study (HRS)](https://hrs.isr.umich.edu/)
- [English Longitudinal Study of Ageing (ELSA)](https://www.elsa-project.ac.uk/) and [UK Data Service](https://ukdataservice.ac.uk/)
- [Survey of Health, Ageing and Retirement in Europe (SHARE)](https://share-eric.eu/)
- [China Health and Retirement Longitudinal Study (CHARLS)](https://charls.pku.edu.cn/)
- [Mexican Health and Aging Study (MHAS)](https://www.mhasweb.org/)
- [Korean Longitudinal Study of Aging (KLoSA)](https://survey.keis.or.kr/)
- [Gateway to Global Aging Data](https://g2aging.org/) for harmonization documentation

## Analysis

1. **Functional dynamics.** A bidirectional continuous-time model estimates difficulty onset and recovery with competing mortality. An eight-substep integration accounts for changes in age during the interval. Marginal standardization averages individual predicted rates over the target distribution. Household resampling preserves dependence within families.
2. **Functional scarring.** The first two visits define item history and symptom transitions. The next visit or confirmed death provides the endpoint. The analyses distinguish new from persistent difficulties and recently resolved from consistently intact items.
3. **Symptom interventions.** Longitudinal incremental propensity score interventions (IPSI) shift the odds of low symptom burden by factors of 1.10, 1.25 and 1.50. A discrete longitudinal modified treatment policy (LMTP) lowers elevated scores within scale support. Outcomes distinguish independent survival, survival with limitation and death.

The analysis estimates effects within cohorts. The primary synthesis uses restricted maximum likelihood and modified Hartung–Knapp intervals with a scale floor of one and degrees of freedom equal to the number of cohorts minus one.

## Software and usage

Use Python 3.12 or later with an isolated environment. The tested versions are NumPy 2.3.5, SciPy 1.18.1, pandas 2.3.3, PyArrow 25.0.1, Matplotlib 3.11.2, Pillow 13.0.0 and PyYAML 6.0.4. The YAML reader accepts PyYAML 6.0 or later.

```
python -m pip install -r requirements.txt
python run_pipeline.py --help
cp config.example.yaml config.yaml
```

Edit the two directory settings in `config.yaml`. After preparing the inputs described below, run the complete analysis in a new output directory.

```
python run_pipeline.py --config config.yaml --stage all
```

To run one component, use the same data, output directory, seed and number of household replicates throughout.

```
python run_pipeline.py --data-dir ./data --output-dir ./outputs --stage dynamics --bootstrap-reps 500 --seed 260215
python run_pipeline.py --config config.yaml --stage standardization
python run_pipeline.py --config config.yaml --stage tipping
python run_pipeline.py --config config.yaml --stage scarring_causal
python run_pipeline.py --config config.yaml --stage figures
```

Command-line paths override `COHORT_DATA_ROOT` and `OUTPUT_DIR` environment variables, which override the YAML paths. Relative YAML paths start at the configuration file. Other relative paths start at the working directory. Use separate data and output trees. Keep the data and all generated files in an approved local environment.

| Component | Code under `src/` | Inputs and outputs |
|---|---|---|
| Panel construction | `harmonization/` | Reads local panels, links deaths, defines eligibility, symptoms, cumulative diagnoses and cognitive reference groups. Called by the analysis modules. |
| `dynamics` | `stochastic_dynamics/` | Fits the primary and comparison models, evaluates held-out households and external validation, and writes `dynamics.json`, `tables/` and `draws/`. |
| `standardization` | `stochastic_dynamics/` | Requires the dynamics fits. Produces `tables/standardized_rates.csv` and coupled projections. |
| `tipping` | `stochastic_dynamics/` | Requires the dynamics fits and the HRS skip tags. Evaluates alternative deficit sets and feedback models. |
| `scarring_causal` | `scarring_and_causal/` | Builds windows directly from panels. Writes transition and intervention estimates under `scarring_causal/`. |
| `figures` | `visualization/` | Uses the fitted outputs and the cohort panels for population counts. Writes four main figures under `figures/`, plot inputs under `source_data/` and available diagnostics under `figures_supp/`. |

The full analysis involves repeated numerical optimization and can take considerable time. The reference settings use 500 bootstrap replicates and seed 260215. Some sensitivity analyses use smaller prespecified counts. Changing the inputs or resampling settings can change eligibility, convergence and precision checks. Use a fresh output directory for each analysis. Keep Python assertions enabled. Times New Roman is preferred for the plots, with Liberation Serif and DejaVu Serif as fallbacks.

## Preparing inputs

The analysis starts with **locally harmonized Parquet files**. It does not download surveys or convert vendor-specific archives. Preserve the original identifiers for local linkage and the order of wide records where skip tags refer to row positions. Check the coding and units against the relevant release documentation.

### Person-wave panels

Place one long table per cohort in `core/` under the data root. Include one row per actual interview, unique by respondent key and integer `wave`. Preserve missing values as nulls, including unadministered items. The reader matches column names without regard to case.

| File | Waves | Respondent and household keys | Age, interview year, month | Symptom score |
|---|---|---|---|---|
| `hrs.parquet` | 5–15 | `hhidpn`, `hhhid` | `ragey_b`, `iwendy`, `iwendm` | `cesd` |
| `elsa.parquet` | 1–9 | `idauniqc`, `hhidc` | `agey`, `iwindy`, `iwindm` | `cesd` |
| `share.parquet` | 1–2, 4–8 | `mergeid`, `hhidc` | `agey`, `iwy`, `iwm` | `eurod` |
| `charls.parquet` | 1–5 | `ID`, `householdID` | `age`, `iwy`, `iwm` | `cesd10` |
| `mhas.parquet` | 1–2, 3–5 | `rahhidnp`, `hhidc` | `agey`, `iwy`, `iwm` | `cesd_m` |
| `klosa.parquet` | External assessment | `pid`, household linked from the wide table | `agey`, `iwy`, `iwm` | `cesd10a`, `cesd10b` |

For the five primary cohorts, encode functional difficulty as 1 for present and 0 for absent. Use `dressa batha eata beda toilta medsa shopa moneya mealsa phonea chaira stoopa armsa dimea climsa`, omitting `phonea` for MHAS. The index requires at least 80% observed items. Keep the SHARE wave 2–4 and MHAS wave 2–3 gaps out of primary transitions. ELSA mortality follow-up is evaluated separately through wave 6.

Use `ragender` (0 female, 1 male), `raeducl` (1 low, 2 middle, 3 high), diagnoses `hibpe diabe cancre lunge hearte stroke arthre` and immediate and delayed recall `imrc dlrc`. MHAS uses `respe` in place of `lunge`, omits `hearte` and uses `imrc8 dlrc8`. HRS also uses paired recall by interview mode. Retain `country` in SHARE. Include grip trials and summaries, timed walking, other available performance tests, smoking, household composition, activity and economic measures.

The cohort-specific field lists and transformations are in `harmonization/exposures.py`, `harmonization/multimorbidity_design.py`, `scarring_and_causal/covariates.py` and `scarring_and_causal/measurements.py`. See `stochastic_dynamics/extensions.py` for additional deficit domains and `stochastic_dynamics/ode_objective.py` for the distinct KLoSA assistance scale.

### Linked survey tables

Create a local UTF-8 `cohort_manifest.csv` at the data root with the header `file_id,parquet_path,tag_path`. Use one row per file identifier. These identifiers are lookup keys for this analysis. Assign each key to the corresponding local release in Parquet format. Absolute paths and paths relative to the data root are supported. Leave `tag_path` empty except where noted.

| Cohort | File identifiers and source tables |
|---|---|
| HRS | `F12656` RAND HRS 1992–2020 v2 including tracking and ages, `F12621` Harmonized HRS D |
| ELSA | `F09004` Harmonized ELSA G3, `F09123` end-of-life A2, `F09121` nurse examinations for waves 8–9, `F09172` wave 6 nurse examination |
| SHARE | `F13222` Harmonized SHARE F2, `F13220` all-wave cover screen, `F13388` and `F13424` behavioural risks for waves 6 and 7, `F13562` easySHARE |
| CHARLS | `F08915` Harmonized CHARLS D, `F08911` sample information, `F08906` exit interviews, `F08791 F08831 F08868 F08889 F08908` health and functioning modules in wave order |
| MHAS | `F12859` Harmonized MHAS C2 |
| KLoSA | `F12669` Harmonized KLoSA E2, `F12687 F12699 F12710 F12712 F12727 F12739` imputation files for waves 3, 4, 5, 5 (new sample), 6 and 7 |

For `F12656`, supply a second Parquet file in `tag_path` for the original tagged missing values. Store the variable name, tag and inclusive one-based row ranges in `variable`, `tag`, `start_row_1based` and `end_row_1based`. The equipment sensitivity analysis uses structural skips marked `s` in the original wide record order. See `stochastic_dynamics/anchor.py` for the exact rules.

## License

The [MIT License](LICENSE) applies to the code. Cohort access and redistribution remain subject to each data provider's terms.
