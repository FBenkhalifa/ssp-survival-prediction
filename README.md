
---

# Do Subjective Survival Beliefs Improve Survival Prediction?

Replication code for:

> Benkhalifa, F., Arrich, M., & De Giorgi, E. (2026).
> *Do Subjective Survival Beliefs Improve Survival Prediction?*

This repository contains the code required to reproduce the empirical results and figures of the paper using data from the Survey of Health, Ageing and Retirement in Europe (SHARE).

---

# 1. Prerequisites

Before running the project, please install the following software:

- **uv** (Python package manager)  
  [https://docs.astral.sh/uv/getting-started/installation/](https://docs.astral.sh/uv/getting-started/installation/)  
  `uv` will auto-install Python 3.10 into your venv.

- **R 4.2**  
  [https://cran.r-project.org/bin/windows/base/old/4.2.3/](https://cran.r-project.org/bin/windows/base/old/4.2.3/)

  - **Windows users:** also install **Rtools42**  
    [https://cran.r-project.org/bin/windows/Rtools/rtools42/](https://cran.r-project.org/bin/windows/Rtools/rtools42/rtools.html)

If R 4.2 is not your default system version, create a `.env` file in the project root and link to the `Rscript` executable of your R 4.2 installation:
```bash
# .env
RSCRIPT=/absolute/path/to/Rscript
```

The R executable will be used during the automated setup and pipeline execution.

---

# 2. Data Requirements

This project uses data from:

> **Survey of Health, Ageing and Retirement in Europe (SHARE, https://share-eric.eu/)**

The analysis was developed and validated using:

> **SHARE Release 8.0.0 (Waves 1–8)**

For full reproducibility use **Release 8.0.0**.

---

## 2.1 Obtain SHARE Data

1. Register for access at:
   [https://share-eric.eu/data/become-a-user](https://share-eric.eu/data/become-a-user)

2. Download from:
   [https://releases.sharedataportal.eu/data-release-core/releases/index-archive](https://releases.sharedataportal.eu/data-release-core/releases/index-archive)

Required files (make sure to download the `SPSS` versions):

* Waves 1–8 SPSS datasets
  `sharew<wave>_rel8-0-0_ALL_datasets_spss.zip`
* All-waves coverscreen dataset
  `sharewX_rel8-0-0_gv_allwaves_cv_r_spss.zip`

---

## 2.2 Data Directory Structure

Create a `data/raw` folder within this repo's directory:

```bash
mkdir -p data/raw
```

Extract all downloaded files into `data/raw`.

Final structure:

```
data/raw/
├── sharew1_rel8-0-0_ALL_datasets_spss/
├── sharew2_rel8-0-0_ALL_datasets_spss/
├── sharew3_rel8-0-0_ALL_datasets_spss/
├── sharew4_rel8-0-0_ALL_datasets_spss/
├── sharew5_rel8-0-0_ALL_datasets_spss/
├── sharew6_rel8-0-0_ALL_datasets_spss/
├── sharew7_rel8-0-0_ALL_datasets_spss/
├── sharew8_rel8-0-0_ALL_datasets_spss/
└── sharewX_rel8-0-0_gv_allwaves_cv_r.sav
```
Make sure that the file `sharewX_rel8-0-0_gv_allwaves_cv_r.sav` (extracted from `sharewX_rel8-0-0_gv_allwaves_cv_r_spss.zip`) is placed **directly in the `data/raw/` directory**, not inside any subfolder. 

---

# 3. Installation

## 3.1 Automatic (recommended)

Run from the project root:

```bash
python setup_environment.py
```

This will:

* install and verify Python 3.10 (`uv sync`)
* install Python dependencies
* install the local package
* install or restore R packages (`renv::restore()`)

---

## 3.3 Manual Installation

Please make sure that your default R version is 4.2.3.
```bash
uv sync
source .venv/bin/activate   # macOS/Linux
# .venv\Scripts\activate    # Windows


Rscript -e "if (!requireNamespace('renv', quietly=TRUE)) install.packages('renv', repos='https://cloud.r-project.org')"
Rscript -e "renv::restore(prompt=FALSE)"
```

---

# 4. Running the Analysis

## 4.1 Automatic (recommended)

The entire analysis pipeline can be executed with a single command:
```bash
python reproduce.py
```


---

## 4.2 Manual (script-by-script)

Please make sure that your default R version is 4.2.3. before you execute in the following order:

```bash
# 1. Data preparation
uv run python scripts/1_data/1_build_share_data.py
Rscript scripts/1_data/2_preliminary_analysis.R

# 2. Effects of SSP on mortality
uv run python scripts/2_effects_of_ssp_on_mortality/1_linear_effects.py
uv run python scripts/2_effects_of_ssp_on_mortality/2_non_linear_effects.py
Rscript scripts/2_effects_of_ssp_on_mortality/1_linear_effects_plots.R
Rscript scripts/2_effects_of_ssp_on_mortality/2_non_linear_effects_plots.R

# 3. Mortality prediction with SSPs
uv run python scripts/3_predicting_mortality_with_ssps/1_added_value.py
uv run python scripts/3_predicting_mortality_with_ssps/2_information_substitution.py
Rscript scripts/3_predicting_mortality_with_ssps/1_added_value_plots.R
Rscript scripts/3_predicting_mortality_with_ssps/2_information_substitution_plots.R

# 4. Drivers of SSPs and mortality
uv run python scripts/4_drivers_of_ssps_and_mortality/1_OSP_predictions.py
uv run python scripts/4_drivers_of_ssps_and_mortality/2_SSP_predictions.py
Rscript scripts/4_drivers_of_ssps_and_mortality/3_rank_regression.R

# 5. Appendix analyses
uv run python scripts/5_appendix/2_region_effects.py
uv run python scripts/5_appendix/3_region_non_linear_effects.py
uv run python scripts/5_appendix/4_focal_points.py
Rscript scripts/5_appendix/1_lpm_diagnostics.R
Rscript scripts/5_appendix/2_region_effects_plot.R
Rscript scripts/5_appendix/3_region_non_linear_effects_plots.R
Rscript scripts/5_appendix/4_focal_points_plot.R
```

---

# 5. Outputs

All generated figures and tables are written to:

```
out/
```

The directory is organized according to the structure of the paper.

---

# 6. Reproducibility Notes

Exact numerical replication requires:

* Python 3.10.20
* R 4.2.3
* uv 0.10.9
* macOS Tahoe 26.3
* SHARE Release 8.0.0

