# Multi-disease multitask nowcasting

Reproducibility code for *Modelling the dynamics of multiple respiratory pathogens across multiple regions with multitask learning*.

This public repository contains the analysis and modelling code, but **does not contain the restricted respiratory-surveillance records used in the study**. A deterministic, fully synthetic dataset is included solely to test installation and execute the modelling pipeline. Synthetic outputs are not study results and must not be used to verify the numerical values reported in the manuscript.

## Features

- Nowcast trailing three-week smoothed weekly positivity for multiple respiratory pathogens across multiple cities with a shared multitask neural network, conditional on contemporaneous climate.
- Compare parameter sharing with pathogen-specific models and feature fusion, in which measurements from other pathogens are added as predictors.
- Evaluate five neural sharing strategies: a shared network, adaptive task weighting, two-stage training, a hypernetwork and similarity-guided training.
- Measure directed transfer between pairs of pathogens and pairs of cities.
- Adapt models trained on existing pathogens or cities to previously unseen pathogens or cities.
- Test whether conclusions change when missing lagged observations are excluded or replaced with training-period means.
- Compare joint training with six pathogens against joint training with eight pathogens.
- Reproduce the principal manuscript figures from model outputs.
- Generate fully synthetic demonstration data and run a fast end-to-end example without access to the study data.

Weekly positivity is smoothed before modelling using a trailing three-week moving average: the value for a given week is the mean positivity across that week and the two preceding weeks. The code refers to this outcome as **Smooth-3 positivity**. A smoothed value is treated as missing unless all three weekly observations are available, preventing future observations from entering the predictors or outcome.

Both the linear and neural models use the preceding three weekly values of the target pathogen (L1--L3) as own-pathogen history. Cross-feature models additionally use L1--L3 from the other pathogens, whereas parameter-sharing models share fitted structure without requiring those other-pathogen measurements as prediction-time inputs.

## Data access requirements

The respiratory-surveillance data analysed in the study are not distributed in this repository. Access to the original weekly pathogen counts and associated analysis data must be requested from the responsible data provider and is subject to its approval and data-use conditions. The final article will identify the responsible provider and the applicable request procedure.

The included synthetic data require no application and are sufficient for testing installation and running the example workflow. They were generated independently of the study data and cannot reproduce the numerical results reported in the manuscript. See [DATA_ACCESS.md](DATA_ACCESS.md) for the required input format and instructions for configuring an authorized local dataset.

## Installation

The study environment used Python 3.9--3.11 and PyTorch 2.0.x.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For development checks, install the additional test dependency and run:

```bash
python -m pip install -r requirements-dev.txt
pytest -q
```

## Run the synthetic demonstration

The committed synthetic files can be regenerated deterministically:

```bash
python scripts/generate_synthetic_demo_data.py
python scripts/run_synthetic_demo.py --epochs 2
```

The demonstration builds a weekly city-pathogen panel, applies the trailing three-week positivity transformation, selects climate variables, trains a pathogen-specific model and a shared multitask model, and evaluates both on the held-out synthetic period. Results are written to `output/synthetic_demo_metrics.json` and are ignored by Git.

## Reproduce analyses with authorized data

Create an untracked `local_config.json` from `local_config.example.json`, then change `pathogen_data_root` to an authorized local copy matching the schema in [DATA_ACCESS.md](DATA_ACCESS.md). Never place restricted files inside this repository.

Principal entry points:

```bash
# Main feature-fusion versus parameter-sharing comparison
python scripts/run_multitask_feature_fusion_smooth3_target.py

# Six-pathogen neural sharing modes
python scripts/run_multitask_sharing_six_smooth3_target.py

# Directed pathogen and city pair transfer
python scripts/run_multitask_pair_transfer_smooth3_target.py

# Sequential transfer to new pathogens and cities
python scripts/run_multitask_transfer_adaptation_smooth3_target.py --from-step 1

# SI: missing-lag handling / training-mean imputation
python scripts/run_multitask_ablate_features_eight_smooth3_target.py
python scripts/run_multitask_ablate_features_eight_mask_own_impute_smooth3_target.py

# SI: six- versus eight-pathogen co-training
python scripts/run_multitask_sharing_eight_smooth3_target.py
python scripts/run_multitask_six_vs_eight_on_core6_smooth3_target.py
```

These full analyses use the training period 2009--2015 and test period 2016--2019 as encoded in `src/multitask_rate/data.py`.

## Repository and archived versions

GitHub is the development and issue-tracking location. Tagged releases intended to support the article should be archived in Zenodo. Cite the version-specific Zenodo DOI for the exact release used in the article.

## Licence

The source code is released under the [MIT License](LICENSE). The licence applies to the software, not to the restricted surveillance data, which are not distributed in this repository.
