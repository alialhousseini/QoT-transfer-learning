# QoT Transfer Learning

PyTorch code accompanying the ONDM 2026 paper **"Cross-Domain Generalization in Optical Networks via Joint Contrastive and Classification Learning"** by Ali Al Housseini, Carlos Natalino, Paolo Monti, and Omran Ayoub.

The repository focuses on cross-domain Quality of Transmission (QoT) estimation for optical networks. The main idea is to learn a latent representation that remains useful under topology and operating-condition shifts by training a contrastive objective and a classifier jointly, instead of freezing the representation before classification.

## Paper Summary

The paper studies QoT estimation when training and deployment data come from different optical-network domains. The proposed method combines:

- a backbone network that embeds tabular lightpath features,
- a contrastive loss that shapes the latent space,
- a classification head trained on top of the same representation,
- an optional few-shot fine-tuning stage on a small amount of target-domain data.

Framework overview of the method:

![Framework of the joint contrastive and classification pipeline](assets/framework_pipeline.svg)

In the manuscript, the joint method improves robustness under challenging transfers and adapts quickly when only 1-4% labeled target data is available.

## Repository Scope

This public snapshot contains the training pipeline, configuration files, preprocessing helpers, and Slurm launchers used for the neural experiments.

## Main Files

| Path | Purpose |
| --- | --- |
| `separate_training.py` | Main entry point for joint training, separate training, evaluation, tuning, and optional fine-tuning (sorry for this name that is confusing!). |
| `lightpath_nn.py` | Tabular preprocessing utilities and model building blocks. |
| `contrastive_data.py` | Contrastive dataset wrappers and augmentation utilities. |
| `create_perc_datasets.py` | Generates balanced 1-5% target-domain subsets and disjoint complements for few-shot adaptation experiments. |
| `create_dataset2_shards.py` | Splits dataset 2 into non-overlapping random shards. |
| `configs/` | Joint-training sweep configs with `data1` as source and `data2` as evaluation target. |
| `configs_data2/` | Joint-training sweep configs with `data2` as source and `data1` as evaluation target. |
| `configs_final/` | Zero-shot and few-shot final-result configs, including both `joint` and `separate` runs. |
| `sbatches/` | Slurm array launchers and tuning scripts for cluster runs. |
| `baselines.ipynb` | Classical baseline notebook (Logistic Regression, Random Forest, ExtraTrees, XGBoost, CatBoost). |
| `eda_lightpath.py`, `feature_transform_analysis.py`, `preprocess_dataset.py` | EDA and preprocessing helpers used during data preparation. |

## Installation

Use Python 3.10+ with a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

If you are running on CPU only, install a CPU-compatible PyTorch build and pass `--device cpu`.

The baseline notebook uses additional packages that are not pinned in `requirements.txt`:

```bash
pip install xgboost catboost
```

## Data Layout

Datasets and trained checkpoints are intentionally not committed to the repository.

The main training script accepts arbitrary CSV paths, but the committed JSON configs expect the following aliases inside `datasets/`:

```text
datasets/data1.csv
datasets/target1.csv
datasets/data2.csv
datasets/target2.csv
```

In this local workspace, the raw cleaned files are named:

```text
datasets/cleaned_lightpath_dataset.csv
datasets/cleaned_lightpath_target.csv
datasets/cleaned_lightpath_dataset_2.csv
datasets/cleaned_lightpath_target_2.csv
```

If your local files keep the `cleaned_lightpath_*` names, either:

1. pass those paths explicitly on the command line, or
2. edit the JSON configs to point to your local filenames.

For the few-shot experiments in `configs_final/`, the code additionally expects derived files such as:

```text
datasets/data1_1perc.csv
datasets/data1_1perc_target.csv
datasets/data1_minus_1perc.csv
datasets/data1_minus_1perc_target.csv
datasets/data2_1perc.csv
datasets/data2_1perc_target.csv
datasets/data2_minus_1perc.csv
datasets/data2_minus_1perc_target.csv
```

These are generated with:

```bash
python create_perc_datasets.py --data-dir datasets --percs 1,2,3,4,5
```

Note that `create_perc_datasets.py` itself expects the shorter `data1.csv` / `data2.csv` aliases.

## Running Experiments

### Minimal direct run

This example avoids the config alias issue by using the cleaned filenames directly:

```bash
python separate_training.py \
  --mode joint \
  --data1 datasets/cleaned_lightpath_dataset.csv \
  --target1 datasets/cleaned_lightpath_target.csv \
  --eval data2:datasets/cleaned_lightpath_dataset_2.csv:datasets/cleaned_lightpath_target_2.csv \
  --num-scaler standard \
  --impute-strategy median \
  --loss-name NTXentLoss \
  --miner-name MultiSimilarityMiner \
  --normalize-embeddings \
  --device cuda \
  --save-dir runs/example_joint
```

### Config-driven reproduction

Once the dataset aliases match the config files, the main experiment families are:

```bash
python separate_training.py --config configs/run_0.json --save-dir runs_data1/array_0
python separate_training.py --config configs_data2/run_0.json --save-dir runs_data2/array_0
python separate_training.py --config configs_final/run_12.json --save-dir runs_final/array_12
```

Interpretation of the config folders:

- `configs/`: joint runs with `data1` as source and `data2` as evaluation target.
- `configs_data2/`: joint runs with `data2` as source and `data1` as evaluation target.
- `configs_final/`: final zero-shot and few-shot runs. These configs cover both `joint` and `separate` modes and use `finetune_data` plus `*_minus_*` evaluation splits for target-data injection experiments.

### Hyperparameter tuning

```bash
python separate_training.py \
  --mode joint \
  --data1 datasets/cleaned_lightpath_dataset.csv \
  --target1 datasets/cleaned_lightpath_target.csv \
  --device cuda \
  --tune \
  --tune-space tune_space_full.json
```

### Slurm launchers

The committed batch scripts that line up with committed config directories are:

```bash
sbatch sbatches/train_data1_joint.sbatch
sbatch sbatches/train_data2_joint.sbatch
sbatch sbatches/train_final_results.sbatch
sbatch sbatches/fine_tune_joint_test.sbatch
sbatch sbatches/fine_tune_sep.sbatch
```

Two additional scripts, `sbatches/train_data1_sep.sbatch` and `sbatches/train_data2_sep.sbatch`, reference local folders named `config_sep1/` and `config_sep2/`. Those folders are not included in this checkout, so these two scripts need local adjustment before use.

## Outputs

Each run writes artifacts under `--save-dir`, including:

- `*_config.json`: the resolved runtime configuration,
- `*_metrics.json`: validation, test, evaluation, and optional fine-tuning metrics,
- `*_joint.pt`: checkpoint for joint training,
- `*_contrastive.pt` and `*_classifier.pt`: checkpoints for separate training,
- `*_finetune.pt`: checkpoint after target-domain fine-tuning.


## Citation

If you use this repository, please cite the accompanying paper. A GitHub-compatible citation file is provided in [`CITATION.cff`](CITATION.cff).

```bibtex
@inproceedings{alhousseini2026crossdomain,
  title={Cross-Domain Generalization in Optical Networks via Joint Contrastive and Classification Learning},
  author={Al Housseini, Ali and Natalino, Carlos and Monti, Paolo and Ayoub, Omran},
  booktitle={International Conference on Optical Network Design and Modeling (ONDM)},
  year={2026}
}
```

## License

The repository now includes an [MIT License](LICENSE) for the code in this project.

License scope note:

- The MIT license is intended for the source code and repository-authored documentation.
- External datasets are not redistributed in this repository and remain subject to their original terms.
- The framework schematic in `assets/framework_pipeline.svg` is a repository-authored redraw intended for the public project page.
