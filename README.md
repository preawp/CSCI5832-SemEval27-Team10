# CSCI5832-SemEval27-Team10

## Project Overview

This project focuses on SemEval-2027 Task 8: StereoQueerEval, specifically Subtask A (Stereotype Detection), a binary classification task that identifies whether a YouTube comment contains a stereotype about the LGBTQIA+ community.

We compare two pretrained language models with different architectures:

- Qwen2.5-0.5B-Instruct (decoder-only)
- XLM-RoBERTa-base (encoder-only)

We train our models using English, Italian, and Dutch data and evaluate their cross-lingual performance on Persian data.

## Final Model Selection

XLM-RoBERTa-base was selected as our final team model based on its higher evaluation performance.

## Team Members

- Pimpisut Puttipongkawin
- Ariana Sanchez

## Dataset

The dataset is provided by the StereoQueerEval task organizers.

Official task website:
https://stereoqueereval.github.io

Official repository:
https://github.com/StereoQueerEval/StereoQueerEval_SemEval-2027

The datasets are not included in this repository, must be obtained from the task organizers.

## Repository Structure

- `qwen_model/`: Qwen training code, evaluation scripts, and experiment results.
- `xlm_roberta/`: XLM-RoBERTa training code, evaluation scripts, and experiment results.

## XLM-RoBERTa Model

Our selected XLM-RoBERTa model is `xlm-roberta-base`, fully fine-tuned on the combined English, Italian, and Dutch training data with a classification head. Persian is evaluated zero-shot.

### Files

- `data_prep.py`: Group-based training and validation splitting.
- `training.py`: Training and evaluation of the XLM-RoBERTa model. Logs each run to `results.txt` and saves misclassified validation examples to `errors.csv`.
- `results.txt`: Log of all hyperparameter experiments.
- `errors.csv`: Misclassified validation examples used for error analysis.

### Dependencies

- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- pandas
- scikit-learn

### How to Run

Place the extracted `StereoQueerEval_training` folder and `StereoQueerEval_FA_development.tsv` inside `xlm_roberta/`.

Run the following commands from the repository root:

```bash
cd xlm_roberta
python training.py
```

## Qwen2.5 Model

Our selected Qwen model uses multilingual training, class weighting and partial fine-tuning of the last two transformer layers and the classification head.

### Files

- `explore_data.py`: Dataset exploration and linguistic feature analysis.
- `prepare_data.py`: Group-based training, validation, and test splitting.
- `experiments.py`: Training and testing of the selected Qwen model.
- `evaluate_shared.py`: Evaluation on the shared validation dataset.
- `evaluate_persian.py`: Cross-lingual evaluation on Persian data.
- `results/`: Experiment result logs.

### Dependencies

- PyTorch
- Hugging Face Transformers
- pandas
- scikit-learn

### How to Run

Place the extracted `StereoQueerEval_training` folder and `StereoQueerEval_FA_development.tsv` inside `qwen_model/`.

Run the following commands from the repository root:

```bash
cd qwen_model
python explore_data.py
python experiments.py
```

Rename the saved checkpoint before running the evaluation scripts:

```bash
mv best_multilingual_2layers_8epochs_head.pt picked_best_multilingual_2layers_8epochs_head.pt
```

Run the evaluation scripts:

```bash
python evaluate_shared.py
python evaluate_persian.py
```

Model checkpoints are not included in this repository.

## Model Comparison

| Language | Qwen2.5 | XLM-RoBERTa |
|---|---:|---:|
| English | 0.7059 | 0.7345 |
| Italian | 0.6137 | 0.6683 |
| Dutch | 0.5935 | 0.7336 |
| Combined | 0.6757 | 0.7339 |
| Persian | 0.4601 | 0.6667 |

All results are reported using macro F1. The combined score includes English, Italian, and Dutch. Persian was used for evaluation only.

