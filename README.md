# Game Data ML Benchmark

**A comparative machine learning study of player behaviour, strategic game decisions and hand-drawn image recognition.**

Python · scikit-learn · TensorFlow/Keras · pandas · NumPy · Jupyter

## Overview

How does the structure of player-generated data influence the performance and generalisation of a machine learning model?

This project investigates that question across three distinct classification problems using **130,339 observations**: predicting StarCraft II player skill from behavioural telemetry, forecasting Dota 2 match outcomes before a match begins, and recognising hand-drawn sketches from Google Quick, Draw!

The objective is not simply to maximise accuracy. The experiments examine which algorithms and feature representations suit each problem, how they respond to reduced training data, where they overfit, and what their errors reveal about the available information.

## Results at a glance

| Problem | Representative model | Held-out test accuracy | Additional test metric |
| --- | --- | ---: | --- |
| StarCraft II player skill | Logistic Regression | 41.97% | Macro F1: 0.3773; within one league: 83.65% |
| Dota 2 match outcome | Logistic Regression | 59.73% | ROC-AUC: 0.6346 |
| Quick, Draw! sketch recognition | Three-block CNN | **94.00%** | Macro F1: **0.9400** |

These values come from the recorded notebook outputs. Each dataset has different targets, baselines and difficulty, so its metrics should be interpreted independently rather than ranked across tasks.

## 1. Research problems and datasets

| Dataset | Problem | Representation | Observations | Evaluation split |
| --- | --- | --- | ---: | --- |
| [SkillCraft1](notebooks/01_SkillCraft.ipynb) | Predict one of eight ordered player leagues | 15 continuous behavioural features after cleaning | 3,395 | 2,716 train / 679 test |
| [Dota2 Games Results](notebooks/02_Dota2.ipynb) | Predict the winning team using pre-match information | 113 signed hero-selection features plus match metadata | 102,944 | 92,650 train / 10,294 official test |
| [Quick, Draw!](notebooks/03_QuickDraw_Classical_MLP.ipynb) | Recognise one of eight sketch categories | 784 flattened pixels or 28 × 28 × 1 images | 24,000 | 19,200 train / 2,400 validation / 2,400 test |

The datasets deliberately span three different representations: dense numerical telemetry, sparse categorical strategy data and spatial image data.

### SkillCraft1: Player skill prediction

Predicting player skill from in-game behaviour is challenging because adjacent leagues overlap and high-level players are underrepresented. The notebook preserves all 3,395 players by excluding the identifier `GameID` and three demographic variables (`Age`, `HoursPerWeek`, `TotalHours`) with missing values concentrated in the Professional league.

It then studies relationships between actions per minute (APM), action latency, perception-action cycles, hotkey usage and skill level. Model experiments include k-nearest neighbours, Decision Trees, Random Forest, Logistic Regression, Naive Bayes variants, a Bayesian network, Perceptron and MLP. Ordinal regression, PCA, feature selection and clustering provide additional views of the data.

Macro F1 gives every league equal weight; within-one-league accuracy accounts for the ordering of the target. Stratified cross-validation and a majority-class baseline help assess generalisation and the effect of imbalance.

### Dota 2: Pre-match outcome prediction

Can a model identify which team is more likely to win using only its hero composition and match settings?

The data includes 113 signed hero indicators: `+1` for Team 1, `-1` for Team 2 and `0` for an unselected hero. Each match contains exactly five heroes per team, making the hero matrix approximately 91.15% sparse. The modelling pipeline compares hero encodings, feature subsets and metadata inclusion before tuning classification models.

The notebook records **101 cross-validated experiment rows**, comparing Decision Trees, Logistic Regression, Naive Bayes, Random Forest, Extra Trees and MLPs. It uses ROC-AUC alongside accuracy, F1, sensitivity, specificity and confusion matrices to evaluate the models. A paired prediction comparison and game-mode error analysis investigate whether apparent improvements are meaningful.

### Quick, Draw!: Image classification

A balanced subset of 24,000 sketches is sampled from Google's bitmap dataset using a fixed seed, with 3,000 images per class: airplane, apple, bicycle, cat, fish, guitar, house and tree.

Pixels are normalised to [0, 1], and the processed dataset is stored in a compressed NumPy archive. Classical models and MLPs consume flattened vectors; CNNs retain the 2D spatial layout.

Experiments compare classical baselines, six MLP configurations, CNN hyperparameter tuning, six CNN architecture variants, 10-fold CNN cross-validation, feature selection, PCA, clustering and per-class ROC curves. The final CNN is evaluated separately using the saved model checkpoint.

## 2. Experimental workflow

```mermaid
flowchart TD
    A["Three public datasets"] --> B["Validation, cleaning and exploration"]
    B --> C["Stratified or official data splits"]
    C --> D["Dense numerical features"]
    C --> E["Sparse hero-selection features"]
    C --> F["Flattened pixels or 2D images"]
    D --> G["Classical models, MLP and feature analysis"]
    E --> H["Classical models, MLP and encoding comparison"]
    F --> I["Classical models, MLP and CNNs"]
    G --> J["Cross-validation and model selection"]
    H --> J
    I --> J
    J --> K["Held-out evaluation and error analysis"]
    K --> L["Metrics, plots and reproducible artefacts"]
```

Across the studies, models are assessed against simple baselines, parameter settings are compared on training cross-validation or a dedicated validation set, and test metrics are reported separately from selection scores.

For the tabular studies, preprocessing is placed within scikit-learn pipelines where required so that scaling and transformations can be fitted within each cross-validation fold. The image studies share a fixed, stratified dataset and generate model artefacts for subsequent evaluation.

The training-size sensitivity experiments on the tabular tasks change the evaluation set as training examples are moved out; they are not controlled learning curves with an invariant test set.

## 3. Experimental findings

### SkillCraft1: Simpler models remain competitive

| Model | Test accuracy | Test macro F1 | Test ROC-AUC |
| --- | ---: | ---: | ---: |
| Majority baseline | 23.86% | 0.0482 | 0.5000 |
| Logistic Regression | 41.97% | 0.3773 | 0.8382 |
| Random Forest | 41.97% | 0.3774 | 0.8395 |
| k-NN | 39.03% | 0.3772 | 0.7765 |
| MLP | 41.97% | 0.3767 | 0.8344 |

![SkillCraft test macro F1 and confusion matrix for the Random Forest](figures/skillcraft_final_test.png)

Logistic Regression and Random Forest have nearly identical held-out scores, but their train-test accuracy gaps differ substantially (0.81 versus 44.51 percentage points). Increased model complexity does not necessarily improve generalisation on this small dataset.

The strongest models reach approximately 84% within-one-league accuracy despite modest exact-league accuracy. Feature analysis and clustering support the interpretation that skill behaves more like a continuous progression than a set of sharply separated groups.

[Explore the SkillCraft analysis and complete results](notebooks/01_SkillCraft.ipynb).

### Dota 2: Strategic composition provides a modest predictive signal

| Model | Test accuracy | Test ROC-AUC |
| --- | ---: | ---: |
| Majority baseline | 53.45% | 0.5000 |
| Logistic Regression | **59.73%** | **0.6346** |
| Multinomial Naive Bayes | 59.60% | 0.6329 |
| MLP | 59.30% | 0.6325 |
| Random Forest | 59.07% | 0.6260 |
| Extra Trees | 58.19% | 0.6134 |
| Decision Tree | 56.08% | 0.5772 |

![Dota 2 model comparison using official test accuracy and ROC-AUC](figures/dota2_model_comparison.png)

Logistic Regression outperforms the majority baseline by 6.28 percentage points in test accuracy. Multinomial Naive Bayes is close, with a paired comparison yielding a p-value of 0.60; the observed difference does not establish superiority.

The relatively modest scores reflect the limits of pre-match inputs. Hero selection does not capture player skill, tactical execution, coordination or events occurring during a match.

[Explore the Dota 2 analysis and complete results](notebooks/02_Dota2.ipynb).

### Quick, Draw!: Spatial structure improves classification

| Model | Validation accuracy | Validation macro F1 |
| --- | ---: | ---: |
| Majority baseline | 12.50% | 0.0278 |
| Decision Tree | 73.42% | 0.7349 |
| Logistic Regression | 83.92% | 0.8392 |
| Random Forest | 89.08% | 0.8907 |
| k-NN | 89.54% | 0.8930 |
| MLP | 90.33% | 0.9035 |
| Two-block CNN | 94.79% | 0.9479 |
| Three-block CNN | **95.54%** | **0.9556** |

The tuned CNN uses three convolutional blocks (32, 64 and 128 filters), 2 × 2 max pooling, a 128-unit dense layer, dropout of 0.3, Adam with a learning rate of 0.001 and a batch size of 64. Its 241,288 parameters are fewer than the initial two-block CNN's 421,384 because the additional pooling reduces the dense input.

The selected architecture improves validation macro F1 by 5.21 percentage points over the MLP and reaches 0.9458 ± 0.0063 mean macro F1 in 10-fold training-set cross-validation. It achieves the highest validation macro F1 of the six CNN architectures studied, although other configurations score very similarly.

![Comparison of six CNN architectures by validation macro F1, overfitting gap and training time](figures/quickdraw_cnn_architecture_comparison.png)

The selected CNN achieves **94.00% accuracy and 0.9400 macro F1** on 2,400 held-out sketches.

![Held-out Quick, Draw! predictions shown in an eight-class confusion matrix](figures/quickdraw_cnn_confusion_test.png)

House, bicycle and tree are the strongest classes by test F1. Airplane, fish and cat are more difficult to distinguish at 28 × 28 resolution. This experiment supports the value of convolutions and spatial inductive bias in sketch recognition, rather than treating every input pixel as an independent location.

[Explore CNN tuning](notebooks/05_QuickDraw_CNN_tuning.ipynb) · [See the final test evaluation](notebooks/06_QuickDraw_CNN_final_test.ipynb) · [Compare CNN architectures](notebooks/10_QuickDraw_CNN_architectures.ipynb).

## 4. Software engineering and experimental design

The repository is structured as a research-oriented, modular notebook collection. It applies the following engineering principles within that scope:

| Principle | Implementation |
| --- | --- |
| **High cohesion** | Each notebook or experiment stage groups a focused responsibility, such as tabular model comparison, CNN tuning, cross-validation or final evaluation. |
| **Loose coupling** | The three dataset investigations are mostly independent. Quick, Draw! notebooks exchange data and models through explicit file contracts rather than depending on another notebook's in-memory variables. |
| **Separation of concerns** | Data preparation, exploratory analysis, model fitting, parameter selection, evaluation and visualisation are divided into identifiable stages. The selected CNN is saved and loaded separately for test evaluation. |
| **Reusability** | Evaluation helper functions centralise repeated metric calculations. scikit-learn pipelines compose preprocessing with estimators; CNN builder functions and configuration dictionaries enable controlled comparisons of model structures. |
| **Reproducibility** | Fixed seeds, stratified splits, explicit parameters, recorded notebook outputs and dataset fingerprints support verification. |
| **Maintainability** | Relative paths, a consistent directory layout, documented data sources and a dependency manifest make experiments easier to locate and rerun. |

These choices support systematic experimentation without presenting the notebooks as a production ML service. Some model-building and metric logic is repeated across notebooks; shared Python modules and automated tests would be useful future improvements.

## 5. Repository structure

```text
game-data-ml-benchmark/
├── data/
│   └── README.md
├── figures/                          # Recorded evaluation and EDA figures
├── notebooks/
│   ├── 01_SkillCraft.ipynb
│   ├── 02_Dota2.ipynb
│   ├── 03_QuickDraw_Classical_MLP.ipynb
│   ├── 04_QuickDraw_CNN.ipynb
│   ├── 05_QuickDraw_CNN_tuning.ipynb
│   ├── 06_QuickDraw_CNN_final_test.ipynb
│   ├── 07_QuickDraw_CNN_crossval.ipynb
│   ├── 08_QuickDraw_feature_selection_PCA_clustering.ipynb
│   ├── 09_QuickDraw_ROC_perceptron.ipynb
│   └── 10_QuickDraw_CNN_architectures.ipynb
├── DATA_SOURCES.md
├── requirements.txt
├── .gitignore
└── README.md
```

`data/quickdraw/` and `results/` are generated locally. Raw data, generated model weights and repeated experiment artefacts are not committed. The included figures and notebook outputs provide a preview of the recorded experiments without requiring retraining.

## 6. Getting started

### Install the dependencies

Run these commands from the repository root. Use a Python environment compatible with your TensorFlow installation; the recorded experiments used several Python 3 versions, including Python 3.10 and 3.11.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment instead with:

```powershell
.venv\Scripts\Activate.ps1
```

The requirements file lists dependencies but does not lock all package versions. Notebook setup cells record environment details where available, and results may vary across versions and hardware.

### Obtain the datasets

Follow the instructions in [data/README.md](data/README.md) and the source links in [DATA_SOURCES.md](DATA_SOURCES.md).

- Download SkillCraft1 and the two official Dota 2 CSV files into `data/`.
- Notebook 03 downloads the eight Quick, Draw! bitmap files directly and creates the processed NumPy archive; allow sufficient disk space for the raw bitmap files.

### Run the experiments

Launch Jupyter from the notebook directory so the repository-relative paths resolve correctly.

```bash
cd notebooks
jupyter notebook
```

| Notebook | Purpose | Dependency |
| --- | --- | --- |
| 01 | SkillCraft exploration, models, feature analysis, clustering and final test | SkillCraft CSV |
| 02 | Dota 2 exploration, 10-fold experiments, tuning and official test | Dota 2 training and test CSV files |
| 03 | Download, preprocess, train classical models and compare MLP architectures | Internet access for initial Quick, Draw! download |
| 04 | Initial two-block CNN | Processed dataset from 03 |
| 05 | CNN tuning and selected-model checkpoint | Processed dataset from 03 |
| 06 | Held-out test evaluation of selected CNN | Processed dataset from 03 and checkpoint/config from 05 |
| 07 | Ten-fold CNN cross-validation | Processed dataset from 03 |
| 08 | Feature selection, PCA and clustering | Processed dataset from 03 |
| 09 | CNN ROC curves and linear neural baseline | Processed dataset from 03 and checkpoint from 05 |
| 10 | Six CNN architecture experiments | Processed dataset from 03 |

For a full exploratory run, execute notebooks in numerical order. Keep the test-only evaluation separate from selection decisions; notebook 03 deliberately leaves its optional final MLP test disabled.

## 7. Limitations and future work

- **Class imbalance and sample size:** SkillCraft includes few examples from the highest leagues, limiting minority-class estimates and the confidence of small model differences.
- **Historical data:** The Dota 2 matches reflect a particular game version and collection period, so the recorded model is not validated for current matches.
- **Image scope:** Quick, Draw! uses only eight categories and low-resolution bitmap images. Broader classes, higher resolution, stroke-sequence features and independent datasets would provide more demanding evaluations.
- **Experimental scope:** Some analyses reuse held-out predictions or change the test composition, and the Quick, Draw! classical and MLP comparison is reported on validation rather than the CNN's test partition.
- **Engineering:** Introduce shared model/metric modules, a locked environment, unit tests and automated experiment execution to improve portability and regression testing.

## 8. Data provenance

The raw datasets are downloaded from their original providers rather than redistributed. Dataset credits, links, licences and transformations are documented in [DATA_SOURCES.md](DATA_SOURCES.md).

Please follow the original datasets' attribution and licence requirements when reusing them.

## Acknowledgements

This project was a collaborative team effort. Credit is shared among the contributors for the research, data preparation, implementation, experimentation, evaluation and interpretation of results.
