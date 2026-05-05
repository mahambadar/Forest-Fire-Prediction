# 🔥 Forest Fire Prediction — Multi-Model Classification System

> Predict the occurrence of forest fires using environmental and ecological features — benchmarking Logistic Regression, Decision Tree, and Neural Network (MLP) classifiers with real-time interactive prediction.

---

## 📚 Table of Contents

- [Short Description](#-short-description)
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Tech Stack](#-tech-stack)
- [Pipeline](#-pipeline)
- [Data Preprocessing](#-data-preprocessing)
- [Input Features](#-input-features)
- [Models Trained](#-models-trained)
- [Model Comparison](#-model-comparison)
- [Evaluation Metrics](#-evaluation-metrics)
- [Real-Time Prediction](#-real-time-prediction)
- [Repository Structure](#-repository-structure)
- [Setup & Usage](#-setup--usage)
- [Key Highlights](#-key-highlights)
- [Topics](#-topics)
- [License](#-license)

---

## 📝 Short Description

> 🌲🔥 Forest fire occurrence prediction using three ML classifiers — Logistic Regression, Decision Tree, and MLP Neural Network. Features environmental inputs like humidity, wind intensity, rain, and tree density, with interactive real-time fire risk prediction per model.

---

## 📌 Overview

This project develops a **binary classification system** to predict whether a forest fire will occur based on environmental, ecological, and temporal features collected from forest monitoring stations.

Three models are trained, validated, and benchmarked side by side: **Logistic Regression**, **Decision Tree**, and **MLP Neural Network**. Each model includes a custom interactive `predict_fire()` function for real-time user input predictions. A final comparison table summarizes performance across all models.

---

## 📂 Dataset

| Property         | Details                                              |
|------------------|------------------------------------------------------|
| File             | `forestdata.csv`                                     |
| Target Column    | `fire` (binary — fire occurred / did not occur)      |
| Feature Types    | Numerical + Categorical (`time.of.day`)              |
| Missing Values   | Filled with column mean (`fillna(df.mean())`)        |
| Duplicates       | Checked via `df.duplicated().sum()`                  |
| Typo Fix         | `'morni7ng'` → corrected to `'morning'`              |

---

## 🔧 Tech Stack

| Library                  | Purpose                                         |
|--------------------------|-------------------------------------------------|
| `pandas`                 | Data loading, cleaning, manipulation            |
| `matplotlib`             | Histogram plots for EDA                         |
| `seaborn`                | Confusion matrix heatmap                        |
| `scikit-learn`           | Models, scaling, splitting, metrics             |
| `tabulate`               | Final model comparison table                    |
| `Jupyter Notebook`       | Development environment                         |

---

## 🚀 Pipeline

```
forestdata.csv
      │
      ▼
Data Loading & Preview (df.head())
      │
      ▼
EDA — Histogram plots for all features
      │
      ▼
Data Cleaning
  └─▶ Null check  →  fillna(df.mean())
  └─▶ Duplicate check
  └─▶ Fix typo: 'morni7ng' → 'morning'
  └─▶ Encode time.of.day:
        afternoon → 1 | night → 2 | morning → 3
      │
      ▼
Feature / Target Split
  X = all columns except 'fire'
  y = 'fire'
      │
      ▼
Train / Validation / Test Split
  └─▶ 80% train+val  |  20% test
  └─▶ 75% train      |  25% validation (from train)
      │
      ▼
Feature Scaling — StandardScaler
  (fit on train, transform val & test)
      │
      ├──▶ Logistic Regression
      │       └─▶ Train | Validate | Test | Confusion Matrix
      │       └─▶ predict_fire() — interactive input
      │
      ├──▶ Decision Tree Classifier
      │       └─▶ Train | Validate | Test
      │       └─▶ predict_fire() — interactive input
      │
      └──▶ MLP Neural Network (MLPClassifier)
              └─▶ Train | Validate | Test
              └─▶ predict_fire() — interactive input
      │
      ▼
Model Comparison Table
  (Accuracy | F1 Score | Precision across all 3 models)
```

---

## 🛠️ Data Preprocessing

- **Null values** imputed with column mean
- **Categorical encoding** — `time.of.day` manually mapped to integers:
  - `afternoon` → `1`
  - `night` → `2`
  - `morning` → `3`
- **Typo correction** — `'morni7ng'` fixed to `'morning'` before encoding
- **Duplicate detection** verified with `df.duplicated().sum()`
- **Feature scaling** via `StandardScaler` (fit on training set only)

---

## 🌿 Input Features

| Feature            | Description                              |
|--------------------|------------------------------------------|
| `collector.id`     | ID of the data collector (1–11)          |
| `c.score`          | Combustibility score                     |
| `l.score`          | Litter score                             |
| `rain`             | Rainfall amount                          |
| `tree.age`         | Age of trees in the area                 |
| `surface.litter`   | Amount of surface litter (dry material)  |
| `wind.intensity`   | Wind speed/intensity                     |
| `humidity`         | Atmospheric humidity level               |
| `tree.density`     | Density of trees in the monitored area   |
| `month`            | Month of observation (1–12)              |
| `time.of.day`      | Time of observation (encoded 1/2/3)      |

**Target:** `fire` — binary (1 = fire occurred, 0 = no fire)

---

## 🤖 Models Trained

### 1. Logistic Regression
- Scaled input features
- Evaluated on train, validation, and test sets
- Confusion matrix heatmap plotted
- Metrics: Accuracy, Precision, F1-score

### 2. Decision Tree Classifier
- `criterion='gini'`, default depth (no pruning)
- Evaluated on train, validation, and test sets
- Metrics: Accuracy, Precision, F1-score

### 3. MLP Neural Network (`MLPClassifier`)
- `hidden_layer_sizes=(100,)`, `activation='relu'`, `solver='adam'`
- Evaluated on train, validation, and test sets
- Metrics: Accuracy, Precision, F1-score

---

## 📊 Model Comparison

| Model               | Accuracy | F1 Score | Precision |
|---------------------|----------|----------|-----------|
| MLP Classifier      | 0.85     | 0.82     | 0.85      |
| Decision Tree       | **0.88** | **0.86** | 0.85      |
| Logistic Regression | 0.85     | 0.82     | 0.85      |

> ✅ **Decision Tree achieved the highest accuracy (88%) and F1-score (0.86)**

---

## 📈 Evaluation Metrics

Each model is evaluated using:

| Metric               | Description                                        |
|----------------------|----------------------------------------------------|
| **Training Accuracy**   | Performance on training data                    |
| **Validation Accuracy** | Performance on held-out validation set          |
| **Testing Accuracy**    | Final performance on unseen test set            |
| **Precision**           | Correct positive predictions / all positives   |
| **F1-Score**            | Balance between precision and recall           |
| **Confusion Matrix**    | Visual breakdown of TP, FP, TN, FN (LR model) |

---

## 🔮 Real-Time Prediction

Each model includes an interactive `predict_fire()` function. Example:

```python
predict_fire()

# Prompts:
# Enter collector ID (1-11): 5
# Enter c.score: 0.72
# Enter l.score: 0.60
# Enter rain: 0.1
# Enter tree age: 45
# Enter surface litter: 0.8
# Enter wind intensity: 12.5
# Enter humidity: 35.0
# Enter tree density: 0.65
# Enter month (1-12): 7
# Enter time of day (1=afternoon, 2=night, 3=morning): 1

# Output: 🔥 Fire Predicted  /  ✅ No Fire Predicted
```

---

## 📁 Repository Structure

```
forest-fire-prediction/
│
├── forestfirePredection.ipynb    # Main notebook (full pipeline)
├── forestdata.csv                # Dataset (add manually)
└── README.md                     # Project documentation
```

---

## ⚙️ Setup & Usage

### 1. Clone the repository
```bash
git clone https://github.com/your-username/forest-fire-prediction.git
cd forest-fire-prediction
```

### 2. Install dependencies
```bash
pip install pandas matplotlib seaborn scikit-learn tabulate
```

### 3. Add the dataset
Place `forestdata.csv` in the project root directory.

### 4. Run the notebook
```bash
jupyter notebook forestfirePredection.ipynb
```

---

## 📌 Key Highlights

- ✅ **3 models benchmarked** — Logistic Regression, Decision Tree, MLP Neural Network
- ✅ **Real-time `predict_fire()` function** included for each model
- ✅ **Full preprocessing pipeline** — null imputation, typo fixing, encoding, scaling
- ✅ **Train / Validation / Test split** for reliable evaluation
- ✅ **Confusion matrix heatmap** for visual error analysis
- ✅ **Final comparison table** — side-by-side Accuracy, F1, Precision across all models
- ✅ **Decision Tree** achieves best performance at **88% accuracy**

---

## 🏷️ Topics

`forest-fire-prediction` `binary-classification` `logistic-regression` `decision-tree` `neural-network` `mlp-classifier` `machine-learning` `environmental-data` `scikit-learn` `python` `jupyter-notebook` `wildfire` `data-preprocessing`

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

---

> Built with 🐍 Python · scikit-learn · pandas · Jupyter
