# Who Survived the Titanic?

An end-to-end machine learning project: explore the passenger list, engineer features without leaking the answer, compare models honestly, and serve predictions through a REST API.

![CI](https://github.com/chapi1420/Survive_titanic/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

![Survival by class and sex](reports/figures/survival_by_class_and_sex.png)

## Results

The model was chosen by 5-fold cross-validation on 1,047 passengers, then tested once on 262 passengers it had never seen.

| Model | CV accuracy | CV ROC-AUC | Test accuracy | Test ROC-AUC |
|---|---|---|---|---|
| Gender baseline ("women survive") | 77.5% | 0.755 | 80.2% | 0.784 |
| **Logistic Regression (chosen)** | **80.2%** | **0.849** | **83.6%** | **0.884** |
| Random Forest | 79.9% | 0.846 | 85.1% | 0.897 |
| Gradient Boosting | 79.3% | 0.847 | 83.2% | 0.895 |

- **Every model clearly beats the baseline** on ROC-AUC (0.85+ vs 0.76). The engineered features add real information on top of sex.
- **Why Logistic Regression and not Random Forest?** The choice was made on cross-validation, before the test set was touched. Random Forest happens to score slightly higher on the test set, but picking the winner by test score would be peeking at the answers, and on 262 passengers a 1.5-point gap is within noise. The simpler, explainable model wins the tie.

<p align="center">
  <img src="reports/figures/roc_curves.png" width="45%" alt="ROC curves" />
  <img src="reports/figures/feature_importance.png" width="52%" alt="Feature importance" />
</p>

**What the model relies on:** sex first, then the **title** extracted from the name (it encodes sex, age and status), then class. Shuffling `embarked` or `ticket` barely changes anything.

## What the data says

Full analysis in [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).

- **"Women and children first" is real:** 73% of women survived and 19% of men. Children under 13 survived at 57%.
- **Class decided a lot for women:** 97% of 1st-class women survived, against 49% in 3rd class.
- **Family size has an inverted-U effect:** small families of 2–4 survived best. People travelling alone, and families of 5 or more, did worst.

![Survival by family size](reports/figures/survival_by_family_size.png)

## The trap: data leakage

The dataset has two columns recorded **after** the sinking: `boat` (lifeboat number) and `body` (body identification number).

| Features | Cross-validated accuracy |
|---|---|
| sex + class | 78.0% |
| sex + class + boat + body | **97.6%** |

A near-perfect score, and completely useless: nobody knows at boarding time who will get a lifeboat seat. Both columns are dropped before modelling, and a test makes sure they stay out. The same care applies inside the pipeline: median ages and ticket group sizes are learned from the **training passengers only**, so the test set never influences the features.

## Features

| Feature | Built from | Why |
|---|---|---|
| `title` | `name` | Mr, Mrs, Miss, Master or Rare. Encodes sex, age and status. |
| `age` | `age`, `title` | 20% missing, filled with the median age **per title** |
| `is_child` | `age` | Under 13 |
| `family_size`, `is_alone` | `sibsp`, `parch` | Captures the inverted-U effect |
| `ticket_group_size`, `fare_per_person` | `ticket`, `fare` | One fare paid for the whole group, so split it |
| `deck`, `has_cabin` | `cabin` | Cabin location, and a hint of wealth |
| `pclass`, `sex`, `embarked` | as is | One-hot encoded |

## Use the API

```bash
uvicorn titanic.api:app --reload      # interactive docs at http://127.0.0.1:8000/docs
```

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"pclass": 1, "sex": "female", "age": 17, "parch": 1, "fare": 100, "embarked": "S", "name": "DeWitt Bukater, Miss. Rose", "cabin": "B52"}'
# {"survival_probability": 0.9479, "survived": true}
```

| Passenger | Survival probability |
|---|---|
| 17-year-old woman, 1st class, travelling with a parent | 94.8% |
| 20-year-old man, 3rd class, travelling alone | 11.8% |

Only `pclass` and `sex` are required. Everything else is optional, and missing values are handled the same way as in training. There's also `POST /predict/batch` for many passengers at once.

## Run it yourself

```bash
git clone https://github.com/chapi1420/Survive_titanic.git
cd Survive_titanic
pip install -e ".[dev,notebook]"

make train      # compare models, evaluate, save models/model.joblib and reports/
make test       # 26 tests
make api        # start the API
```

Or with Docker:

```bash
docker build -t titanic-api .
docker run -p 8000:8000 titanic-api
```

## Project structure

```
├── data/raw/titanic3.csv        # all 1,309 passengers (source and columns in data/README.md)
├── notebooks/01_eda.ipynb       # exploratory analysis and the leakage experiment
├── src/titanic/
│   ├── data.py                  # loading, dropping leaky columns, train/test split
│   ├── features.py              # TitanicFeatures: the feature engineering transformer
│   ├── model.py                 # pipelines, candidate models, cross-validation
│   ├── evaluate.py              # metrics, ROC curves, permutation importance
│   ├── train.py                 # python -m titanic.train
│   ├── predict.py               # predictions for new passengers
│   └── api.py                   # FastAPI service
├── tests/                       # data, features, models and API
├── reports/                     # metrics.json and figures
└── Dockerfile, Makefile, pyproject.toml
```

## Tech

Python · pandas · scikit-learn · Matplotlib · seaborn · FastAPI · pydantic · pytest · Ruff · Docker · GitHub Actions

## Author

Nahom Temesgen Nadew · [GitHub](https://github.com/chapi1420) · [LinkedIn](https://www.linkedin.com/in/nahom-temesgen-nadew-8b504534b)
