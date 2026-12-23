# TDEE Calorie Predictor

This estimates how many calories an adult burns per day from age, sex, height and weight. The data covers 382 people whose daily burn was measured. The saved scikit-learn model was trained on 305 of them, with the other 77 held out for testing. A **Streamlit** app lets you try it.

**The model is only about as accurate as the standard formula.** In repeated 5-fold cross-validation, its average error was **259 kcal per day**. The Mifflin–St Jeor formula times 1.55 was off by **262 kcal** on the same people. Age, sex, height and weight explain a bit under half of the variation in calorie burn (R² 0.48 on the 77 held-out people).

An earlier version reported an error of 81 kcal. That came from made-up data, which has been replaced.

---

## The data

Each row is one person. Their daily calorie burn was measured with doubly labeled water, which tracks how fast the body uses up tagged water while people go about normal life.

| Study | People | Ages | Who |
| --- | ---: | --- | --- |
| [Valiani et al. 2017](https://doi.org/10.1371/journal.pone.0186289) | 301 | 70–82 | US adults in the Health, Aging and Body Composition Study |
| [Albuquerque et al. 2015](https://doi.org/10.1371/journal.pone.0131891) | 66 | 19–44 | Low-income women in Maceió, Brazil |
| [Kinnunen et al. 2019](https://doi.org/10.1371/journal.pone.0219563) | 15 | 19–39 | Finnish men, measured before a training program |

All three were published in PLOS ONE under CC BY. `src/prepare_data.py` downloads the original files and builds `data/tdee_data.csv`. It leaves out two people: one whose measurement failed the study's own quality check, and one recorded with more lean mass than body weight.

### Limits

- **Nobody in the data is 45 to 69**, so predictions for those ages are a guess between the two groups.
- **The only younger men are the 15 from Finland.**
- **It doesn't carry over well to new groups.** Trained without one study and tested on it, the model was off by 190 kcal for Finland, 313 for Brazil and 373 for the US group.
- **Activity isn't an input.** The studies recorded it in ways that can't be compared, so it will probably guess too low for very active people. The earlier inputs for steps and resting heart rate are gone too, because no usable data stood behind them.

---

## Quickstart

    # 1) Create & activate a clean env (recommended)
    python -m venv .venv
    # Windows: .venv\Scripts\activate
    source .venv/bin/activate

    # 2) Install deps
    pip install -r requirements.txt

    # 3) (Optional) Rebuild the data and retrain
    python src/prepare_data.py
    python src/train.py

    # 4) Run the app
    streamlit run src/streamlit_app.py

If you already have a trained model somewhere else, point the app to it:

    export TDEE_MODEL_PATH=/path/to/tdee_pipeline.joblib
    streamlit run src/streamlit_app.py

---

## What’s included

- **Training script** (`src/train.py`)  
  - 80/20 train/test split  
  - 5-fold CV on everyone, repeated 5 times, next to the plain formula  
  - Saves `models/tdee_pipeline.joblib` with the *entire* pipeline + a small `meta` dict containing `residual_std` (used by the app to show a ±1σ band).

- **Feature engineering** (`src/features.py`)  
  - Adds BMI/BMR/TDEE baseline features (Mifflin–St Jeor & Katch–McArdle)  
  - Handles messy inputs (coercion, optional fields, activity synonyms)  
  - Implemented as an sklearn transformer (`FeatureBuilder`) so pickling/cloning works anywhere.

- **Streamlit app** (`src/streamlit_app.py`)  
  - Simple form for age, sex, height and weight  
  - Displays predicted kcal/day and a ±1σ band, about ±328 kcal  
  - Includes a tiny “legacy shim” so older models saved with `FunctionTransformer(build_features)` also load.

---

## Project structure

    calorie-predictor/
    ├─ src/
    │  ├─ features.py          # FeatureBuilder transformer (BMI/BMR, etc.)
    │  ├─ prepare_data.py      # Builds the CSV from the published studies
    │  ├─ train.py             # Train & save pipeline bundle
    │  └─ streamlit_app.py     # Streamlit UI for predictions
    ├─ data/
    │  └─ tdee_data.csv        # 382 measured people
    ├─ models/
    │  └─ tdee_pipeline.joblib # Saved model
    ├─ requirements.txt        # Pinned dependencies
    └─ README.md               # You are here

---

## Data schema

The training CSV should have these columns (headers are case-sensitive):

| column           | type   | notes |
|------------------|--------|-------|
| `study`          | str    | where the row came from, not used by the model |
| `age`            | int    | 16–90 filtered by default |
| `sex`            | str    | `male` / `female` (common aliases like `m`/`f` mapped) |
| `height_cm`      | float  | 120–220 filtered |
| `weight_kg`      | float  | 35–220 filtered |
| `body_fat_pct`   | float  | in the data but not used by the model, since it didn't clearly help |
| `tdee_kcal`      | int    | **target**, measured |

**Minimal example row:**

    age,sex,height_cm,weight_kg,tdee_kcal
    28,male,178,72,2550

---

## How it works

1. **FeatureBuilder** (`src/features.py`) runs first and adds:
   - `height_m`, `bmi`, `bmi2`
   - **Mifflin–St Jeor BMR**, used for the formula comparison
2. **ColumnTransformer** keeps age, height, weight and sex, then scales and encodes them.
3. **RidgeCV**, a linear model, makes the prediction. The gradient boosting model used before scored worse on the measured data (270 against 259 kcal).
4. Training prints CV/test metrics and saves:  
   `{"pipeline": sklearn_pipeline, "meta": {"residual_std": <float>}}`
5. The app loads that bundle and shows `prediction ± residual_std`.

---

## Configuration

All paths have sensible defaults, but you can override via env vars:

- **`TDEE_CSV`** – input CSV for training  (default: `data/tdee_data.csv`)
- **`TDEE_MODEL_PATH`** – where to save/read the model  (default: `models/tdee_pipeline.joblib`)

Examples:

    TDEE_CSV=/path/to/my.csv python src/train.py
    TDEE_MODEL_PATH=/tmp/model.joblib streamlit run src/streamlit_app.py

---

## Troubleshooting

- **Model not found in the app**  
  Run `python src/train.py` first, or set `TDEE_MODEL_PATH` to an existing `.joblib`.

- **Cross-val cloning error about FeatureBuilder**  
  You’re likely on an older copy. This repo’s `FeatureBuilder` is clone-safe; make sure you’re using *this* `src/features.py`.

- **Prediction failed (column/type mismatch)**  
  Ensure your input row has these raw fields:  
  `age, sex, height_cm, weight_kg`

- **Large files rejected by git**  
  Don’t commit `.joblib`. Use Releases or Git LFS.

---

## Deploy (optional)

- **Streamlit Community Cloud**  
  Point it at `src/streamlit_app.py`. If you also host a pre-trained model, download it on startup or store it in a release and set `TDEE_MODEL_PATH` via app secrets.

- **Docker** (sketch)

    FROM python:3.10-slim
    WORKDIR /app
    COPY requirements.txt .
    RUN pip install -r requirements.txt
    COPY src/ src/
    COPY models/ models/
    EXPOSE 8501
    CMD ["streamlit", "run", "src/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]

---

## Contributing

Issues and PRs welcome! Please:
- keep `features.py` clone-safe (don’t mutate params in `__init__`),
- avoid committing large data/models,
- include a quick note on how you validated changes.

---

## License

The code is [MIT](LICENSE). The data comes from the three studies above and is shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with credit to their authors.
