<div align="center">
  <img src="./assets/cover.svg" alt="Customer Churn Predictor Banner" width="100%" />

  <br />

  <img src="https://img.shields.io/badge/Python-3.x-7FA8F5?style=flat-square&labelColor=1B2430" alt="Python" />
  <img src="https://img.shields.io/badge/Streamlit-Web%20App-B7A1F0?style=flat-square&labelColor=1B2430" alt="Streamlit" />
  <img src="https://img.shields.io/badge/scikit--learn-Random%20Forest-7FA8F5?style=flat-square&labelColor=1B2430" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/pandas-Data%20Handling-9AA8B8?style=flat-square&labelColor=1B2430" alt="pandas" />
</div>

<br />

An interactive **Streamlit** application that predicts whether a travel/airline customer is likely to churn or stay using a pre-trained **Random Forest** classifier (`model.pkl`). Built as a B.Tech Gen AI coursework project.

---

## Problem & Approach

Customer retention teams need a fast way to estimate churn risk from basic engagement signals. This app wraps a pickled scikit-learn Random Forest model behind a clean two-column web form so users can adjust customer attributes, view the predicted class and probability, inspect the exact encoded input DataFrame, and see a brief retention recommendation.

```mermaid
flowchart LR
    U["Customer Inputs\n(6 features via Streamlit)"] --> E["Categorical Encoding\n(encode_inputs)"]
    E --> M["Random Forest Model\n(model.pkl)"]
    M --> O["Churn / Retention Label\n+ Class Probability"]
```

---

## Input Features & Encoding

Exact features and encodings expected by `encode_inputs()` in [`app.py`](./app.py):

| Feature Column | UI Control | Values / Encoding |
| --- | --- | --- |
| `Age` | Slider | `18` – `70` (default: `30`) |
| `FrequentFlyer` | Selectbox | `No` → `0`, `Yes` → `1` |
| `AnnualIncomeClass` | Selectbox | `High Income` → `0`, `Low Income` → `1`, `Middle Income` → `2` |
| `ServicesOpted` | Slider | `1` – `6` (default: `3`) |
| `AccountSyncedToSocialMedia` | Selectbox | `No` → `0`, `Yes` → `1` |
| `BookedHotelOrNot` | Selectbox | `No` → `0`, `Yes` → `1` |

---

## Quickstart

```bash
git clone https://github.com/niyatijain810/churn-predictor.git
cd churn-predictor

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL printed by Streamlit (typically `http://localhost:8501`).

> **Dependency Note:** `requirements.txt` currently includes `scikit-plot`, `matplotlib`, and `seaborn` alongside `streamlit`, `pandas`, `numpy`, and `scikit-learn`. Only `streamlit`, `pandas`, and `numpy` (plus `scikit-learn` to unpickle `model.pkl`) are required to run `app.py`. If `scikit-plot` fails on newer Python/SciPy environments, install the minimal runtime packages directly:
> ```bash
> pip install streamlit pandas numpy scikit-learn
> ```

---

## Repository Contents

```text
.
├── app.py              # Streamlit UI, encoding logic, and model inference
├── model.pkl           # Serialized Random Forest model (1.3 MB)
├── requirements.txt    # Python dependencies
├── assets/
│   └── cover.svg       # Project header banner
└── README.md
```

---

## Limitations & Roadmap

This repository currently contains the inference app and serialized model only — no training script, dataset citation, or benchmark metrics are committed.

- [ ] Add the model training script/notebook and document the dataset source
- [ ] Record reproducible evaluation metrics (accuracy, precision/recall, ROC-AUC, confusion matrix)
- [ ] Pin the exact `scikit-learn` version compatible with `model.pkl` and trim unused packages from `requirements.txt`
- [ ] Add a real screenshot of the running Streamlit app
- [ ] Add a `.gitignore` and project `LICENSE` file

---

## License

No license file is currently specified in this repository. All rights are reserved by default until a license is added.
