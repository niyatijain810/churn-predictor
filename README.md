<div align="center">
  <img src="./assets/hero/churn-hero.gif" alt="Customer Churn Predictor — Animated Inference Scan" width="100%" />

  <br />

  <img src="https://img.shields.io/badge/Python-3.x-00E5FF?style=for-the-badge&labelColor=0B0D14" alt="Python" />&nbsp;
  <img src="https://img.shields.io/badge/Streamlit-Web%20App-FF2A6D?style=for-the-badge&labelColor=0B0D14" alt="Streamlit" />&nbsp;
  <img src="https://img.shields.io/badge/scikit--learn-Random%20Forest-FCEE0A?style=for-the-badge&labelColor=0B0D14" alt="scikit-learn" />&nbsp;
  <img src="https://img.shields.io/badge/pandas-Data-7B2CFF?style=for-the-badge&labelColor=0B0D14" alt="pandas" />
</div>

<br />

<img src="./assets/animations/div-churn.gif" alt="Wave divider" width="100%" />

An interactive **Streamlit** application that predicts whether a travel/airline customer is likely to churn or stay using a pre-trained **Random Forest** classifier (`model.pkl`). Built as a B.Tech Gen AI coursework project.

---

## Inference Pipeline

<img src="./assets/diagrams/inference-flow.svg" alt="Streamlit inference pipeline" width="100%" />

---

## Input Features & Encoding

Exact features and encodings from `encode_inputs()` in [`app.py`](./app.py):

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
.venv\Scripts\Activate.ps1   # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

> **Dependency Note:** `requirements.txt` lists `scikit-plot`, `matplotlib`, and `seaborn` alongside `streamlit`, `pandas`, `numpy`, and `scikit-learn`. Only `streamlit`, `pandas`, `numpy` (and `scikit-learn` to unpickle `model.pkl`) are needed at runtime:
> ```bash
> pip install streamlit pandas numpy scikit-learn
> ```

---

## Repository Contents

```text
├── app.py              # Streamlit UI, encoding logic, and model inference
├── model.pkl           # Serialized Random Forest model (1.3 MB)
├── requirements.txt    # Python dependencies
├── assets/             # Cyberfunk hero GIF, wave divider, SVG diagram
└── README.md
```

## Limitations & Roadmap
- [ ] Add model training script/notebook and cite dataset source
- [ ] Record reproducible evaluation metrics (accuracy, precision/recall, ROC-AUC)
- [ ] Pin `scikit-learn` version and trim unused dependencies from `requirements.txt`
- [ ] Add a real screenshot of the running Streamlit app
- [ ] Add `.gitignore` and project `LICENSE` (currently unlicensed — all rights reserved by default)

<div align="center">
  <sub>Part of <a href="https://github.com/niyatijain810">@niyatijain810</a> — Cyberfunk Developer Identity</sub>
</div>
