# Intelligent Crop Yield Prediction and Agricultural Risk Assessment (ANN Practical)

A complete, reproducible Machine Learning / Deep Learning solution built with **Python, NumPy, Pandas, Matplotlib, Seaborn, scikit-learn, and TensorFlow/Keras (MLPs/Dense networks only)** on `Agricultural_Intelligence_ANN.csv`.

---

## 1. Repository Structure

```text
Bandi_Ashok_Crop_Yield_ANN/
├── Agricultural_Intelligence_ANN.csv          # Source dataset (6,600 rows, 31 columns)
├── Crop_Yield_ANN_Practical.docx              # Practical specification
├── requirements.txt                           # Python dependencies
├── experiments_log.csv                        # Structured tracker (20 logged runs)
├── README.md                                  # Summary, findings, limitations & instructions
├── src/
│   ├── __init__.py
│   ├── utils.py                               # Fixed seed (42), paths, experiment logger
│   ├── preprocessing.py                       # Cleaning, farm overlap check, chronological split, pipeline
│   └── models.py                              # Reusable MLP builder, timer, metrics & diagnostic plots
├── notebooks/
│   ├── 01_eda_and_math.ipynb                  # Hours 1–2: EDA, cleaning, targets, NumPy math & backprop
│   ├── 02_models_and_experiments.ipynb        # Hours 3–5: Baselines, 3 core MLPs, 14 screening runs, ES & persistence
│   └── 03_scenarios_debug_and_inference.ipynb # Hour 6: Scenarios, 5 debugging proofs, reload & inference
└── artifacts/
    ├── preprocessor.joblib                    # Train-fitted ColumnTransformer (imputers, scaler, OHE)
    ├── crop_thresholds.csv                    # Train-only crop-specific percentile thresholds (q15, q25, q75)
    ├── model_metadata.json                    # Feature schema, tuned binary threshold, test metrics
    ├── regression_model.keras                 # Final EarlyStopping yield regression MLP
    ├── binary_risk_model.keras                # Final EarlyStopping low-yield risk MLP
    ├── multiclass_prod_model.keras            # Final EarlyStopping productivity class MLP
    └── figures/                               # Saved diagnostic PNG figures from Hours 1–6
```

---

## 2. Key EDA & Data Preparation Findings (Hour 1)

- **Deduplication Before Splitting:** Removed **100 exact duplicate rows** (`6,600 -> 6,500` unique `Record_ID`s).
- **Category Normalization:** Stripped whitespace and normalized casing across `Region`, `Crop_Type`, `Season`, `Soil_Type`, `Irrigation_Type`, and `Farming_Practice` (e.g., `' dryland '` -> `'Dryland'`, `' maize '` -> `'Maize'`).
- **Domain-Bounded Cleaning (Zero Leakage):** Replaced **72 physically impossible values** (`12` each of `Soil_pH=15.0`, `Rainfall_mm=-50.0`, `Avg_Temperature_C=75.0`, `Humidity_pct=140.0`, `Soil_Moisture_pct=-10.0`, `Fertiliser_kg_ha=1800.0`) with `NaN`, normalized `-0.0` in `Dry_Spell_Days`, and retained plausible extremes (`Rainfall_mm=1400.0`, `Farm_Area_ha=44.047`). Median/mode imputation and numeric scaling were fitted **strictly on Train**.
- **Feature Exclusions:** Excluded `Record_ID`, `Farm_ID`, `Year` (chronological split key; yield is stationary across 2020–2025 and validation/test years are out-of-range), `Yield_t_ha`, `low_yield_risk`, and `productivity_class` from `X`, leaving **27 raw predictors** (**44** encoded features after one-hot encoding). Retained `Random_Sensor_Value` (`r = 0.0016` with yield) as realistic sensor noise.
- **Repeated `Farm_ID` Investigation:** Across 1,295 unique farms, **96.22%** of validation farms (`712/740`) and **95.09%** of test farms (`717/754`) also appear in Train, with `2,099` extra same-farm same-year plot/season records.
- **Chronological Splits & Train-Only Crop Targets:**
  - **Train (`2020–2023`):** `4,344` rows (`15.03%` low-yield risk; class counts `{0: 1087, 1: 2169, 2: 1088}`)
  - **Validation (`2024`):** `1,084` rows (`15.31%` low-yield risk; class counts `{0: 287, 1: 519, 2: 278}`)
  - **Test (`2025`):** `1,072` rows (`17.16%` low-yield risk; class counts `{0: 300, 1: 496, 2: 276}`)
- **Non-Linear Relationships:** `Previous_Yield_t_ha` (`r = 0.604`) and `Heat_Stress_Days` (`r = -0.217`) exhibit strong monotonic trends, while `Soil_pH` (peak ~6.2–7.1) and `Fertiliser_kg_ha` (peak ~120–180 kg/ha) show clear **inverted-U** curves that linear models cannot capture.

---

## 3. Model Performance Summary (Hours 3–5)

| Task | Model Configuration | Validation (`2024`) | Held-Out Test (`2025`) |
|---|---|---|---|
| **Yield Regression** | `LinearRegression` (Baseline) | RMSE `0.9113`, MAE `0.7258`, R² `0.6834` | RMSE `0.8995`, MAE `0.7209`, R² `0.6828` |
| **Yield Regression** | Core Baseline ANN (`32-16`, `he_normal`, 30 ep) | RMSE `0.8038`, MAE `0.6475`, R² `0.7537` | RMSE `0.7685`, MAE `0.6088`, R² `0.7684` |
| **Yield Regression** | **Final Tuned ANN** (`32-16`, `glorot_uniform`, `L2=1e-3`, `bs=32`, ES ep 40) | **RMSE `0.7414`, MAE `0.5963`, R² `0.7904`** | **RMSE `0.7326`, MAE `0.5776`, R² `0.7896`** |
| **Low-Yield Risk** | Core Baseline ANN (`32-16`, thr=`0.50` / tuned `0.16`) | F1 `0.4718` (`0.50`) -> `0.5379` (`0.16`), PR-AUC `0.5109` | F1 `0.5373` (`0.16`), PR-AUC `0.5767` |
| **Low-Yield Risk** | **Final Tuned ANN** (`32-16`, `L2=1e-3`, `bs=64`, ES ep 22, Val thr=`0.22`) | **F1 `0.5526`, Precision `0.4650`, Recall `0.6807`, PR-AUC `0.5103`** | **F1 `0.5467`, Precision `0.4624`, Recall `0.6685`, PR-AUC `0.5915`** |
| **Productivity Class** | Core Baseline ANN (`32-16`, `he_normal`, 30 ep) | Macro F1 `0.6411`, Acc `0.6467` | Macro F1 `0.6481`, Acc `0.6511` |
| **Productivity Class** | **Final Tuned ANN** (`32-16`, `glorot_uniform`, `L2=1e-3`, `bs=64`, ES ep 30) | **Macro F1 `0.6526`, Acc `0.6596`** | **Macro F1 `0.6682`, Acc `0.6698`** |

- **Class Imbalance Insight:** On `15.3%` validation risk prevalence, default thresholding (`0.50`) yields `86.2%` accuracy with only `0.404` recall (`0.472` F1). Tuning the threshold on Validation (`0.22` on final model) lifts Test Recall to `66.85%` and PR-AUC to `0.5915` (vs. `0.172` no-skill baseline). Unweighted training + threshold tuning outperformed `balanced` class weighting on validation PR-AUC (`0.5109` vs. `0.4860`).

---

## 4. Controlled Screening & Diagnostic Highlights (Hour 5)

All 14 controlled regression screening runs (`15` epochs, `seed=42`) and final `EarlyStopping` runs are recorded in [experiments_log.csv](experiments_log.csv):
- **Underfitting:** `8`-unit network (`Val RMSE = 0.9519`, worse than `LinearRegression`), `SGD lr=0.001` (`Val RMSE = 1.1605`), and `Dropout(0.2)` on compact `32-16` layers (`Val RMSE = 0.9699`).
- **Emerging Overfitting:** `64-32-16` drops train MSE rapidly (`0.4610`) while validation MSE lags (`0.7207`), widening the train–val gap compared to `32-16` (`0.6572` vs. `0.7488`).
- **Vanishing Gradients:** `sigmoid` lags `ReLU` (`Val RMSE = 0.9998–1.0176` vs. `0.8260–0.8653`). On a targeted 5-hidden-layer check, Layer 1 kernel gradient L2 norm under `sigmoid` collapsed to `0.007036` vs. `9.770004` at output (~**1,388× attenuation**), whereas `ReLU` maintained `1.112481`.
- **Dying ReLU / Symmetry Failure:** `zeros` initialization locked `100.0%` of `hidden_1` activations at `0.0` (`Val RMSE = 2.6908`, `R² = -1.7604`).
- **Feature Scaling:** Unscaled features diverged severely (`Val RMSE = 3.7624`, `R² = -4.3969`) due to scale mismatch (`Rainfall_mm` up to `1400` vs. `Organic_Matter_pct` `0.5–5.0`).

---

## 5. Scenario Insights & Debugging Fixes (Hour 6)

Testing ceteris-paribus perturbations around 2025 Coastal Maize record `R03054` (`observed yield = 4.549 t/ha`, `Maize q15=3.124, q25=3.655, q75=5.474`):
- **Baseline:** `4.920 t/ha`, `Risk_Prob = 0.006` (`Risk_Flag = 0`), `Moderate (1)` (`P(Mod)=0.780`).
- **Heat Stress (`41.0°C`, `28` days):** Yield plunges to `2.861 t/ha` (`<= q15`), Multiclass switches to `Low (0)` (`P(Low)=0.695`), while Binary Risk rises 17× to `0.102` yet stays under `0.22` (`Risk_Flag=0`)—a clear **cross-model discrepancy** caused by independent training objectives and high `Previous_Yield_t_ha = 7.281`.
- **Drought (`Rainfall=120`, `Irrigation=30`, `DrySpell=25`):** Regression drops to `4.616 t/ha` and Risk rises to `0.016`, whereas Multiclass `P(High)` jumps to `0.488` due to holding `Soil_Moisture_pct = 38.94%` fixed (an out-of-distribution feature combination).
- **Pest Outbreak (`Pest_Severity=9`):** Yield drops to `4.103 t/ha`, `P(Low)` nearly triples (`0.170`), Risk rises to `0.029`.
- **Fertiliser Sensitivity (`30 -> 150 -> 280 kg/ha`):** Reproduces the inverted-U (`4.533 -> 4.914 -> 4.819 t/ha`).
- **Disclaimer:** These scenarios demonstrate **simulated statistical associations on synthetic data**, not causal evidence or agronomic advice.

All **5 debugging challenges** (`Dense(1, softmax)` constant `1.0` output; `sigmoid + categorical_crossentropy` degeneracy; softmax `>= 0.5` leaving `2.89%` of test samples unassigned vs. `argmax`; full-dataset `StandardScaler` leakage; `Yield_t_ha` target leakage inflating Val Acc to `92.9%`) are documented and executed live in `03_scenarios_debug_and_inference.ipynb`.

---

## 6. Limitations & Scope Notes

- **Repeated Farm Entities Across Years:** `95–96%` of validation/test farms also appear in 2020–2023 training data; performance reflects temporal generalization across known farms rather than unseen geographic regions.
- **Unconstrained Independent Models:** Separate regression, binary, and multiclass MLPs can disagree near crop threshold boundaries or under unnatural single-variable perturbations.
- **Target Floor & Sensor Noise:** `Yield_t_ha` is clamped at `0.1 t/ha` (`133` records), introducing minor residual truncation at low yield, and `Random_Sensor_Value` remains in `X` as uninformative Gaussian noise.
- **Optional Extensions Deferred:** Group-split unseen-farm cross-validation, batch normalisation, gradient clipping, and explicit sensor-noise ablation were left out as optional extensions outside the core 6-hour scope.

---

## 7. Step-by-Step Execution Instructions

```bash
# 1. Install dependencies (Python 3.10–3.13)
pip install -r requirements.txt

# 2. Execute notebooks sequentially from project root
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_and_math.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks/02_models_and_experiments.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_scenarios_debug_and_inference.ipynb
```

Or launch Jupyter (`jupyter lab` / `jupyter notebook`) and run `01_eda_and_math.ipynb` -> `02_models_and_experiments.ipynb` -> `03_scenarios_debug_and_inference.ipynb` in order.
