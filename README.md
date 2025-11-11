# Heart Disease Prediction – Explainable Deep Learning

This project trains a TensorFlow/Keras DNN to predict heart disease on the UCI Heart Disease dataset and integrates SHAP and LIME for local/global explanations. It includes a Streamlit web demo.

## Folder Structure
- `data/heart.csv` – dataset (CSV)
- `models/` – saved model and preprocessing artifacts
- `outputs/` – evaluation results, plots, and explainability exports
- `app/streamlit_app.py` – interactive demo app
- `main.py` – CLI entrypoint
- `project_utils.py` – preprocessing, model, training, and explainability utilities

## Setup
```bash
pip install -r requirements.txt
```

## Commands
- Train and evaluate, save artifacts and plots:
```bash
python main.py train --csv data/heart.csv --epochs 100 --batch_size 32
```
- Generate SHAP summary and force plot HTML:
```bash
python main.py shap --csv data/heart.csv --sample_size 200
```
- Generate a LIME HTML explanation:
```bash
python main.py lime --csv data/heart.csv
```
- Run the Streamlit demo app:
```bash
python main.py run_streamlit
```

## Artifacts Saved
- `models/heart_dnn.keras` – trained model (best checkpoint)
- `models/preprocessor.joblib` – fitted ColumnTransformer (scaler + OHE)
- `models/feature_names.json` – preprocessed feature names
- `outputs/evaluation.txt` – accuracy, ROC-AUC, classification report, confusion matrix
- `outputs/training_curves.png` – training/validation loss & accuracy
- `outputs/confusion_matrix.png` – confusion matrix heatmap
- `outputs/shap_summary.png` – SHAP global summary plot
- `outputs/shap_force.html` – SHAP single-instance force plot (HTML)
- `outputs/lime_explanation.html` – LIME single-instance explanation (HTML)

## Notes
- EarlyStopping and ModelCheckpoint are enabled.
- Streamlit app supports manual input and CSV upload for batch predictions.
- For viva/demo, run train, shap, lime in order, then launch the app.

## Block Diagram
The following Mermaid diagram outlines the end-to-end flow. You can render it on platforms that support Mermaid, or open `docs/block_diagram.mmd`.

```mermaid
flowchart TD
    A[UCI Heart CSV (data/heart.csv)] --> B[Load with Pandas]
    B --> C[Preprocess (ColumnTransformer)
    - StandardScaler (numeric)
    - OneHotEncoder (categorical)]
    C --> D[Train/Test Split]
    D --> E[DNN (TensorFlow/Keras)
    - Dense layers
    - BatchNorm + Dropout
    - EarlyStopping + Checkpoint]
    D --> F[Baseline Models (sklearn)
    - Logistic Regression
    - Random Forest
    - SVC]
    E --> G[Metrics & Plots
    - Accuracy, ROC-AUC
    - Confusion Matrix
    - Training Curves]
    F --> G
    E --> H[Explainability]
    H --> H1[SHAP
    - Summary plot
    - Force plot (HTML)]
    H --> H2[LIME
    - HTML explanation
    - Top features JSON
    - Bar chart]
    E --> I[Artifacts (models/)
    - heart_dnn.keras
    - preprocessor.joblib
    - feature_names.json]
    I --> J[Streamlit App]
    G --> J
    H1 --> J
    H2 --> J
    J[Interactive UI
    - Manual input form
    - CSV upload
    - Risk + guidance
    - Model comparison]
```

