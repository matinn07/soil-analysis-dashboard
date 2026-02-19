import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib
import matplotlib.pyplot as plt
from src.model import FusionModel
from src.config import SEQUENCE_LENGTH, DEVICE

# ==================== Page Config ====================
st.set_page_config(page_title="Soil Analysis Dashboard", layout="wide")
st.title("🌱 Soil Analysis Dashboard")
st.markdown("Predict **soil moisture at 20 cm** (multi‑modal) or **Total Organic Carbon** (hyperspectral CNN).")

# ==================== Multi‑modal Model Definitions ====================
soil_cols = ['SM_0_5cm', 'ST_0_5cm', 'SM_5cm', 'ST_5cm', 'ST_20cm',
             'SM_50cm', 'ST_50cm', 'SM_100cm', 'ST_100cm', 'SM_150cm', 'ST_150cm']
meteo_cols = ['Air_Temp', 'Precip_Total', 'Wind_Speed', 'Rel_Humidity',
              'Precip_24h_sum', 'Air_Temp_24h_mean', 'Wind_Speed_24h_mean',
              'Rel_Humidity_24h_mean', 'day_of_year_sin', 'day_of_year_cos',
              'hour_sin', 'hour_cos', 'is_frozen', 'Wind_Dir_sin', 'Wind_Dir_cos']
target_col_mm = 'SM_20cm'

MM_MODEL_PATH = "models/best_model.pth"
MM_SCALER_SOIL = "models/scaler_soil.pkl"
MM_SCALER_METEO = "models/scaler_meteo.pkl"
MM_SCALER_Y = "models/scaler_y_soil.pkl"

# ==================== CNN Model Definitions ====================
class SpectralCNNWithAttention(nn.Module):
    """1D CNN with self-attention for spectral data"""
    def __init__(self, input_length=2041, num_filters=[64, 128], kernel_size=5, num_heads=4, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(1, num_filters[0], kernel_size=kernel_size, padding=kernel_size//2)
        self.bn1 = nn.BatchNorm1d(num_filters[0])
        self.pool1 = nn.MaxPool1d(2)

        self.conv2 = nn.Conv1d(num_filters[0], num_filters[1], kernel_size=kernel_size, padding=kernel_size//2)
        self.bn2 = nn.BatchNorm1d(num_filters[1])
        self.pool2 = nn.MaxPool1d(2)

        self.attention = nn.MultiheadAttention(embed_dim=num_filters[1], num_heads=num_heads, batch_first=True, dropout=dropout)

        self.fc1 = nn.Linear(num_filters[1], 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)

        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.layer_norm = nn.LayerNorm(num_filters[1])

    def forward(self, x):
        # x: (batch, input_length)
        x = x.unsqueeze(1)                     # (batch, 1, input_length)
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu(self.bn2(self.conv2(x))))  # (batch, num_filters[1], seq_len)
        x = x.transpose(1, 2)                   # (batch, seq_len, num_filters[1])
        x, _ = self.attention(x, x, x)
        x = self.layer_norm(x)
        x = x.mean(dim=1)                        # (batch, num_filters[1])
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.dropout(self.relu(self.fc2(x)))
        x = self.fc3(x)
        return x.squeeze()

CNN_MODEL_PATH = "models/cnn/soilwise_cnn.pth"
CNN_SCALER_X = "models/cnn/scaler_X.pkl"
CNN_SCALER_Y = "models/cnn/scaler_y.pkl"
EXPECTED_BANDS = 2041
WAVELENGTH_START = 405
WAVELENGTH_END = 2445
SAMPLE_DATA_PATH = "data/D3.2_20240117_ProbeField_Preprocessed_Spectra_DT_EPO_V1.csv"

# ==================== Load Models (cached) ====================
@st.cache_resource
def load_multimodal():
    model = FusionModel(input_dim1=len(soil_cols), input_dim2=len(meteo_cols))
    model.load_state_dict(torch.load(MM_MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    scaler_soil = joblib.load(MM_SCALER_SOIL)
    scaler_meteo = joblib.load(MM_SCALER_METEO)
    scaler_y = joblib.load(MM_SCALER_Y)
    return model, scaler_soil, scaler_meteo, scaler_y

@st.cache_resource
def load_cnn():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SpectralCNNWithAttention(input_length=EXPECTED_BANDS)
    model.load_state_dict(torch.load(CNN_MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    scaler_X = joblib.load(CNN_SCALER_X)
    scaler_y = joblib.load(CNN_SCALER_Y)
    return model, scaler_X, scaler_y, device

# ==================== Sidebar ====================
st.sidebar.header("Navigation")
app_mode = st.sidebar.radio("Choose model", ["Soil Moisture (Multi‑modal)", "Soil Organic Carbon (CNN)"])

# ==================== Multi‑modal Tab ====================
if app_mode == "Soil Moisture (Multi‑modal)":
    st.header("🌧️ Soil Moisture Predictor (Multi‑modal GRU + Attention)")
    st.markdown("Predict soil moisture at **20 cm depth** for the next hour using sensor data.")

    try:
        mm_model, mm_scaler_soil, mm_scaler_meteo, mm_scaler_y = load_multimodal()
        st.sidebar.success("✅ Multi‑modal model loaded")
    except Exception as e:
        st.sidebar.error(f"Error loading multi‑modal model: {e}")
        st.stop()

    global_y_min = mm_scaler_y.mean_[0] - 3 * mm_scaler_y.scale_[0]
    global_y_max = mm_scaler_y.mean_[0] + 3 * mm_scaler_y.scale_[0]

    st.sidebar.header("Input Data (Multi‑modal)")
    option = st.sidebar.radio("Choose input method:", ("Upload CSV", "Use sample data"))
    use_global_y = st.sidebar.checkbox("Use global y‑axis range", value=True)

    def predict_mm(df):
        if len(df) < SEQUENCE_LENGTH:
            st.error(f"Need at least {SEQUENCE_LENGTH} rows.")
            return None, None, False
        df_seq = df.iloc[-SEQUENCE_LENGTH:].copy()
        missing_soil = [c for c in soil_cols if c not in df_seq.columns]
        missing_meteo = [c for c in meteo_cols if c not in df_seq.columns]
        if missing_soil or missing_meteo:
            st.error(f"Missing columns. Soil: {missing_soil}, Meteo: {missing_meteo}")
            return None, None, False
        has_target = target_col_mm in df_seq.columns
        X_soil = mm_scaler_soil.transform(df_seq[soil_cols].values)
        X_meteo = mm_scaler_meteo.transform(df_seq[meteo_cols].values)
        x1 = torch.FloatTensor(X_soil).unsqueeze(0).to(DEVICE)
        x2 = torch.FloatTensor(X_meteo).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            pred_scaled, _ = mm_model(x1, x2)
        pred = mm_scaler_y.inverse_transform(pred_scaled.cpu().numpy().reshape(-1, 1))[0, 0]
        return pred, df_seq, has_target

    def plot_mm(df_seq, pred, has_target):
        fig, ax = plt.subplots(figsize=(10, 4))
        if 'Timestamp' in df_seq.columns:
            time_index = pd.to_datetime(df_seq['Timestamp'])
            next_time = time_index.iloc[-1] + pd.Timedelta(hours=1)
            all_times = list(time_index) + [next_time]
            ax.set_xlim([min(all_times), max(all_times)])
        else:
            time_index = np.arange(len(df_seq))
            next_time = len(df_seq)
            ax.set_xlim([0, next_time + 0.5])
        if has_target:
            ax.plot(time_index, df_seq[target_col_mm], 'o-', label='Actual (past)')
        if use_global_y:
            ax.set_ylim([global_y_min, global_y_max])
        else:
            y_values = df_seq[target_col_mm].tolist() if has_target else []
            y_values.append(pred)
            y_min, y_max = min(y_values), max(y_values)
            padding = (y_max - y_min) * 0.1 or 0.1
            ax.set_ylim([y_min - padding, y_max + padding])
        ax.scatter([next_time], [pred], color='red', s=100, label='Predicted (next)')
        ax.set_ylabel('Soil Moisture (m³/m³)')
        ax.set_title(f'{target_col_mm}: Past {SEQUENCE_LENGTH} steps + Prediction')
        ax.legend()
        st.pyplot(fig)

    if option == "Upload CSV":
        uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"], key="mm_upload")
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            if 'Timestamp' in df.columns:
                df['Timestamp'] = pd.to_datetime(df['Timestamp'])
            st.subheader("Uploaded Data Preview")
            st.dataframe(df.head())
            if st.sidebar.button("Predict", key="mm_predict"):
                pred, df_seq, has_target = predict_mm(df)
                if pred is not None:
                    st.success(f"### Predicted soil moisture at 20 cm: **{pred:.4f} m³/m³**")
                    plot_mm(df_seq, pred, has_target)
    else:  # sample data
        try:
            df_full = pd.read_csv("data/final_sk4.csv", parse_dates=['Timestamp'])
            max_start = len(df_full) - SEQUENCE_LENGTH
            start = np.random.randint(0, max_start)
            sample_df = df_full.iloc[start:start+SEQUENCE_LENGTH].copy()
            st.subheader("Sample Input Data")
            st.dataframe(sample_df)
            if st.sidebar.button("Run Prediction on Sample", key="mm_sample"):
                pred, df_seq, has_target = predict_mm(sample_df)
                if pred is not None:
                    st.success(f"### Predicted soil moisture at 20 cm: **{pred:.4f} m³/m³**")
                    plot_mm(df_seq, pred, has_target)
        except FileNotFoundError:
            st.error("Sample data file not found.")

# ==================== CNN Tab ====================
else:
    st.header("🌿 Soil Organic Carbon Predictor (CNN)")
    st.markdown("Upload a soil spectrum (reflectance values from 405 nm to 2445 nm) to estimate **Total Organic Carbon (TOC)**.")

    try:
        cnn_model, cnn_scaler_X, cnn_scaler_y, cnn_device = load_cnn()
        st.sidebar.success("✅ CNN model loaded")
    except Exception as e:
        st.sidebar.error(f"Error loading CNN model: {e}")
        st.stop()

    st.sidebar.header("Input Data (CNN)")
    uploaded_file = st.sidebar.file_uploader("Upload CSV with one row", type=["csv"], key="cnn_upload")
    use_sample = st.sidebar.checkbox("Use sample spectrum from dataset")

    def predict_cnn(spectrum):
        if spectrum.ndim == 1:
            spectrum = spectrum.reshape(1, -1)
        spectrum_scaled = cnn_scaler_X.transform(spectrum)
        tensor = torch.tensor(spectrum_scaled, dtype=torch.float32).to(cnn_device)
        with torch.no_grad():
            pred_scaled = cnn_model(tensor).cpu().numpy()
        pred = cnn_scaler_y.inverse_transform(pred_scaled.reshape(-1, 1))[0, 0]
        return pred

    if use_sample:
        try:
            sample_df = pd.read_csv(SAMPLE_DATA_PATH, sep=';', decimal=',', nrows=1)
            spectral_cols = [c for c in sample_df.columns if c.isdigit() and WAVELENGTH_START <= int(c) <= WAVELENGTH_END]
            if len(spectral_cols) != EXPECTED_BANDS:
                st.warning(f"Sample has {len(spectral_cols)} bands, expected {EXPECTED_BANDS}. Using random.")
                sample_spectrum = np.random.randn(EXPECTED_BANDS).astype(np.float32)
                actual_toc = None
            else:
                sample_spectrum = sample_df[spectral_cols].values.astype(np.float32).flatten()
                actual_toc = sample_df['TOC'].values[0]
                st.subheader("Sample Spectrum")
                st.write(f"Actual TOC: **{actual_toc:.3f}** %")
        except Exception as e:
            st.warning(f"Could not load sample: {e}. Using random spectrum.")
            sample_spectrum = np.random.randn(EXPECTED_BANDS).astype(np.float32)
            actual_toc = None

        if st.sidebar.button("Predict on Sample", key="cnn_sample"):
            pred = predict_cnn(sample_spectrum)
            st.success(f"### Predicted TOC: **{pred:.3f}** %")
            if actual_toc is not None:
                st.info(f"Actual: {actual_toc:.3f} % | Difference: {pred - actual_toc:.3f}")
            # Plot spectrum
            fig, ax = plt.subplots(figsize=(10, 4))
            wavelengths = np.arange(WAVELENGTH_START, WAVELENGTH_END+1)
            ax.plot(wavelengths, sample_spectrum, linewidth=1)
            ax.set_xlabel('Wavelength (nm)')
            ax.set_ylabel('Reflectance (scaled)')
            ax.set_title('Input Spectrum')
            st.pyplot(fig)

    elif uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file, header=None)
            if df.shape[0] != 1:
                st.error("File must contain exactly one row.")
            elif df.shape[1] != EXPECTED_BANDS:
                st.error(f"Expected {EXPECTED_BANDS} columns, got {df.shape[1]}.")
            else:
                spectrum = df.values.astype(np.float32).flatten()
                st.subheader("Uploaded Spectrum Preview")
                st.write("First 10 values:", spectrum[:10])
                if st.sidebar.button("Predict", key="cnn_predict"):
                    pred = predict_cnn(spectrum)
                    st.success(f"### Predicted TOC: **{pred:.3f}** %")
                    fig, ax = plt.subplots(figsize=(10, 4))
                    wavelengths = np.arange(WAVELENGTH_START, WAVELENGTH_END+1)
                    ax.plot(wavelengths, spectrum, linewidth=1)
                    ax.set_xlabel('Wavelength (nm)')
                    ax.set_ylabel('Reflectance (scaled)')
                    ax.set_title('Uploaded Spectrum')
                    st.pyplot(fig)
        except Exception as e:
            st.error(f"Error reading file: {e}")   # <-- missing except added
    else:
        st.info("👈 Upload a CSV file with one row of spectral data, or use the sample spectrum.")

st.markdown("---")
st.markdown("""
### 📋 Instructions
- **Soil Moisture (Multi‑modal)**: Upload a CSV with at least 24 rows of sensor data. Required columns are listed in the app.
- **Soil Organic Carbon (CNN)**: Upload a CSV with a single row containing exactly 2041 reflectance values (wavelengths 405–2445 nm). No header.
""")