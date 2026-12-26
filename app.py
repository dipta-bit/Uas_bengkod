import sklearn.compose._column_transformer as _ct

if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass
    _ct._RemainderColsList = _RemainderColsList
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja",
    page_icon="💼",
    layout="wide",
)

MODEL_PATH = "model_prediksi_pindah_kerja.joblib"


@st.cache_resource
def load_artifact(path: str):
    return joblib.load(path)


try:
    artifact = load_artifact(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"File `{MODEL_PATH}` tidak ditemukan. Jalankan dulu script training di VS Code "
        "agar file model tersimpan di folder yang sama dengan `app.py`."
    )
    st.stop()

model = artifact["model"]
model_name = artifact.get("model_name", "Best Model")
feature_columns = artifact.get("feature_columns", [])
metrics = artifact.get("metrics", {})

# Coba baca CSV referensi (opsional) untuk mengisi opsi dropdown & nilai default yang realistis
ref_df = None
for candidate_csv in ["UAS_DS_BENGKOD.csv", "data/UAS_DS_BENGKOD.csv"]:
    try:
        ref_df = pd.read_csv(candidate_csv)
        break
    except Exception:
        pass

st.title("💼 Prediksi Keinginan Pindah Kerja")
st.caption(f"Model aktif: **{model_name}**")

# Ringkasan metrik jika tersedia
if metrics:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{metrics.get('accuracy', 0):.4f}")
    c2.metric("Precision", f"{metrics.get('precision', 0):.4f}")
    c3.metric("Recall", f"{metrics.get('recall', 0):.4f}")
    c4.metric("F1-Score", f"{metrics.get('f1_score', 0):.4f}")

tab_single, tab_batch, tab_info = st.tabs(
    ["Prediksi Individual", "Prediksi Batch (CSV)", "Info Model & Fitur"]
)

with tab_single:
    st.subheader("Input Data Peserta")
    if not feature_columns:
        st.warning("Metadata `feature_columns` tidak ada di dalam file `.joblib`.")
    else:
        with st.form("single_prediction_form"):
            input_data = {}
            cols_ui = st.columns(3)

            for i, col in enumerate(feature_columns):
                container = cols_ui[i % 3]
                is_numeric = False
                options = None
                default_num = 0.0

                if ref_df is not None and col in ref_df.columns:
                    series = ref_df[col].dropna()
                    if pd.api.types.is_numeric_dtype(series):
                        is_numeric = True
                        default_num = float(series.median()) if not series.empty else 0.0
                    else:
                        uniq = sorted(series.astype(str).unique().tolist())
                        if 0 < len(uniq) <= 50:
                            options = uniq

                if is_numeric:
                    input_data[col] = container.number_input(
                        col, value=default_num, step=0.1
                    )
                elif options:
                    input_data[col] = container.selectbox(col, options=options)
                else:
                    input_data[col] = container.text_input(col, value="")

            submitted = st.form_submit_button("Prediksi Sekarang", type="primary")

        if submitted:
            X_input = pd.DataFrame([input_data])[feature_columns]

            # Konversi kolom yang seharusnya numerik jika CSV referensi tersedia
            if ref_df is not None:
                for col in feature_columns:
                    if col in ref_df.columns and pd.api.types.is_numeric_dtype(ref_df[col]):
                        X_input[col] = pd.to_numeric(X_input[col], errors="coerce")

            pred = int(model.predict(X_input)[0])
            proba = None
            if hasattr(model, "predict_proba"):
                proba = float(model.predict_proba(X_input)[0][1])

            st.divider()
            if pred == 1:
                st.warning("Hasil Prediksi: **Berpotensi Ingin Pindah Kerja (Kelas 1)**")
            else:
                st.success("Hasil Prediksi: **Cenderung Tidak Pindah Kerja (Kelas 0)**")

            if proba is not None:
                st.write(f"Probabilitas Kelas 1 (Ingin Pindah): **{proba:.2%}**")

with tab_batch:
    st.subheader("Upload File CSV untuk Prediksi Massal")
    uploaded_file = st.file_uploader("Pilih file CSV", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.write("Preview data (5 baris pertama):", batch_df.head())

        missing_cols = [c for c in feature_columns if c not in batch_df.columns]
        if missing_cols:
            st.error(f"Kolom berikut belum ada di CSV: {missing_cols}")
        else:
            X_batch = batch_df[feature_columns].copy()
            preds = model.predict(X_batch)

            hasil_df = batch_df.copy()
            hasil_df["prediksi_pindah_kerja"] = preds
            if hasattr(model, "predict_proba"):
                hasil_df["prob_pindah_kerja"] = model.predict_proba(X_batch)[:, 1]

            st.success(f"Berhasil memprediksi {len(hasil_df):,} baris.")
            st.dataframe(hasil_df.head(20), use_container_width=True)

            csv_bytes = hasil_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Hasil Prediksi (.csv)",
                data=csv_bytes,
                file_name="hasil_prediksi_pindah_kerja.csv",
                mime="text/csv",
            )

with tab_info:
    st.subheader("Metadata & Feature Importance")
    st.write(f"Jumlah fitur input: **{len(feature_columns)}**")
    if feature_columns:
        st.code(", ".join(feature_columns), language="text")

    if hasattr(model, "named_steps"):
        prep = model.named_steps.get("preprocessor")
        clf = model.named_steps.get("classifier")
        if prep is not None and clf is not None and hasattr(clf, "feature_importances_"):
            try:
                feat_names = prep.get_feature_names_out()
                clean_names = [
                    n.replace("num__", "").replace("cat__", "") for n in feat_names
                ]
                fi_df = (
                    pd.DataFrame(
                        {"Fitur": clean_names, "Importance": clf.feature_importances_}
                    )
                    .sort_values("Importance", ascending=False)
                    .head(15)
                    .set_index("Fitur")
                )
                st.bar_chart(fi_df)
            except Exception as e:
                st.info(f"Feature importance tidak dapat ditampilkan: {e}")