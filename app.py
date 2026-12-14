import joblib
import numpy as np
import pandas as pd
import streamlit as st
from collections import Counter

st.set_page_config(
    page_title="Sistem Clustering & Rekomendasi Produk Skincare",
    page_icon="🧴",
    layout="wide"
)

@st.cache_resource
def load_assets():
    art = joblib.load("model_skincare_clustering.joblib")
    df = pd.read_csv("data_produk_cluster.csv")
    return art, df

art, df = load_assets()

# Deteksi otomatis nama kolom klaster di CSV
cluster_col = next(
    (c for c in df.columns if "cluster" in c.lower() or "label" in c.lower()),
    df.columns[-1]
)

tfidf = art["tfidf"]
scaler = art["scaler"]
weight = art.get("weight", art.get("num_weight", art.get("bobot", 0.1)))
model = art["model"]
num_cols = art.get("num_cols", ["price_clean", "jumlah_bahan"])

n_klaster = art.get("n_clusters", df[cluster_col].nunique())
nama_model = art.get("best_model_name", "K-Means")

st.title("🧴 Sistem Clustering & Rekomendasi Produk Skincare")
st.markdown(
    f"Model aktif: **{nama_model}** dengan "
    f"**k = {n_klaster} klaster** "
    f"(Bobot fitur numerik = `{weight}`)"
)

tab1, tab2, tab3 = st.tabs([
    "🔍 Prediksi Klaster Produk Baru",
    "📊 Eksplorasi Profil Klaster",
    "📈 Performa & Info Model"
])

# ================= TAB 1 =================
with tab1:
    st.subheader("Cek Klaster Berdasarkan Komposisi Bahan & Harga")
    col1, col2 = st.columns([2, 1])

    with col1:
        bahan_input = st.text_area(
            "Masukkan daftar bahan (pisahkan dengan koma):",
            value="aqua, glycerin, phenoxyethanol, sodium hyaluronate, parfum",
            height=110
        )
    with col2:
        harga_input = st.number_input(
            "Perkiraan Harga Produk (£ GBP):",
            min_value=0.0,
            max_value=1000.0,
            value=20.00,
            step=1.0
        )

    if st.button("Prediksi Klaster", type="primary"):
        if not bahan_input.strip():
            st.warning("Silakan masukkan daftar bahan terlebih dahulu.")
        else:
            daftar_bahan = [b.strip().lower() for b in bahan_input.split(",") if b.strip()]
            teks = " ".join(daftar_bahan)
            X_t = tfidf.transform([teks]).toarray()

            num_vals = []
            for col in num_cols:
                if col == "price_clean":
                    num_vals.append(harga_input)
                elif col == "jumlah_bahan":
                    num_vals.append(len(daftar_bahan))
                else:
                    num_vals.append(float(df[col].median()) if col in df.columns else 0.0)

            X_n = scaler.transform([num_vals]) * weight
            X_new = np.hstack([X_t, X_n])

            pred_cluster = int(model.predict(X_new)[0])
            anggota = df[df[cluster_col] == pred_cluster]

            st.success(f"Produk ini masuk ke **Klaster {pred_cluster}** (mirip dengan **{len(anggota)} produk** lainnya).")
            st.markdown("#### Rekomendasi Produk Serupa:")
            cols_tampil = [c for c in ["product_name", "product_type", "price_clean", "jumlah_bahan"] if c in df.columns]
            st.dataframe(anggota[cols_tampil].head(5), use_container_width=True)

# ================= TAB 2 =================
with tab2:
    st.subheader("Jelajahi Anggota & Karakteristik Setiap Klaster")
    daftar_klaster = sorted(df[cluster_col].unique())
    pilih_k = st.selectbox("Pilih ID Klaster:", daftar_klaster)
    sub = df[df[cluster_col] == pilih_k]

    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah Produk", len(sub))
    c2.metric("Rata-rata Harga", f"£{sub['price_clean'].mean():.2f}" if "price_clean" in sub.columns else "-")
    c3.metric("Kategori Terbanyak", sub["product_type"].mode()[0] if "product_type" in sub.columns and not sub.empty else "-")

    if "clean_ingreds" in sub.columns:
        semua_bahan = [
            b.strip()
            for row in sub["clean_ingreds"].dropna()
            for b in str(row).split(",")
            if b.strip()
        ]
        top_bahan = Counter(semua_bahan).most_common(8)
        teks_bahan = ", ".join([f"{b} ({n})" for b, n in top_bahan])
        st.info(f"**8 Bahan Paling Dominan:** {teks_bahan}")

    cols_tampil = [c for c in ["product_name", "product_type", "price_clean", "jumlah_bahan"] if c in df.columns]
    st.dataframe(sub[cols_tampil], use_container_width=True)

# ================= TAB 3 =================
with tab3:
    st.subheader("Hasil Evaluasi Model pada Data Uji")
    st.markdown("Data Latih: **900** produk | Data Uji: **226** produk")
    metrics_dict = art.get("metrics", {})
    if metrics_dict:
        st.json(metrics_dict)
    else:
        st.json({k: str(v) for k, v in art.items() if k not in ["tfidf", "scaler", "model"]})
