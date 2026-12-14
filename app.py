import streamlit as st
import pandas as pd
import numpy as np
import joblib
from collections import Counter

st.set_page_config(page_title="Skincare Product Clustering", page_icon="🧴", layout="wide")

@st.cache_resource
def load_artifacts():
    artefak = joblib.load("model_skincare_clustering.joblib")
    df_produk = pd.read_csv("data_produk_cluster.csv")
    return artefak, df_produk

artefak, df = load_artifacts()
tfidf = artefak["tfidf"]
scaler = artefak["scaler"]
bobot = artefak["bobot"]
model = artefak["model"]
num_cols = artefak.get("num_cols", ["price_log", "jumlah_bahan"])
metrik = artefak.get("metrik", {})

st.title("🧴 Sistem Clustering & Rekomendasi Produk Skincare")
st.markdown(
    f"Model aktif: **{artefak['algo']}** dengan **k = {artefak['k']} klaster** "
    f"(Bobot fitur numerik = `{bobot}`)"
)

tab1, tab2, tab3 = st.tabs([
    "🔍 Prediksi Klaster Produk Baru",
    "📊 Eksplorasi Profil Klaster",
    "📈 Performa & Info Model"
])

with tab1:
    st.subheader("Cek Klaster Berdasarkan Komposisi Bahan & Harga")
    col1, col2 = st.columns([2, 1])

    with col1:
        ingreds_input = st.text_area(
            "Masukkan daftar bahan (pisahkan dengan koma):",
            value="aqua, glycerin, phenoxyethanol, sodium hyaluronate, parfum",
            height=120
        )
    with col2:
        harga_input = st.number_input(
            "Perkiraan Harga Produk (£ GBP):",
            min_value=0.5, max_value=500.0, value=20.0, step=0.5
        )

    if st.button("Prediksi Klaster", type="primary"):
        daftar_bahan = [b.strip().lower() for b in ingreds_input.split(",") if b.strip()]
        if not daftar_bahan:
            st.warning("Harap masukkan minimal 1 nama bahan.")
        else:
            teks = "|".join(daftar_bahan)
            A_new = tfidf.transform([teks]).toarray()
            num_df = pd.DataFrame({
                "price_log": [np.log1p(harga_input)],
                "jumlah_bahan": [len(daftar_bahan)]
            })
            X_new = np.hstack([A_new, scaler.transform(num_df[num_cols]) * bobot])
            cluster_pred = int(model.predict(X_new)[0])

            st.success(f"Produk ini masuk ke **Klaster {cluster_pred}**!")

            sub = df[df["Cluster"] == cluster_pred]
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Produk Serupa", f"{len(sub)} produk")
            c2.metric("Rata-rata Harga Klaster", f"£{sub['price_clean'].mean():.2f}")
            c3.metric("Rata-rata Jumlah Bahan", f"{sub['jumlah_bahan'].mean():.1f} bahan")

            st.markdown("**Contoh Produk Serupa di Klaster Ini:**")
            st.dataframe(
                sub[["product_name", "product_type", "price_clean", "jumlah_bahan"]].head(10),
                use_container_width=True
            )

with tab2:
    st.subheader("Jelajahi Anggota & Karakteristik Setiap Klaster")
    pilih_klaster = st.selectbox(
        "Pilih ID Klaster:",
        sorted(df["Cluster"].unique())
    )
    sub_k = df[df["Cluster"] == pilih_klaster]

    m1, m2, m3 = st.columns(3)
    m1.metric("Jumlah Produk", len(sub_k))
    m2.metric("Rata-rata Harga", f"£{sub_k['price_clean'].mean():.2f}")
    m3.metric("Kategori Terbanyak", sub_k["product_type"].mode()[0])

    bahan_counter = Counter(
        b for t in sub_k["ingreds_text"].fillna("") for b in set(t.split("|")) if b
    )
    top_bahan = ", ".join([f"{b} ({cnt})" for b, cnt in bahan_counter.most_common(8)])
    st.info(f"**8 Bahan Paling Dominan:** {top_bahan}")

    st.dataframe(
        sub_k[["product_name", "product_type", "price_clean", "jumlah_bahan"]],
        use_container_width=True
    )

with tab3:
    st.subheader("Hasil Evaluasi Model pada Data Uji")
    if "n_train" in artefak and "n_test" in artefak:
        st.write(f"Data Latih: **{artefak['n_train']}** produk | Data Uji: **{artefak['n_test']}** produk")
    st.json(metrik if metrik else {"k": artefak["k"], "algo": artefak["algo"], "bobot": bobot})