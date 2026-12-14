import joblib
import pandas as pd
import streamlit as st
import numpy as np
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Skincare AI Dashboard",
    page_icon="🧴",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS (LUXURY BEAUTY EDITORIAL THEME)
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.stApp {
    background: linear-gradient(180deg, #FFF7FA 0%, #FFFDFE 100%);
    color: #2B1720;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #FDF0F5 0%, #FCE4EC 100%);
    border-right: 1px solid #F8BBD0;
}

[data-testid="stSidebar"] h1, 
[data-testid="stSidebar"] h2, 
[data-testid="stSidebar"] h3 {
    color: #880E4F !important;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] li,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div {
    color: #3D1A2B !important;
}

/* Perjelas Kotak Input, Label & Selectbox agar Tidak Gelap/Samar */
label, .stTextArea label, .stNumberInput label, .stSelectbox label {
    color: #6B123B !important;
    font-weight: 700 !important;
    font-size: 14px !important;
}

.stTextArea textarea,
.stNumberInput input,
div[data-baseweb="input"],
div[data-baseweb="base-input"],
div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #2B1720 !important;
    -webkit-text-fill-color: #2B1720 !important;
    border: 1.5px solid #F48FB1 !important;
    border-radius: 12px !important;
}

.stNumberInput button {
    background-color: #FCE4EC !important;
    color: #880E4F !important;
    border: none !important;
}

/* Kotak Info Arsitektur Model di Sidebar */
div[data-testid="stAlert"] {
    background-color: #FCE4EC !important;
    border: 1px solid #F48FB1 !important;
    border-radius: 12px !important;
}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span,
div[data-testid="stAlert"] strong {
    color: #6B123B !important;
}

/* Hero Banner */
.hero {
    background: linear-gradient(125deg, #880E4F 0%, #C2185B 55%, #EC407A 100%);
    padding: 36px 40px;
    border-radius: 24px;
    color: white;
    margin-bottom: 26px;
    box-shadow: 0 12px 30px rgba(136, 14, 79, 0.18);
    position: relative;
    overflow: hidden;
}

.hero-badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.2);
    backdrop-filter: blur(6px);
    padding: 5px 14px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.5px;
    margin-bottom: 12px;
    text-transform: uppercase;
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 32px;
    font-weight: 800;
    margin: 0 0 8px 0;
    letter-spacing: -0.5px;
}

.hero p {
    color: #FCE4EC;
    font-size: 15px;
    margin: 0 0 18px 0;
    max-width: 720px;
    line-height: 1.5;
}

.hero-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
}

.hero-pill {
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.3);
    padding: 6px 14px;
    border-radius: 12px;
    font-size: 13px;
    font-weight: 600;
    color: #FFFFFF;
}

/* Section Title */
.section-title {
    color: #880E4F;
    font-size: 22px;
    font-weight: 800;
    margin: 4px 0 4px 0;
    letter-spacing: -0.3px;
}

.section-sub {
    color: #6D4C5B;
    font-size: 14px;
    margin-bottom: 18px;
}

/* Metric Cards */
div[data-testid="metric-container"] {
    background: #FFFFFF;
    border: 1px solid #F8BBD0;
    padding: 18px 20px;
    border-radius: 18px;
    box-shadow: 0 4px 14px rgba(173, 20, 87, 0.05);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

div[data-testid="metric-container"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(173, 20, 87, 0.10);
}

[data-testid="stMetricValue"] {
    color: #AD1457 !important;
    font-weight: 800 !important;
    font-size: 26px !important;
}

[data-testid="stMetricLabel"] {
    color: #7A5263 !important;
    font-weight: 600 !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: #FCE4EC;
    padding: 7px;
    border-radius: 16px;
    margin-bottom: 16px;
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 11px;
    color: #880E4F;
    font-weight: 700;
    padding: 10px 20px;
    border: none;
}

.stTabs [aria-selected="true"] {
    background: #FFFFFF !important;
    color: #AD1457 !important;
    box-shadow: 0 3px 10px rgba(173, 20, 87, 0.12);
}

/* Primary Button */
.stButton > button[kind="primary"], .stButton > button {
    background: linear-gradient(90deg, #C2185B 0%, #880E4F 100%);
    color: #FFFFFF !important;
    border: none;
    border-radius: 14px;
    padding: 12px 22px;
    font-weight: 700;
    letter-spacing: 0.3px;
    box-shadow: 0 6px 16px rgba(173, 20, 87, 0.22);
    transition: all 0.25s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 22px rgba(173, 20, 87, 0.32);
    color: #FFFFFF !important;
}

/* Product Recommendation Card */
.product-card {
    background: #FFFFFF;
    border: 1px solid #F8BBD0;
    border-left: 5px solid #D81B60;
    border-radius: 16px;
    padding: 16px 20px;
    margin-bottom: 12px;
    box-shadow: 0 4px 12px rgba(136, 14, 79, 0.04);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
}

.product-title {
    font-size: 16px;
    font-weight: 700;
    color: #2B1720;
    margin-bottom: 4px;
}

.product-meta {
    font-size: 13px;
    color: #6D4C5B;
}

.badge-type {
    background: #FCE4EC;
    color: #AD1457;
    padding: 3px 10px;
    border-radius: 8px;
    font-weight: 700;
    font-size: 12px;
    margin-right: 8px;
}

.badge-match {
    background: #E8F5E9;
    color: #2E7D32;
    padding: 4px 10px;
    border-radius: 8px;
    font-weight: 700;
    font-size: 12px;
}

.product-price {
    font-size: 19px;
    font-weight: 800;
    color: #AD1457;
    text-align: right;
}

/* Ingredient Bar */
.ingred-card {
    background: #FFFFFF;
    border: 1px solid #F8BBD0;
    border-radius: 14px;
    padding: 12px 16px;
    margin-bottom: 10px;
}

.ingred-header {
    display: flex;
    justify-content: space-between;
    font-size: 13px;
    font-weight: 700;
    color: #4A152C;
    margin-bottom: 6px;
}

.ingred-bar-bg {
    background: #FCE4EC;
    height: 8px;
    border-radius: 99px;
    overflow: hidden;
}

.ingred-bar-fill {
    background: linear-gradient(90deg, #EC407A, #AD1457);
    height: 100%;
    border-radius: 99px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #F8BBD0;
    border-radius: 14px;
    overflow: hidden;
}

hr {
    border-color: #F8BBD0;
    margin: 22px 0;
}

.footer {
    text-align: center;
    color: #8E6376;
    padding: 24px 10px;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL DAN DATA (100% SINKRON COLAB)
# ==========================================
@st.cache_resource
def load_model():
    return joblib.load("model_skincare_clustering.joblib")


@st.cache_data
def load_data():
    return pd.read_csv("data_produk_cluster.csv")


art = load_model()
df = load_data().copy()

tfidf = art["tfidf"]
scaler = art["scaler"]
weight = art.get("bobot", art.get("weight", 0.1))
model = art["model"]
num_cols = art.get("num_cols", ["price_log", "jumlah_bahan"])
nama_model = art.get("algo", art.get("best_model_name", "K-Means"))
n_klaster = int(art.get("k", 16))

# Pastikan kolom klaster konsisten dengan hasil model (k=16)
if "Cluster" in df.columns:
    cluster_col = "Cluster"
elif "cluster" in df.columns:
    cluster_col = "cluster"
else:
    X_all = np.hstack([
        tfidf.transform(df["ingreds_text"].fillna("")).toarray(),
        scaler.transform(df[num_cols]) * weight
    ])
    df["Cluster"] = model.predict(X_all)
    cluster_col = "Cluster"

ingred_col = "ingreds_text" if "ingreds_text" in df.columns else "clean_ingreds"
sep_char = "|" if ingred_col == "ingreds_text" else ","


# ==========================================
# SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown("## 🧴 Skincare AI")
    st.caption("SMART FORMULATION & PRODUCT ANALYTICS")
    st.divider()

    st.markdown("### 📌 Ringkasan Dataset")
    col_s1, col_s2 = st.columns(2)
    col_s1.metric("Produk", f"{len(df):,}")
    col_s2.metric("Klaster", n_klaster)

    st.markdown("### 🤖 Arsitektur Model")
    st.info(
        f"**Algoritma:** {nama_model}\n\n"
        f"**Jumlah Klaster (k):** `{n_klaster}`\n\n"
        f"**Bobot Numerik:** `{weight}`"
    )

    st.markdown("### 💡 Cara Penggunaan")
    st.markdown("""
    1. Pilih contoh formulasi atau ketik daftar bahan (**INCI**).
    2. Tentukan perkiraan harga produk (£).
    3. Tekan tombol **Analisis & Cari Rekomendasi**.
    4. Lihat klaster & rekomendasi produk paling mirip.
    """)

    st.divider()
    st.caption("✨ Skincare Clustering & Recommender")


# ==========================================
# HERO HEADER
# ==========================================
st.markdown(f"""
<div class="hero">
    <div class="hero-badge">✨ Machine Learning Beauty Analytics</div>
    <h1>🧴 Skincare Clustering & Recommender</h1>
    <p>
        Sistem segmentasi cerdas dan rekomendasi produk skincare berbasis komposisi bahan aktif (INCI) 
        serta transformasi log harga pasar.
    </p>
    <div class="hero-pills">
        <div class="hero-pill">🤖 Model: {nama_model}</div>
        <div class="hero-pill">📊 {n_klaster} Segmen Klaster</div>
        <div class="hero-pill">🛍️ {len(df):,} Katalog Produk</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ==========================================
# TABS
# ==========================================
tab1, tab2, tab3 = st.tabs([
    "🔍 Prediksi & Rekomendasi",
    "📊 Eksplorasi Klaster",
    "📈 Evaluasi Model"
])


# ==========================================
# TAB 1 - PREDIKSI & REKOMENDASI
# ==========================================
with tab1:
    st.markdown('<div class="section-title">✨ Analisis Formulasi & Rekomendasi Produk</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Gunakan preset cepat di bawah atau masukkan daftar komposisi bahan Anda sendiri.</div>', unsafe_allow_html=True)

    presets = {
        "💧 Hydrating Serum": (
            "aqua, glycerin, niacinamide, sodium hyaluronate, panthenol, betaine, phenoxyethanol",
            18.50
        ),
        "🌿 Acne & Pore Care": (
            "aqua, salicylic acid, niacinamide, zinc pca, tea tree leaf oil, centella asiatica extract, butylene glycol",
            14.00
        ),
        "✨ Anti-Aging & Brightening": (
            "aqua, ascorbic acid, retinol, tocopherol, ferulic acid, squalane, ceramide np, glycerin",
            36.00
        )
    }

    if "bahan_val" not in st.session_state:
        st.session_state.bahan_val = presets["💧 Hydrating Serum"][0]
    if "harga_val" not in st.session_state:
        st.session_state.harga_val = presets["💧 Hydrating Serum"][1]

    p_cols = st.columns(3)
    for idx, (label, (b_preset, h_preset)) in enumerate(presets.items()):
        if p_cols[idx].button(f"Isi Contoh: {label}", use_container_width=True):
            st.session_state.bahan_val = b_preset
            st.session_state.harga_val = h_preset
            st.rerun()

    st.write("")
    col1, col2 = st.columns([2.2, 1])

    with col1:
        bahan_input = st.text_area(
            "🧪 Daftar Komposisi Bahan (INCI)",
            key="bahan_val",
            height=135,
            help="Pisahkan setiap bahan menggunakan tanda koma (,)."
        )

    with col2:
        harga_input = st.number_input(
            "💰 Perkiraan Harga (£ GBP)",
            min_value=0.5,
            max_value=500.0,
            key="harga_val",
            step=0.5
        )

        daftar_bahan_list = [b.strip().lower() for b in bahan_input.split(",") if b.strip()]
        jumlah_bahan_est = len(daftar_bahan_list)

        c_in1, c_in2 = st.columns(2)
        c_in1.metric("Total Bahan", f"{jumlah_bahan_est}")
        c_in2.metric("Harga", f"£{harga_input:.2f}")

    st.write("")
    if st.button("✨ ANALISIS FORMULASI & CARI REKOMENDASI", use_container_width=True):
        if jumlah_bahan_est == 0:
            st.warning("⚠️ Silakan masukkan minimal satu komposisi bahan yang valid.")
        else:
            teks = "|".join(daftar_bahan_list)
            X_t = tfidf.transform([teks]).toarray()

            num_df = pd.DataFrame({
                "price_log": [np.log1p(harga_input)],
                "price_clean": [harga_input],
                "jumlah_bahan": [jumlah_bahan_est]
            })
            X_n = scaler.transform(num_df[num_cols]) * weight
            X_new = np.hstack([X_t, X_n])

            pred_cluster = int(model.predict(X_new)[0])
            anggota = df[df[cluster_col] == pred_cluster].copy()

            st.success(f"🎉 Formulasi ini teridentifikasi masuk ke **Klaster {pred_cluster}** bersama **{len(anggota)} produk** serupa!")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Klaster Prediksi", f"Klaster {pred_cluster}")
            m2.metric("Populasi Klaster", f"{len(anggota)} Produk")
            m3.metric("Rata-rata Harga", f"£{anggota['price_clean'].mean():.2f}" if not anggota.empty else "-")
            kategori = anggota["product_type"].mode()[0] if not anggota.empty else "-"
            m4.metric("Kategori Dominan", kategori)

            st.divider()
            st.markdown("### 🛍️ Top 5 Rekomendasi Produk Paling Mirip")

            if not anggota.empty:
                cand_texts = anggota[ingred_col].fillna("").astype(str).tolist()
                X_cand = tfidf.transform(cand_texts)
                sims = cosine_similarity(tfidf.transform([teks]), X_cand)[0]
                anggota["similarity"] = sims
                rekom = anggota.sort_values(by="similarity", ascending=False).head(5)

                for _, row in rekom.iterrows():
                    match_pct = int(round(row["similarity"] * 100))
                    match_badge = f'<span class="badge-match">✨ {match_pct}% Kecocokan Bahan</span>' if match_pct > 0 else ""

                    st.markdown(f"""
                    <div class="product-card">
                        <div>
                            <div class="product-title">{row['product_name']}</div>
                            <div class="product-meta">
                                <span class="badge-type">{row['product_type']}</span>
                                {match_badge}
                                 •  🧪 {int(row['jumlah_bahan'])} bahan aktif
                            </div>
                        </div>
                        <div class="product-price">£{row['price_clean']:.2f}</div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.warning("Belum ditemukan produk pada klaster tersebut.")


# ==========================================
# TAB 2 - EKSPLORASI KLASTER
# ==========================================
with tab2:
    st.markdown('<div class="section-title">📊 Peta Distribusi Produk Skincare</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Sebaran jumlah produk pada setiap segmen klaster hasil pemodelan (k = 16).</div>', unsafe_allow_html=True)

    dist = df[cluster_col].value_counts().sort_index()
    a, b = st.columns([2.2, 1])

    with a:
        st.bar_chart(dist, color="#C2185B", height=290)

    with b:
        st.metric("Total Katalog", f"{len(df):,} Produk")
        st.metric("Jumlah Segmen", f"{len(dist)} Klaster")
        st.metric("Klaster Terpadat", f"Klaster {dist.idxmax()} ({dist.max()} item)")

    st.divider()
    st.markdown('<div class="section-title">🔎 Bedah Karakteristik Klaster</div>', unsafe_allow_html=True)

    pilih_k = st.selectbox(
        "Pilih ID Klaster yang ingin dieksplorasi:",
        sorted(df[cluster_col].unique()),
        format_func=lambda x: f"Klaster {x} ({len(df[df[cluster_col] == x])} produk)"
    )

    sub = df[df[cluster_col] == pilih_k]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Produk", f"{len(sub)} Item")
    c2.metric("Rata-rata Harga", f"£{sub['price_clean'].mean():.2f}")
    c3.metric("Rata-rata Bahan", f"{sub['jumlah_bahan'].mean():.1f} Bahan")
    kategori = sub["product_type"].mode()[0] if not sub.empty else "-"
    c4.metric("Kategori Dominan", kategori)

    st.write("")
    st.markdown("#### 🧪 Top 8 Bahan Aktif Paling Dominan")

    semua_bahan = [
        b.strip()
        for row in sub[ingred_col].dropna()
        for b in set(str(row).split(sep_char))
        if b.strip()
    ]
    top_bahan = Counter(semua_bahan).most_common(8)

    if top_bahan:
        max_count = top_bahan[0][1]
        col_b1, col_b2 = st.columns(2)
        for idx, (nama, jumlah) in enumerate(top_bahan):
            pct = int((jumlah / len(sub)) * 100) if len(sub) > 0 else 0
            bar_w = int((jumlah / max_count) * 100)
            target_col = col_b1 if idx % 2 == 0 else col_b2
            target_col.markdown(f"""
            <div class="ingred-card">
                <div class="ingred-header">
                    <span>🧴 {nama.title()}</span>
                    <span>{jumlah} produk ({pct}%)</span>
                </div>
                <div class="ingred-bar-bg">
                    <div class="ingred-bar-fill" style="width: {bar_w}%;"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("Tidak ada data komposisi bahan.")

    st.write("")
    st.markdown("#### 📋 Daftar Lengkap Produk dalam Klaster")
    tabel_sub = sub[["product_name", "product_type", "price_clean", "jumlah_bahan"]].copy()
    tabel_sub.columns = ["Nama Produk", "Kategori", "Harga (£)", "Jumlah Bahan"]
    st.dataframe(tabel_sub, use_container_width=True, hide_index=True)


# ==========================================
# TAB 3 - EVALUASI MODEL
# ==========================================
with tab3:
    st.markdown('<div class="section-title">📈 Performa & Validasi Model Clustering</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Ringkasan metrik internal dan eksternal pada Testing Data (226 Produk).</div>', unsafe_allow_html=True)

    metrics_dict = art.get("metrik", art.get("metrics", {}))

    if metrics_dict:
        st.markdown("#### 🤖 Konfigurasi & Metrik Utama")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Algoritma Terbaik", str(metrics_dict.get("Algoritma", nama_model)))
        k2.metric("Jumlah Klaster", f"{int(metrics_dict.get('Klaster', n_klaster))} Klaster")
        k3.metric("Silhouette Score (↑)", f"{metrics_dict.get('Silhouette (↑)', 0):.4f}")
        k4.metric("Davies-Bouldin (↓)", f"{metrics_dict.get('Davies-Bouldin (↓)', 0):.4f}")

        st.write("")
        st.markdown("#### 📊 Metrik Validasi Tambahan")
        k5, k6, k7, k8 = st.columns(4)
        k5.metric("Calinski-Harabasz (↑)", f"{metrics_dict.get('Calinski-Harabasz (↑)', 0):.2f}")
        k6.metric("Adjusted Rand Index (↑)", f"{metrics_dict.get('ARI (↑)', 0):.4f}")
        k7.metric("Normalized Mutual Info (↑)", f"{metrics_dict.get('NMI (↑)', 0):.4f}")
        k8.metric("Data Noise (-1)", f"{int(metrics_dict.get('Noise (-1)', 0))} Produk")

        st.divider()
        with st.expander("ℹ️ Panduan Membaca Skor Evaluasi Clustering"):
            st.markdown("""
            - **Silhouette Score (↑):** Mengukur seberapa rapat produk berada di dalam klasternya dibanding klaster lain *(semakin tinggi semakin baik)*.
            - **Davies-Bouldin Index (↓):** Mengukur rasio kemiripan antar klaster *(semakin mendekati 0 semakin baik)*.
            - **Calinski-Harabasz (↑):** Mengukur rasio dispersi antar klaster dan di dalam klaster *(semakin tinggi semakin terpisah tegas)*.
            - **Adjusted Rand Index / ARI (↑):** Mengukur tingkat kesesuaian hasil klasterisasi dengan kategori produk asli.
            - **Normalized Mutual Information / NMI (↑):** Mengukur informasi bersama antara hasil klaster dan label kategori acuan.
            - **Data Noise (-1):** Jumlah outlier yang tidak masuk ke klaster mana pun (`0` menandakan seluruh produk terkelompokkan).
            """)
    else:
        st.json({k: str(v) for k, v in art.items() if k not in ["tfidf", "scaler", "model"]})


# ==========================================
# FOOTER
# ==========================================
st.divider()
st.markdown("""
<div class="footer">
    🧴 <b>Skincare AI Dashboard</b>  •  Product Clustering & Recommendation System<br>
    Built with Python, Streamlit & Scikit-Learn
</div>
""", unsafe_allow_html=True)
