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

.stButton > button[kind="primary"], .stButton > button {
    background: linear-gradient(90deg, #C2185B 0%, #880E4F 100%);
    color: #FFFFFF;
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
    color: #FFFFFF;
}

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
# LOAD MODEL DAN DATA (ANTI-KEYERROR)
# ==========================================
@st.cache_resource
def load_assets():
    art = joblib.load("model_skincare_clustering.joblib")
    df = pd.read_csv("data_produk_cluster.csv")
    return art, df


art, df = load_assets()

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
    st.info(f"**Algoritma:** {nama_model}\n\n**Bobot Numerik:** `{weight}`")

    st.markdown("### 💡 Cara Penggunaan")
    st.markdown("""
    1. Pilih contoh formulasi atau ketik daftar bahan (**INCI**).
    2. Tentukan perkiraan harga produk.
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
        serta estimasi harga pasar.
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

        jumlah_bahan_est = len([b for b in bahan_input.split(",") if b.strip()])

        c_in1, c_in2 = st.columns(2)
        c_in1.metric("Total Bahan", f"{jumlah_bahan_est}")
        c_in2.metric("Harga", f"£{harga_input:.2f}")

    st.write("")
    if st.button("✨ ANALISIS FORMULASI & CARI REKOMENDASI", use_container_width=True):
        if not bahan_input.strip() or jumlah_bahan_est == 0:
            st.warning("⚠️ Silakan masukkan minimal satu komposisi bahan yang valid.")
        else:
            teks = " ".join([b.strip().lower() for b in bahan_input.split(",") if b.strip()])
            X_t = tfidf.transform([teks]).toarray()

            num_vals = []
            for col in num_cols:
                if col == "price_clean":
                    num_vals.append(harga_input)
                elif col == "jumlah_bahan":
                    num_vals.append(jumlah_bahan_est)
                else:
                    num_vals.append(float(df[col].median()) if col in df.columns else 0.0)

            X_n = scaler.transform([num_vals]) * weight
            X_new = np.hstack([X_t, X_n])

            pred_cluster = int(model.predict(X_new)[0])
            anggota = df[df[cluster_col] == pred_cluster].copy()

            st.success(f"🎉 Formulasi ini teridentifikasi masuk ke **Klaster {pred_cluster}** bersama **{len(anggota)} produk** serupa!")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Klaster Prediksi", f"Klaster {pred_cluster}")
            m2.metric("Populasi Klaster", f"{len(anggota)} Produk")
            m3.metric("Rata-rata Harga", f"£{anggota['price_clean'].mean():.2f}" if not anggota.empty and "price_clean" in anggota.columns else "-")
            kategori = anggota["product_type"].mode()[0] if not anggota.empty and "product_type" in anggota.columns else "-"
            m4.metric("Kategori Dominan", kategori)

            st.divider()
            st.markdown("### 🛍️ Top 5 Rekomendasi Produk Paling Mirip")

            if not anggota.empty:
                if "clean_ingreds" in anggota.columns:
                    cand_texts = anggota["clean_ingreds"].fillna("").astype(str).tolist()
                    X_cand = tfidf.transform(cand_texts)
                    sims = cosine_similarity(tfidf.transform([teks]), X_cand)[0]
                    anggota["similarity"] = sims
                    rekom = anggota.sort_values(by="similarity", ascending=False).head(5)
                else:
                    anggota["similarity"] = 0.0
                    rekom = anggota.head(5)

                for _, row in rekom.iterrows():
                    match_pct = int(round(row["similarity"] * 100))
                    match_badge = f'<span class="badge-match">✨ {match_pct}% Kecocokan Bahan</span>' if match_pct > 0 else ""
                    nama_prod = row["product_name"] if "product_name" in row else "Produk Skincare"
                    tipe_prod = row["product_type"] if "product_type" in row else "Skincare"
                    jml_bhn = int(row["jumlah_bahan"]) if "jumlah_bahan" in row else 0
                    hrg_prod = f"£{row['price_clean']:.2f}" if "price_clean" in row else "-"

                    st.markdown(f"""
                    <div class="product-card">
                        <div>
                            <div class="product-title">{nama_prod}</div>
                            <div class="product-meta">
                                <span class="badge-type">{tipe_prod}</span>
                                {match_badge}
                                 •  🧪 {jml_bhn} bahan aktif
                            </div>
                        </div>
                        <div class="product-price">{hrg_prod}</div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.warning("Belum ditemukan produk pada klaster tersebut.")


# ==========================================
# TAB 2 - EKSPLORASI KLASTER
# ==========================================
with tab2:
    st.markdown('<div class="section-title">📊 Peta Distribusi Produk Skincare</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Sebaran jumlah produk pada setiap segmen klaster hasil pemodelan.</div>', unsafe_allow_html=True)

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
    c2.metric("Rata-rata Harga", f"£{sub['price_clean'].mean():.2f}" if "price_clean" in sub.columns else "-")
    c3.metric("Rata-rata Bahan", f"{sub['jumlah_bahan'].mean():.1f} Bahan" if "jumlah_bahan" in sub.columns else "-")
    kategori = sub["product_type"].mode()[0] if not sub.empty and "product_type" in sub.columns else "-"
    c4.metric("Kategori Dominan", kategori)

    st.write("")
    st.markdown("#### 🧪 Top 8 Bahan Aktif Paling Dominan")

    if "clean_ingreds" in sub.columns:
        semua_bahan = [
            b.strip()
            for row in sub["clean_ingreds"].dropna()
            for b in str(row).split(",")
            if b.strip()
        ]
        top_bahan = Counter(semua_bahan).most_common(8)
    else:
        top_bahan = []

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
    cols_ada = [c for c in ["product_name", "product_type", "price_clean", "jumlah_bahan"] if c in sub.columns]
    tabel_sub = sub[cols_ada].copy()
    rename_map = {
        "product_name": "Nama Produk",
        "product_type": "Kategori",
        "price_clean": "Harga (£)",
        "jumlah_bahan": "Jumlah Bahan"
    }
    tabel_sub.rename(columns=rename_map, inplace=True)
    st.dataframe(tabel_sub, use_container_width=True, hide_index=True)


# ==========================================
# TAB 3 - EVALUASI MODEL
# ==========================================
with tab3:
    st.markdown('<div class="section-title">📈 Performa & Validasi Model Clustering</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Ringkasan metrik internal dan eksternal berdasarkan pengujian model.</div>', unsafe_allow_html=True)

    metrics_dict = art.get("metrics", {})

    if metrics_dict:
        st.markdown("#### 🤖 Konfigurasi & Metrik Utama")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Algoritma Terbaik", str(metrics_dict.get("Algoritma", nama_model)))
        k2.metric("Jumlah Klaster", f"{metrics_dict.get('Klaster', n_klaster)} Klaster")
        k3.metric("Silhouette Score (↑)", f"{metrics_dict.get('Silhouette (↑)', 0):.4f}")
        k4.metric("Davies-Bouldin (↓)", f"{metrics_dict.get('Davies-Bouldin (↓)', 0):.4f}")

        st.write("")
        st.markdown("#### 📊 Metrik Validasi Tambahan")
        k5, k6, k7, k8 = st.columns(4)
        k5.metric("Calinski-Harabasz (↑)", f"{metrics_dict.get('Calinski-Harabasz (↑)', 0):.2f}")
        k6.metric("Adjusted Rand Index (↑)", f"{metrics_dict.get('ARI (↑)', 0):.4f}")
        k7.metric("Normalized Mutual Info (↑)", f"{metrics_dict.get('NMI (↑)', 0):.4f}")
        k8.metric("Data Noise (-1)", f"{metrics_dict.get('Noise (-1)', 0)} Produk")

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
