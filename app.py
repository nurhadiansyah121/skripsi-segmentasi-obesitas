import streamlit as st
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import MinMaxScaler

# =============================================
# KONFIGURASI HALAMAN
# =============================================
st.set_page_config(
    page_title="Cek Risiko Obesitas",
    page_icon="🏥",
    layout="centered"
)

# CSS kustom
st.markdown("""
<style>
    .main { background-color: #F0FBF5; }
    .stApp { background-color: #F0FBF5; }
    .header-box {
        background: linear-gradient(135deg, #0B6E4F, #13A06B);
        padding: 2rem;
        border-radius: 16px;
        text-align: center;
        color: white;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        margin: 1rem 0;
    }
    .risk-rendah { background: #D1FAE5; border: 2px solid #10B981; }
    .risk-sedang { background: #FEF9C3; border: 2px solid #F59E0B; }
    .risk-tinggi { background: #FEE2E2; border: 2px solid #EF4444; }
    .info-card {
        background: white;
        padding: 1rem 1.5rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 4px solid #13A06B;
    }
    .rekomendasi-card {
        background: white;
        padding: 1rem 1.5rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# =============================================
# HEADER
# =============================================
st.markdown("""
<div class="header-box">
    <h1>🏥 Cek Risiko Obesitas Anda</h1>
    <p>Isi data gaya hidup Anda untuk mengetahui tingkat risiko obesitas berdasarkan analisis clustering DBSCAN</p>
</div>
""", unsafe_allow_html=True)

# =============================================
# FORM INPUT
# =============================================
st.subheader("📋 Data Diri & Gaya Hidup")
st.caption("Isi semua pertanyaan di bawah ini dengan jujur untuk hasil yang akurat.")

with st.form("form_risiko"):
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Jenis Kelamin", ["Perempuan", "Laki-laki"])
        age = st.number_input("Usia (tahun)", min_value=14, max_value=80, value=22)
        family_history = st.selectbox(
            "Apakah ada anggota keluarga yang memiliki riwayat kelebihan berat badan/obesitas?",
            ["Tidak", "Ya"]
        )
        favc = st.selectbox(
            "Apakah Anda sering mengonsumsi makanan berkalori tinggi (gorengan, fast food, dll)?",
            ["Tidak", "Ya"]
        )
        fcvc = st.selectbox(
            "Seberapa sering Anda mengonsumsi sayuran?",
            ["Jarang (≤1x seminggu)", "Kadang-kadang (2-3x seminggu)", "Sering (hampir setiap hari)"]
        )
        ncp = st.selectbox(
            "Berapa kali makan utama dalam sehari?",
            ["1 kali", "2 kali", "3 kali", "Lebih dari 3 kali"]
        )
        caec = st.selectbox(
            "Seberapa sering mengonsumsi camilan di luar jam makan?",
            ["Tidak pernah", "Kadang-kadang", "Sering", "Selalu"]
        )

    with col2:
        smoke = st.selectbox("Apakah Anda merokok?", ["Tidak", "Ya"])
        ch2o = st.selectbox(
            "Berapa banyak air putih yang dikonsumsi per hari?",
            ["Sedikit (< 1 liter)", "Cukup (1-2 liter)", "Banyak (> 2 liter)"]
        )
        scc = st.selectbox(
            "Apakah Anda memantau jumlah kalori yang dikonsumsi?",
            ["Tidak", "Ya"]
        )
        faf = st.selectbox(
            "Seberapa sering melakukan aktivitas fisik/olahraga?",
            ["Tidak pernah", "1-2x seminggu", "3-4x seminggu", "Setiap hari"]
        )
        tue = st.selectbox(
            "Berapa lama menggunakan perangkat teknologi (HP, laptop, TV) per hari?",
            ["< 2 jam", "2-5 jam", "> 5 jam"]
        )
        calc = st.selectbox(
            "Seberapa sering mengonsumsi alkohol?",
            ["Tidak pernah", "Kadang-kadang", "Sering", "Selalu"]
        )
        transport = st.multiselect(
            "Moda transportasi utama yang digunakan sehari-hari:",
            ["Mobil", "Motor", "Sepeda", "Transportasi umum", "Berjalan kaki"],
            default=["Transportasi umum"]
        )

    submitted = st.form_submit_button("🔍 Cek Risiko Saya", use_container_width=True)

# =============================================
# PROSES & HASIL
# =============================================
if submitted:
    # Encoding input
    gender_val = 1 if gender == "Laki-laki" else 0
    age_val = age
    family_val = 1 if family_history == "Ya" else 0
    favc_val = 1 if favc == "Ya" else 0
    fcvc_map = {"Jarang (≤1x seminggu)": 1, "Kadang-kadang (2-3x seminggu)": 2, "Sering (hampir setiap hari)": 3}
    fcvc_val = fcvc_map[fcvc]
    ncp_map = {"1 kali": 1, "2 kali": 2, "3 kali": 3, "Lebih dari 3 kali": 4}
    ncp_val = ncp_map[ncp]
    caec_map = {"Tidak pernah": 0, "Kadang-kadang": 1, "Sering": 2, "Selalu": 3}
    caec_val = caec_map[caec]
    smoke_val = 1 if smoke == "Ya" else 0
    ch2o_map = {"Sedikit (< 1 liter)": 1, "Cukup (1-2 liter)": 2, "Banyak (> 2 liter)": 3}
    ch2o_val = ch2o_map[ch2o]
    scc_val = 1 if scc == "Ya" else 0
    faf_map = {"Tidak pernah": 0, "1-2x seminggu": 1, "3-4x seminggu": 2, "Setiap hari": 3}
    faf_val = faf_map[faf]
    tue_map = {"< 2 jam": 0, "2-5 jam": 1, "> 5 jam": 2}
    tue_val = tue_map[tue]
    calc_map = {"Tidak pernah": 0, "Kadang-kadang": 1, "Sering": 2, "Selalu": 3}
    calc_val = calc_map[calc]
    auto_val = 1 if "Mobil" in transport else 0
    motor_val = 1 if "Motor" in transport else 0
    bike_val = 1 if "Sepeda" in transport else 0
    pubtr_val = 1 if "Transportasi umum" in transport else 0
    walk_val = 1 if "Berjalan kaki" in transport else 0

    # Buat array input
    user_input = np.array([[
        gender_val, age_val, family_val, favc_val, fcvc_val,
        ncp_val, caec_val, smoke_val, ch2o_val, scc_val,
        faf_val, tue_val, calc_val, auto_val, motor_val,
        bike_val, pubtr_val, walk_val
    ]])

    # Load data Kaggle untuk fit scaler
    try:
        df_kaggle = pd.read_csv('X_normalized.csv')
        # Karena X_normalized sudah ternormalisasi, kita perlu data asli
        # Buat scaler berdasarkan range yang diketahui
        feature_min = np.array([0, 14, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        feature_max = np.array([1, 61, 1, 1, 3, 4, 3, 1, 3, 1, 3, 2, 3, 1, 1, 1, 1, 1])

        # Normalisasi manual
        user_normalized = (user_input - feature_min) / (feature_max - feature_min)
        user_normalized = np.clip(user_normalized, 0, 1)

        # Load data Kaggle yang sudah ternormalisasi
        X_kaggle = df_kaggle.values

        # Gabungkan untuk DBSCAN
        X_combined = np.vstack([X_kaggle, user_normalized])

        # Fit DBSCAN — eps disamakan dengan parameter pada BAB 4 skripsi (eps=1,1, min_samples=5)
        dbscan = DBSCAN(eps=1.1, min_samples=5)
        labels = dbscan.fit_predict(X_combined)

        # Label untuk data user (index terakhir)
        user_cluster = labels[-1]

        # =====================================================
        # PENENTUAN TINGKAT RISIKO — LANGSUNG DARI HASIL CLUSTER DBSCAN
        # Pemetaan cluster -> tingkat risiko mengikuti Tabel 4.12 (BAB 4 skripsi)
        # =====================================================
        risk_label = {0: "SEDANG", 1: "TINGGI", 2: "RENDAH", 3: "RENDAH"}

        if user_cluster == -1:
            # DBSCAN menandai data user sebagai noise (tidak masuk cluster utama manapun).
            # Sebagai estimasi, dicari cluster utama dengan karakteristik (centroid) TERDEKAT
            # menggunakan pendekatan nearest-centroid, hanya untuk menentukan label risiko —
            # bukan untuk mengklaim data user "masuk" ke cluster tersebut.
            cluster_centroids = {}
            for c in [0, 1, 2, 3]:
                mask = labels[:-1] == c  # centroid dihitung dari data Kaggle saja (tanpa data user)
                if mask.sum() > 0:
                    cluster_centroids[c] = X_kaggle[mask].mean(axis=0)

            if cluster_centroids:
                dists = {c: np.linalg.norm(user_normalized[0] - cen) for c, cen in cluster_centroids.items()}
                nearest_c = min(dists, key=dists.get)
                risiko = risk_label[nearest_c]
            else:
                # Fallback ekstrem: seluruh data Kaggle ikut jadi noise (seharusnya tidak terjadi)
                risiko = "SEDANG"
        else:
            risiko = risk_label.get(user_cluster, "SEDANG")

        css_class = {"RENDAH": "risk-rendah", "SEDANG": "risk-sedang", "TINGGI": "risk-tinggi"}[risiko]
        emoji = {"RENDAH": "✅", "SEDANG": "⚠️", "TINGGI": "🔴"}[risiko]
        warna = {"RENDAH": "#10B981", "SEDANG": "#F59E0B", "TINGGI": "#EF4444"}[risiko]

        # Tampilkan hasil
        st.markdown("---")
        st.subheader("📊 Hasil Analisis Risiko Obesitas")

        st.markdown(f"""
        <div class="result-box {css_class}">
            <h2>{emoji} Tingkat Risiko Obesitas Anda: <strong>{risiko}</strong></h2>
            <p>Berdasarkan pola gaya hidup yang Anda masukkan</p>
        </div>
        """, unsafe_allow_html=True)

        # Info cluster
        if user_cluster == -1:
            st.info("ℹ️ Data Anda teridentifikasi sebagai pola gaya hidup yang unik (tidak masuk cluster utama). Tingkat risiko di atas diestimasi dari cluster dengan karakteristik paling mendekati.")
        else:
            st.success(f"✅ Data Anda termasuk dalam Cluster {user_cluster} berdasarkan analisis DBSCAN.")

        # Penjelasan faktor risiko
        st.markdown("### 🔍 Faktor Risiko yang Teridentifikasi")

        faktor_list = []
        if favc_val == 1:
            faktor_list.append(("🍔 Konsumsi makanan berkalori tinggi", "Kebiasaan mengonsumsi fast food dan makanan berlemak meningkatkan risiko obesitas.", "negatif"))
        if family_val == 1:
            faktor_list.append(("🧬 Riwayat keluarga obesitas", "Faktor genetik dari keluarga meningkatkan kecenderungan obesitas.", "negatif"))
        if faf_val == 0:
            faktor_list.append(("🏃 Tidak ada aktivitas fisik", "Kurangnya olahraga menyebabkan kalori tidak terbakar optimal.", "negatif"))
        if caec_val >= 2:
            faktor_list.append(("🍿 Sering mengonsumsi camilan", "Kebiasaan ngemil di luar jam makan menambah asupan kalori.", "negatif"))
        if smoke_val == 1:
            faktor_list.append(("🚬 Merokok", "Merokok berkaitan dengan gangguan metabolisme tubuh.", "negatif"))
        if tue_val == 2:
            faktor_list.append(("📱 Penggunaan teknologi > 5 jam/hari", "Terlalu lama menggunakan gadget mengurangi waktu aktivitas fisik.", "negatif"))
        if faf_val >= 2:
            faktor_list.append(("✅ Aktif berolahraga", "Aktivitas fisik yang teratur membantu menjaga berat badan ideal.", "positif"))
        if favc_val == 0:
            faktor_list.append(("✅ Menghindari makanan berkalori tinggi", "Pola makan yang terkontrol membantu mencegah obesitas.", "positif"))
        if fcvc_val == 3:
            faktor_list.append(("✅ Rajin mengonsumsi sayuran", "Konsumsi sayuran tinggi membantu menjaga kesehatan dan berat badan.", "positif"))

        for faktor, desc, tipe in faktor_list:
            border = "#EF4444" if tipe == "negatif" else "#10B981"
            st.markdown(f"""
            <div class="info-card" style="border-left-color: {border};">
                <strong>{faktor}</strong><br>
                <small>{desc}</small>
            </div>
            """, unsafe_allow_html=True)

        # Rekomendasi
        st.markdown("### 💡 Rekomendasi Gaya Hidup")

        if risiko == "RENDAH":
            rekomendasi = [
                "✅ Pertahankan pola makan sehat dan seimbang yang sudah Anda jalankan.",
                "✅ Lanjutkan rutinitas aktivitas fisik secara teratur.",
                "✅ Perbanyak konsumsi sayur dan buah setiap hari.",
                "✅ Jaga konsumsi air putih minimal 2 liter per hari.",
                "✅ Lakukan pemeriksaan kesehatan rutin minimal 1 tahun sekali."
            ]
        elif risiko == "SEDANG":
            rekomendasi = [
                "⚠️ Kurangi konsumsi makanan berkalori tinggi dan fast food.",
                "⚠️ Tingkatkan frekuensi olahraga minimal 3x seminggu selama 30 menit.",
                "⚠️ Perbanyak konsumsi sayur, buah, dan air putih.",
                "⚠️ Kurangi durasi penggunaan gadget dan perbanyak gerak.",
                "⚠️ Konsultasikan kondisi kesehatan ke dokter atau ahli gizi."
            ]
        else:
            rekomendasi = [
                "🔴 Segera konsultasikan kondisi Anda ke dokter atau ahli gizi.",
                "🔴 Mulai program diet sehat dengan panduan tenaga kesehatan.",
                "🔴 Lakukan aktivitas fisik secara bertahap dan konsisten.",
                "🔴 Hindari makanan berlemak tinggi, gorengan, dan minuman manis.",
                "🔴 Pantau berat badan dan IMT (Indeks Massa Tubuh) secara rutin.",
                "🔴 Kurangi kebiasaan merokok dan konsumsi alkohol."
            ]

        for rek in rekomendasi:
            st.markdown(f"""
            <div class="rekomendasi-card">
                {rek}
            </div>
            """, unsafe_allow_html=True)

        # Disclaimer
        st.markdown("---")
        st.caption("⚠️ **Disclaimer:** Hasil analisis ini bersifat informatif berdasarkan pola gaya hidup dan tidak menggantikan diagnosis medis dari tenaga kesehatan profesional. Silakan konsultasikan lebih lanjut ke dokter atau ahli gizi untuk penanganan yang tepat.")

    except Exception as e:
        st.error(f"Terjadi kesalahan: {e}")
        st.info("Pastikan file X_normalized.csv tersedia di folder yang sama dengan app.py")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align:center; color: #6B7280; font-size: 0.85rem;">
    Aplikasi Segmentasi Tingkat Risiko Obesitas | Skripsi Nurhadiansyah | Teknik Informatika UNKRIS 2026
</div>
""", unsafe_allow_html=True)
