"""SAHİBİ: Kişi 3 (Takip & Arayüz)

Streamlit demo arayüzü: video yükle (ya da data/videos/ içinden seç) → İHA tespit + takip
→ sonucu izle / indir. Takip mantığı scripts/track.py::run_tracking içindedir; burada sadece
import edilip çağrılır.

Çalıştırma (repo kökünden, venv aktifken):
    streamlit run app.py
"""
import hashlib
import tempfile
import time
from pathlib import Path

import streamlit as st

from scripts.track import run_tracking, son_istatistik

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "models" / "weights" / "best.pt"
FALLBACK_WEIGHTS = "yolo11n.pt"
VIDEO_DIR = ROOT / "data" / "videos"
UPLOAD_DIR = Path(tempfile.gettempdir()) / "iha_takip_yuklenen"
VIDEO_TURLERI = ["mp4", "avi", "mov"]
TRACKERLAR = {"ByteTrack": "bytetrack.yaml", "BoT-SORT": "botsort.yaml"}

st.set_page_config(page_title="İHA Tespit ve Takip", layout="wide")
st.title("İHA Tespit ve Takip")
st.write("YOLO11 + ByteTrack ile videoda İHA (drone) tespiti ve takibi: "
         "her İHA kutu, kimlik numarası (ID) ve iz çizgisiyle işaretlenir.")

if "sonuclar" not in st.session_state:
    st.session_state.sonuclar = {}  # önbellek: (video_özeti, conf, tracker) -> sonuç

# --- Kenar çubuğu: ayarlar ---------------------------------------------------
with st.sidebar:
    st.header("Ayarlar")
    conf = st.slider("Güven eşiği", min_value=0.1, max_value=0.9, value=0.25, step=0.05)
    tracker_adi = st.radio("Takip algoritması", list(TRACKERLAR.keys()))
    tracker = TRACKERLAR[tracker_adi]

    st.subheader("Model")
    # models/weights/ içindeki tüm .pt dosyaları seçilebilir; best.pt varsa varsayılan odur
    secenekler = sorted(WEIGHTS.parent.glob("*.pt"), key=lambda p: (p != WEIGHTS, p.name)) \
        if WEIGHTS.parent.is_dir() else []
    if secenekler:
        secili = st.selectbox("Ağırlık dosyası", secenekler, format_func=lambda p: p.name)
        weights = str(secili)
        if secili == WEIGHTS:
            st.success(f"Eğitilmiş model: `{WEIGHTS.relative_to(ROOT)}`")
        else:
            st.info(f"Ekibin modeli değil, deneme amaçlı: `{secili.name}`")
    else:
        weights = FALLBACK_WEIGHTS
        st.warning("Eğitilmiş model yok, yolo11n.pt kullanılıyor "
                   "(COCO ağırlıkları, drone sınıfı yok).")

# --- Video kaynağı -----------------------------------------------------------
hazir = sorted(p for p in VIDEO_DIR.glob("*") if p.suffix.lower().lstrip(".") in VIDEO_TURLERI) \
    if VIDEO_DIR.is_dir() else []

kaynak_tipi = st.radio("Video kaynağı", ["Hazır videolar (data/videos/)", "Dosya yükle"],
                       index=0 if hazir else 1, horizontal=True)

video_yolu, video_ozeti = None, None
if kaynak_tipi.startswith("Hazır"):
    if hazir:
        secim = st.selectbox("Video seç", hazir, format_func=lambda p: p.name)
        video_yolu = secim
        s = secim.stat()
        video_ozeti = f"{secim.resolve()}|{s.st_size}|{s.st_mtime_ns}"
    else:
        st.info("`data/videos/` içinde video yok. Drive'daki `videolar/` klasöründen "
                "indirip buraya koyun ya da dosya yükleyin.")
else:
    yuklenen = st.file_uploader("Video yükle", type=VIDEO_TURLERI)
    if yuklenen is not None:
        veri = yuklenen.getvalue()
        video_ozeti = hashlib.md5(veri).hexdigest()
        # Aynı içerik tekrar tekrar diske yazılmasın: özet adlı klasöre, orijinal adla
        klasor = UPLOAD_DIR / video_ozeti[:12]
        klasor.mkdir(parents=True, exist_ok=True)
        video_yolu = klasor / Path(yuklenen.name).name
        if not video_yolu.exists():
            video_yolu.write_bytes(veri)

if video_yolu is None:
    st.stop()

anahtar = (video_ozeti, round(conf, 2), tracker, weights)
sonuc = st.session_state.sonuclar.get(anahtar)

sol, sag = st.columns(2)
with sol:
    st.subheader("Orijinal video")
    st.video(str(video_yolu))

isle = st.button("İşle", type="primary", disabled=sonuc is not None,
                 help="Bu video + ayarlar zaten işlendiyse sonuç önbellekten gösterilir.")

if isle and sonuc is None:
    with st.spinner(f"İşleniyor ({tracker_adi}, güven ≥ {conf:.2f})... "
                    "Video uzunluğuna göre biraz sürebilir."):
        try:
            t0 = time.perf_counter()
            cikti = run_tracking(video_yolu, weights=weights, conf=conf, tracker=tracker)
            sure = time.perf_counter() - t0
        except Exception as e:  # noqa: BLE001 — arayüzde hatayı göster, çökme
            st.error(f"İşleme sırasında hata: {e}")
            st.stop()
    # run_tracking aynı video+tracker için aynı dosyaya yazar; farklı conf'lar
    # birbirini ezmesin diye çıktıyı bellekte tutuyoruz.
    sonuc = {"video": Path(cikti).read_bytes(), "ad": Path(cikti).name,
             "yol": str(cikti), "sure": sure, **son_istatistik()}
    st.session_state.sonuclar[anahtar] = sonuc

with sag:
    st.subheader("Takip sonucu")
    if sonuc is None:
        st.info("Sonucu görmek için **İşle** butonuna basın.")
    else:
        st.video(sonuc["video"], format="video/mp4")
        st.download_button("Sonuç videosunu indir", data=sonuc["video"],
                           file_name=sonuc["ad"], mime="video/mp4")

if sonuc is not None:
    st.subheader("Metrikler")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Benzersiz İHA (ID) sayısı", sonuc["benzersiz_id"])
    m2.metric("Ortalama FPS", f"{sonuc['fps']:.1f}")
    m3.metric("İşlem süresi", f"{sonuc['sure']:.1f} sn")
    m4.metric("Kare sayısı", sonuc["kare"])
    st.caption(f"Çıktı dosyası: `{sonuc['yol']}` · Takip: {tracker_adi} · Güven eşiği: {conf:.2f}")
