"""SAHİBİ: Kişi 3 (Takip & Arayüz)

Streamlit demo arayüzü: video yükle (ya da data/videos/ içinden seç) → İHA tespit + takip
→ video yüklenir yüklenmez kendi hızında canlı takip → kayıtlı sonucu izle / indir. Takip mantığı scripts/track.py içindedir
(takip_akisi üreteci; run_tracking de bunu kullanır); burada sadece
import edilip çağrılır.

Çalıştırma (repo kökünden, venv aktifken):
    streamlit run app.py
"""
import hashlib
import tempfile
import time
from pathlib import Path

import cv2
import streamlit as st

from scripts.track import MIN_HIZ, son_cikti, son_istatistik, takip_akisi

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "models" / "weights" / "best.pt"
FALLBACK_WEIGHTS = "yolo11n.pt"
VIDEO_DIR = ROOT / "data" / "videos"
UPLOAD_DIR = Path(tempfile.gettempdir()) / "iha_takip_yuklenen"
VIDEO_TURLERI = ["mp4", "avi", "mov"]
EKRAN_GENISLIGI = 960  # canlı görüntü için en fazla piksel genişliği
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
    vektor = st.toggle("Hareket vektörü", value=True,
                       help="Her İHA'ya Kalman filtresinin hız tahmininden yön + hız oku çizer "
                            "(ok ucu ≈ 0.5 sn sonraki tahmini konum).")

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

anahtar = (video_ozeti, round(conf, 2), tracker, weights, vektor)
sonuc = st.session_state.sonuclar.get(anahtar)

with st.expander("Orijinal video"):
    st.video(str(video_yolu))

st.subheader("Canlı takip")
canli = st.empty()
durum = st.empty()
m1, m2, m3 = st.columns(3)
k_id, k_fps, k_kare = m1.empty(), m2.empty(), m3.empty()
k_tablo = st.empty()  # canlı hareket tablosu (ID, hız, yön)

tekrar = False
if sonuc is not None:
    tekrar = st.button("Canlı olarak tekrar oynat",
                       help="Bu video + ayarlar zaten işlendi; kayıtlı sonuç aşağıda. "
                            "Canlı akışı yeniden görmek için bas.")


def _yon_adi(aci: float) -> str:
    """0°=sağ, 90°=yukarı açısını 8 yönlü okunur isme çevirir (görüntü düzleminde)."""
    adlar = ["sağa", "sağ-yukarı", "yukarı", "sol-yukarı", "sola", "sol-aşağı", "aşağı", "sağ-aşağı"]
    return adlar[int(((aci + 22.5) % 360) // 45)]


def _canli_oynat():
    """Video yüklenir yüklenmez kareleri işleyip videonun kendi hızında gösterir.

    İşleme videodan hızlıysa kareler arasında beklenir (gerçek zamanlı oynatma);
    yavaşsa gecikmeyi kapatmak için bazı kareler ekranda atlanır (kayda hepsi yazılır).
    """
    t0 = time.perf_counter()
    son_metrik, uyku = 0.0, 0.0  # uyku: gerçek zamanlı oynatma için beklenen toplam süre
    for d in takip_akisi(video_yolu, weights=weights, conf=conf, tracker=tracker,
                         vektor=vektor):
        hedef = t0 + (d["no"] - 1) / d["giris_fps"]  # bu karenin ekranda görünmesi gereken an
        simdi = time.perf_counter()
        son_kare = d["toplam"] and d["no"] >= d["toplam"]
        if simdi < hedef:
            time.sleep(hedef - simdi)
            uyku += hedef - simdi
        elif simdi - hedef > 1.0 / d["giris_fps"] and not son_kare:
            continue  # gerideyiz: bu kareyi ekranda atla
        kare = d["kare"]
        if kare.shape[1] > EKRAN_GENISLIGI:  # tarayıcıya giden veriyi küçült
            olcek = EKRAN_GENISLIGI / kare.shape[1]
            kare = cv2.resize(kare, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
        canli.image(kare, channels="BGR", output_format="JPEG", width="stretch")
        if time.perf_counter() - son_metrik > 0.25 or son_kare:
            son_metrik = time.perf_counter()
            sn, top = d["no"] / d["giris_fps"], (d["toplam"] or 0) / d["giris_fps"]
            durum.caption(f"▶ {sn:.1f} / {top:.1f} sn · {tracker_adi} · güven ≥ {conf:.2f}")
            k_id.metric("Benzersiz İHA (ID)", d["benzersiz_id"])
            isleme = time.perf_counter() - t0 - uyku
            k_fps.metric("İşleme hızı (FPS)", f"{d['no'] / isleme:.1f}" if isleme > 0 else "-",
                         help="Bekleme hariç: model + takip + çizim hızı.")
            k_kare.metric("Kare", f"{d['no']}/{d['toplam'] or '?'}")
            if vektor and d["hareket"]:
                k_tablo.dataframe(
                    [{"ID": i, "Hız (px/sn)": round(h["hiz"]), "Yön (°)": round(h["aci"]),
                      "Yön": _yon_adi(h["aci"]) if h["hiz"] >= MIN_HIZ else "duruyor"}
                     for i, h in sorted(d["hareket"].items())],
                    hide_index=True, width="stretch")
    return time.perf_counter() - t0, uyku


if sonuc is None or tekrar:
    try:
        sure, uyku = _canli_oynat()
        cikti = son_cikti()
        ist = son_istatistik()
        if sure - uyku > 0:  # track.py'nin FPS'i beklemeyi de içerir; bekleme hariç hesapla
            ist["fps"] = round(ist["kare"] / (sure - uyku), 2)
    except Exception as e:  # noqa: BLE001 — arayüzde hatayı göster, çökme
        st.error(f"İşleme sırasında hata: {e}")
        st.stop()
    # Aynı video+tracker aynı dosyaya yazılır; farklı conf'lar birbirini ezmesin diye bellekte tut
    sonuc = {"video": Path(cikti).read_bytes(), "ad": Path(cikti).name,
             "yol": str(cikti), "sure": sure, **ist}
    st.session_state.sonuclar[anahtar] = sonuc
    durum.success("Video bitti. Kayıtlı sonuç aşağıda.")
    k_id.empty(); k_fps.empty(); k_kare.empty(); k_tablo.empty()

st.subheader("Kayıtlı sonuç")
st.video(sonuc["video"], format="video/mp4")
st.download_button("Sonuç videosunu indir", data=sonuc["video"],
                   file_name=sonuc["ad"], mime="video/mp4")
st.subheader("Metrikler")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Benzersiz İHA (ID) sayısı", sonuc["benzersiz_id"])
m2.metric("Ortalama işleme FPS", f"{sonuc['fps']:.1f}",
          help="Bekleme hariç: model + takip + çizim + ekrana gönderme hızı.")
m3.metric("Toplam süre", f"{sonuc['sure']:.1f} sn",
          help="Canlı oynatmada video kendi hızında gösterildiği için ≈ video süresi.")
m4.metric("Kare sayısı", sonuc["kare"])
st.caption(f"Çıktı dosyası: `{sonuc['yol']}` · Takip: {tracker_adi} · Güven eşiği: {conf:.2f}")
