"""SAHİBİ: Kişi 3 (Takip & Arayüz)

Streamlit demo arayüzü — "yer kontrol istasyonu" (GCS) görünümünde İHA tespit ve takip:
arşivden video seç / dosya yükle / canlı kamera → seçildiği anda kendi hızında canlı takip
(solda HUD'lu sensör görüntüsü, sağda telemetri + hedef listesi) → kaydı izle / indir.
Takip mantığı scripts/track.py içindedir (takip_akisi üreteci; run_tracking de bunu kullanır);
burada sadece import edilip çağrılır. Tema: .streamlit/config.toml + aşağıdaki CSS.

Çalıştırma (repo kökünden, venv aktifken):
    streamlit run app.py
"""
import hashlib
import queue
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import streamlit as st

from scripts.track import MIN_HIZ, _cihaz_sec, takip_akisi

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "models" / "weights" / "best.pt"
FALLBACK_WEIGHTS = "yolo11n.pt"
# Ekibin eğittiği ağırlıklar (dosya adı -> mimari); diğer .pt dosyaları "deneme modeli" sayılır
EKIP_MODELLERI = {"best.pt": "YOLO11n", "best_s.pt": "YOLO11s"}
VIDEO_DIR = ROOT / "data" / "videos"
UPLOAD_DIR = Path(tempfile.gettempdir()) / "iha_takip_yuklenen"
VIDEO_TURLERI = ["mp4", "avi", "mov"]
EKRAN_GENISLIGI = 960  # canlı görüntü için en fazla piksel genişliği
EKRAN_FPS = 30         # canlı görüntü hedefi; daha yüksek FPS'li videolarda kareler seyreltilir
JPEG_KALITE = 80
KUYRUK_KARE = 60       # işleme ile ekran arasındaki tampon (kare)
BASLANGIC_TAMPON = 0.3 # sn; ilk karelerde işleme dalgalanmasını emmek için
METRIK_ARALIGI = 0.5   # sn; telemetri/hedef listesi güncelleme aralığı
TRACKERLAR = {"ByteTrack": "bytetrack.yaml", "BoT-SORT": "botsort.yaml"}
KAYNAKLAR = ["ARŞİV", "DOSYA YÜKLE", "CANLI KAMERA"]

# HUD renkleri (BGR) — yalnızca ekran görüntüsüne çizilir, kayıt videosu temiz kalır
HUD_YESIL = (83, 211, 57)
HUD_KIRMIZI = (60, 60, 255)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&display=swap');
.stApp {
  background-color: #040805;
  background-image:
    linear-gradient(rgba(57,211,83,.035) 1px, transparent 1px),
    linear-gradient(90deg, rgba(57,211,83,.035) 1px, transparent 1px);
  background-size: 36px 36px;
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.0rem; padding-bottom: 1rem; max-width: 100%; }
h1, h2, h3, h4 { text-transform: uppercase; letter-spacing: .14em; color: #39d353 !important; }
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { font-size: .95rem !important; }
label, [data-testid="stWidgetLabel"] p { text-transform: uppercase; letter-spacing: .08em;
  font-size: .78rem !important; color: #7fc28d !important; }

/* Üst durum çubuğu */
.gcs-bar { display: flex; align-items: center; justify-content: space-between; gap: 12px;
  border: 1px solid #1d4d2a; background: linear-gradient(180deg, #0b1d10 0%, #050c07 100%);
  padding: 10px 16px; margin-bottom: 12px; box-shadow: 0 0 18px rgba(57,211,83,.10) inset; }
.gcs-baslik { color: #39d353; font-size: 1.25rem; letter-spacing: .22em; text-shadow: 0 0 8px rgba(57,211,83,.55); }
.gcs-alt { color: #5f9e6c; font-size: .72rem; letter-spacing: .18em; margin-top: 2px; }
.gcs-chips { display: flex; flex-wrap: wrap; gap: 6px; justify-content: flex-end; }
.gcs-chip { border: 1px solid #1d4d2a; padding: 3px 9px; font-size: .72rem; color: #9fd8aa;
  letter-spacing: .1em; background: rgba(5,12,7,.8); white-space: nowrap; }
.gcs-chip b { color: #c8f7d0; font-weight: normal; }
.lamba { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px;
  background: #39d353; box-shadow: 0 0 7px #39d353; vertical-align: middle; }
.lamba.sari { background: #e6c84a; box-shadow: 0 0 7px #e6c84a; }
.lamba.kirmizi { background: #ff4d4d; box-shadow: 0 0 7px #ff4d4d; animation: yanip 1s steps(2) infinite; }
@keyframes yanip { 50% { opacity: .15; } }

/* Panel başlıkları */
.gcs-panel { color: #39d353; border-bottom: 1px solid #1d4d2a; font-size: .8rem;
  letter-spacing: .24em; padding: 3px 0 5px; margin: 2px 0 8px; }
.gcs-panel span { color: #4f8a5b; float: right; letter-spacing: .1em; }

/* Telemetri */
.gcs-tel { border: 1px solid #1d4d2a; background: rgba(6,16,10,.85); padding: 6px 10px; }
.gcs-tel .s { display: flex; justify-content: space-between; padding: 4px 0;
  border-bottom: 1px dashed #13331c; font-size: .8rem; }
.gcs-tel .s:last-child { border-bottom: none; }
.gcs-tel .k { color: #6fae7c; letter-spacing: .08em; }
.gcs-tel .v { color: #c8f7d0; }
.gcs-tel .v.buyuk { color: #39d353; font-size: 1.35rem; text-shadow: 0 0 8px rgba(57,211,83,.5); }

/* Hedef listesi */
.gcs-hedef { width: 100%; border-collapse: collapse; font-size: .78rem; border: 1px solid #1d4d2a;
  background: rgba(6,16,10,.85); }
.gcs-hedef th { color: #39d353; text-align: left; padding: 4px 6px; border-bottom: 1px solid #2e7d3f;
  letter-spacing: .1em; font-weight: normal; }
.gcs-hedef td { padding: 3px 6px; border-bottom: 1px dashed #13331c; color: #c8f7d0; }
.gcs-hedef td.ok { color: #39d353; font-size: 1rem; }
.gcs-bos { border: 1px dashed #1d4d2a; color: #4f8a5b; text-align: center; padding: 10px;
  font-size: .78rem; letter-spacing: .15em; }

/* Görüntü / video çerçevesi */
[data-testid="stImage"] img, [data-testid="stVideo"] video {
  border: 1px solid #2e7d3f; box-shadow: 0 0 14px rgba(57,211,83,.22); }
.gcs-bekle { border: 1px solid #1d4d2a; height: 360px; display: flex; align-items: center;
  justify-content: center; color: #4f8a5b; letter-spacing: .25em; font-size: .85rem;
  background: repeating-linear-gradient(0deg, rgba(57,211,83,.04) 0 2px, transparent 2px 4px); }

/* Kenar çubuğu notları */
.gcs-not { border: 1px solid #1d4d2a; border-left: 3px solid #39d353; padding: 8px 10px;
  font-size: .75rem; letter-spacing: .1em; color: #9fd8aa; background: rgba(6,16,10,.85); }
.gcs-not.sari { border-left-color: #e6c84a; color: #e6d98a; }
.gcs-not.kirmizi { border-left-color: #ff4d4d; color: #ffb3b3; }
.gcs-not div { color: #7fa889; margin-top: 4px; letter-spacing: .04em; }

/* Durum satırı */
.gcs-durum { font-size: .78rem; letter-spacing: .12em; color: #9fd8aa; padding: 4px 0; }

/* Butonlar */
.stButton button, .stDownloadButton button { border: 1px solid #39d353; background: transparent;
  color: #39d353; text-transform: uppercase; letter-spacing: .14em; }
.stButton button:hover, .stDownloadButton button:hover { background: rgba(57,211,83,.12);
  color: #b6ffc2; border-color: #b6ffc2; }
.stButton button[kind="primary"] { background: #39d353; color: #031006; }
.stButton button[kind="primary"]:hover { background: #5cf078; color: #031006; }
[data-testid="stAlert"] { border-left: 3px solid #39d353; }
[data-testid="stExpander"] summary p { text-transform: uppercase; letter-spacing: .14em; font-size: .78rem; }
</style>
"""

st.set_page_config(page_title="İHA GCS — Tespit ve Takip", layout="wide", page_icon="🛰️")
st.markdown(CSS, unsafe_allow_html=True)

if "sonuclar" not in st.session_state:
    st.session_state.sonuclar = {}  # önbellek: (video_özeti, conf, tracker, weights, vektor) -> sonuç


# --- Görünüm yardımcıları ----------------------------------------------------
def _panel(baslik: str, sag: str = "") -> str:
    return f'<div class="gcs-panel">▌ {baslik}<span>{sag}</span></div>'


def _telemetri_html(satirlar) -> str:
    """[(etiket, değer, büyük_mü), ...] → telemetri paneli."""
    govde = "".join(
        f'<div class="s"><span class="k">{k}</span><span class="v{" buyuk" if b else ""}">{v}</span></div>'
        for k, v, b in satirlar)
    return f'<div class="gcs-tel">{govde}</div>'


OKLAR = ["→", "↗", "↑", "↖", "←", "↙", "↓", "↘"]
YONLER = ["DOĞU", "KD", "KUZEY", "KB", "BATI", "GB", "GÜNEY", "GD"]  # görüntü düzleminde (yukarı=K)


def _sektor(aci: float) -> int:
    return int(((aci + 22.5) % 360) // 45)


def _hedef_html(hareket: dict) -> str:
    """Aktif izler: ID, hız, yön açısı, rota oku."""
    if not hareket:
        return '<div class="gcs-bos">— TEMAS YOK —</div>'
    satirlar = []
    for i, h in sorted(hareket.items()):
        if h["hiz"] >= MIN_HIZ:
            s = _sektor(h["aci"])
            ok, rota, aci = OKLAR[s], YONLER[s], f'{h["aci"]:03.0f}°'
        else:
            ok, rota, aci = "■", "SABİT", "—"
        satirlar.append(f'<tr><td>TGT-{i:03d}</td><td>{h["hiz"]:.0f}</td><td>{aci}</td>'
                        f'<td class="ok">{ok}</td><td>{rota}</td></tr>')
    return ('<table class="gcs-hedef"><tr><th>İZ</th><th>HIZ px/s</th><th>YÖN</th><th></th>'
            f'<th>ROTA</th></tr>{"".join(satirlar)}</table>')


def _not_html(renk: str, baslik: str, metin: str) -> str:
    return (f'<div class="gcs-not {renk}"><span class="lamba {renk}"></span>{baslik}'
            f'<div>{metin}</div></div>')


def _bekle_html(metin: str) -> str:
    return f'<div class="gcs-bekle">{metin}</div>'


def _ascii(metin: str, n: int = 28) -> str:
    """cv2.putText Türkçe karakter çizemez: HUD metni için ASCII'ye indir."""
    tablo = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    return metin.translate(tablo).encode("ascii", "ignore").decode()[:n]


def _hud(kare, d: dict, etiket: str, canli: bool):
    """Ekran karesine yer kontrol istasyonu HUD'u çizer (köşe çerçeveleri, bilgi satırları)."""
    h, w = kare.shape[:2]
    kare[::3] = (kare[::3] * 0.86).astype(kare.dtype)  # hafif tarama çizgisi efekti
    m, L = 14, max(24, w // 22)
    for (x, y, dx, dy) in ((m, m, 1, 1), (w - m, m, -1, 1), (m, h - m, 1, -1), (w - m, h - m, -1, -1)):
        cv2.line(kare, (x, y), (x + dx * L, y), HUD_YESIL, 2, cv2.LINE_AA)
        cv2.line(kare, (x, y), (x, y + dy * L), HUD_YESIL, 2, cv2.LINE_AA)
    fs = max(0.5, w / 1280 * 0.62)

    def yaz(metin, x, y, renk=HUD_YESIL):
        cv2.putText(kare, metin, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(kare, metin, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, renk, 1, cv2.LINE_AA)

    ust, alt = m + L // 2 + 10, h - m - 10
    yaz(f"{etiket}", m + 10, ust)
    saat = datetime.now(timezone.utc).strftime("%H:%M:%S") + "Z"
    (tw, _), _ = cv2.getTextSize(saat, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    yaz(saat, w - m - 10 - tw, ust)
    if canli and int(time.time() * 2) % 2 == 0:  # yanıp sönen REC
        cv2.circle(kare, (w - m - 22 - tw, ust - 5), 5, HUD_KIRMIZI, -1, cv2.LINE_AA)
    kare_bilgi = f"FRM {d['no']}" + (f"/{d['toplam']}" if d["toplam"] else "")
    yaz(f"TGT {len(d['hareket']):02d}  UNQ {d['benzersiz_id']:02d}  {kare_bilgi}", m + 10, alt)
    sag = f"PROC {d['fps']:.0f} FPS"
    (tw, _), _ = cv2.getTextSize(sag, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    yaz(sag, w - m - 10 - tw, alt)
    return kare


# --- Kenar çubuğu: görev parametreleri ---------------------------------------
with st.sidebar:
    st.markdown("## ◆ GÖREV PARAMETRELERİ")
    st.markdown(_panel("TESPİT"), unsafe_allow_html=True)
    conf = st.slider("Güven eşiği (conf)", min_value=0.1, max_value=0.9, value=0.25, step=0.05)
    st.markdown(_panel("İZ TAKİBİ"), unsafe_allow_html=True)
    tracker_adi = st.radio("Algoritma", list(TRACKERLAR.keys()), horizontal=True)
    tracker = TRACKERLAR[tracker_adi]
    dongu = st.toggle("Otomatik döngü", value=True, key="dongu",
                      help="Arşiv/dosya videosu bitince canlı işleme otomatik olarak baştan başlar.")
    vektor = st.toggle("Hareket vektörü", value=True,
                       help="Her İHA'ya Kalman filtresinin hız tahmininden yön + hız oku çizer "
                            "(ok ucu ≈ 0.5 sn sonraki tahmini konum).")

    st.markdown(_panel("MODEL"), unsafe_allow_html=True)
    # models/weights/ içindeki tüm .pt dosyaları seçilebilir; best.pt varsa varsayılan odur
    secenekler = sorted(WEIGHTS.parent.glob("*.pt"), key=lambda p: (p != WEIGHTS, p.name)) \
        if WEIGHTS.parent.is_dir() else []
    if secenekler:
        secili = st.selectbox("Ağırlık dosyası", secenekler, format_func=lambda p: p.name)
        weights = str(secili)
        if secili.name in EKIP_MODELLERI:
            model_durum = ("yesil", "EĞİTİLMİŞ")
            st.markdown(_not_html("yesil", "EKİP MODELİ",
                                  f"{secili.name} ({EKIP_MODELLERI[secili.name]})"), unsafe_allow_html=True)
        else:
            model_durum = ("sari", "DENEME")
            st.markdown(_not_html("sari", "DENEME MODELİ", "Ekibin modeli değil; yalnızca deneme amaçlı."),
                        unsafe_allow_html=True)
    else:
        weights = FALLBACK_WEIGHTS
        model_durum = ("kirmizi", "COCO")
        st.markdown(_not_html("kirmizi", "EĞİTİLMİŞ MODEL YOK",
                              "yolo11n.pt kullanılıyor (COCO, drone sınıfı yok)."), unsafe_allow_html=True)

# --- Üst durum çubuğu --------------------------------------------------------
_lamba, _mdurum = model_durum
st.markdown(f"""
<div class="gcs-bar">
  <div>
    <div class="gcs-baslik">◉ İHA TESPİT &amp; TAKİP</div>
    <div class="gcs-alt">YER KONTROL İSTASYONU · YOLO11 + {tracker_adi.upper()} · KALMAN HAREKET KESTİRİMİ</div>
  </div>
  <div class="gcs-chips">
    <span class="gcs-chip"><span class="lamba"></span>SİSTEM <b>ÇEVRİMİÇİ</b></span>
    <span class="gcs-chip"><span class="lamba {_lamba}"></span>MODEL <b>{Path(weights).stem.upper()} · {_mdurum}</b></span>
    <span class="gcs-chip">CİHAZ <b>{_cihaz_sec().upper()}</b></span>
    <span class="gcs-chip">EŞİK <b>{conf:.2f}</b></span>
    <span class="gcs-chip">UTC <b>{datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")}</b></span>
  </div>
</div>
""", unsafe_allow_html=True)


# --- Arka plan işleme --------------------------------------------------------
def _kuyruga_koy(kuyruk: queue.Queue, mesaj, dur: threading.Event, eskiyi_at: bool) -> None:
    """Dosya modunda kuyruk boşalana kadar bekler (geri basınç). Canlı modda (webcam) en eski
    kareyi atar: ekran hep en güncel kareyi göstersin, gecikme birikmesin."""
    while not dur.is_set():
        try:
            kuyruk.put(mesaj, timeout=0.1)
            return
        except queue.Full:
            if eskiyi_at:
                try:
                    kuyruk.get_nowait()
                except queue.Empty:
                    pass


def _uretici(kuyruk: queue.Queue, dur: threading.Event, ayar: dict, hud_etiket: str,
             canli_kaynak: bool = False, kutu: dict | None = None):
    """Arka plan iş parçacığı: kareleri işler, ekran için küçültüp HUD çizer, JPEG'e çevirir,
    kuyruğa koyar.

    Ekrana basma (Streamlit) ile model/takip ayrı iş parçacıklarında çalıştığı için yavaş bir
    kare görüntüyü dondurmaz. Kuyruk doluysa bekler (geri basınç); `dur` gelince temiz kapanır.
    Kuyruğa son olarak ("bitti", çıktı_yolu, istatistik, meşgul_süre) ya da ("hata", e) konur.
    Sonuçlar track.py'nin modül düzeyi son_*() fonksiyonlarından değil, bu oturumun kendi son
    karesinden alınır (iki sekme aynı anda işlerse birbirinin sonucunu almasın diye).
    canli_kaynak=True (webcam): kuyrukta eski kare atılır; durdurulunca kayıt track.py'de
    tamamlanır ve sonuç `kutu` sözlüğüne yazılır (ana iş parçacığı oradan okur).
    HUD yalnızca ekrana giden kopyaya çizilir; kayıt videosu temiz kalır.
    """
    mesgul = 0.0  # kuyrukta bekleme hariç işleme süresi
    son = None
    akis = takip_akisi(**ayar)
    try:
        t = time.perf_counter()
        for d in akis:
            kare = d["kare"]
            if kare.shape[1] > EKRAN_GENISLIGI:  # tarayıcıya giden veriyi küçült
                olcek = EKRAN_GENISLIGI / kare.shape[1]
                kare = cv2.resize(kare, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
            else:
                kare = kare.copy()  # kayda giden kareye HUD çizilmesin
            _hud(kare, d, hud_etiket, canli_kaynak)
            d["jpeg"] = cv2.imencode(".jpg", kare, [cv2.IMWRITE_JPEG_QUALITY, JPEG_KALITE])[1].tobytes()
            d["kare"] = None  # büyük diziyi kuyrukta taşıma
            son = d
            mesgul += time.perf_counter() - t
            _kuyruga_koy(kuyruk, ("kare", d), dur, eskiyi_at=canli_kaynak)
            if dur.is_set():
                return
            t = time.perf_counter()
        if son is None:
            raise RuntimeError("Videodan hiç kare okunamadı.")
        ist = {"benzersiz_id": son["benzersiz_id"], "kare": son["no"],
               "fps": round(son["no"] / mesgul, 2) if mesgul > 0 else 0.0}
        _kuyruga_koy(kuyruk, ("bitti", son["cikti"], ist, mesgul), dur, eskiyi_at=True)
    except Exception as e:  # noqa: BLE001 — hatayı ana iş parçacığına ilet
        _kuyruga_koy(kuyruk, ("hata", e), dur, eskiyi_at=True)
        if kutu is not None:
            kutu["hata"] = e
    finally:
        try:
            akis.close()  # dosya: yarım kaydı siler; webcam: kaydı tamamlar + kamerayı bırakır
        except Exception as e:  # noqa: BLE001
            if kutu is not None:
                kutu["hata"] = e
        else:
            if kutu is not None and son is not None:
                kutu.update(cikti=son["cikti"], benzersiz_id=son["benzersiz_id"], kare=son["no"],
                            fps=round(son["no"] / mesgul, 2) if mesgul > 0 else 0.0)


def _canli_telemetri(d: dict, sure_sn: float, kaynak_metin: str, ekran_fps: float | None = None):
    satirlar = [
        ("AKTİF HEDEF", f'{len(d["hareket"]):02d}', True),
        ("BENZERSİZ İZ", f'{d["benzersiz_id"]:02d}', True),
        ("KAYNAK", kaynak_metin, False),
        ("GÖREV SÜRESİ", f"{sure_sn:6.1f} sn", False),
        ("KARE", f'{d["no"]}' + (f'/{d["toplam"]}' if d["toplam"] else ""), False),
        ("İŞLEME HIZI", f'{d["fps"]:.1f} FPS', False),
    ]
    if ekran_fps is not None:
        satirlar.append(("KAYNAK / EKRAN", f'{d["giris_fps"]:.0f} / {ekran_fps:.0f} FPS', False))
    satirlar += [("ALGORİTMA", tracker_adi.upper(), False), ("EŞİK", f"{conf:.2f}", False)]
    return _telemetri_html(satirlar)


def _ozet_telemetri(sonuc: dict, ek=()):
    return _telemetri_html([
        ("BENZERSİZ İZ", f'{sonuc["benzersiz_id"]:02d}', True),
        ("İŞLEME HIZI", f'{sonuc["fps"]:.1f} FPS', True),
        ("KARE", f'{sonuc["kare"]}', False),
        *ek,
        ("ALGORİTMA", tracker_adi.upper(), False),
        ("EŞİK", f"{conf:.2f}", False),
    ])


# --- Canlı kamera ------------------------------------------------------------
def _webcam_durdur_bekle(saniye: float = 15.0):
    """Önceki webcam işini durdurur ve kaydın tamamlanmasını bekler (kamera serbest kalsın)."""
    is_ = st.session_state.get("wc_is")
    if is_ is None:
        return None
    thread, dur, kutu = is_
    dur.set()
    thread.join(timeout=saniye)
    st.session_state.wc_is = None
    return kutu


def _webcam_bolumu():
    """Webcam'den canlı tespit + takip. Başlat → canlı görüntü; Durdur → kayıt + özet."""
    st.session_state.setdefault("wc_aktif", False)
    st.session_state.setdefault("wc_is", None)

    def _baslat():
        st.session_state.wc_aktif = True
        st.session_state.wc_sonuc = None

    def _durdur():
        st.session_state.wc_aktif = False

    c1, c2, c3 = st.columns([1, 1, 3])
    kamera = c1.number_input("Kamera no", min_value=0, max_value=9, value=0, step=1,
                             help="Dahili kamera genelde 0; harici/telefon kamerası 1, 2 ...",
                             disabled=st.session_state.wc_aktif)
    if st.session_state.wc_aktif:
        c2.button("⏹ GÖREVİ DURDUR", type="primary", on_click=_durdur, width="stretch")
    else:
        c2.button("▶ GÖREVİ BAŞLAT", type="primary", on_click=_baslat, width="stretch")
    c3.markdown('<div class="gcs-durum">İlk açılışta macOS kamera izni isteyebilir '
                '(Terminal / Python için izin verin).</div>', unsafe_allow_html=True)

    sol, sag = st.columns([3, 1], gap="medium")

    if not st.session_state.wc_aktif:
        kutu = _webcam_durdur_bekle()  # Durdur'a basıldıysa önceki işi kapat, sonucu al
        if kutu is not None:
            if "hata" in kutu:
                st.error(f"Kamera hatası: {kutu['hata']}")
            elif "cikti" in kutu and Path(kutu["cikti"]).exists():
                st.session_state.wc_sonuc = dict(kutu, video=Path(kutu["cikti"]).read_bytes(),
                                                 sure=st.session_state.get("wc_sure", 0.0))
        sonuc = st.session_state.get("wc_sonuc")
        with sol:
            st.markdown(_panel("GÖREV KAYDI", "CAM-%d" % int(kamera)), unsafe_allow_html=True)
            if sonuc:
                st.video(sonuc["video"], format="video/mp4")
            else:
                st.markdown(_bekle_html("SENSÖR BEKLEMEDE — GÖREVİ BAŞLATIN"), unsafe_allow_html=True)
        with sag:
            st.markdown(_panel("GÖREV ÖZETİ"), unsafe_allow_html=True)
            if sonuc:
                st.markdown(_ozet_telemetri(sonuc, [("SÜRE", f'{sonuc["sure"]:.1f} sn', False)]),
                            unsafe_allow_html=True)
                st.download_button("⬇ KAYDI İNDİR", data=sonuc["video"],
                                   file_name=Path(sonuc["cikti"]).name, mime="video/mp4",
                                   width="stretch")
            else:
                st.markdown('<div class="gcs-bos">— VERİ YOK —</div>', unsafe_allow_html=True)
        return

    _webcam_durdur_bekle()  # ayar değişip sayfa yenilendiyse eski işi kapat (kamera meşgul kalmasın)

    with sol:
        st.markdown(_panel("SENSÖR BESLEMESİ", f"CAM-{int(kamera)} · ● CANLI"), unsafe_allow_html=True)
        canli_alan = st.empty()
        durum_alan = st.empty()
    with sag:
        st.markdown(_panel("TELEMETRİ"), unsafe_allow_html=True)
        tel = st.empty()
        st.markdown(_panel("HEDEF LİSTESİ"), unsafe_allow_html=True)
        tablo = st.empty()

    kuyruk = queue.Queue(maxsize=2)
    dur = threading.Event()
    kutu = {}
    ayar = dict(source=str(int(kamera)), weights=weights, conf=conf, tracker=tracker, vektor=vektor)
    thread = threading.Thread(target=_uretici, args=(kuyruk, dur, ayar, f"CAM-{int(kamera)} // LIVE"),
                              kwargs={"canli_kaynak": True, "kutu": kutu}, daemon=True)
    st.session_state.wc_is = (thread, dur, kutu)
    thread.start()

    canli_alan.markdown(_bekle_html("KAMERA AÇILIYOR · MODEL YÜKLENİYOR"), unsafe_allow_html=True)
    t0 = time.perf_counter()
    son_ekran = son_metrik = 0.0
    try:
        while True:
            try:
                mesaj = kuyruk.get(timeout=0.5)
            except queue.Empty:
                if not thread.is_alive():
                    break
                continue
            if mesaj[0] in ("hata", "bitti"):  # hata ya da kamera akışı kendiliğinden bitti
                break
            d = mesaj[1]
            simdi = time.perf_counter()
            if simdi - son_ekran < 1.0 / EKRAN_FPS:
                continue
            son_ekran = simdi
            canli_alan.image(d["jpeg"], width="stretch")
            st.session_state.wc_sure = simdi - t0
            if simdi - son_metrik > METRIK_ARALIGI:
                son_metrik = simdi
                durum_alan.markdown(
                    f'<div class="gcs-durum"><span class="lamba kirmizi"></span>CANLI · '
                    f'{simdi - t0:.0f} sn · CAM-{int(kamera)}</div>', unsafe_allow_html=True)
                tel.markdown(_canli_telemetri(d, simdi - t0, f"CAM-{int(kamera)}"),
                             unsafe_allow_html=True)
                tablo.markdown(_hedef_html(d["hareket"]), unsafe_allow_html=True)
    finally:
        dur.set()  # Durdur / sayfa yenileme: arka plan işi kaydı tamamlayıp kamerayı bırakır
    # Buraya ancak kamera kendiliğinden kapanınca/hata olunca gelinir (hata kutuda, özette gösterilir)
    st.session_state.wc_aktif = False
    st.rerun()


# --- Kaynak seçimi -----------------------------------------------------------
hazir = sorted(p for p in VIDEO_DIR.glob("*") if p.suffix.lower().lstrip(".") in VIDEO_TURLERI) \
    if VIDEO_DIR.is_dir() else []

k1, k2 = st.columns([2, 3])
kaynak_tipi = k1.radio("Sensör kaynağı", KAYNAKLAR, index=0 if hazir else 1, horizontal=True)

video_yolu, video_ozeti = None, None
if kaynak_tipi == "CANLI KAMERA":
    _webcam_bolumu()
    st.stop()
elif kaynak_tipi == "ARŞİV":
    if hazir:
        secim = k2.selectbox("Arşiv kaydı (data/videos/)", hazir, format_func=lambda p: p.name)
        video_yolu = secim
        s = secim.stat()
        video_ozeti = f"{secim.resolve()}|{s.st_size}|{s.st_mtime_ns}"
    else:
        k2.info("`data/videos/` içinde video yok. Drive'daki `videolar/` klasöründen "
                "indirip buraya koyun ya da dosya yükleyin.")
else:
    yuklenen = k2.file_uploader("Video yükle", type=VIDEO_TURLERI)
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
    sol, sag = st.columns([3, 1], gap="medium")
    sol.markdown(_panel("SENSÖR BESLEMESİ") + _bekle_html("KAYNAK BEKLENİYOR"), unsafe_allow_html=True)
    sag.markdown(_panel("TELEMETRİ") + '<div class="gcs-bos">— VERİ YOK —</div>', unsafe_allow_html=True)
    st.stop()

# --- Arşiv / dosya: canlı oynatma --------------------------------------------
anahtar = (video_ozeti, round(conf, 2), tracker, weights, vektor)
sonuc = st.session_state.sonuclar.get(anahtar)
kaynak_adi = Path(video_yolu).name
hud_etiket = f"SRC {_ascii(Path(video_yolu).stem.upper())}"

sol, sag = st.columns([3, 1], gap="medium")
with sol:
    baslik_alan = st.empty()
    canli = st.empty()
    durum = st.empty()
with sag:
    st.markdown(_panel("TELEMETRİ"), unsafe_allow_html=True)
    tel = st.empty()
    st.markdown(_panel("HEDEF LİSTESİ"), unsafe_allow_html=True)
    k_tablo = st.empty()
    aksiyon = st.container()


def _canli_oynat(tur: int = 0):
    """Video seçilir seçilmez kareleri işleyip videonun kendi hızında gösterir.

    İşleme arka planda yapılır; bu döngü sadece zamanı gelen kareyi ekrana basar. Ekran en
    fazla EKRAN_FPS kez/sn güncellenir (60 FPS videoda tarayıcıyı boğmamak için); geride
    kalınırsa eski kareler atlanır. Kayıt videosuna her durumda bütün kareler yazılır.
    """
    kuyruk = queue.Queue(maxsize=KUYRUK_KARE)
    dur = threading.Event()
    ayar = dict(source=video_yolu, weights=weights, conf=conf, tracker=tracker, vektor=vektor)
    is_parcacigi = threading.Thread(target=_uretici, args=(kuyruk, dur, ayar, hud_etiket), daemon=True)
    is_parcacigi.start()

    t0 = None            # ilk kare gelince saat başlar (model yükleme süresi sayılmaz)
    son_metrik = 0.0
    gosterilen = 0
    try:
        while True:
            mesaj = kuyruk.get()
            if mesaj[0] == "hata":
                raise mesaj[1]
            if mesaj[0] == "bitti":
                _, cikti, ist, mesgul = mesaj
                return cikti, ist, mesgul, time.perf_counter() - (t0 or time.perf_counter()), gosterilen
            d = mesaj[1]
            fps = d["giris_fps"]
            if t0 is None:
                t0 = time.perf_counter() + BASLANGIC_TAMPON
            hedef = t0 + (d["no"] - 1) / fps  # bu karenin ekranda görünmesi gereken an
            simdi = time.perf_counter()
            son_kare = bool(d["toplam"]) and d["no"] >= d["toplam"]
            if simdi < hedef:
                time.sleep(hedef - simdi)
            elif simdi - hedef > 1.0 / fps and not kuyruk.empty() and not son_kare:
                continue  # gerideyiz ve sırada yeni kare var: bunu atla
            # Ekran hızı sınırı: eşit aralıklı seyreltme (60 FPS -> her 2. kare) akıcı görünür;
            # saate dayalı sınır ms'lik oynamalarda gereksiz kare atıyordu.
            adim = max(1, round(fps / EKRAN_FPS))
            if (d["no"] - 1) % adim and not son_kare:
                continue
            simdi = time.perf_counter()
            canli.image(d["jpeg"], width="stretch")
            gosterilen += 1
            if simdi - son_metrik > METRIK_ARALIGI or son_kare:
                son_metrik = simdi
                sn, top = d["no"] / fps, (d["toplam"] or 0) / fps
                yuzde = 100 * d["no"] / d["toplam"] if d["toplam"] else 0
                durum.markdown(
                    f'<div class="gcs-durum"><span class="lamba kirmizi"></span>OYNATILIYOR · '
                    f'T+{sn:05.1f} / {top:05.1f} sn · %{yuzde:.0f}'
                    f'{f" · DÖNGÜ #{tur}" if tur else ""}</div>', unsafe_allow_html=True)
                tel.markdown(_canli_telemetri(d, sn, "ARŞİV", fps / adim), unsafe_allow_html=True)
                k_tablo.markdown(_hedef_html(d["hareket"]), unsafe_allow_html=True)
    finally:
        dur.set()  # sayfa yenilenir/ayar değişirse arka plan işini durdur


def _sonucu_kaydet(cikti, ist, sure, gosterilen) -> dict:
    # Aynı video+tracker aynı dosyaya yazılır; farklı conf'lar birbirini ezmesin diye bellekte tut
    s = {"video": Path(cikti).read_bytes(), "ad": Path(cikti).name,
         "yol": str(cikti), "sure": sure, "gosterilen": gosterilen, **ist}
    st.session_state.sonuclar[anahtar] = s
    return s


if dongu:
    # Döngü modu: video bitince baştan canlı işlenir; ilk turdan sonra kayıt indirilebilir.
    # Ayar değişir ya da anahtar kapatılırsa Streamlit sayfayı yeniden çalıştırır ve döngü biter.
    baslik_alan.markdown(_panel("SENSÖR BESLEMESİ", f"{kaynak_adi} · ● CANLI İŞLEME · DÖNGÜ"),
                         unsafe_allow_html=True)
    canli.markdown(_bekle_html("MODEL YÜKLENİYOR · İZ TAKİBİ BAŞLATILIYOR"), unsafe_allow_html=True)
    indir_alan = aksiyon.empty()
    tur = 0
    while True:
        tur += 1
        if sonuc is not None:
            indir_alan.download_button("⬇ KAYDI İNDİR", data=sonuc["video"], file_name=sonuc["ad"],
                                       mime="video/mp4", width="stretch", key=f"indir_{tur}")
        try:
            cikti, ist, mesgul, sure, gosterilen = _canli_oynat(tur)
        except Exception as e:  # noqa: BLE001 — arayüzde hatayı göster, çökme
            st.error(f"İşleme sırasında hata: {e}")
            st.stop()
        sonuc = _sonucu_kaydet(cikti, ist, sure, gosterilen)
        durum.markdown(f'<div class="gcs-durum"><span class="lamba"></span>TUR #{tur} TAMAMLANDI · '
                       f'BAŞTAN BAŞLATILIYOR...</div>', unsafe_allow_html=True)
        time.sleep(0.8)

tekrar = False
if sonuc is not None:
    tekrar = aksiyon.button("▶ CANLI TEKRAR OYNAT", width="stretch",
                            help="Bu video + ayarlar zaten işlendi. Canlı akışı yeniden görmek için bas.")

if sonuc is None or tekrar:
    baslik_alan.markdown(_panel("SENSÖR BESLEMESİ", f"{kaynak_adi} · ● CANLI İŞLEME"),
                         unsafe_allow_html=True)
    canli.markdown(_bekle_html("MODEL YÜKLENİYOR · İZ TAKİBİ BAŞLATILIYOR"), unsafe_allow_html=True)
    try:
        cikti, ist, mesgul, sure, gosterilen = _canli_oynat()  # ist["fps"]: bekleme hariç
    except Exception as e:  # noqa: BLE001 — arayüzde hatayı göster, çökme
        st.error(f"İşleme sırasında hata: {e}")
        st.stop()
    sonuc = _sonucu_kaydet(cikti, ist, sure, gosterilen)
    st.session_state.son_mesaj = (f"GÖREV TAMAMLANDI · {gosterilen} kare ekrana basıldı "
                                  f"({gosterilen / sure if sure > 0 else 0:.1f} FPS) · {sure:.1f} sn")
    st.rerun()  # sonuç görünümüne geç

# Sonuç görünümü: solda kayıt, sağda görev özeti
baslik_alan.markdown(_panel("GÖREV KAYDI", kaynak_adi), unsafe_allow_html=True)
canli.video(sonuc["video"], format="video/mp4")
mesaj = st.session_state.pop("son_mesaj", None)
durum.markdown(f'<div class="gcs-durum"><span class="lamba"></span>'
               f'{mesaj or "KAYITLI SONUÇ (ÖNBELLEK)"}</div>', unsafe_allow_html=True)
tel.markdown(_ozet_telemetri(sonuc, [("SÜRE", f'{sonuc["sure"]:.1f} sn', False)]),
             unsafe_allow_html=True)
k_tablo.markdown('<div class="gcs-bos">GÖREV SONU — İZLER KAPANDI</div>', unsafe_allow_html=True)
aksiyon.download_button("⬇ KAYDI İNDİR", data=sonuc["video"], file_name=sonuc["ad"],
                        mime="video/mp4", width="stretch")
with st.expander("Ham görüntü (orijinal video)"):
    st.video(str(video_yolu))
st.markdown(f'<div class="gcs-durum">ÇIKTI: {sonuc["yol"]}</div>', unsafe_allow_html=True)
