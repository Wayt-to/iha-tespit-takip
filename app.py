"""SAHİBİ: Kişi 3 (Takip & Arayüz)

Streamlit demo arayüzü: video yükle (ya da data/videos/ içinden seç, ya da webcam) → İHA tespit + takip
→ video yüklenir yüklenmez kendi hızında canlı takip → kayıtlı sonucu izle / indir. Takip mantığı scripts/track.py içindedir
(takip_akisi üreteci; run_tracking de bunu kullanır); burada sadece
import edilip çağrılır.

Çalıştırma (repo kökünden, venv aktifken):
    streamlit run app.py
"""
import hashlib
import queue
import tempfile
import threading
import time
from pathlib import Path

import cv2
import streamlit as st

from scripts.track import MIN_HIZ, takip_akisi

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "models" / "weights" / "best.pt"
FALLBACK_WEIGHTS = "yolo11n.pt"
VIDEO_DIR = ROOT / "data" / "videos"
UPLOAD_DIR = Path(tempfile.gettempdir()) / "iha_takip_yuklenen"
VIDEO_TURLERI = ["mp4", "avi", "mov"]
EKRAN_GENISLIGI = 960  # canlı görüntü için en fazla piksel genişliği
EKRAN_FPS = 30         # canlı görüntü hedefi; daha yüksek FPS'li videolarda kareler seyreltilir
JPEG_KALITE = 80
KUYRUK_KARE = 60       # işleme ile ekran arasındaki tampon (kare)
BASLANGIC_TAMPON = 0.3 # sn; ilk karelerde işleme dalgalanmasını emmek için
METRIK_ARALIGI = 0.5   # sn; metrik/tablo güncelleme aralığı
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

def _yon_adi(aci: float) -> str:
    """0°=sağ, 90°=yukarı açısını 8 yönlü okunur isme çevirir (görüntü düzleminde)."""
    adlar = ["sağa", "sağ-yukarı", "yukarı", "sol-yukarı", "sola", "sol-aşağı", "aşağı", "sağ-aşağı"]
    return adlar[int(((aci + 22.5) % 360) // 45)]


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


def _uretici(kuyruk: queue.Queue, dur: threading.Event, ayar: dict,
             canli_kaynak: bool = False, kutu: dict | None = None):
    """Arka plan iş parçacığı: kareleri işler, ekran için küçültüp JPEG'e çevirir, kuyruğa koyar.

    Ekrana basma (Streamlit) ile model/takip ayrı iş parçacıklarında çalıştığı için yavaş bir
    kare görüntüyü dondurmaz. Kuyruk doluysa bekler (geri basınç); `dur` gelince temiz kapanır.
    Kuyruğa son olarak ("bitti", çıktı_yolu, istatistik, meşgul_süre) ya da ("hata", e) konur.
    Sonuçlar track.py'nin modül düzeyi son_*() fonksiyonlarından değil, bu oturumun kendi son
    karesinden alınır (iki sekme aynı anda işlerse birbirinin sonucunu almasın diye).
    canli_kaynak=True (webcam): kuyrukta eski kare atılır; durdurulunca kayıt track.py'de
    tamamlanır ve sonuç `kutu` sözlüğüne yazılır (ana iş parçacığı oradan okur).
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
    """Webcam'den canlı tespit + takip. Başlat → canlı görüntü; Durdur → kayıt + metrikler."""
    st.session_state.setdefault("wc_aktif", False)
    st.session_state.setdefault("wc_is", None)
    kamera = st.number_input("Kamera numarası", min_value=0, max_value=9, value=0, step=1,
                             help="Dahili kamera genelde 0; harici/telefon kamerası 1, 2 ...",
                             disabled=st.session_state.wc_aktif)
    st.caption("İlk açılışta macOS kamera izni isteyebilir (Terminal / Python için izin verin).")

    def _baslat():
        st.session_state.wc_aktif = True
        st.session_state.wc_sonuc = None

    def _durdur():
        st.session_state.wc_aktif = False

    if not st.session_state.wc_aktif:
        st.button("▶ Webcam'i başlat", type="primary", on_click=_baslat)
        kutu = _webcam_durdur_bekle()  # Durdur'a basıldıysa önceki işi kapat, sonucu al
        if kutu is not None:
            if "hata" in kutu:
                st.error(f"Webcam hatası: {kutu['hata']}")
            elif "cikti" in kutu and Path(kutu["cikti"]).exists():
                st.session_state.wc_sonuc = dict(kutu, video=Path(kutu["cikti"]).read_bytes(),
                                                 sure=st.session_state.get("wc_sure", 0.0))
        sonuc = st.session_state.get("wc_sonuc")
        if sonuc:
            st.subheader("Webcam kaydı")
            st.video(sonuc["video"], format="video/mp4")
            st.download_button("Kaydı indir", data=sonuc["video"],
                               file_name=Path(sonuc["cikti"]).name, mime="video/mp4")
            c1, c2, c3 = st.columns(3)
            c1.metric("Benzersiz İHA (ID) sayısı", sonuc["benzersiz_id"])
            c2.metric("Ortalama işleme FPS", f"{sonuc['fps']:.1f}")
            c3.metric("Kare sayısı", sonuc["kare"])
            st.caption(f"Kayıt: `{sonuc['cikti']}` · Takip: {tracker_adi} · Güven eşiği: {conf:.2f}")
        return

    st.button("⏹ Durdur", type="primary", on_click=_durdur)
    _webcam_durdur_bekle()  # ayar değişip sayfa yenilendiyse eski işi kapat (kamera meşgul kalmasın)

    canli_alan = st.empty()
    durum_alan = st.empty()
    w1, w2, w3 = st.columns(3)
    k1, k2, k3 = w1.empty(), w2.empty(), w3.empty()
    tablo = st.empty()

    kuyruk = queue.Queue(maxsize=2)
    dur = threading.Event()
    kutu = {}
    ayar = dict(source=str(int(kamera)), weights=weights, conf=conf, tracker=tracker, vektor=vektor)
    thread = threading.Thread(target=_uretici, args=(kuyruk, dur, ayar),
                              kwargs={"canli_kaynak": True, "kutu": kutu}, daemon=True)
    st.session_state.wc_is = (thread, dur, kutu)
    thread.start()

    durum_alan.info("Kamera açılıyor ve model yükleniyor...")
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
            if mesaj[0] == "hata":
                st.error(f"Webcam hatası: {mesaj[1]}  (Kamera numarasını ve kamera iznini kontrol edin.)")
                break
            if mesaj[0] == "bitti":  # kamera akışı kendiliğinden bitti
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
                durum_alan.caption(f"● CANLI · {simdi - t0:.0f} sn · kamera {int(kamera)} · "
                                   f"{tracker_adi} · güven ≥ {conf:.2f}")
                k1.metric("Benzersiz İHA (ID)", d["benzersiz_id"])
                k2.metric("İşleme hızı (FPS)", f"{d['fps']:.1f}")
                k3.metric("Kare", d["no"])
                if vektor and d["hareket"]:
                    tablo.dataframe(
                        [{"ID": i, "Hız (px/sn)": round(h["hiz"]), "Yön (°)": round(h["aci"]),
                          "Yön": _yon_adi(h["aci"]) if h["hiz"] >= MIN_HIZ else "duruyor"}
                         for i, h in sorted(d["hareket"].items())],
                        hide_index=True, width="stretch")
                else:
                    tablo.empty()
    finally:
        dur.set()  # Durdur / sayfa yenileme: arka plan işi kaydı tamamlayıp kamerayı bırakır
    # Buraya ancak kamera kendiliğinden kapanınca/hata olunca gelinir
    st.session_state.wc_aktif = False
    st.rerun()


# --- Video kaynağı -----------------------------------------------------------
hazir = sorted(p for p in VIDEO_DIR.glob("*") if p.suffix.lower().lstrip(".") in VIDEO_TURLERI) \
    if VIDEO_DIR.is_dir() else []

kaynak_tipi = st.radio("Video kaynağı",
                       ["Hazır videolar (data/videos/)", "Dosya yükle", "Webcam (canlı)"],
                       index=0 if hazir else 1, horizontal=True)

video_yolu, video_ozeti = None, None
if kaynak_tipi.startswith("Webcam"):
    _webcam_bolumu()
    st.stop()
elif kaynak_tipi.startswith("Hazır"):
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


def _canli_oynat():
    """Video yüklenir yüklenmez kareleri işleyip videonun kendi hızında gösterir.

    İşleme arka planda yapılır; bu döngü sadece zamanı gelen kareyi ekrana basar. Ekran en
    fazla EKRAN_FPS kez/sn güncellenir (60 FPS videoda tarayıcıyı boğmamak için); geride
    kalınırsa eski kareler atlanır. Kayıt videosuna her durumda bütün kareler yazılır.
    """
    kuyruk = queue.Queue(maxsize=KUYRUK_KARE)
    dur = threading.Event()
    ayar = dict(source=video_yolu, weights=weights, conf=conf, tracker=tracker, vektor=vektor)
    is_parcacigi = threading.Thread(target=_uretici, args=(kuyruk, dur, ayar), daemon=True)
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
                durum.caption(f"▶ {sn:.1f} / {top:.1f} sn · {tracker_adi} · güven ≥ {conf:.2f}")
                k_id.metric("Benzersiz İHA (ID)", d["benzersiz_id"])
                k_fps.metric("Kaynak / ekran FPS", f"{fps:.0f} / {fps / max(1, round(fps / EKRAN_FPS)):.0f}",
                             help="Ekran en fazla EKRAN_FPS kez/sn güncellenir; kayda tüm kareler yazılır.")
                k_kare.metric("Kare", f"{d['no']}/{d['toplam'] or '?'}")
                if vektor and d["hareket"]:
                    k_tablo.dataframe(
                        [{"ID": i, "Hız (px/sn)": round(h["hiz"]), "Yön (°)": round(h["aci"]),
                          "Yön": _yon_adi(h["aci"]) if h["hiz"] >= MIN_HIZ else "duruyor"}
                         for i, h in sorted(d["hareket"].items())],
                        hide_index=True, width="stretch")
    finally:
        dur.set()  # sayfa yenilenir/ayar değişirse arka plan işini durdur


if sonuc is None or tekrar:
    try:
        cikti, ist, mesgul, sure, gosterilen = _canli_oynat()  # ist["fps"]: bekleme hariç
    except Exception as e:  # noqa: BLE001 — arayüzde hatayı göster, çökme
        st.error(f"İşleme sırasında hata: {e}")
        st.stop()
    # Aynı video+tracker aynı dosyaya yazılır; farklı conf'lar birbirini ezmesin diye bellekte tut
    sonuc = {"video": Path(cikti).read_bytes(), "ad": Path(cikti).name,
             "yol": str(cikti), "sure": sure, "gosterilen": gosterilen, **ist}
    st.session_state.sonuclar[anahtar] = sonuc
    durum.success(f"Video bitti ({gosterilen} kare ekrana basıldı, "
                  f"{gosterilen / sure if sure > 0 else 0:.1f} FPS). Kayıtlı sonuç aşağıda.")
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
