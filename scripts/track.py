"""SAHİBİ: Kişi 3 (Takip & Arayüz)

Videoda İHA tespiti (YOLO11) + takip (ByteTrack / BoT-SORT, Ultralytics içinde hazır)
yapar; kutu, "ID n", güven skoru, son 30 karelik iz çizgisi ve hareket vektörü (Kalman
hızından tahmin edilen yön + hız oku) çizilmiş çıktı videosunu
results/videos/<girdi_adı>_<tracker>.mp4 olarak tarayıcıda oynayan H.264 formatında kaydeder.

Çalıştırma (repo kökünden, venv aktifken):
    python scripts/track.py --source data/videos/test.mp4
    python scripts/track.py --source data/videos/test.mp4 --tracker botsort.yaml --conf 0.3
    python scripts/track.py --source 0            # webcam
    python scripts/track.py --source X.mp4 --vektor-yok   # hareket oku çizme
    python scripts/track.py --karsilastir --weights models/weights/best.pt [--sources a.mp4 b.mp4]
        # ByteTrack vs BoT-SORT x track_buffer {30,60}: her video x koşul için vekil metrikler (GT yok) ->
        # results/figures/takip_tracker_karsilastirma.{csv,png}; tanımlar: tracker_olc()
    python scripts/track.py --model-karsilastir [--sources a.mp4 b.mp4]
        # MODEL_KARSILASTIRMA'daki ağırlıklar (hazır HF modeli, ekip yolo11n/s): her 2. karede
        # yalnız tespit (takip yok), vekil metrikler -> results/figures/takip_model_karsilastirma.{csv,png}

SÖZLEŞME (app.py bunu import eder, imzayı değiştirme):
    run_tracking(source, weights="models/weights/best.pt", conf=0.25,
                 tracker="bytetrack.yaml") -> Path   # çıktı videosunun yolu
    son_istatistik() -> {"benzersiz_id": n, "fps": x, "kare": k}

Notlar:
- best.pt yoksa uyarı basılır ve yolo11n.pt (COCO, Ultralytics otomatik indirir) kullanılır.
- Cihaz otomatik seçilir: cuda -> mps -> cpu.
- Önce OpenCV 'avc1' (H.264) denenir; açılamazsa 'mp4v' yazılır ve sistemde ffmpeg varsa
  libx264'e dönüştürülür.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = "models/weights/best.pt"
FALLBACK_WEIGHTS = "yolo11n.pt"
OUTPUT_DIR = ROOT / "results" / "videos"
TRAIL_LEN = 30  # iz çizgisi için tutulan kare sayısı
TRACKERS = ("bytetrack.yaml", "botsort.yaml")
VEKTOR_SURE = 0.5   # hareket oku: kaç saniye sonraki tahmini konumu gösterir
MIN_HIZ = 15.0      # px/sn; bundan yavaşsa ok yerine "duruyor" noktası çizilir
HIZ_YUMUSATMA = 0.5 # hız için üstel ortalama katsayısı (titremeyi azaltır)

_son_istatistik = {"benzersiz_id": 0, "fps": 0.0, "kare": 0}
_son_cikti = None


def _cihaz_sec() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _agirlik_bul(weights) -> str:
    """Ağırlık yolunu çözer (cwd ya da repo köküne göre); yoksa yolo11n.pt'ye düşer."""
    p = Path(weights)
    for aday in (p, ROOT / p):
        if aday.is_file():
            return str(aday)
    if p.name == FALLBACK_WEIGHTS:
        return FALLBACK_WEIGHTS  # Ultralytics indirir
    msg = f"UYARI: '{weights}' bulunamadı, '{FALLBACK_WEIGHTS}' (COCO, drone sınıfı yok) kullanılıyor."
    print(msg, file=sys.stderr)
    return FALLBACK_WEIGHTS


def _renk(track_id: int) -> tuple:
    """ID'ye göre sabit, ayırt edilebilir BGR renk."""
    h = (track_id * 37) % 180
    hsv = (int(h), 220, 255)

    bgr = cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(c) for c in bgr)


def _kalman_hizlari(model) -> dict:
    """Tracker'ın Kalman durumundan aktif izlerin hızını okur: {id: (vx, vy)} px/kare.

    ByteTrack (XYAH) ve BoT-SORT (XYWH) durum vektörlerinde 4. ve 5. elemanlar merkezin
    x/y hızıdır. Kalman filtresi ölçüm gürültüsünü zaten süzdüğü için ham konum farkından
    daha kararlı bir yön tahmini verir.
    """
    trackers = getattr(getattr(model, "predictor", None), "trackers", None)
    if not trackers:
        return {}
    hizlar = {}
    for t in trackers[0].tracked_stracks:
        if t.is_activated and t.mean is not None:
            hizlar[int(t.track_id)] = (float(t.mean[4]), float(t.mean[5]))
    return hizlar


def _hareket_hesapla(hizlar: dict, onceki: dict, fps: float) -> dict:
    """Kalman hızını yumuşatır; {id: {"vx","vy" (px/sn), "hiz" (px/sn), "aci" (derece)}} döner.

    Açı: 0° = sağa, 90° = yukarı (saat yönünün tersi; görüntüde y aşağı doğru arttığı için
    vy'nin işareti çevrilir).
    """
    hareket = {}
    for tid, (vx, vy) in hizlar.items():
        vx, vy = vx * fps, vy * fps
        if tid in onceki:
            a = HIZ_YUMUSATMA
            vx = a * vx + (1 - a) * onceki[tid]["vx"]
            vy = a * vy + (1 - a) * onceki[tid]["vy"]
        hareket[tid] = {"vx": vx, "vy": vy, "hiz": float(np.hypot(vx, vy)),
                        "aci": float(np.degrees(np.arctan2(-vy, vx)) % 360)}
    return hareket


def _ok_ciz(frame, merkez, h, renk):
    """Merkezden VEKTOR_SURE saniye sonraki tahmini konuma ok + hız/yön etiketi."""
    cx, cy = merkez
    if h["hiz"] < MIN_HIZ:
        cv2.circle(frame, (cx, cy), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 4, renk, 2, cv2.LINE_AA)
        return
    ux = int(round(cx + h["vx"] * VEKTOR_SURE))
    uy = int(round(cy + h["vy"] * VEKTOR_SURE))
    # beyaz kontur + ID rengi: her arka planda görünsün
    cv2.arrowedLine(frame, (cx, cy), (ux, uy), (255, 255, 255), 5, cv2.LINE_AA, tipLength=0.25)
    cv2.arrowedLine(frame, (cx, cy), (ux, uy), renk, 2, cv2.LINE_AA, tipLength=0.25)
    etiket = f"{h['hiz']:.0f}px/s {h['aci']:.0f}deg"
    fs = max(0.45, frame.shape[1] / 1280 * 0.6)  # yazı boyu çözünürlükle ölçeklensin
    for kalin, r in ((3, (0, 0, 0)), (1, (255, 255, 255))):
        cv2.putText(frame, etiket, (ux + 6, uy + 6), cv2.FONT_HERSHEY_SIMPLEX, fs, r, kalin,
                    cv2.LINE_AA)


def _ciz(frame, boxes, izler, hareket=None):
    """Kutu + 'ID n güven' etiketi + iz çizgisi (+ varsa hareket vektörü) çizer."""
    if boxes is None or boxes.id is None:
        return frame
    xyxy = boxes.xyxy.cpu().numpy().astype(int)
    ids = boxes.id.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy()
    for (x1, y1, x2, y2), tid, c in zip(xyxy, ids, confs):
        renk = _renk(tid)
        cv2.rectangle(frame, (x1, y1), (x2, y2), renk, 2)
        etiket = f"ID {tid} {c:.2f}"
        (tw, th), _ = cv2.getTextSize(etiket, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), renk, -1)
        cv2.putText(frame, etiket, (x1 + 2, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 1, cv2.LINE_AA)
        izler[tid].append(((x1 + x2) // 2, (y1 + y2) // 2))
        pts = list(izler[tid])
        for i in range(1, len(pts)):
            kalinlik = max(1, int(3 * i / len(pts)))
            cv2.line(frame, pts[i - 1], pts[i], renk, kalinlik, cv2.LINE_AA)
        if hareket is not None and tid in hareket:
            _ok_ciz(frame, ((x1 + x2) // 2, (y1 + y2) // 2), hareket[tid], renk)
    return frame


def _yazici_ac(yol: Path, fps: float, boyut: tuple):
    """Önce avc1 (H.264) dener; olmazsa mp4v. (yazici, codec) döner."""
    for fourcc in ("avc1", "mp4v"):
        w = cv2.VideoWriter(str(yol), cv2.VideoWriter_fourcc(*fourcc), fps, boyut)
        if w.isOpened():
            return w, fourcc
        w.release()
    raise RuntimeError(f"VideoWriter açılamadı: {yol}")


def _h264_donustur(yol: Path) -> bool:
    """mp4v dosyasını ffmpeg ile H.264'e çevirir (yerinde). Başarılıysa True."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("UYARI: ffmpeg yok; çıktı mp4v kodekli, tarayıcıda oynamayabilir.", file=sys.stderr)
        return False
    gecici = yol.with_name(yol.stem + "_h264.mp4")
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", str(yol), "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(gecici)]
    if subprocess.run(cmd).returncode == 0 and gecici.exists():
        gecici.replace(yol)
        return True
    print("UYARI: ffmpeg dönüşümü başarısız; mp4v çıktı bırakıldı.", file=sys.stderr)
    gecici.unlink(missing_ok=True)
    return False


def _tracker_cfg(tracker: str, conf: float, track_buffer=None) -> tuple:
    """Kullanıcı eşiğini tracker'ın 'yüksek güven' eşiğine taşır.

    ByteTrack ikinci eşleştirmede track_low_thresh < skor < track_high_thresh aralığındaki
    düşük güvenli kutuları kullanır. Dedektöre conf=0.25 verilirse bu aralık hep boş kalır.
    Bu yüzden dedektöre düşük eşik (track_low_thresh) verilir; kullanıcının conf değeri
    track_high_thresh ve new_track_thresh olur. (geçici_yaml_yolu, dedektör_conf) döner.
    track_buffer: kaybolan izin kaç kare boyunca "kayıp" olarak saklanıp yeniden
    eşleşebileceği. None ise yaml'daki değer (Ultralytics varsayılanı 30) korunur.
    """
    import tempfile

    import yaml
    from ultralytics.utils import ROOT as UL_ROOT

    yol = Path(tracker)
    if not yol.is_file():
        yol = UL_ROOT / "cfg" / "trackers" / Path(tracker).name
    cfg = yaml.safe_load(yol.read_text())
    low = float(cfg.get("track_low_thresh", 0.1))
    ek = ""
    if track_buffer is not None:
        cfg["track_buffer"] = int(track_buffer)
        ek = f"_tb{int(track_buffer)}"
    if conf <= low:  # eşik zaten çok düşük: eşikleri varsayılan bırak
        if not ek:
            return str(yol), conf
        det_conf = conf
    else:
        cfg["track_high_thresh"] = float(conf)
        cfg["new_track_thresh"] = max(float(conf), float(cfg.get("new_track_thresh", conf)))
        det_conf = low
    gecici = Path(tempfile.gettempdir()) / f"k3_{yol.stem}_{conf:.2f}{ek}.yaml"
    gecici.write_text(yaml.safe_dump(cfg))
    return str(gecici), det_conf


def _eski_gecicileri_sil(saat: float = 1.0):
    """Süreç öldürülünce (ör. sunucu yeniden başlatma) kalan yarım geçici dosyaları siler."""
    sinir = time.time() - saat * 3600
    for f in OUTPUT_DIR.glob(".*.mp4"):
        try:
            if f.stat().st_mtime < sinir:
                f.unlink()
        except OSError:
            pass


def takip_akisi(source, weights=DEFAULT_WEIGHTS, conf=0.25, tracker="bytetrack.yaml",
                vektor=True):
    """Kare kare takip yapan üreteç (app.py'de canlı gösterim için).

    Her karede {"kare": çizimli BGR kare, "no": i, "toplam": N (bilinmiyorsa 0),
    "giris_fps": kaynak videonun FPS'i, "benzersiz_id": n, "fps": anlık ortalama,
    "hareket": {id: {"vx","vy","hiz" (px/sn), "aci" (0°=sağ, 90°=yukarı)}}}.
    "cikti": çıktı videosunun yolu (dosya ancak üreteç bitince hazırdır)}.
    vektor=True ise her İHA'ya Kalman hızından hesaplanan hareket oku çizilir. Bitince çıktı
    videosunu kapatır, H.264'e çevirir ve son_istatistik()/son_cikti() değerlerini günceller.
    Eşzamanlı kullanımda (ör. Streamlit'te birden çok oturum) modül düzeyindeki son_*()
    yerine son karenin "cikti"/"benzersiz_id"/"no" alanlarını kullanın.
    """
    global _son_istatistik, _son_cikti
    src = str(source)
    if src.isdigit():  # "0" -> webcam
        source_arg, ad = int(src), f"webcam{src}"
    else:
        if not Path(src).exists() and not src.startswith(("http://", "https://", "rtsp://")):
            raise FileNotFoundError(f"Kaynak bulunamadı: {src}")
        source_arg, ad = src, Path(src).stem

    model = YOLO(_agirlik_bul(weights))
    device = _cihaz_sec()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cikti = OUTPUT_DIR / f"{ad}_{Path(tracker).stem}.mp4"
    # Aynı anda aynı videoyu işleyen iki çağrı (ör. iki sekme + CLI) aynı dosyayı bozmasın:
    # önce işleme özel geçici dosyaya yaz, bitince tek hamlede yerine koy.
    gecici = cikti.with_name(f".{cikti.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.mp4")
    _eski_gecicileri_sil()

    # Girdi FPS'i (çıktı videosu aynı hızda oynasın) ve toplam kare sayısı
    giris_fps, toplam = 30.0, 0
    if isinstance(source_arg, str):
        cap = cv2.VideoCapture(source_arg)
        f = cap.get(cv2.CAP_PROP_FPS)
        toplam = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        cap.release()
        if f and f > 0:
            giris_fps = f

    # Canlı kaynak (webcam / akış): sonu yok; durdurulunca (Ctrl+C ya da üreteç kapatılınca)
    # o ana kadarki kayıt silinmez, normal biter gibi kaydedilir.
    canli = isinstance(source_arg, int) or src.startswith(("rtsp://", "rtmp://"))
    durduruldu = False

    izler = defaultdict(lambda: deque(maxlen=TRAIL_LEN))
    hareket = {}
    benzersiz = set()
    yazici, codec, kare = None, None, 0
    tracker_yaml, det_conf = _tracker_cfg(tracker, conf)
    akis = model.track(source_arg, stream=True, persist=True, tracker=tracker_yaml,
                       conf=det_conf, device=device, verbose=False)
    t0 = time.perf_counter()
    try:
        for r in akis:
            if kare == 0 and canli:  # kameranın gerçek FPS'i (Ultralytics akış yükleyicisinden)
                f = getattr(getattr(model.predictor, "dataset", None), "fps", None)
                if isinstance(f, (list, tuple)):  # LoadStreams: kaynak başına liste
                    f = f[0] if f else None
                if isinstance(f, (int, float)) and 0 < f <= 120:
                    giris_fps = float(f)
            frame = r.orig_img.copy()
            if r.boxes is not None and r.boxes.id is not None:
                benzersiz.update(r.boxes.id.cpu().numpy().astype(int).tolist())
            hareket = _hareket_hesapla(_kalman_hizlari(model), hareket, giris_fps)
            frame = _ciz(frame, r.boxes, izler, hareket if vektor else None)
            if yazici is None:
                h, w = frame.shape[:2]
                yazici, codec = _yazici_ac(gecici, giris_fps, (w, h))
            yazici.write(frame)
            kare += 1
            gecen = time.perf_counter() - t0
            yield {"kare": frame, "no": kare, "toplam": toplam, "giris_fps": giris_fps,
                   "benzersiz_id": len(benzersiz), "fps": kare / gecen if gecen > 0 else 0.0,
                   "hareket": hareket, "cikti": cikti}
    except (GeneratorExit, KeyboardInterrupt):
        if not canli:
            raise  # dosya kaynağı yarıda kesildi: yarım kaydı sil (finally)
        durduruldu = True  # canlı kaynak durduruldu: buraya kadarki kaydı tamamla
    finally:
        akis.close()  # kamerayı / dosyayı bırak
        if yazici is not None:
            yazici.release()
        if (sys.exc_info()[0] is not None and not durduruldu) or kare == 0:
            gecici.unlink(missing_ok=True)  # yarım kalan dosyayı bırakma
    sure = time.perf_counter() - t0

    if kare == 0:
        raise RuntimeError(f"Kaynaktan hiç kare okunamadı: {src}")
    if codec != "avc1":
        _h264_donustur(gecici)
    gecici.replace(cikti)  # atomik

    _son_istatistik = {"benzersiz_id": len(benzersiz),
                       "fps": round(kare / sure, 2) if sure > 0 else 0.0,
                       "kare": kare}
    _son_cikti = cikti


def run_tracking(source, weights=DEFAULT_WEIGHTS, conf=0.25, tracker="bytetrack.yaml") -> Path:
    """Videoda takip yapar, çizimli çıktı videosunu kaydeder ve yolunu döner."""
    for _ in takip_akisi(source, weights=weights, conf=conf, tracker=tracker):
        pass
    return _son_cikti


def son_cikti() -> Path:
    """Son tamamlanan takibin çıktı videosu yolu (takip_akisi ile kullanım için)."""
    return _son_cikti


def son_istatistik() -> dict:
    """Son run_tracking çağrısının istatistikleri: {"benzersiz_id": n, "fps": x, "kare": k}"""
    return dict(_son_istatistik)


# --------------------------------------------------------------------------------------
# ByteTrack vs BoT-SORT karşılaştırması (vekil metrikler; gerçek etiket/GT YOK)
# --------------------------------------------------------------------------------------
KARSILASTIRMA_CSV = ROOT / "results" / "figures" / "takip_tracker_karsilastirma.csv"
KARSILASTIRMA_PNG = ROOT / "results" / "figures" / "takip_tracker_karsilastirma.png"
KISA_IZ_KARE = 15       # bundan az karede görünen iz "kısa ömürlü" sayılır (~0,5 sn @30 FPS)
PARCA_BOSLUK_KARE = 30  # ölü izin son karesi ile yeni ID'nin ilk karesi arası en fazla bu kadar
PARCA_MESAFE_ORAN = 0.10  # ... ve merkezler arası mesafe <= bu oran x görüntü köşegeni
# Uzun video adları için CSV/grafikte kullanılan kısa etiketler (dosya adı öneki -> etiket)
VIDEO_ETIKETLERI = {"Multi-Manufacturer Drone Swarm Strike": "auterion_suru"}
TRACK_BUFFERLAR = (30, 60)  # karşılaştırılan track_buffer değerleri (30 = Ultralytics varsayılanı)
KARSILASTIRMA_ALANLARI = ["video", "kosul", "tracker", "track_buffer", "agirlik", "kare",
                          "benzersiz_id",
                          "ort_tespit_kare", "kisa_iz", "parcalanma", "ort_iz_omru_kare", "fps"]


def _video_etiketi(source) -> str:
    """CSV/grafik için kısa video adı: VIDEO_ETIKETLERI önekine uyarsa etiketi, yoksa dosya adı."""
    ad = Path(source).stem
    for onek, etiket in VIDEO_ETIKETLERI.items():
        if ad.startswith(onek):
            return etiket
    return ad


def _parcalanma_say(izler: dict, kosegen: float) -> int:
    """Parçalanma vekili: bir iz kaybolduktan kısa süre sonra yakınında doğan yeni ID sayısı.

    izler: {id: {"ilk", "son" (kare no), "ilk_merkez", "son_merkez" (x, y)}}.
    Yeni ID B, şu koşulları sağlayan bir A izi varsa "parçalanma" sayılır:
      A.son < B.ilk, B.ilk - A.son <= PARCA_BOSLUK_KARE ve
      |A.son_merkez - B.ilk_merkez| <= PARCA_MESAFE_ORAN * köşegen.
    Her ölü A en fazla bir kez eşlenir (en yakın aday seçilir). Yani aynı hedefin ID
    değiştirmesi (ID switch / iz kopması) için kaba bir tahmindir; iki farklı drone'un
    yer değiştirmesi gibi durumlarda yanılabilir.
    """
    sinir = PARCA_MESAFE_ORAN * kosegen
    kullanildi = set()
    sayi = 0
    for b_id, b in sorted(izler.items(), key=lambda kv: kv[1]["ilk"]):
        en_iyi, en_iyi_d = None, None
        for a_id, a in izler.items():
            if a_id == b_id or a_id in kullanildi:
                continue
            bosluk = b["ilk"] - a["son"]
            if not (0 < bosluk <= PARCA_BOSLUK_KARE):
                continue
            d = float(np.hypot(a["son_merkez"][0] - b["ilk_merkez"][0],
                               a["son_merkez"][1] - b["ilk_merkez"][1]))
            if d <= sinir and (en_iyi_d is None or d < en_iyi_d):
                en_iyi, en_iyi_d = a_id, d
        if en_iyi is not None:
            kullanildi.add(en_iyi)
            sayi += 1
    return sayi


def tracker_olc(source, weights=DEFAULT_WEIGHTS, conf=0.25, tracker="bytetrack.yaml",
                track_buffer=None) -> dict:
    """Bir videoyu bir tracker ile çizim/video yazımı yapmadan işler, vekil metrikleri döner.

    Tespit + takip hattı run_tracking ile aynıdır (aynı _tracker_cfg eşikleri, aynı cihaz).
    track_buffer verilirse geçici tracker yaml'ında o değer kullanılır (None: yaml'daki değer).
    Ölçülenler (GT olmadığı için hepsi VEKİL metriktir, doğruluk ölçmez):
      kare             : işlenen kare sayısı
      benzersiz_id     : çıktıda en az bir kez görünen farklı iz ID'si sayısı (onaylanmış izler)
      ort_tespit_kare  : kare başına ortalama ID'li kutu sayısı (tracker çıktısı)
      kisa_iz          : KISA_IZ_KARE'den az karede görünen iz sayısı (kısa ömürlü, çoğu zaman
                         yanlış pozitif ya da kopmuş iz parçası)
      parcalanma       : _parcalanma_say tanımı (ID değişimi / iz kopması vekili)
      ort_iz_omru_kare : bir izin göründüğü ortalama kare sayısı
      fps              : tespit+takip hızı; ilk kare (model ısınması) hariç, çizim ve video
                         yazımı dahil değil
    Benzersiz ID için ideal değer videodaki gerçek drone sayısıdır; kısa iz ve parçalanma
    düşük, iz ömrü uzun olması daha kararlı takip anlamına gelir.
    """
    model = YOLO(_agirlik_bul(weights))  # her çalıştırmada yeni model: tracker durumu sıfır
    tracker_yaml, det_conf = _tracker_cfg(tracker, conf, track_buffer=track_buffer)
    akis = model.track(str(source), stream=True, persist=True, tracker=tracker_yaml,
                       conf=det_conf, device=_cihaz_sec(), verbose=False)
    izler = {}
    kare, toplam_kutu, kosegen, t0 = 0, 0, 1.0, None
    try:
        for r in akis:
            if kare == 0:
                h, w = r.orig_img.shape[:2]
                kosegen = float(np.hypot(w, h))
            if kare == 1:
                t0 = time.perf_counter()  # ilk kare ısınma: zamanlamaya katma
            b = r.boxes
            if b is not None and b.id is not None:
                ids = b.id.cpu().numpy().astype(int)
                xyxy = b.xyxy.cpu().numpy()
                toplam_kutu += len(ids)
                for tid, (x1, y1, x2, y2) in zip(ids.tolist(), xyxy):
                    m = ((x1 + x2) / 2, (y1 + y2) / 2)
                    iz = izler.setdefault(tid, {"ilk": kare, "ilk_merkez": m, "sayi": 0})
                    iz["son"], iz["son_merkez"] = kare, m
                    iz["sayi"] += 1
            kare += 1
    finally:
        akis.close()
    if kare == 0:
        raise RuntimeError(f"Kaynaktan hiç kare okunamadı: {source}")
    sure = time.perf_counter() - t0 if t0 is not None else 0.0
    omurler = [iz["sayi"] for iz in izler.values()]
    return {
        "kare": kare,
        "benzersiz_id": len(izler),
        "ort_tespit_kare": round(toplam_kutu / kare, 3),
        "kisa_iz": sum(1 for o in omurler if o < KISA_IZ_KARE),
        "parcalanma": _parcalanma_say(izler, kosegen),
        "ort_iz_omru_kare": round(float(np.mean(omurler)), 1) if omurler else 0.0,
        "fps": round((kare - 1) / sure, 2) if sure > 0 else 0.0,
    }


def _agirlik_etiketi(weights) -> str:
    """Grafik başlığı için ağırlık adı; best.pt değilse 'deneme modeli' eklenir."""
    ad = Path(_agirlik_bul(weights)).name
    return ad if ad == "best.pt" else f"{ad} (deneme modeli)"


def _karsilastirma_grafigi(satirlar: list, baslik_agirlik: str, yol: Path):
    """Gruplanmış çubuk grafik: her metrik için bir panel, video başına iki tracker çubuğu."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    videolar = list(dict.fromkeys(s["video"] for s in satirlar))
    kosullar = list(dict.fromkeys(s["kosul"] for s in satirlar))
    trackerlar = kosullar  # her çubuk bir koşul (tracker x track_buffer)
    # Renk tracker'ı (sabit kategorik sıra), doku track_buffer'ı kodlar: varsayılan dolu,
    # diğer değerler taralı. Böylece kimlik yalnız renge bağlı kalmaz.
    renkler = {"bytetrack": "#257de0", "botsort": "#f47230"}
    kosul_bilgi = {s["kosul"]: (s["tracker"], int(s["track_buffer"])) for s in satirlar}
    tb_taban = min(tb for _, tb in kosul_bilgi.values())  # dolu çizilen (en küçük) değer
    metrikler = [("benzersiz_id", "Benzersiz ID"), ("kisa_iz", f"Kısa iz (<{KISA_IZ_KARE} kare)"),
                 ("parcalanma", "Parçalanma (yeni ID)"), ("fps", "FPS")]
    kisa = [v if len(v) <= 30 else v[:28] + "…" for v in videolar]
    x = np.arange(len(videolar))
    gen = 0.8 / max(1, len(trackerlar))

    fig, axes = plt.subplots(len(metrikler), 1, figsize=(max(8, 1.3 * len(videolar)), 11),
                             sharex=True)
    for ax, (anahtar, ad) in zip(axes, metrikler):
        for i, t in enumerate(trackerlar):
            degerler = [next((float(s[anahtar]) for s in satirlar
                              if s["video"] == v and s["kosul"] == t), 0.0) for v in videolar]
            trk, tb = kosul_bilgi[t]
            ax.bar(x + (i - (len(trackerlar) - 1) / 2) * gen, degerler, gen * 0.92,
                   color=renkler.get(trk, f"C{i}"), label=t, zorder=2,
                   hatch=None if tb == tb_taban else "///", edgecolor="white", linewidth=0)
        ax.set_ylabel(ad, color="#191919")
        ax.grid(axis="y", color="#e6e6e6", zorder=0)
        for k in ("top", "right"):
            ax.spines[k].set_visible(False)
        ax.spines["left"].set_color("#999999")
        ax.spines["bottom"].set_color("#999999")
        ax.tick_params(colors="#666666")
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(kisa, rotation=25, ha="right")
    axes[0].legend(frameon=False, ncol=len(trackerlar), loc="lower right",
                   bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(f"ByteTrack ve BoT-SORT (track_buffer {'/'.join(map(str, TRACK_BUFFERLAR))}): "
                 f"{baslik_agirlik}\n"
                 "Vekil metrikler (gerçek etiket yok); FPS: tespit+takip, çizim hariç",
                 color="#191919")
    fig.tight_layout()
    yol.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def karsilastir(sources, weights=DEFAULT_WEIGHTS, conf=0.25, trackers=TRACKERS,
                track_bufferlar=TRACK_BUFFERLAR, csv_yol=KARSILASTIRMA_CSV,
                png_yol=KARSILASTIRMA_PNG) -> list:
    """Her video x tracker x track_buffer koşulu için tracker_olc çalıştırır; CSV + grafik yazar.

    Koşul adı "<tracker>_tb<track_buffer>" (ör. bytetrack_tb30, botsort_tb60).

    Satır listesi döner. Sonuçlar vekil metriktir (bkz. tracker_olc); doğruluk (MOTA/IDF1)
    için gerçek takip etiketi gerekir, bu repoda yoktur.
    """
    import csv

    agirlik_adi = Path(_agirlik_bul(weights)).name
    satirlar = []
    for src in sources:
        for t in trackers:
            for tb in track_bufferlar:
                kosul = f"{Path(t).stem}_tb{int(tb)}"
                print(f"[karşılaştırma] {Path(src).name} / {kosul} ...", flush=True)
                m = tracker_olc(src, weights=weights, conf=conf, tracker=t, track_buffer=tb)
                satir = {"video": _video_etiketi(src), "kosul": kosul, "tracker": Path(t).stem,
                         "track_buffer": int(tb), "agirlik": agirlik_adi, **m}
                satirlar.append(satir)
                print("   ", {k: satir[k] for k in KARSILASTIRMA_ALANLARI[5:]}, flush=True)
    Path(csv_yol).parent.mkdir(parents=True, exist_ok=True)
    with open(csv_yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=KARSILASTIRMA_ALANLARI)
        w.writeheader()
        w.writerows(satirlar)
    _karsilastirma_grafigi(satirlar, _agirlik_etiketi(weights), Path(png_yol))
    return satirlar


# --------------------------------------------------------------------------------------
# Model karşılaştırması (yalnız tespit; takipçi kullanılmaz)
# --------------------------------------------------------------------------------------
MODEL_KARSILASTIRMA = [  # (etiket, ağırlık yolu) — yolu olmayan atlanır
    ("hazir_hf_yolo11n", "models/weights/hazir_drone_yolo11.pt"),  # HF SkyGuardAI/drone-detection-yolov11
    ("ekip_yolo11n", "models/weights/best.pt"),
    ("ekip_yolo11s", "models/weights/best_s.pt"),
]
NEGATIF_VIDEOLAR = {"negatif_kus_surusu", "ek_kus_ikili_negatif"}  # drone yok: her tespit yanlış pozitif
MODEL_KARS_ADIM = 2  # her kaçıncı kare işlenir
MODEL_KARS_CSV = ROOT / "results" / "figures" / "takip_model_karsilastirma.csv"
MODEL_KARS_ALANLARI = ["video", "tur", "model", "kare", "tespitli_kare_yuzde", "ort_kutu_kare",
                       "ort_guven", "fps"]


def model_olc(source, weights, conf=0.25, adim=MODEL_KARS_ADIM) -> dict:
    """Bir videoda tek modelin vekil tespit metrikleri (gerçek etiket yok).

    tespitli_kare_yuzde: en az bir kutu bulunan işlenen karelerin yüzdesi (pozitif videoda
    yüksek = iyi, ama yanlış pozitifleri de içerir; negatif videoda doğrudan yanlış alarm oranı).
    fps: yalnız model çıkarımı (okuma/çizim hariç).
    """
    model, cihaz = YOLO(_agirlik_bul(weights)), _cihaz_sec()
    cap = cv2.VideoCapture(str(source))
    i = k = tespitli = kutu = 0
    guven = sure = 0.0
    while True:
        ok, kare = cap.read()
        if not ok:
            break
        if i % adim == 0:
            t0 = time.perf_counter()
            b = model.predict(kare, conf=conf, imgsz=640, device=cihaz, verbose=False)[0].boxes
            sure += time.perf_counter() - t0
            k += 1
            tespitli += len(b) > 0
            kutu += len(b)
            guven += float(b.conf.sum()) if len(b) else 0.0
        i += 1
    cap.release()
    return {"kare": k, "tespitli_kare_yuzde": round(100 * tespitli / max(k, 1), 1),
            "ort_kutu_kare": round(kutu / max(k, 1), 3),
            "ort_guven": round(guven / kutu, 3) if kutu else 0.0,
            "fps": round(k / sure, 1) if sure else 0.0}


def _model_grafigi(satirlar: list, modeller: list, yol: Path):
    """Video başına tespitli kare yüzdesi, model başına bir çubuk; negatif videolar gölgeli."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    videolar = list(dict.fromkeys(s["video"] for s in satirlar))
    x, gen = np.arange(len(videolar)), 0.8 / len(modeller)
    renkler = ["#2a78b5", "#e08a2c", "#3f9a5b"]
    fig, ax = plt.subplots(figsize=(max(8, 1.2 * len(videolar)), 5.5))
    for j, ad in enumerate(modeller):
        y = [next(float(s["tespitli_kare_yuzde"]) for s in satirlar
                  if s["video"] == v and s["model"] == ad) for v in videolar]
        ax.bar(x + (j - (len(modeller) - 1) / 2) * gen, y, gen * 0.92, label=ad,
               color=renkler[j % len(renkler)], zorder=2)
    for j, v in enumerate(videolar):
        if v in NEGATIF_VIDEOLAR:
            ax.axvspan(j - 0.45, j + 0.45, color="#f3d6d6", zorder=0)
    ax.set_xticks(x, [v + (" (negatif)" if v in NEGATIF_VIDEOLAR else "") for v in videolar],
                  rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Tespit olan kare (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", color="#e6e6e6", zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Model karşılaştırması: tespit olan kare oranı (conf=0,25; vekil metrik, "
                 "gölgeli = negatif video, yüksek değer = yanlış alarm)", fontsize=10)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def model_karsilastir(sources, conf=0.25, modeller=MODEL_KARSILASTIRMA,
                      csv_yol=MODEL_KARS_CSV) -> list:
    """Her video x model için model_olc çalıştırır; CSV + PNG yazar, satır listesi döner."""
    import csv

    mevcut = [(ad, w) for ad, w in modeller if (ROOT / w).exists() or Path(w).exists()]
    satirlar = []
    for src in sources:
        for ad, w in mevcut:
            print(f"[model] {Path(src).name} / {ad} ...", flush=True)
            v = _video_etiketi(src)
            satirlar.append({"video": v, "tur": "negatif" if v in NEGATIF_VIDEOLAR else "pozitif",
                             "model": ad, **model_olc(src, w, conf=conf)})
    Path(csv_yol).parent.mkdir(parents=True, exist_ok=True)
    with open(csv_yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MODEL_KARS_ALANLARI)
        w.writeheader()
        w.writerows(satirlar)
    _model_grafigi(satirlar, [ad for ad, _ in mevcut], Path(csv_yol).with_suffix(".png"))
    return satirlar


def main():
    ap = argparse.ArgumentParser(description="YOLO11 + ByteTrack/BoT-SORT ile İHA takibi")
    ap.add_argument("--source",
                    help="Video yolu ya da webcam için 0 (webcam'de Ctrl+C ile durdur; kayıt korunur)")
    ap.add_argument("--karsilastir", action="store_true",
                    help="ByteTrack vs BoT-SORT vekil metrik karşılaştırması (CSV + PNG)")
    ap.add_argument("--model-karsilastir", action="store_true",
                    help="Hazır HF modeli vs ekip yolo11n/s tespit karşılaştırması (CSV + PNG)")
    ap.add_argument("--track-bufferlar", nargs="+", type=int, default=list(TRACK_BUFFERLAR),
                    help="--karsilastir için track_buffer değerleri (varsayılan: 30 60)")
    ap.add_argument("--sources", nargs="+",
                    help="--karsilastir için videolar (varsayılan: data/videos/*.mp4)")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--tracker", default="bytetrack.yaml", choices=TRACKERS)
    ap.add_argument("--vektor-yok", action="store_true", help="Hareket vektörü (ok) çizme")
    a = ap.parse_args()

    if a.model_karsilastir:
        kaynaklar = a.sources or sorted(str(p) for p in (ROOT / "data" / "videos").glob("*.mp4"))
        satirlar = model_karsilastir(kaynaklar, conf=a.conf)
        print("\n" + ",".join(MODEL_KARS_ALANLARI))
        for s in satirlar:
            print(",".join(str(s[k]) for k in MODEL_KARS_ALANLARI))
        print(f"\nCSV: {MODEL_KARS_CSV}\nPNG: {MODEL_KARS_CSV.with_suffix('.png')}")
        return
    if a.karsilastir:
        kaynaklar = a.sources or sorted(str(p) for p in (ROOT / "data" / "videos").glob("*.mp4"))
        if not kaynaklar:
            ap.error("Karşılaştırılacak video yok (data/videos/*.mp4 boş; --sources verin)")
        satirlar = karsilastir(kaynaklar, weights=a.weights, conf=a.conf,
                               track_bufferlar=a.track_bufferlar)
        print("\n" + ",".join(KARSILASTIRMA_ALANLARI))
        for s in satirlar:
            print(",".join(str(s[k]) for k in KARSILASTIRMA_ALANLARI))
        print(f"\nCSV: {KARSILASTIRMA_CSV}\nPNG: {KARSILASTIRMA_PNG}")
        return
    if not a.source:
        ap.error("--source gerekli (ya da --karsilastir kullanın)")

    if a.vektor_yok:
        for _ in takip_akisi(a.source, weights=a.weights, conf=a.conf, tracker=a.tracker,
                             vektor=False):
            pass
        yol = son_cikti()
    else:
        yol = run_tracking(a.source, weights=a.weights, conf=a.conf, tracker=a.tracker)
    s = son_istatistik()
    print(f"Çıktı: {yol}")
    print(f"Benzersiz İHA (ID) sayısı: {s['benzersiz_id']}")
    print(f"Ortalama FPS: {s['fps']} ({s['kare']} kare)")


if __name__ == "__main__":
    main()
