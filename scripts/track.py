"""SAHİBİ: Kişi 3 (Takip & Arayüz)

Videoda İHA tespiti (YOLO11) + takip (ByteTrack / BoT-SORT, Ultralytics içinde hazır)
yapar; kutu, "ID n", güven skoru ve son 30 karelik iz çizgisi çizilmiş çıktı videosunu
results/videos/<girdi_adı>_<tracker>.mp4 olarak tarayıcıda oynayan H.264 formatında kaydeder.

Çalıştırma (repo kökünden, venv aktifken):
    python scripts/track.py --source data/videos/test.mp4
    python scripts/track.py --source data/videos/test.mp4 --tracker botsort.yaml --conf 0.3
    python scripts/track.py --source 0            # webcam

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


def _ciz(frame, boxes, izler):
    """Kutu + 'ID n güven' etiketi + iz çizgisi çizer."""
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


def _tracker_cfg(tracker: str, conf: float) -> tuple:
    """Kullanıcı eşiğini tracker'ın 'yüksek güven' eşiğine taşır.

    ByteTrack ikinci eşleştirmede track_low_thresh < skor < track_high_thresh aralığındaki
    düşük güvenli kutuları kullanır. Dedektöre conf=0.25 verilirse bu aralık hep boş kalır.
    Bu yüzden dedektöre düşük eşik (track_low_thresh) verilir; kullanıcının conf değeri
    track_high_thresh ve new_track_thresh olur. (geçici_yaml_yolu, dedektör_conf) döner.
    """
    import tempfile

    import yaml
    from ultralytics.utils import ROOT as UL_ROOT

    yol = Path(tracker)
    if not yol.is_file():
        yol = UL_ROOT / "cfg" / "trackers" / Path(tracker).name
    cfg = yaml.safe_load(yol.read_text())
    low = float(cfg.get("track_low_thresh", 0.1))
    if conf <= low:  # eşik zaten çok düşük: varsayılan ayarlarla bırak
        return str(yol), conf
    cfg["track_high_thresh"] = float(conf)
    cfg["new_track_thresh"] = max(float(conf), float(cfg.get("new_track_thresh", conf)))
    gecici = Path(tempfile.gettempdir()) / f"k3_{yol.stem}_{conf:.2f}.yaml"
    gecici.write_text(yaml.safe_dump(cfg))
    return str(gecici), low


def takip_akisi(source, weights=DEFAULT_WEIGHTS, conf=0.25, tracker="bytetrack.yaml"):
    """Kare kare takip yapan üreteç (app.py'de canlı gösterim için).

    Her karede {"kare": çizimli BGR kare, "no": i, "toplam": N (bilinmiyorsa 0),
    "giris_fps": kaynak videonun FPS'i, "benzersiz_id": n, "fps": anlık ortalama} döner. Bitince çıktı videosunu kapatır,
    H.264'e çevirir ve son_istatistik()/son_cikti() değerlerini günceller.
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

    # Girdi FPS'i (çıktı videosu aynı hızda oynasın) ve toplam kare sayısı
    giris_fps, toplam = 30.0, 0
    if isinstance(source_arg, str):
        cap = cv2.VideoCapture(source_arg)
        f = cap.get(cv2.CAP_PROP_FPS)
        toplam = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        cap.release()
        if f and f > 0:
            giris_fps = f

    izler = defaultdict(lambda: deque(maxlen=TRAIL_LEN))
    benzersiz = set()
    yazici, codec, kare = None, None, 0
    tracker_yaml, det_conf = _tracker_cfg(tracker, conf)
    t0 = time.perf_counter()
    try:
        for r in model.track(source_arg, stream=True, persist=True, tracker=tracker_yaml,
                             conf=det_conf, device=device, verbose=False):
            frame = r.orig_img.copy()
            if r.boxes is not None and r.boxes.id is not None:
                benzersiz.update(r.boxes.id.cpu().numpy().astype(int).tolist())
            frame = _ciz(frame, r.boxes, izler)
            if yazici is None:
                h, w = frame.shape[:2]
                yazici, codec = _yazici_ac(gecici, giris_fps, (w, h))
            yazici.write(frame)
            kare += 1
            gecen = time.perf_counter() - t0
            yield {"kare": frame, "no": kare, "toplam": toplam, "giris_fps": giris_fps,
                   "benzersiz_id": len(benzersiz), "fps": kare / gecen if gecen > 0 else 0.0}
    finally:
        if yazici is not None:
            yazici.release()
        if sys.exc_info()[0] is not None or kare == 0:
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


def main():
    ap = argparse.ArgumentParser(description="YOLO11 + ByteTrack/BoT-SORT ile İHA takibi")
    ap.add_argument("--source", required=True, help="Video yolu ya da webcam için 0")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--tracker", default="bytetrack.yaml", choices=TRACKERS)
    a = ap.parse_args()

    yol = run_tracking(a.source, weights=a.weights, conf=a.conf, tracker=a.tracker)
    s = son_istatistik()
    print(f"Çıktı: {yol}")
    print(f"Benzersiz İHA (ID) sayısı: {s['benzersiz_id']}")
    print(f"Ortalama FPS: {s['fps']} ({s['kare']} kare)")


if __name__ == "__main__":
    main()
