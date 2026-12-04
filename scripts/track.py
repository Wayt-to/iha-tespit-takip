"""SAHİBİ: Kişi 3 (Takip & Arayüz)

Videoda İHA tespiti + ByteTrack takibi yapar, ID'li çıktı videosunu kaydeder.
Çalıştırma: python scripts/track.py --source data/videos/test.mp4

SÖZLEŞME (app.py bunu import eder, imzayı değiştirme):
    run_tracking(source, weights="models/weights/best.pt", conf=0.25,
                 tracker="bytetrack.yaml") -> Path   # çıktı videosunun yolu

TODO (Kişi 3):
- best.pt yoksa uyarı verip yolo11n.pt kullan
- Çıktıyı results/videos/ altına tarayıcıda oynatılabilir .mp4 olarak kaydet
- (Opsiyonel) ID başına iz (trail) çiz
"""
from pathlib import Path

DEFAULT_WEIGHTS = "models/weights/best.pt"


def run_tracking(source, weights=DEFAULT_WEIGHTS, conf=0.25, tracker="bytetrack.yaml") -> Path:
    raise NotImplementedError("Kişi 3 dolduracak")


def son_istatistik() -> dict:
    """Son run_tracking çağrısının istatistikleri: {"benzersiz_id": n, "fps": x, "kare": k}"""
    raise NotImplementedError("Kişi 3 dolduracak")


if __name__ == "__main__":
    raise NotImplementedError("Kişi 3: argparse ile CLI ekle")
