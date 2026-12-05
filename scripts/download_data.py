"""Roboflow'dan drone veri setini indirir ve data/data.yaml dosyasını üretir.

Sahibi : Kişi 1 (Veri) — k1-veri-toplayici
Ne yapar:
    1. .env dosyasından ROBOFLOW_API_KEY okur (python-dotenv).
    2. Seçilen Roboflow Universe veri setini `yolov8` formatında repo DIŞINA,
       ../datasets/drone dizinine indirir.
    3. data/data.yaml dosyasını Ultralytics formatında yazar
       (path: ../datasets/drone, names: {0: drone}).
    4. İndirilen setin kendi sınıf listesini kontrol eder; tek sınıf 'drone'
       değilse UYARI basar (tek sınıfa indirgeme prepare_data.py'nin işidir).

Not: Roboflow doğrulama bölümünü "val" değil "valid" klasörüne koyar;
     data.yaml'daki `val: valid/images` bu yüzdendir.

Çalıştırma (repo kökünden):
    source venv/bin/activate
    python scripts/download_data.py
    python scripts/download_data.py --workspace W --project P --version 3
    python scripts/download_data.py --overwrite      # var olan indirmeyi ezer
"""

import argparse
import os
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

# --- Sabitler (veri setini değiştirmek için sadece burayı düzenle) ---------
# Varsayılan aday: "Drone vs Bird Detection" (Drone Detection Project)
# https://universe.roboflow.com/drone-detection-project/drone-vs-bird-detection
WORKSPACE = "drone-detection-project"
PROJECT = "drone-vs-bird-detection"
VERSION = 3  # v3: augmentation YOK (v5 train 2 ek augment kopyası içeriyor; YOLO kendi augmentation'ını yapar). None => en son sürüm

EXPORT_FORMAT = "yolov8"
REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = (REPO_ROOT / ".." / "datasets" / "drone").resolve()
DATA_YAML = REPO_ROOT / "data" / "data.yaml"

# Göreli `path` Ultralytics'te çalışma dizinine göre çözülür; bu yüzden
# eğitim/val komutları repo kökünden çalıştırılmalı (AGENTS.md §4, §6).
DATA_YAML_CONTENT = {
    "path": "../datasets/drone",
    "train": "train/images",
    "val": "valid/images",  # Roboflow klasör adı "valid"
    "test": "test/images",
    "names": {0: "drone"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Roboflow'dan drone veri setini indirir ve data/data.yaml üretir."
    )
    parser.add_argument("--workspace", default=WORKSPACE, help=f"Roboflow workspace (varsayılan: {WORKSPACE})")
    parser.add_argument("--project", default=PROJECT, help=f"Roboflow project slug (varsayılan: {PROJECT})")
    parser.add_argument(
        "--version", type=int, default=VERSION,
        help="Veri seti sürüm numarası (varsayılan: en son sürüm)",
    )
    parser.add_argument("--location", type=Path, default=DATASET_DIR, help=f"İndirme dizini (varsayılan: {DATASET_DIR})")
    parser.add_argument("--overwrite", action="store_true", help="Dizin varsa yeniden indir")
    parser.add_argument("--yaml-only", action="store_true", help="İndirme yapma, sadece data/data.yaml yaz")
    return parser.parse_args()


def get_api_key() -> str:
    load_dotenv(REPO_ROOT / ".env")
    key = os.getenv("ROBOFLOW_API_KEY", "").strip()
    if not key:
        sys.exit(
            "HATA: ROBOFLOW_API_KEY bulunamadı.\n"
            "Roboflow hesabı açıp API anahtarını .env dosyasına yaz:\n"
            "  1) https://app.roboflow.com adresinde ücretsiz hesap aç\n"
            "  2) Settings > API Keys > Private API Key değerini kopyala\n"
            f"  3) {REPO_ROOT / '.env'} dosyasına şu satırı ekle:\n"
            "     ROBOFLOW_API_KEY=anahtarin_buraya"
        )
    return key


def download(workspace: str, project_slug: str, version, location: Path, overwrite: bool) -> Path:
    from roboflow import Roboflow  # import burada: --help ve --yaml-only için gerekmez

    rf = Roboflow(api_key=get_api_key())
    project = rf.workspace(workspace).project(project_slug)
    if version is None:
        versions = project.versions()
        if not versions:
            sys.exit(f"HATA: {workspace}/{project_slug} projesinde indirilebilir sürüm yok.")
        version = max(int(v.version) for v in versions)
        print(f"Sürüm belirtilmedi, en son sürüm kullanılıyor: v{version}")

    location.parent.mkdir(parents=True, exist_ok=True)
    print(f"İndiriliyor: {workspace}/{project_slug} v{version} ({EXPORT_FORMAT}) -> {location}")
    project.version(int(version)).download(EXPORT_FORMAT, location=str(location), overwrite=overwrite)
    return location


def check_source_classes(location: Path) -> None:
    """Roboflow'un indirdiği data.yaml'daki sınıfları kontrol et, gerekirse uyar."""
    src_yaml = location / "data.yaml"
    if not src_yaml.exists():
        print(f"UYARI: {src_yaml} bulunamadı, sınıf kontrolü yapılamadı.")
        return
    names = yaml.safe_load(src_yaml.read_text(encoding="utf-8")).get("names", [])
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    print(f"İndirilen setin sınıfları: {names}")
    if [str(n).lower() for n in names] != ["drone"]:
        print(
            "UYARI: Veri seti tek sınıf 'drone' değil. data/data.yaml {0: drone} olarak yazıldı;\n"
            "       eğitimden ÖNCE etiketler tek sınıfa indirgenmeli (drone -> 0, diğer sınıfların\n"
            "       kutuları silinir, görüntüler arka plan/negatif olarak kalır).\n"
            "       Bu dönüşüm scripts/prepare_data.py (k1-veri-analisti) işidir."
        )
    for split in ("train", "valid", "test"):
        img_dir = location / split / "images"
        n = len(list(img_dir.glob("*"))) if img_dir.exists() else 0
        print(f"  {split:5s}: {n} görüntü" + ("" if n else "  <-- EKSİK"))


def write_data_yaml() -> None:
    DATA_YAML.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Ultralytics veri tanımı — Kişi 1 (Veri), scripts/download_data.py üretir.\n"
        "# Görüntüler Git'e girmez: repo dışındaki ../datasets/drone (+ Drive).\n"
        "# Roboflow doğrulama klasörü 'valid' adını kullanır.\n"
    )
    body = yaml.safe_dump(DATA_YAML_CONTENT, sort_keys=False, allow_unicode=True)
    DATA_YAML.write_text(header + body, encoding="utf-8")
    print(f"Yazıldı: {DATA_YAML}")


def main() -> None:
    args = parse_args()
    if not args.yaml_only:
        location = download(args.workspace, args.project, args.version, args.location.resolve(), args.overwrite)
        check_source_classes(location)
    write_data_yaml()


if __name__ == "__main__":
    main()
