# 🛩️ İHA Tespit ve Takip Sistemi — 1 Haftalık Yol Haritası

> **Amaç:** Hazır bir drone veri setiyle YOLO11'i eğitmek, videoda İHA'ları tespit edip ID vererek takip etmek ve bunu bir web arayüzüyle göstermek.
> **Süre:** 7 gün · **Ekip:** 3 kişi (her birinde 1 şef + 3 alt ajan) → [`GOREV_DAGILIMI.md`](GOREV_DAGILIMI.md)

## Mimari

```
Video → YOLO11n/s (bizim eğittiğimiz) → ByteTrack (hazır) → bbox + ID'li çıktı videosu → Streamlit arayüzü
```

## Kullanılacaklar (hepsi hazır, sıfırdan yazmıyoruz)

- **Veri:** Roboflow Universe'ten YOLO formatında hazır bir "drone detection" veri seti
- **Model:** Ultralytics YOLO11n (ana) ve YOLO11s (karşılaştırma), ön-eğitimli ağırlıktan ince ayar
- **Takip:** Ultralytics içindeki ByteTrack (BoT-SORT ile karşılaştırma)
- **Eğitim:** Google Colab T4 GPU (yedek: Kaggle). Süre: ~2k görüntü 20–30 dk, ~5k görüntü ~1 saat
- **Arayüz:** Streamlit

## Günlük Plan

| Gün | Kişi 1 (Veri) | Kişi 2 (Model) | Kişi 3 (Takip & Arayüz) |
|---|---|---|---|
| **1** | Veri seti + `data.yaml` → **öğlen** PR | Colab notebook; **akşam yolo11n eğitimi** | `track.py` (hazır yolo11n.pt ile) |
| **2** | Veri analizi + test videoları | `best.pt` → Drive; **yolo11s eğitimi** | `app.py` (Streamlit) |
| **3** | Literatür taraması | `evaluate.py`, metrics.csv, n ve s karşılaştırması | `best.pt` entegrasyonu |
| **4** | Rapor 1–3 taslağı | Grafikler + hata analizi | Test videoları işlenir, ekran görüntüleri |
| **5** | Tampon / eksikler | Tampon (ör. imgsz 960 denemesi) | ByteTrack ve BoT-SORT karşılaştırması, demo kaydı |
| **6** | Rapor + slayt 1–4 | Rapor + slayt 5–7, 12 | Rapor + slayt 8–11 |
| **7** | **Ortak:** Özet, Sonuç, Kaynakça, birleştirme, prova, teslim | | |

## Kilometre Taşları

| # | Ne zaman | Kontrol |
|---|---|---|
| M1 | Gün 1 öğlen | `data.yaml` main'de |
| M2 | Gün 2 sabah | `best.pt` (yolo11n) Drive'da |
| M3 | Gün 3 | `metrics.csv` (n ve s) + arayüz çalışıyor |
| M4 | Gün 4 | Tüm test videoları işlendi |
| M5 | Gün 6 | Tüm rapor bölümleri + slaytlar dolu |
| M6 | Gün 7 | Teslim ✅ |

## Temel Komutlar

```bash
bash scripts/setup_env.sh                       # ortam kurulumu
bash scripts/git_durum.sh                       # ekip senkron durumu
python scripts/track.py --source data/videos/x.mp4
streamlit run app.py
```
