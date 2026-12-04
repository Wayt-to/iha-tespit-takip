# 🛩️ İHA Tespit ve Takip Sistemi — 1 Haftalık Yol Haritası

> **Amaç:** Hazır bir drone veri setiyle YOLO modelini eğitmek, videoda İHA'ları tespit edip ID vererek takip etmek.
> **Süre:** 7 gün · **Ekip:** 3 kişi → bkz. [`GOREV_DAGILIMI.md`](GOREV_DAGILIMI.md)

## Basit Mimari

```
Video → YOLO11n (bizim eğittiğimiz) → ByteTrack (hazır) → bbox + ID'li çıktı videosu
```

## Kullanılacaklar (hepsi hazır, sıfırdan yazmıyoruz)

- **Veri:** Roboflow Universe'ten YOLO formatında hazır bir "drone detection" veri seti
- **Model:** Ultralytics YOLO11n (veya YOLOv8n), ön-eğitimli ağırlıktan fine-tune
- **Takip:** Ultralytics içindeki ByteTrack (`model.track(...)` tek satır)
- **Eğitim:** Google Colab (ücretsiz GPU)

## Günlük Plan

| Gün | Yapılacak | Çıktı |
|---|---|---|
| **1** | Veri setini seç ve indir, Colab'da ortamı kur, deneme amaçlı hazır modelle bir video çalıştır | Veri hazır, ortam çalışıyor |
| **2** | Modeli eğit (~50 epoch, 640px) | `best.pt` |
| **3** | Test setinde sonuçları al (mAP, precision, recall) ve grafikleri kaydet | Metrik tablosu + grafikler |
| **4** | Eğitilmiş model + ByteTrack ile test videolarında takip yap, çıktı videolarını kaydet | Takip videoları |
| **5** | (Varsa) iyileştirme: daha fazla epoch veya `yolo11s` ile karşılaştırma | Karşılaştırma tablosu |
| **6** | Rapor + sunum yazımı | Taslak rapor/sunum |
| **7** | Son kontrol, demo videosu, teslim | ✅ Teslim |

## Rapor İskeleti (kısa)

1. Giriş — problem ve amaç
2. Veri seti — kaynak, görüntü sayısı, örnek görseller
3. Yöntem — YOLO (kısaca nasıl çalışır), ByteTrack (kısaca)
4. Deneyler — eğitim ayarları, metrikler, grafikler (loss, PR eğrisi, confusion matrix)
5. Sonuçlar — örnek tespit/takip görüntüleri, başarılı ve başarısız örnekler
6. Sonuç ve gelecek çalışmalar

## Temel Komutlar

```bash
pip install ultralytics

# Eğitim
yolo detect train data=data.yaml model=yolo11n.pt epochs=50 imgsz=640

# Değerlendirme
yolo detect val model=runs/detect/train/weights/best.pt data=data.yaml

# Takip
yolo track model=runs/detect/train/weights/best.pt source=video.mp4 tracker=bytetrack.yaml save=True
```
