# Bölüm 1–3: Giriş, İlgili Çalışmalar, Veri Seti

> **SORUMLU: Kişi 1 (Veri)** · Toplam ~4 sayfa

## 1. Giriş (~1 sayfa)
- **Motivasyon:** İHA'ların yaygınlaşması; havalimanı ihlalleri, kritik tesis güvenliği, izinsiz çekim, askeri tehditler
- **Problem:** İHA'lar görüntüde **küçük**, hızlı hareket eden ve kuş/uçakla karışabilen nesneler → zor bir tespit problemi
- **Amaç:** Videoda İHA'ları tespit eden ve her birine kimlik vererek takip eden bir sistem
- **Katkılarımız (madde madde):** veri setinin hazırlanması, YOLO11 ince ayarı, ByteTrack entegrasyonu, web arayüzü
- **Raporun düzeni:** "Bölüm 2'de ... anlatılmaktadır" paragrafı

## 2. İlgili Çalışmalar (~1–1,5 sayfa)
- **Klasik yöntemler:** radar, RF sinyal ve akustik tespit; görüntüde arka plan çıkarma → sınırları
- **Derin öğrenme ile nesne tespiti:**
  - İki aşamalı: R-CNN → Faster R-CNN (doğru ama yavaş)
  - Tek aşamalı: SSD, **YOLO ailesi** (v1 → v8 → YOLO11) (gerçek zamanlı)
  - Transformer tabanlı: DETR, RT-DETR
- **Çoklu nesne takibi:** SORT → DeepSORT → **ByteTrack** → BoT-SORT (1–2 cümle her biri)
- **İHA'ya özel çalışmalar:** Drone-vs-Bird Challenge, Anti-UAV yarışması; 2–3 makale kısaca
- Bizim çalışmamızın bunlar arasındaki yeri (1 paragraf)

## 3. Veri Seti (~1,5–2 sayfa)
- **Kaynak:** Roboflow Universe'teki veri setinin adı, linki, lisansı
- **Tablo:** train / val / test görüntü sayısı ve toplam kutu (bbox) sayısı
- **Örnek görseller:** etiketli 4–6 görüntüden oluşan bir ızgara (`results/figures/veri_ornekler.png`)
- **Analiz grafikleri:**
  - bbox boyut dağılımı (İHA'ların ne kadar küçük olduğunu gösterir)
  - görüntü başına nesne sayısı
- **Ön işleme ve veri artırma:** 640px yeniden boyutlandırma; Ultralytics varsayılanları (mosaic, flip, HSV) kısaca
- **Test videoları:** 2–3 video, kaynak, süre, neden seçildi (kolay/zor)
- **Sınırlamalar:** veri setinin eksikleri (ör. gece görüntüsü yok, tek tip drone)
