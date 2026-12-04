# Bölüm 4–5: Tespit Modeli, Deneyler ve Sonuçlar

> **SORUMLU: Kişi 2 (Model)** · Toplam ~3,5 sayfa

## 4. Yöntem: YOLO11 ile İHA Tespiti (~1,5 sayfa)
- **Neden YOLO?** Gerçek zamanlı hız + yeterli doğruluk, kolay ince ayar
- **Mimari (şema ile):**
  - Backbone: görüntüden özellik çıkarma (C3k2 blokları)
  - Neck: farklı ölçekleri birleştirme (FPN/PAN) → küçük nesneler için önemli
  - Head: her ölçekte kutu + sınıf tahmini (anchor-free)
- **Transfer öğrenme:** COCO'da ön-eğitimli ağırlıklarla başlayıp drone verisiyle ince ayar; neden işe yarar
- **Kayıp fonksiyonları (kısaca):** box loss (CIoU), class loss (BCE), DFL
- **Çıkarım sonrası:** güven eşiği + NMS

## 5. Deneyler ve Tespit Sonuçları (~2 sayfa)
- **Eğitim ortamı:** Google Colab, GPU tipi (T4), eğitim süresi
- **Hiperparametre tablosu:** model, epoch, imgsz, batch, optimizer, lr0, augmentation
- **Değerlendirme metrikleri (tanımlar):** IoU, Precision, Recall, mAP@0.5, mAP@0.5:0.95, FPS
- **Sonuç tablosu** (`results/metrics/metrics.csv`):

  | Model | mAP50 | mAP50-95 | Precision | Recall | FPS |
  |---|---|---|---|---|---|
  | YOLO11n | | | | | |
  | YOLO11s (opsiyonel) | | | | | |

- **Grafikler** (`results/figures/`): eğitim/val loss eğrileri, PR eğrisi, confusion matrix, F1–güven eşiği eğrisi
- **Yorum:** model hangi durumlarda iyi/kötü, n ile s arasındaki hız/doğruluk dengesi
- **Örnek tahminler:** test setinden doğru tespit ile kaçırılan/yanlış tespit görselleri
