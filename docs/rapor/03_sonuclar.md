# Bölüm 6–8: Takip, Sistem/Arayüz, Takip Sonuçları

> **SORUMLU: Kişi 3 (Takip & Arayüz)** · Toplam ~3,5 sayfa

## 6. Yöntem: ByteTrack ile Takip (~1 sayfa)
- **Takip-tespit yaklaşımı (tracking-by-detection):** her karede tespit, ardından kareler arası eşleştirme
- **ByteTrack'in adımları (şema ile):**
  1. Kalman filtresi ile her izin bir sonraki konumunu tahmin et
  2. Yüksek güvenli kutuları IoU ile izlerle eşleştir (Macar algoritması)
  3. **Düşük güvenli kutuları da** kalan izlerle eşleştir (ByteTrack'in farkı; örtülme/bulanıklıkta işe yarar)
  4. Eşleşmeyen izi bir süre (track buffer) sakla, sonra sil; yeni kutuya yeni ID ver
- Kullanılan parametreler: `track_high_thresh`, `track_low_thresh`, `track_buffer`, `match_thresh`
- (Opsiyonel) BoT-SORT ile kısa karşılaştırma

## 7. Sistem ve Arayüz (~1 sayfa)
- **Uçtan uca akış şeması:** Video → ön işleme → YOLO11 → ByteTrack → çizim → çıktı videosu
- **Arayüz (Streamlit):** ekran görüntüsü + özellikler (video yükleme, güven eşiği, tracker seçimi, İHA sayısı, indirme)
- **Çalıştırma ortamı:** donanım (ör. MacBook, MPS), FPS ölçümü

## 8. Takip Sonuçları ve Hata Analizi (~1,5 sayfa)
- **Test videoları tablosu:** video, süre, drone sayısı, ortalama FPS, ID değişimi (gözle sayım)
- **Nitel sonuçlar:** her videodan 2–3 kare (ID'li kutular, iz çizgisi)
- **Başarısız durumlar (önemli!):**
  - çok küçük/uzak drone kaçırılıyor
  - kuş/uçak drone sanılıyor (yanlış pozitif)
  - drone kadrajdan çıkıp girince ID değişiyor
  - hızlı hareket/bulanıklık
- Her hata için olası çözüm (daha büyük imgsz, SAHI, daha fazla veri, Re-ID)
