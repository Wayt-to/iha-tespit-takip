# Devir Notu — Kişi 3 (Takip & Arayüz)

**Tarih:** 2026-12-04 · **Branch:** `takip-arayuz` (son commit `9f7b319`) · **PR:** #4 (açık, inceleme bekliyor)

Sonraki oturumda: `/basla 3` → bu dosyayı oku → `bash scripts/git_durum.sh` ile ekipten ne geldiğine bak.

## Durum: ekibi bekliyoruz
Kullanıcı: "buraya kadar olan kısımları push et, gerisi ekibin eklemelerinden sonra devam edecek." Yerelde bekleyen değişiklik yok.

## Bitenler (hepsi push'lu)
- `scripts/track.py`:
  - `run_tracking()` sözleşmesi korunuyor; canlı akış için `takip_akisi()` jeneratörü var.
  - ByteTrack eşik düzeltmesi: dedektör 0.1 ile çalışıyor; kullanıcının conf değeri `track_high_thresh` oluyor.
  - Kalman hızından hareket vektörü çiziliyor (0,5 sn ileri; 15 px/s altı "sabit").
  - H.264 çıktı yazılıyor, dosya atomik olarak taşınıyor.
  - Webcam (`--source 0`): Ctrl+C'de kayıt korunuyor.
- `app.py`:
  - Siyah-yeşil yer kontrol istasyonu (GCS) teması; HUD'da nişangâh yok.
  - Video seçilir seçilmez canlı ve kendi hızında işleniyor (üretici thread, en fazla 30 FPS gösterim); video bitince baştan başlıyor.
  - Webcam ile başlat/durdur, telemetri ve hedef listesi paneli.
  - Tema dosyası: `.streamlit/config.toml`.
- Rapor:
  - `docs/rapor/03_sonuclar.md` Bölüm 6–7 tamam; Bölüm 8 iskelet.
  - Kaynaklar [K3-1…10] `docs/rapor/04_sonuc_kaynakca.md` dosyasında.
- `results/figures/takip_vektor_ornek.png`: hazır (deneme) modelle üretildi, altyazısında bunu belirtiyor.
- Issue #1 ve #2'ye yorum bırakıldı:
  - Veri setine kuş/uçak gibi zor negatifler eklenmesi.
  - `best.pt` tek sınıf olmalı.
  - `lap` paketi.

## Sıradakiler (tetikleyici → iş)
1. **`best.pt` gelince** (Kişi 2, Drive → `models/weights/best.pt`):
   - Arayüzde ve CLI'da dene.
   - Kuş/uçak yanlış pozitiflerini deneme modeliyle karşılaştır.
2. **Resmi test videoları gelince** (Kişi 1, Drive → `data/videos/`):
   - Videoları işleyip çıktıları `results/videos/` altına koy.
   - ByteTrack ve BoT-SORT'u karşılaştır.
   - `results/figures/takip_*` şekillerini üret.
3. **Rapor:**
   - Bölüm 8'i doldur (takip sonuçları ve hata analizi).
   - §7.4'e FPS sayısını yaz.
   - §7.3'e arayüz ekran görüntüsünü ekle.
4. **Sunum:** Slayt 8–11 (`docs/sunum/k3_*`) ve demo senaryosu. Ekibi beklemeden de yazılabilir.
5. **İnsan işleri:**
   - 30–60 sn yedek demo kaydı (`best.pt` ile çekilmesi daha iyi).
   - PR #4'ün bir ekip arkadaşınca merge edilmesi.
   - `lap>=0.5.12` paketinin `requirements.txt`'e eklenmesine kullanıcı onayı (ortak dosya, hâlâ cevapsız).

## Dikkat
- **Asla commit etme:** `models/weights/hazir_drone_yolo11.pt` (Hugging Face'ten indirilen deneme modeli SkyGuardAI/drone-detection-yolov11) ve `data/videos/*.mp4`. Push öncesi kontrol et:
  ```bash
  git ls-files | grep -E '\.(pt|mp4)$'
  ```
- Kullanıcı "commit etme" derse değişikliği yerelde bırak.
- Görsel değişiklikleri önce kullanıcıya göster, beğenirse commit et.
- Deneme modeliyle görülenler:
  - Kuşları ve yolcu uçaklarını da drone sanıyor.
  - Küçük veya uzak drone'ları kaçırıyor.
  - Sahne kesmeli videolarda ID'ler kısa ömürlü (Auterion videosu: 49 ID). Bu sonuçlar raporda kesin sonuç olarak kullanılmaz.
- Arayüzü çalıştırmak için:
  ```bash
  source venv/bin/activate && streamlit run app.py --server.maxUploadSize 500
  ```
  Ardından http://localhost:8501 adresini aç.
