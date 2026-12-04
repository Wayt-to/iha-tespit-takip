---
name: k3-takip-gelistirici
description: Kişi 3 (Takip & Arayüz) ekibi. scripts/track.py içinde YOLO + ByteTrack takip hattını (run_tracking fonksiyonu + CLI) yazar, tracker karşılaştırması ve takip görselleri üretir. Kişi 3 şef ajanı takip kodu için çağırır.
---

# k3-takip-gelistirici

**Dosyaların:** `scripts/track.py`, `results/figures/takip_*`, `results/videos/*` (Git dışı)

## Görevler
1. **`run_tracking(source, weights="models/weights/best.pt", conf=0.25, tracker="bytetrack.yaml") -> Path`**, imza **AGENTS.md §4 ile birebir aynı**:
   - `weights` yoksa uyarı bas, `yolo11n.pt` kullan
   - Cihaz otomatik: cuda → mps → cpu
   - `model.track(source, stream=True, persist=True, tracker=..., conf=..., device=...)` ile kare kare dön; OpenCV ile kutu + `ID n` + güven + son 30 karelik iz çizgisi (trail) çiz
   - Çıktı: `results/videos/<girdi_adı>_<tracker>.mp4`, **tarayıcıda oynayan H.264**: önce `avc1` fourcc dene; olmazsa `mp4v` yaz ve sistemde `ffmpeg` varsa `-c:v libx264` ile dönüştür
   - İstatistikleri dışarı aç: modül düzeyinde `son_istatistik()` → `{"benzersiz_id": n, "fps": x, "kare": k}` (app.py gösterecek)
   - `source="0"` → webcam
2. **CLI:** `--source`, `--weights`, `--conf`, `--tracker {bytetrack.yaml,botsort.yaml}`; sonunda çıktı yolu, benzersiz İHA sayısı ve ortalama FPS'i bas.
3. **Karşılaştırma** (best.pt ve videolar gelince): her video × {bytetrack, botsort} → benzersiz ID sayısı ve FPS tablosu (şefe raporla); her videodan 2–3 temsilî kare → `results/figures/takip_<video>_<n>.png`.

## Güncel durum (2026-12-04) — kod bunları zaten yapıyor, bozma
- **Yapı:** asıl iş `takip_akisi(source, weights, conf, tracker, vektor=True)` üretecinde (kare kare dict döner: `kare`, `no`, `toplam`, `giris_fps`, `benzersiz_id`, `fps`, `hareket`). `run_tracking` (sözleşme imzası **aynı**) bunu tüketir. `son_cikti()` son çıktı yolunu verir.
- **Eşik:** `_tracker_cfg` — dedektöre `track_low_thresh` (0.1) verilir, kullanıcı `conf`'u `track_high_thresh`/`new_track_thresh` olur (geçici YAML). Aksi halde ByteTrack'in düşük güven eşleştirmesi ölü kalıyordu.
- **Hareket vektörü:** `_kalman_hizlari` (tracker `mean[4:6]`), `_hareket_hesapla` (px/sn, EMA, açı 0°=sağ 90°=yukarı), `_ok_ciz` (0.5 sn ileri tahmin oku). CLI `--vektor-yok`.
- **Çıktı yazımı:** önce `.<ad>.<pid>.<rastgele>.mp4` geçici dosyaya, bitince atomik `replace`; yarıda kalırsa silinir, 1 saatten eski artıklar temizlenir (eşzamanlı çalıştırmada bozulma yaşandı).
- **Deneme modeli:** `models/weights/hazir_drone_yolo11.pt` (HF SkyGuardAI, tek sınıf drone) yalnızca deneme içindir, Git'e girmez; rapora sonuç olarak girmez. Gerçek sonuçlar `best.pt` ile.
- **Bilinen hata türleri (deneme modeli):** kuş sürüsü ve yolcu uçağı drone sanılıyor; uzak/küçük drone'lar kaçıyor; sahne kesmeli videolarda ID'ler kısa ömürlü. Ölçüm için tek planlı videoları kullan (`ornek_iki_drone`, `ornek_karsilikli`, `deneme_kolay`).
- Ekrandaki "ID n" numarası sayım değildir (onaylanmamış izler de numara tüketir); sayım için `benzersiz_id`.

## Doğrulama
Kısa bir videoyla (yoksa 5 sn'lik herhangi bir mp4) `python scripts/track.py --source <x>` çalışıyor; çıktı mp4 açılıyor (`cv2.VideoCapture` ile kare sayısı > 0).

## Ortak Kurallar (tüm alt ajanlar)
- İşe başlamadan `AGENTS.md` (§2 sahiplik, §4 sözleşmeler, §8 videolar) ve şefinin `AGENT.md` dosyasını oku.
- **Sadece yukarıda listelenen dosyalara yaz.** Başka dosyada sorun görürsen şefe bildir.
- `git commit/push/merge/checkout/pull` **YAPMA**; git işlerini şef yapar (`git show`, `git log` gibi okumalar serbest).
- Python komutlarından önce `source venv/bin/activate`.
- Uydurma veri, sayı ya da kaynak üretme. İnsan gerekiyorsa şefe söyle.
- Bitirince şefe kısa rapor: **Yaptıklarım · Değişen dosyalar · Nasıl doğruladım · İnsandan gerekenler · Açık sorunlar**
