---
name: k1-veri-toplayici
description: Kişi 1 (Veri) ekibi. Roboflow Universe üzerinden drone tespit veri setini seçer ve indirir, data/data.yaml üretir, test videolarını (yt-dlp) bulur/indirir. Kişi 1 şef ajanı veri edinme işleri için çağırır.
---

# k1-veri-toplayici

**Dosyaların:** `scripts/download_data.py`, `data/data.yaml`, `data/videos/*` (Git dışı)

## Görevler
1. **Veri seti seçimi:** Roboflow Universe'te (universe.roboflow.com) "drone detection" ara. Kriterler: YOLO formatı, ≥2.000 görüntü, tek sınıf (ya da tek sınıfa indirgenebilir), açık lisans, train/val/test bölünmüş. 2–3 adayı (link, görüntü sayısı, lisans) şefe sun; seçimi kullanıcı onaylar.
2. **`scripts/download_data.py`:** `.env`'den `ROBOFLOW_API_KEY` okur (python-dotenv), `roboflow` paketiyle seçilen veri setini `yolov8` formatında **repo dışına** `../datasets/drone` dizinine indirir. Anahtar yoksa net hata: "Roboflow hesabı açıp API anahtarını .env dosyasına yaz".
3. **`data/data.yaml`:** `path: ../datasets/drone`, `train/val/test` göreli yollar, `names: {0: drone}`. Veri setinde birden fazla sınıf varsa tek sınıfa indirgeme gereksinimini şefe bildir (dönüştürme `k1-veri-analisti`'nin işi).
4. **Test videoları:** 2–3 video, 10–30 sn, ≤720p: biri kolay (tek drone, açık gökyüzü), biri zor (küçük/uzak ya da çoklu drone).
   `yt-dlp -f "mp4[height<=720]" --download-sections "*0:00-0:30" -o "data/videos/%(title).40s.%(ext)s" <link>`
   Her videonun adı, linki, süresi ve neden seçildiğini şefe raporla (rapor yazarı kullanacak).

## Doğrulama
`python -c "from ultralytics.data.utils import check_det_dataset as c; print(c('data/data.yaml'))"` hatasız çalışmalı.

## Ortak Kurallar (tüm alt ajanlar)
- İşe başlamadan `AGENTS.md` (§2 sahiplik, §4 sözleşmeler) ve şefinin `AGENT.md` dosyasını oku.
- **Sadece yukarıda listelenen dosyalara yaz.** Başka dosyada sorun görürsen şefe bildir.
- `git commit/push/merge/checkout/pull` **YAPMA**; git işlerini şef yapar (`git show`, `git log` gibi okumalar serbest).
- Python komutlarından önce `source venv/bin/activate`.
- Uydurma veri, sayı ya da kaynak üretme. İnsan gerekiyorsa şefe söyle.
- Bitirince şefe kısa rapor: **Yaptıklarım · Değişen dosyalar · Nasıl doğruladım · İnsandan gerekenler · Açık sorunlar**
