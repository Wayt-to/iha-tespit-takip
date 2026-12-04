# AGENTS.md — Proje Bağlamı (Tüm AI ajanları önce bunu okusun)

Bu repo 3 kişilik bir öğrenci ekibinin **Derin Öğrenme dersi ödevi**dir. Her öğrenci kendi AI ajanıyla (Claude Code, Codex, Cursor vb.) **paralel** çalışır. Sen bu ajanlardan birisin. Bu dosya ortak sözleşmedir; buradaki kurallara uy.

## 1. Proje Ne?

Videoda **İHA (drone) tespiti ve takibi**.

```
Video ─► YOLO11n (veri setimizle fine-tune) ─► ByteTrack (Ultralytics içinde hazır) ─► bbox + ID'li çıktı videosu
                                                                                     └► Streamlit demo arayüzü
```

- **Teslim: 1 hafta.** Basit tut. Sıfırdan model/tracker yazma; Ultralytics'in hazır API'lerini kullan.
- Tek sınıf: `drone` (class id `0`).
- Eğitim **Google Colab GPU**'da yapılır; yerel makinede sadece çıkarım (inference) + arayüz çalışır.

## 2. Ekip ve Sahiplik (ÇAKIŞMAYI ÖNLEMEK İÇİN EN ÖNEMLİ KISIM)

Önce kullanıcına **hangi kişi olduğunu** sor (Kişi 1 / 2 / 3), sonra **sadece o kişinin dosyalarına** yaz.

| Kişi | Rol | Branch | Sahip olduğu dosyalar (sadece bunlara yaz) |
|---|---|---|---|
| **Kişi 1** | Veri | `veri` | `scripts/prepare_data.py`, `data/data.yaml`, `notebooks/01_veri_analizi.ipynb`, `docs/rapor/01_giris_veri.md` |
| **Kişi 2** | Model | `model` | `notebooks/02_egitim_colab.ipynb`, `scripts/evaluate.py`, `results/metrics/*`, `results/figures/*`, `docs/rapor/02_yontem_deneyler.md` |
| **Kişi 3** | Takip & Arayüz | `takip-arayuz` | `scripts/track.py`, `app.py`, `results/videos/*`, `docs/rapor/03_sonuclar.md`, `docs/sunum/*` |
| Ortak | — | — | `docs/rapor/00_ozet.md`, `docs/rapor/04_sonuc_kaynakca.md` (herkes kendi kaynaklarını ekler), `docs/BOLUM_PAYLASIMI.md`, `README.md`, `AGENTS.md`, `requirements.txt`, `.gitignore` → **değiştirmeden önce kullanıcına sor**, değişikliği PR açıklamasında belirt |

Başka kişinin dosyasında bir sorun görürsen **düzeltme**, bunun yerine o dosyanın sahibine GitHub Issue aç (`gh issue create`).

## 3. Arayüz Sözleşmeleri (Kişiler bu noktalarda birbirine bağlanır)

Bu yollar ve imzalar **sabittir**; değiştirmek gerekirse önce Issue açılır.

| Sözleşme | Üreten | Kullanan | Detay |
|---|---|---|---|
| `data/data.yaml` | Kişi 1 | Kişi 2 | Ultralytics formatı, `names: {0: drone}`, `train/val/test` yolları **göreli** (`path: ../datasets/drone` gibi). Görüntüler Git'e **girmez**, Google Drive'da durur. |
| `models/weights/best.pt` | Kişi 2 | Kişi 3 | Eğitilmiş YOLO ağırlığı. Git'e **girmez**; Drive'dan indirilir. Yoksa kod `yolo11n.pt`'ye düşmeli (uyarı basarak). |
| `scripts/track.py::run_tracking(source, weights, conf, tracker) -> Path` | Kişi 3 | `app.py` | Videoyu işler, çıktı video yolunu döner. CLI: `python scripts/track.py --source X.mp4` |
| `scripts/evaluate.py` | Kişi 2 | Rapor | `results/metrics/metrics.csv` üretir (kolonlar: `model,mAP50,mAP50-95,precision,recall,fps`) |
| `data/videos/*.mp4` | Kişi 1 | Kişi 3 | Test videoları. Git'e **girmez** (büyük), Drive'da paylaşılır. |

## 4. Git İş Akışı

1. `main`'e **asla doğrudan push etme.**
2. Kendi branch'inde çalış: `git checkout <branch>` (yoksa `git checkout -b <branch>`).
3. Başlamadan önce: `git pull origin main` ve gerekirse `git merge main`.
4. Küçük, anlamlı commit'ler. Commit mesajı Türkçe olabilir: `veri: data.yaml eklendi`.
5. İş bitince: `gh pr create --base main` → açıklamada hangi Issue'yu kapattığını yaz (`Closes #N`).
6. Büyük dosyalar (`*.pt`, veri seti görüntüleri, `*.mp4`) **commit edilmez** (`.gitignore` engelliyor).

## 5. Ortam

- Python **3.10+** önerilir. `pip install -r requirements.txt`
- Yerel: `python -m venv venv && source venv/bin/activate` (Windows: `venv\Scripts\activate`)
- Colab: `!pip install ultralytics` + Google Drive mount.
- Komutlar repo kökünden çalıştırılır.
- **Cihaz seçimi:** çıkarım kodunda cihazı otomatik seç: `cuda` varsa o, yoksa Apple Silicon'da `mps`, yoksa `cpu` (`torch.backends.mps.is_available()`). Mac'te `mps` CPU'ya göre çok daha hızlıdır.

## 5.1 Videolar

- Videolar **eğitimde kullanılmaz**; sadece test/demo içindir (eğitim Roboflow görüntüleriyle yapılır).
- Kişi 1, 10–30 sn, ≤720p, 2–3 video bulur (kolay: tek drone açık gökyüzü / zor: küçük-uzak veya çoklu drone), Drive'daki `videolar/` klasörüne koyar.
- Herkes bunları yerelde `data/videos/` içine koyar (Git'e girmez).
- `scripts/track.py --source <video|0>`: `0` = webcam. Çıktılar `results/videos/` altına, tarayıcıda oynatılabilir `.mp4` (H.264) olarak.
- Rapor/sunum için çıktı videolarından ekran görüntüsü + 30–60 sn arayüz ekran kaydı (canlı demo yedeği) alınır.

## 6. Kod Stili

- Basit, okunabilir Python. Her script'in en üstünde kısa docstring (ne yapar, nasıl çalıştırılır).
- Yollar için `pathlib.Path`. Sabit yolları dosyanın üstünde sabit olarak tanımla.
- Gereksiz soyutlama, sınıf hiyerarşisi, config sistemi **yok**. Bu 1 haftalık bir ödev.

## 7. Takvim (Bkz. ROADMAP.md)

Gün 1 veri+ortam · Gün 2 eğitim · Gün 3 değerlendirme · Gün 4 takip · Gün 5 arayüz/iyileştirme · Gün 6 rapor · Gün 7 teslim.
