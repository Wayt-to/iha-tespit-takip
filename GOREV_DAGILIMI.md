# 👥 Görev Dağılımı (1 Hafta)

> Ajanlar için teknik sözleşme: [`AGENTS.md`](AGENTS.md) · Rapor/sunum paylaşımı: [`docs/BOLUM_PAYLASIMI.md`](docs/BOLUM_PAYLASIMI.md)

## Ajan Sistemi

Her kişinin bilgisayarında **1 şef ajan + 3 alt ajan** çalışır. Şef planlar, alt ajanlara iş verir ve git işlerini yapar. Alt ajanlar sadece kendi dosyalarına yazar.

```
Kişi 1 · Şef (ekip/kisi-1-veri/AGENT.md)
 ├─ k1-veri-toplayici      veri seti indirme, data.yaml, test videoları
 ├─ k1-veri-analisti       veri kontrolü, analiz notebook'u, veri grafikleri
 └─ k1-rapor-yazari        Rapor 1–3, slayt 1–4

Kişi 2 · Şef (ekip/kisi-2-model/AGENT.md)
 ├─ k2-egitim-muhendisi    Colab eğitim notebook'u (yolo11n + yolo11s)
 ├─ k2-degerlendirici      evaluate.py, metrics.csv, karşılaştırma, hata analizi
 └─ k2-rapor-yazari        Rapor 4–5, slayt 5–7 ve 12

Kişi 3 · Şef (ekip/kisi-3-takip-arayuz/AGENT.md)
 ├─ k3-takip-gelistirici   track.py (ByteTrack), tracker karşılaştırması
 ├─ k3-arayuz-gelistirici  app.py (Streamlit)
 └─ k3-rapor-sunum         Rapor 6–8, slayt 8–11, demo senaryosu
```

**Başlatma:** repoyu indir → Claude Code'u repo klasöründe aç → `/basla 1` (ya da 2, 3). Ortam kurulumu, branch, senkron ve görevler otomatik başlar.

---

## 🗂️ Kişi 1 — Veri · `__________`
**Branch:** `veri` · **Issue:** #1

| Alan | Sorumluluk |
|---|---|
| Kod | `scripts/download_data.py`, `scripts/prepare_data.py`, `data/data.yaml`, `notebooks/01_veri_analizi.ipynb` |
| Teslim | **Gün 1 öğlen:** veri seti (Drive) + `data.yaml` (PR) → Kişi 2 · **Gün 2:** 2–3 test videosu (Drive `videolar/`) → Kişi 3 |
| Rapor | 1. Giriş · 2. İlgili Çalışmalar · 3. Veri Seti |
| Sunum | Slayt 1–4 |
| İnsan işi | Roboflow hesabı + API anahtarı (`.env`), veri seti seçimini onaylama, Drive'a yükleme |

## 🧠 Kişi 2 — Model · `__________`
**Branch:** `model` · **Issue:** #2

| Alan | Sorumluluk |
|---|---|
| Kod | `notebooks/02_egitim_colab.ipynb`, `scripts/evaluate.py` |
| Teslim | **Gün 1 gece / Gün 2 sabah:** `best.pt` (Drive) → Kişi 3 · **Gün 3:** `metrics.csv` + grafikler (PR) |
| Deney | **YOLO11n ve YOLO11s karşılaştırması (zorunlu)** |
| Rapor | 4. Yöntem (YOLO11) · 5. Deneyler ve Sonuçlar |
| Sunum | Slayt 5–7 ve 12 |
| İnsan işi | Notebook'u Colab'da çalıştırma (eğitim 30 dk–1,5 saat), `best.pt`'yi Drive'a ve `models/weights/`'e koyma |

## 🎯 Kişi 3 — Takip & Arayüz · `__________`
**Branch:** `takip-arayuz` · **Issue:** #3

| Alan | Sorumluluk |
|---|---|
| Kod | `scripts/track.py`, `app.py` |
| Teslim | **Gün 1–2:** `track.py` (PR) · **Gün 2–3:** çalışan arayüz · **Gün 4:** işlenmiş videolar + ekran görüntüleri |
| Deney | ByteTrack ve BoT-SORT karşılaştırması |
| Rapor | 6. Takip (ByteTrack) · 7. Sistem ve Arayüz · 8. Takip Sonuçları |
| Sunum | Slayt 8–11 (demo dahil) |
| İnsan işi | `best.pt` ve videoları Drive'dan indirme, 30–60 sn demo ekran kaydı |

## 🔗 Ortak
- Rapor: Özet, 9. Sonuç, 10. Kaynakça (herkes kendi kaynağını ekler)
- PR'ları **insanlar** merge eder (ajanlar etmez): başkasının PR'ına kısa bakıp merge edin
- **Gün 7:** birleştirme, prova, teslim

## Kim Kime Ne Verecek
```
Kişi 1 ──(veri seti + data.yaml, Gün 1 öğlen)──► Kişi 2 ──(best.pt, Gün 1 gece/Gün 2)──► Kişi 3
Kişi 1 ──(test videoları, Gün 2)─────────────────────────────────────────────────────► Kişi 3
```
