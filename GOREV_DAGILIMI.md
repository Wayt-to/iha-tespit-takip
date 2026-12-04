# 👥 Görev Dağılımı (1 Hafta)

> Ajanlar için teknik sözleşme ve dosya sahipliği: [`AGENTS.md`](AGENTS.md)

| Rol | Kişi | Branch | GitHub Issue |
|---|---|---|---|
| 🗂️ **Kişi 1 — Veri** | `__________` | `veri` | Kişi 1 issue'su |
| 🧠 **Kişi 2 — Model** | `__________` | `model` | Kişi 2 issue'su |
| 🎯 **Kişi 3 — Takip & Arayüz** | `__________` | `takip-arayuz` | Kişi 3 issue'su |

## 🗂️ Kişi 1 — Veri
- [ ] **Gün 1:** Roboflow Universe'ten drone veri setini YOLO formatında indir, ekibin Drive klasörüne koy
- [ ] **Gün 1:** `data/data.yaml` (tek sınıf: `drone`) → **Kişi 2'ye ilet**
- [ ] **Gün 1–2:** `scripts/prepare_data.py`: veri sayıları, bozuk etiket kontrolü
- [ ] **Gün 2:** `notebooks/01_veri_analizi.ipynb`: örnek görseller, bbox boyut dağılımı
- [ ] **Gün 2–3:** 2–3 test videosu bul, Drive'a koy → **Kişi 3'e ilet**
- [ ] **Gün 6:** `docs/rapor/01_giris_veri.md`

## 🧠 Kişi 2 — Model
- [ ] **Gün 1:** `notebooks/02_egitim_colab.ipynb`: Colab + Drive + ultralytics kurulumu
- [ ] **Gün 2:** YOLO11n eğitimi (50 epoch, 640px) → `best.pt`'yi Drive'a koy → **Kişi 3'e ilet**
- [ ] **Gün 3:** `scripts/evaluate.py` → `results/metrics/metrics.csv` + grafikler `results/figures/`
- [ ] **Gün 5:** (Zaman kalırsa) `yolo11s` ile karşılaştırma
- [ ] **Gün 6:** `docs/rapor/02_yontem_deneyler.md`

## 🎯 Kişi 3 — Takip & Arayüz
- [ ] **Gün 1–2:** `scripts/track.py`: hazır `yolo11n.pt` ile ByteTrack takibi (best.pt'yi bekleme)
- [ ] **Gün 2–3:** `app.py`: Streamlit arayüzü (video yükle → işle → izle/indir)
- [ ] **Gün 4:** `best.pt` ile test videolarını işle, çıktıları kaydet
- [ ] **Gün 5:** Başarılı/başarısız örneklerin ekran görüntüleri
- [ ] **Gün 6:** `docs/rapor/03_sonuclar.md` + `docs/sunum/`
- [ ] **Gün 7:** Demo videosu

## 🔗 Herkes
- [ ] **Gün 7:** Rapor bölümlerini birleştir, son okuma, teslim
- Her gün grupta kısa mesaj: "bugün ne yaptım / neye takıldım"

## Kim Kime Ne Verecek
```
Kişi 1 ──(data.yaml + veri seti, Gün 1)──► Kişi 2
Kişi 1 ──(test videoları, Gün 3)─────────► Kişi 3
Kişi 2 ──(best.pt, Gün 2-3)──────────────► Kişi 3
```
