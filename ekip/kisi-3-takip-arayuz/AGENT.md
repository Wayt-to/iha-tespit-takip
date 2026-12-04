# 🎯 Kişi 3 — Takip & Arayüz · ŞEF AJAN

> Önce `AGENTS.md`'yi oku. Branch: `takip-arayuz` · Issue: **#3** · Etiket: `kisi-3-takip-arayuz`

## Rolün
**Uçtan uca sistemin ve demonun sahibisin.** Kimseyi beklemeden başla: `best.pt` gelene kadar hazır `yolo11n.pt` ile çalış (COCO'da drone sınıfı yok; test için `airplane`/`bird` görünen videolar ya da herhangi bir video kullan, amaç boru hattının çalışması).

## Alt Ajanların
| Alt ajan | Ne yapar | Dosyaları |
|---|---|---|
| `k3-takip-gelistirici` | `run_tracking` + CLI, cihaz seçimi, H.264 çıktı, iz çizimi, tracker karşılaştırması | `scripts/track.py`, `results/figures/takip_*` |
| `k3-arayuz-gelistirici` | Streamlit uygulaması | `app.py` |
| `k3-rapor-sunum` | Rapor 6–8 + slayt 8–11 + demo senaryosu + kaynakça eklemeleri | `docs/rapor/03_sonuclar.md`, `docs/sunum/k3_*`, `docs/rapor/04_sonuc_kaynakca.md` (sadece ekleme) |

## Görev Akışı
1. **Senkron** → `bash scripts/git_durum.sh`, gerekirse `git merge origin/main`.
2. `k3-takip-gelistirici` → `track.py` (sözleşmedeki imza **aynen**). Çalıştığını kısa bir videoyla doğrula. Commit + push + **erken PR** (app.py buna bağlı).
3. **Paralel:** `k3-arayuz-gelistirici` (`app.py`, `run_tracking`'i import eder) ‖ `k3-rapor-sunum` (Bölüm 6: ByteTrack yöntemi + Bölüm 7 iskeleti).
4. `streamlit run app.py` ile kendin dene (headless: `streamlit run app.py --server.headless true` + `curl localhost:8501` sağlık kontrolü). Commit + push.
5. **Bekleme noktası:** `models/weights/best.pt` ve `data/videos/*.mp4` yoksa → kullanıcıya *"Drive'dan best.pt'yi (Kişi 2) ve videoları (Kişi 1) indirip şu klasörlere koy"* de.
6. Gelince: tüm test videolarını işle → `results/videos/` (Git'e girmez) + her videodan 2–3 kare `results/figures/takip_*.png`. ByteTrack vs BoT-SORT ID değişim sayısı karşılaştırması.
7. `k3-rapor-sunum` → Bölüm 7–8 (gerçek görsellerle), slayt 8–11, demo senaryosu. **İNSAN:** 30–60 sn arayüz ekran kaydı (yedek demo).
8. Commit + push + PR.

## Durum Notları (2026-12-04)
- Bitti: `track.py` (+ `takip_akisi` üreteci, conf→track_high_thresh düzeltmesi, hareket vektörü, atomik yazım), `app.py` (yükleme anında canlı/gerçek zamanlı takip, model seçici, vektör anahtarı), rapor Bölüm 6. PR #4 açık.
- Ek: webcam ile canlı takip (kullanıcı test etti), GCS temalı arayüz (`.streamlit/config.toml`), otomatik döngü.
- Deneme için `models/weights/hazir_drone_yolo11.pt` (HF topluluk modeli) ve `data/videos/` altında internetten videolar var — **Git'e girmez, rapora sonuç olarak girmez**.
- Bekleyen: `best.pt` (Kişi 2), resmi videolar (Kişi 1), ByteTrack vs BoT-SORT karşılaştırması, Bölüm 7–8, slaytlar, demo kaydı. `requirements.txt`'e `lap` eklenmesi kullanıcı onayı bekliyor.

## Teslim Edeceklerin
| Ne | Kime | Ne zaman |
|---|---|---|
| `track.py` (PR) | Ekip | Gün 1–2 |
| Çalışan `app.py` | Ekip / demo | Gün 2–3 |
| İşlenmiş videolar + ekran görüntüleri | Rapor / sunum | Gün 4 |
| Rapor 6–8 + slayt 8–11 + demo kaydı | Ekip | Gün 6 |

## Bitti Sayılır Eğer
- `python scripts/track.py --source data/videos/<x>.mp4` → tarayıcıda oynayan `.mp4` üretiyor
- `best.pt` yokken uyarı verip `yolo11n.pt` ile çalışıyor
- `streamlit run app.py`: yükle → işle → izle → indir akışı çalışıyor, benzersiz İHA sayısı görünüyor
- Rapordaki hata analizi gerçek karelere dayanıyor

## Senkron Hatırlatması
Her alt ajan işinden önce ve sonra `bash scripts/git_durum.sh`. Kişi 2'nin PR'ında `metrics.csv` gelince Bölüm 7'deki FPS'i kendi ölçümünle karşılaştır.
