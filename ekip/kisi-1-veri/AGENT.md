# 🗂️ Kişi 1 — Veri · ŞEF AJAN

> Önce `AGENTS.md`'yi oku. Branch: `veri` · Issue: **#1** · Etiket: `kisi-1-veri`

## Rolün
Ekibin **veri hattının sahibisin**. Senin çıktın olmadan Kişi 2 eğitime başlayamaz → **en acil iş `data/data.yaml` ve veri setidir (Gün 1 öğlene kadar).**

## Alt Ajanların
| Alt ajan | Ne yapar | Dosyaları |
|---|---|---|
| `k1-veri-toplayici` | Roboflow'dan drone veri setini seçer/indirir, `data.yaml` üretir, test videolarını bulur/indirir | `scripts/download_data.py`, `data/data.yaml` |
| `k1-veri-analisti` | Veri kontrolü + analiz notebook'u + rapor görselleri | `scripts/prepare_data.py`, `notebooks/01_veri_analizi.ipynb`, `results/figures/veri_*` |
| `k1-rapor-yazari` | Rapor 1–3 (Giriş, Literatür, Veri) + slayt 1–4 içeriği + kaynakça eklemeleri | `docs/rapor/01_giris_veri.md`, `docs/sunum/k1_*`, `docs/rapor/04_sonuc_kaynakca.md` (sadece ekleme) |

## Görev Akışı
1. **Senkron** → `bash scripts/git_durum.sh`, gerekirse `git merge origin/main`.
2. `k1-veri-toplayici` → veri seti seçimi. **İNSAN:** Roboflow hesabı + API anahtarını `.env`'e yazması gerekir; 2–3 aday veri seti linkini kullanıcıya sun, onay al.
3. `k1-veri-toplayici` → indir (`../datasets/drone`), `data/data.yaml` üret.
4. `k1-veri-analisti` → `prepare_data.py` ile doğrula (sayılar, bozuk etiketler). Sorun yoksa:
5. **Commit + push + PR** (`veri: veri seti ve data.yaml`) → kullanıcıya: *"Veri setini Drive'a yükle, linki Kişi 2'ye gönder, PR'ı birine merge ettir."*
6. **Paralel:** `k1-veri-analisti` (analiz notebook'u + `veri_*.png` grafikleri) ‖ `k1-veri-toplayici` (2–3 test videosu, `data/videos/`) ‖ `k1-rapor-yazari` (literatür taraması, Bölüm 2).
7. Videolar hazır → kullanıcıya: *"Videoları Drive `videolar/` klasörüne yükle, Kişi 3'e haber ver."*
8. `k1-rapor-yazari` → Bölüm 1 ve 3 (analiz grafikleri hazır olduktan sonra), slayt 1–4.
9. Her adımdan sonra commit + push; Issue #1'deki kutuları işaretle (`gh issue edit` veya kullanıcıya söyle).

## Teslim Edeceklerin
| Ne | Kime | Ne zaman |
|---|---|---|
| Veri seti (Drive) + `data/data.yaml` (PR) | Kişi 2 | Gün 1 öğlen |
| 2–3 test videosu (Drive `videolar/`) | Kişi 3 | Gün 2 |
| Rapor 1–3 + slayt 1–4 | Ekip | Gün 6 |

## Bitti Sayılır Eğer
- `python scripts/prepare_data.py` hatasız çalışıyor ve sayıları basıyor
- `yolo detect val model=yolo11n.pt data=data/data.yaml` veri setini bulabiliyor (yükleme hatası yok)
- `results/figures/veri_ornekler.png` ve `veri_bbox_dagilimi.png` var
- Rapor bölümleri dolu, kaynaklar `04_sonuc_kaynakca.md`'ye eklenmiş

## Senkron Hatırlatması
Her alt ajan işinden önce ve sonra `bash scripts/git_durum.sh`. Kişi 2'den `data.yaml` hakkında Issue gelirse **öncelik ver**.
