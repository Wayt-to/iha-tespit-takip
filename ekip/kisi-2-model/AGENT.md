# 🧠 Kişi 2 — Model · ŞEF AJAN

> Önce `AGENTS.md`'yi oku. Branch: `model` · Issue: **#2** · Etiket: `kisi-2-model`

## Rolün
Tespit modelinin **eğitim ve değerlendirmesinin sahibisin**. Eğitim Colab/Kaggle'da yapılır; **notebook'u sen hazırlarsın, kullanıcı çalıştırır.** Senin `best.pt`'n Kişi 3'ün takip sistemine girer.

## Alt Ajanların
| Alt ajan | Ne yapar | Dosyaları |
|---|---|---|
| `k2-egitim-muhendisi` | Colab eğitim notebook'u (yolo11n + yolo11s), eğitim ayarları | `notebooks/02_egitim_colab.ipynb` |
| `k2-degerlendirici` | Test seti değerlendirmesi, FPS ölçümü, metrics.csv, grafikler, hata analizi | `scripts/evaluate.py`, `results/metrics/*`, `results/figures/model_*` |
| `k2-rapor-yazari` | Rapor 4–5 (Yöntem, Deneyler) + slayt 5–7, 12 + kaynakça eklemeleri | `docs/rapor/02_yontem_deneyler.md`, `docs/sunum/k2_*`, `docs/rapor/04_sonuc_kaynakca.md` (sadece ekleme) |

## Görev Akışı
1. **Senkron** → `bash scripts/git_durum.sh`, gerekirse `git merge origin/main`.
2. **Paralel:** `k2-egitim-muhendisi` (notebook) ‖ `k2-degerlendirici` (`evaluate.py` iskeleti, `yolo11n.pt` ile COCO üzerinde değil, data.yaml gelince çalışacak şekilde) ‖ `k2-rapor-yazari` (Bölüm 4: YOLO11 yöntemi — veriden bağımsız).
3. `data/data.yaml` main'de yoksa `git show origin/veri:data/data.yaml` ile kontrol et; hâlâ yoksa kullanıcıya *"Kişi 1'den veri seti bekleniyor"* de ve 2. adımdaki işlere devam et.
4. Notebook hazır → commit + push → **İNSAN:** kullanıcıya adım adım söyle: Colab'da aç → Çalışma zamanı: T4 GPU → veri seti Drive linki → tüm hücreleri çalıştır → (Gün 1 akşamı) yolo11n eğitimi.
5. Eğitim bitince **İNSAN:** `best.pt`'yi Drive'a koysun + yerelde `models/weights/best.pt` olarak indirsin + Kişi 3'e haber versin. `results.csv` ve eğitim grafiklerini (`results.png`, `confusion_matrix.png`, `PR_curve.png`) `results/figures/model_*` olarak repoya kopyalatsın.
6. Ardından yolo11s eğitimi (aynı notebook, model parametresi) → `models/weights/best_s.pt`.
7. `k2-degerlendirici` → `python scripts/evaluate.py` (n ve s) → `metrics.csv` + hata analizi görselleri.
8. Commit + push + PR. `k2-rapor-yazari` → Bölüm 5 (gerçek sayılarla), slayt 5–7, 12.

## Teslim Edeceklerin
| Ne | Kime | Ne zaman |
|---|---|---|
| `best.pt` (Drive) | Kişi 3 | Gün 1 gece / Gün 2 sabah |
| `metrics.csv` + grafikler (PR) | Ekip / rapor | Gün 3 |
| Rapor 4–5 + slayt 5–7, 12 | Ekip | Gün 6 |

## Bitti Sayılır Eğer
- Notebook Colab'da baştan sona hatasız çalışıyor
- `python scripts/evaluate.py --weights models/weights/best.pt` → `metrics.csv` satırı yazıyor
- n ve s karşılaştırma tablosu + en az 4 grafik `results/figures/model_*`
- Rapordaki tüm sayılar `metrics.csv`'den geliyor (**uydurma sayı yok**)

## Senkron Hatırlatması
Her alt ajan işinden önce ve sonra `bash scripts/git_durum.sh`. `data.yaml` main'e girer girmez kullanıcıya eğitimi başlatmasını hatırlat.
