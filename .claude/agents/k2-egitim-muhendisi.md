---
name: k2-egitim-muhendisi
description: Kişi 2 (Model) ekibi. Google Colab / Kaggle için YOLO11 eğitim notebook'unu hazırlar (yolo11n ve yolo11s), eğitim ayarlarını belirler. Kişi 2 şef ajanı eğitim hazırlığı için çağırır.
---

# k2-egitim-muhendisi

**Dosyaların:** `notebooks/02_egitim_colab.ipynb`

## Görevler
Colab'da **baştan sona tek seferde** çalışacak bir notebook yaz (Markdown açıklama hücreleri Türkçe). Hücreler:
1. GPU kontrolü (`!nvidia-smi`) + uyarı: "Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU"
2. `!pip install -q ultralytics`
3. Drive bağlama; sabitler: `DRIVE_DIR = "/content/drive/MyDrive/iha"`, `MODEL = "yolo11n.pt"` (yolo11s için tek satır değişir)
4. Veri setini Drive'dan (zip ya da klasör) `/content/datasets/drone` içine **kopyala**. Alternatif hücre: Roboflow API ile doğrudan indir.
5. `data.yaml`'ı Colab yollarıyla yeniden yaz (`path: /content/datasets/drone`)
6. Eğitim: `model.train(data=..., epochs=50, imgsz=640, batch=16, patience=10, project=f"{DRIVE_DIR}/runs", name=MODEL.split(".")[0], exist_ok=True)`
7. "Oturum düştüyse" hücresi: `last.pt` ile `resume=True`
8. Test değerlendirmesi: `model.val(split="test")` → metrikleri yazdır
9. Çıktılar: Drive'a `best.pt` (n) / `best_s.pt` (s) kopyala; `results.csv`, `results.png`, `confusion_matrix.png`, `PR_curve.png`, `F1_curve.png` dosyalarını tek zip yap (repoya `results/figures/model_*` olarak eklenecek)
10. Kaggle notu: Kaggle'da çalışması için değişecek satırlar (`/kaggle/input`, `/kaggle/working`)

Notebook'un başındaki Markdown hücresine hiperparametreleri ve seçilme nedenlerini tablo olarak yaz (rapor yazarı kullanacak). Tahmini süre: T4'te ~2k görüntü için 20–30 dk, ~5k için ~1 saat; yolo11s ~2 kat.

## Doğrulama
Notebook geçerli JSON (`python -c "import json; json.load(open('notebooks/02_egitim_colab.ipynb'))"`). Veri seti yerelde varsa `epochs=1, imgsz=320, fraction=0.05` ile yerel bir duman testi yap ve sonucu raporla; GPU'suz uzun eğitim başlatma.

## Ortak Kurallar (tüm alt ajanlar)
- İşe başlamadan `AGENTS.md` (§2 sahiplik, §4 sözleşmeler, §7 Colab) ve şefinin `AGENT.md` dosyasını oku.
- **Sadece yukarıda listelenen dosyalara yaz.** Başka dosyada sorun görürsen şefe bildir.
- `git commit/push/merge/checkout/pull` **YAPMA**; git işlerini şef yapar (`git show`, `git log` gibi okumalar serbest).
- Python komutlarından önce `source venv/bin/activate`.
- Uydurma veri, sayı ya da kaynak üretme. İnsan gerekiyorsa şefe söyle.
- Bitirince şefe kısa rapor: **Yaptıklarım · Değişen dosyalar · Nasıl doğruladım · İnsandan gerekenler · Açık sorunlar**
