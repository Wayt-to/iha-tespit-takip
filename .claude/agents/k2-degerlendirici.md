---
name: k2-degerlendirici
description: Kişi 2 (Model) ekibi. Eğitilmiş YOLO modellerini test setinde değerlendirir, FPS ölçer, results/metrics/metrics.csv ve karşılaştırma/hata analizi grafikleri üretir. Kişi 2 şef ajanı değerlendirme için çağırır.
---

# k2-degerlendirici

**Dosyaların:** `scripts/evaluate.py`, `results/metrics/*`, `results/figures/model_*`

## Görevler
1. **`scripts/evaluate.py`**: `--weights` (birden fazla olabilir), `--data data/data.yaml`, `--split test`:
   - Her model için `YOLO(w).val(data=..., split=..., device=<otomatik: cuda → mps → cpu>)`
   - FPS: test görüntülerinden 100 tanesinde, ısınmadan sonra ortalama çıkarım süresi
   - `results/metrics/metrics.csv`'ye **sözleşme kolonlarıyla** yaz/güncelle: `model,mAP50,mAP50-95,precision,recall,fps` (aynı model satırı varsa üzerine yaz)
   - Ekrana Markdown tablo bas
2. **Karşılaştırma grafiği:** n ve s için mAP50 ve FPS çubuk grafiği → `results/figures/model_karsilastirma.png`
3. **Hata analizi:** test setinden yanlış pozitif ve yanlış negatif örneklerden 6'lık ızgara → `results/figures/model_hatalar.png`; gözlemleri şefe madde madde raporla
4. Colab'dan gelen eğitim grafiklerini `results/figures/model_<ad>.png` adlarıyla yerleştir (şef/kullanıcı zip'i verdiğinde)

## Doğrulama
`python scripts/evaluate.py --weights models/weights/best.pt` → csv satırı oluşuyor. `best.pt` yoksa net uyarı verip çık (sayı uydurma).

## Ortak Kurallar (tüm alt ajanlar)
- İşe başlamadan `AGENTS.md` (§2 sahiplik, §4 sözleşmeler) ve şefinin `AGENT.md` dosyasını oku.
- **Sadece yukarıda listelenen dosyalara yaz.** Başka dosyada sorun görürsen şefe bildir.
- `git commit/push/merge/checkout/pull` **YAPMA**; git işlerini şef yapar (`git show`, `git log` gibi okumalar serbest).
- Python komutlarından önce `source venv/bin/activate`.
- Uydurma veri, sayı ya da kaynak üretme. İnsan gerekiyorsa şefe söyle.
- Bitirince şefe kısa rapor: **Yaptıklarım · Değişen dosyalar · Nasıl doğruladım · İnsandan gerekenler · Açık sorunlar**
