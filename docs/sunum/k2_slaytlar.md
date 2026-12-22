# Sunum — Slayt 5–7 ve 12 (Kişi 2: Model)

> **SORUMLU: Kişi 2 (Model)** · İçerik kaynağı: `docs/rapor/02_yontem_deneyler.md` Bölüm 4–5, `results/metrics/*.csv`, hazır model karşılaştırması için `docs/rapor/03_sonuclar.md` §8.2 (Tablo 8.2 ve 8.2b).
> Her slayt: başlık · 3–5 madde · önerilen görsel · konuşmacı notu (~45–60 sn).
> Tüm sayılar `results/metrics/metrics.csv`, `kaynak_metrikleri.csv`, `boyut_metrikleri.csv`, `hata_turleri.csv`, `kisayol_testi.csv` ve rapor tablolarından birebir alınmıştır (rapordaki yuvarlamalarla). Test kümesi: 1.417 görüntü, 893 kutu.
> Slayt 12 sunumun son slaytıdır; hata analizi, sınırlılıklar, gelecek çalışmalar ve kapanış/teşekkür burada yer alır.

---

## Slayt 5 — Yöntem: YOLO11 ile İHA Tespiti

**Başlık:** Tek aşamalı dedektör: YOLO11n ve YOLO11s

- **Neden YOLO?** Tespit tek ileri geçişte yapılır; gerçek zamanlı hız + rekabetçi doğruluk. Ultralytics eğitim, değerlendirme ve takibi (ByteTrack) tek arayüzde sunar.
- **Mimari (omurga → boyun → başlık):** C3k2 blokları + SPPF + C2PSA dikkat bloğu; FPN + PAN ile iki yönlü özellik birleştirme; P3/8, P4/16, P5/32 olmak üzere üç ölçekte **ayrık ve çapasız** tespit başlığı. P3 başlığı küçük İHA'lar için kritik (veri setindeki kutuların %43,8'i 640 px'te 32×32'nin altında).
- **İki ölçek, aynı mimari:** YOLO11n ≈2,6 M parametre / 6,6 GFLOP; YOLO11s ≈9,5 M parametre / 21,7 GFLOP (s, her katmanda iki kat kanal kullanır; COCO yapılandırması).
- **Transfer öğrenme:** COCO ön-eğitimli `yolo11n.pt` / `yolo11s.pt` ağırlıklarından ince ayar; sınıflandırma çıkışı tek sınıfa (`drone`, id 0) göre yeniden kurulur; hiçbir katman dondurulmadı.
- **Kayıp:** CIoU (kutu) + BCE (sınıf) + DFL (kutu dağılımı); ağırlıklar 7,5 / 0,5 / 1,5 (Ultralytics varsayılanı).

**Önerilen görsel:** Rapordaki Şekil 4.1'in (Mermaid, `02_yontem_deneyler.md` §4.2) sadeleştirilmiş hali. Ayrı bir PNG yoktur (rapordaki öneri: `results/figures/model_mimari.png` olarak dışa aktarılabilir; şu an repoda **yok**). Slayt için önerilen kısa diyagram:

```mermaid
flowchart LR
    I["Girdi<br/>640×640"] --> B["Omurga<br/>Conv + C3k2<br/>SPPF + C2PSA"]
    B --> N["Boyun<br/>FPN + PAN"]
    N --> H3["Başlık P3/8<br/>küçük nesne"]
    N --> H4["Başlık P4/16<br/>orta nesne"]
    N --> H5["Başlık P5/32<br/>büyük nesne"]
    H3 & H4 & H5 --> O["Güven eşiği + NMS<br/>→ drone kutuları"]
```

**Konuşmacı notu:**
> Tespit için YOLO11'i seçtik. YOLO, görüntüye tek bir kez bakıp bütün kutuları ve skorları aynı anda tahmin ediyor; bu yüzden videoda her karede çalışacak kadar hızlı. Mimari üç parçadan oluşuyor: omurga görüntüden özellik çıkarıyor, boyun farklı ölçeklerdeki özellikleri birleştiriyor, başlık da üç farklı ölçekte kutu tahmin ediyor. Bizim için en önemli kısım en yüksek çözünürlüklü P3 başlığı, çünkü veri setimizdeki kutuların yaklaşık %44'ü 640 pikselde 32×32'den küçük. Aynı mimarinin iki boyutunu denedik: en küçük olan YOLO11n ve yaklaşık 3,6 kat daha fazla parametresi olan YOLO11s. Modelleri sıfırdan eğitmedik; COCO'da önceden eğitilmiş ağırlıklardan başlayıp kendi veri setimizle ince ayar yaptık. Sınıf çıkışı tek sınıfa, yani "drone"a göre yeniden kuruldu ve tüm ağ uçtan uca güncellendi.

---

## Slayt 6 — Eğitim Kurulumu ve Eğitim Eğrileri

**Başlık:** Eğitim: aynı ayarlar, iki model

- **Veri:** Kişi 1'in hazırladığı tek sınıflı set (drone-vs-bird-detection v3 + UAV_tv): eğitim 8.257 görüntü / 6.078 kutu, doğrulama 2.648 / 1.656, test 1.417 / 893. Test kümesi eğitimde hiç kullanılmadı.
- **Hiperparametreler (Tablo 5.1, iki modelde aynı):** 50 epoch, `patience` 10, `batch` 16, `imgsz` 640, AMP açık, `seed` 0; mozaik 1,0 (son 10 epoch'ta kapalı), `fliplr` 0,5; döndürme ve MixUp yok.
- **Optimizatör:** `optimizer=auto` → Ultralytics fiilen **AdamW, lr 0,002** seçti (6.500 yineleme < 10.000). Argümandaki `lr0 = 0,01` ve `momentum = 0,937` kullanılmadı; epoch günlüğü bunu doğruluyor.
- **Süre ve en iyi epoch (Google Colab GPU):** YOLO11n 7.525 s (≈2,1 sa), YOLO11s 8.225 s (≈2,3 sa); erken durdurma tetiklenmedi, en iyi ağırlıklar iki modelde de 49. epoch.
- **Eğrilerden çıkanlar:** Eğitim ve doğrulama kayıpları birlikte düştü, belirgin aşırı öğrenme yok; 41. epoch'ta mozaik kapanınca kayıpta ani düşüş; mAP50-95 son epoch'lara kadar artıyor → model tam doymadı, daha uzun eğitim kazanç sağlayabilir.

**Önerilen görsel:** `results/figures/model_yolo11n_egitim_egrileri.png` (ana görsel; rapor Şekil 5.1 sol). İsteğe bağlı yan yana: `results/figures/model_yolo11s_egitim_egrileri.png`. Hiperparametreler için slayta Tablo 5.1'in kısaltılmış hali (yukarıdaki maddeler) yeterlidir.

**Konuşmacı notu:**
> Adil bir karşılaştırma için iki modeli birebir aynı ayarlarla eğittik; tek fark başlangıç ağırlıklarıydı. 50 epoch, 640 piksel görüntü boyutu ve 16'lık yığın kullandık, ayarların çoğu Ultralytics varsayılanı. Burada küçük bir ayrıntıya dikkat çekmek istiyorum: optimizatörü "auto" bıraktığımız için Ultralytics kendi kararını verdi ve AdamW'yi 0,002 öğrenme oranıyla kullandı. Yani argüman dosyasında görünen 0,01 değeri fiilen kullanılmadı; bunu epoch günlüğündeki öğrenme oranından da doğruladık. Eğitimler Colab'da her model için yaklaşık iki saat sürdü. Eğrilere baktığımızda doğrulama kaybı hiç yükselmiyor, yani aşırı öğrenme görmüyoruz. 41. epoch'taki ani düşüş, mozaik artırmanın kapatıldığı an. En iyi epoch 49 ve mAP50-95 hâlâ artıyordu; bu da daha uzun bir eğitimin işe yarayabileceğini gösteriyor.

---

## Slayt 7 — Test Sonuçları: Hız ve Doğruluk Dengesi

**Başlık:** Test kümesi sonuçları: YOLO11n mi, YOLO11s mi?

- **Tablo 5.2 (test kümesi, `metrics.csv`):**

  | Model | mAP50 | mAP50-95 | Precision | Recall | FPS |
  |---|---|---|---|---|---|
  | YOLO11n | 0,8141 | 0,5072 | 0,8883 | 0,7303 | 109,3 |
  | YOLO11s | 0,8204 | 0,5210 | 0,8824 | 0,7458 | 66,0 |

- **Fark küçük:** YOLO11s mAP50'de yalnızca +0,6, mAP50-95'te +1,4, duyarlılıkta +1,6 puan önde; buna karşılık ≈1,7 kat yavaş (FPS: Apple M4, MPS, yalnızca model çıkarımı).
- **PR eğrisi:** Duyarlılık ≈0,6–0,7'ye kadar hassasiyet 0,95'in üzerinde; eğri ≈0,91 duyarlılıkta kesiliyor → ana zayıflık yanlış alarmdan çok **kaçırma**.
- **Kaynağa göre (Tablo 5.5, YOLO11n):** drone-vs-bird-detection v3 mAP50 0,7385 / Recall 0,6558; UAV_tv mAP50 0,8945 / Recall 0,8620. Genel sonucu aşağı çeken, daha çeşitli olan drone-vs-bird v3 kaynağı.
- **Karar:** Başarımı sınırlayan model kapasitesinden çok veri; gerçek zamanlı takip için hız payı yüksek **YOLO11n** varsayılan model.

**Önerilen görsel:**
1. `results/figures/model_n_s_karsilastirma.png`: n ve s'nin metrik/FPS karşılaştırma grafiği (rapor Şekil 5.5).
2. `results/figures/model_yolo11n_PR_egrisi.png`: test kümesi PR eğrisi (rapor Şekil 5.2 sol; YOLO11s için `results/figures/model_yolo11s_PR_egrisi.png`).

**Konuşmacı notu:**
> Sonuçları eğitimde hiç görmediğimiz test kümesinde ölçtük: 1.417 görüntü, 893 drone kutusu. YOLO11n 0,814 mAP50 ve saniyede yaklaşık 109 kare; YOLO11s 0,820 mAP50 ve saniyede 66 kare. Yani büyük model doğrulukta yarım puan kadar önde ama yaklaşık 1,7 kat daha yavaş. PR eğrisi bize şunu söylüyor: model "drone" dediğinde neredeyse her zaman haklı, sorun bazı drone'ları hiç bulamaması. Test kümesini iki kaynağına ayırınca da tablo netleşiyor: UAV_tv'de mAP50 0,89, ama kuşlar, döndürülmüş ve gürültülü kareler içeren drone-vs-bird kaynağında 0,74'e düşüyor. Kanal sayısını iki katına çıkarmak bu zorluğu çözmedi; sorun daha çok veride. Takipte her karede ByteTrack ve çizim de çalıştığı için hız payı yüksek olan YOLO11n'yi varsayılan model olarak seçtik.

---

## Slayt 12 — Hata Analizi, Sınırlılıklar ve Gelecek Çalışmalar

**Başlık:** Model nerede yanılıyor, sırada ne var?

- **Hata türleri (YOLO11n, test, `conf = 0,25`, Tablo 5.4):** 893 kutunun 215'i kaçırıldı; bunların 134'ünde (≈üçte ikisi) kutu doğru yerde ama güven 0,25'in altında, 81'inde hiç tahmin yok. 128 yanlış pozitifin 34'ü aslında doğru drone etrafında isabetsiz kutu. → ByteTrack'in düşük skorlu kutuları kullanması bu yüzden yararlı.
- **Boyut analizi (Tablo 5.6):** Beklenenin aksine küçük nesneler daha kötü **değil** (640 px eşdeğerinde AP50: küçük 0,861, orta 0,778, büyük 0,803). Nedeni boyut ile kaynağın iç içe olması: küçük kutuların %91'i (320/353) daha kolay olan UAV_tv'den geliyor. Belirleyici etken boyuttan çok kaynak ve sahne çeşitliliği.
- **Kısayol (inpainting) testi (Tablo 5.7):** UAV_tv yanlış pozitiflerinin yalnızca %2,6'sı (n) / %4,1'i (s) HUD inpainting bölgesine düşüyor; maske alanı %9,0 → kısayol öğrenildiğine dair bulgu yok.
- **Hazır model paradoksu (rapor §5.8, §8.2):** Etiketli test kümesinde hazır HF YOLO11n açıkça daha kötü (mAP50 0,600'e karşı 0,814), ama yer seviyesi test videolarında drone'lu karelerin %78,5'inde tespit yapıyor (ekip YOLO11n %62,6). Ekibin modeli kendi veri dağılımına iyi uymuş, bu videolara daha zayıf genelleniyor.
- **Gelecek çalışmalar:** daha büyük giriş boyutu (`imgsz = 960`), dilimli çıkarım (SAHI), daha uzun eğitim (mAP50-95 hâlâ artıyordu), yer seviyesinden çekilmiş drone görüntüleri ve kuş gibi zor negatifler eklemek. **Teşekkürler — sorular?**

**Önerilen görsel:**
1. `results/figures/model_hata_fn.jpg`: kaçırılan örnekler (rapor Şekil 5.7).
2. `results/figures/model_hata_fp.jpg`: yanlış pozitif örnekleri (rapor Şekil 5.8).
3. (İsteğe bağlı, hazır model maddesi için) `results/figures/takip_model_karsilastirma.png` (Kişi 3, rapor Şekil 8.1).
Kapanışta ayrı bir "Teşekkürler / Sorular" ara ekranı kullanılabilir.

**Konuşmacı notu:**
> Son olarak modelin nerede yanıldığına baktık. Test kümesinde kaçırılan 215 drone'un yaklaşık üçte ikisinde model aslında doğru yere kutu koymuş ama emin olamamış; skor eşiğin altında kalmış. Bu, takipte ByteTrack'in düşük skorlu kutuları da kullanmasının neden işe yaradığını açıklıyor. Küçük nesnelerin daha zor olmasını bekliyorduk ama öyle çıkmadı: küçük kutuların neredeyse tamamı daha kolay olan UAV_tv kaynağından geliyor, yani asıl etken boyut değil kaynak. HUD yazılarını silerken modelin bu izleri ipucu olarak öğrenmiş olabileceğinden şüphelendik; test ettik, buna dair bir bulgu çıkmadı. En ilginç sonuç da şu: internetteki hazır model bizim test kümemizde çok daha kötü, ama YouTube videolarında daha fazla drone buluyor. Yani modelimiz kendi veri dağılımına iyi uymuş ama yer seviyesi sahnelere daha zayıf genelleniyor. Bu yüzden sırada daha büyük giriş boyutu, dilimli çıkarım, daha uzun eğitim ve yer seviyesinden çekilmiş, kuş içeren zor örnekler var. Dinlediğiniz için teşekkür ederiz, sorularınızı alabiliriz.
