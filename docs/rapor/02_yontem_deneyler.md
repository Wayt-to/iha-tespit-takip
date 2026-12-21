# Bölüm 4–5: Tespit Modeli, Deneyler ve Sonuçlar

> **SORUMLU: Kişi 2 (Model)** · Kaynaklar `04_sonuc_kaynakca.md` içinde [K2-n] (ve Kişi 1'in listesindeki ortak künyeler için [K1-n]) etiketiyle verilmiştir; nihai numaralandırma birleştirmede yapılacaktır.

## 4. Yöntem: YOLO11 ile İHA Tespiti

### 4.1. Neden YOLO?

Bu çalışmada tespit modeli, videodaki her karede çalışacak ve çıktısı doğrudan bir çoklu nesne takipçisine (Bölüm 6) aktarılacaktır. Bu nedenle modelden yalnızca yüksek doğruluk değil, kare hızına yetişebilecek düşük bir çıkarım süresi de beklenmektedir. İki aşamalı yöntemler (R-CNN ailesi) önce aday bölgeler üretip ardından bunları sınıflandırdığı için doğru ancak görece yavaştır [K1-2], [K1-3]. YOLO (You Only Look Once) ailesi ise tespiti, görüntünün tek bir ileri geçişinde kutu koordinatlarını ve sınıf olasılıklarını birlikte kestiren bir regresyon problemi olarak ele alır [K1-4]; bu sayede gerçek zamanlı hızlara ulaşırken rekabetçi doğruluk sunar. Bölüm 2.2'de özetlenen gelişim çizgisinin güncel üyelerinden biri olan YOLO11 [K1-8], [K2-1], Ultralytics kütüphanesi içinde eğitim, doğrulama, çıkarım ve takip için tek bir arayüz sunmaktadır. Bu özellik, bir haftalık proje süresinde modelin hızla ince ayarlanmasını ve aynı kütüphanedeki ByteTrack uygulamasıyla doğrudan birleştirilmesini mümkün kılmıştır. Çalışmada, aynı mimarinin iki ölçeği karşılaştırılmıştır: en küçük ve en hızlı sürüm olan YOLO11n ile ondan yaklaşık 3,6 kat daha fazla parametre içeren YOLO11s.

### 4.2. Mimari

YOLO11, nesne tespitine yönelik tek aşamalı modellerin genel düzenini izleyerek üç bölümden oluşur: özellik çıkaran bir **omurga (backbone)**, farklı ölçeklerdeki özellikleri birleştiren bir **boyun (neck)** ve her ölçekte tahmin üreten bir **başlık (head)** [K1-9], [K2-1]. Aşağıdaki açıklama, Ultralytics kütüphanesindeki `yolo11.yaml` model tanımına dayanmaktadır [K1-8]. Mimarinin genel akışı Şekil 4.1'de gösterilmiştir.

```mermaid
flowchart LR
    I["Girdi<br/>640×640×3"] --> B1["Conv (s=2)<br/>P1/2"]
    B1 --> B2["Conv (s=2) + C3k2<br/>P2/4"]
    B2 --> B3["Conv (s=2) + C3k2<br/>P3/8"]
    B3 --> B4["Conv (s=2) + C3k2<br/>P4/16"]
    B4 --> B5["Conv (s=2) + C3k2<br/>P5/32"]
    B5 --> SP["SPPF"] --> PSA["C2PSA"]

    subgraph OMURGA["Omurga (backbone)"]
        B1
        B2
        B3
        B4
        B5
        SP
        PSA
    end

    subgraph BOYUN["Boyun (neck): FPN + PAN"]
        U1["Yukarı örnekle + birleştir<br/>+ C3k2 (P4)"]
        U2["Yukarı örnekle + birleştir<br/>+ C3k2 (P3)"]
        D1["Aşağı örnekle + birleştir<br/>+ C3k2 (P4)"]
        D2["Aşağı örnekle + birleştir<br/>+ C3k2 (P5)"]
    end

    PSA --> U1
    B4 -. atlama .-> U1
    U1 --> U2
    B3 -. atlama .-> U2
    U2 --> D1
    U1 -. atlama .-> D1
    D1 --> D2
    PSA -. atlama .-> D2

    subgraph BASLIK["Başlık (head): ayrık, çapasız"]
        H3["Detect P3/8<br/>küçük nesneler"]
        H4["Detect P4/16<br/>orta nesneler"]
        H5["Detect P5/32<br/>büyük nesneler"]
    end

    U2 --> H3
    D1 --> H4
    D2 --> H5
    H3 & H4 & H5 --> N["Güven eşiği + NMS"] --> O["Kutular + skorlar"]
```

**Şekil 4.1.** YOLO11 tespit mimarisinin şematik gösterimi (Ultralytics `yolo11.yaml` tanımından sadeleştirilmiştir). "P*k*/*s*" gösterimi, özellik haritasının girdiye göre *s* kat küçültüldüğü seviyeyi belirtir; kesikli oklar omurgadan ve boyundan gelen atlama (birleştirme) bağlantılarıdır.

> *Önerilen şekil:* Nihai raporda bu Mermaid diyagramı bir PNG'ye dönüştürülerek (ör. `results/figures/model_mimari.png`) ya da Khanam ve Hussain'in [K1-9] mimari şekline benzer, katman boyutlarını gösteren bir çizimle değiştirilebilir. Diyagramın asıl vurgusu, P3 seviyesindeki yüksek çözünürlüklü tespit başlığının küçük İHA'lar için taşıdığı önemdir.

**Omurga.** Girdi görüntüsü, adımı (stride) 2 olan art arda evrişim katmanlarıyla beş kez küçültülerek P1'den P5'e kadar giderek daha düşük çözünürlüklü ama anlamsal olarak daha zengin özellik haritalarına dönüştürülür. Küçültme adımları arasında YOLO11'e özgü **C3k2** blokları yer alır. C3k2, CSPNet'in [K2-3] çapraz aşamalı kısmi (cross stage partial) fikrine dayanır: girdinin kanalları ikiye bölünür, yalnızca bir kısmı ardışık darboğaz (bottleneck) alt bloklarından geçirilir ve sonunda tüm ara çıktılar birleştirilir. Bu düzen, gradyan akışını zenginleştirirken hesaplama maliyetini sınırlar. Model tanımında daha derin katmanlarda (P4 ve P5) C3k2 bloklarının içinde küçük çekirdekli C3k alt blokları kullanılırken sığ katmanlarda daha hafif darboğaz blokları tercih edilmiştir [K1-8], [K1-9]. Omurganın sonunda, farklı boyutlardaki havuzlama pencerelerinin etkisini tek bir hızlı işlemle elde eden **SPPF** (hızlı uzamsal piramit havuzlama) katmanı ve konuma duyarlı bir dikkat mekanizması içeren **C2PSA** bloğu bulunur; C2PSA, modelin görüntünün önemli bölgelerine odaklanmasını kolaylaştırmak amacıyla YOLO11'de eklenmiştir [K1-9].

**Boyun.** Derin katmanlar güçlü anlamsal bilgi taşırken uzamsal çözünürlüklerini kaybeder; sığ katmanlar ise ince ayrıntıyı korur ancak anlamsal olarak zayıftır. Boyun, bu iki bilgi türünü birleştirmek için iki yönlü bir özellik piramidi kurar. Önce yukarıdan aşağıya bir yolla (FPN [K1-14]) P5'teki anlamsal bilgi yukarı örneklenerek P4 ve P3 seviyelerindeki omurga özellikleriyle birleştirilir; ardından aşağıdan yukarıya ikinci bir yolla (PAN [K2-4]) P3'teki ince konum bilgisi tekrar P4 ve P5'e taşınır. Her birleştirmeden sonra bir C3k2 bloğu uygulanır. Bu yapı İHA tespiti açısından özellikle önemlidir: veri setimizdeki kutuların %43,8'i 640 piksel ölçeğinde COCO küçük nesne eşiğinin (32×32 piksel) altında kalmaktadır (Bölüm 3.3). Birkaç piksellik bir İHA, P5 seviyesinde (32 kat küçültme) tek bir hücrenin bile altında kalabileceğinden, bu tür nesnelerin tespiti büyük ölçüde anlamsal bilgiyle zenginleştirilmiş P3 haritasına (8 kat küçültme) dayanır.

**Başlık.** Tespit başlığı P3/8, P4/16 ve P5/32 olmak üzere üç ölçekte çalışır. Başlık **ayrık (decoupled)** yapıdadır: kutu regresyonu ve sınıflandırma ayrı evrişim dallarında hesaplanır. Ayrıca **çapasızdır (anchor-free)**: önceden tanımlanmış çapa kutuları yerine, özellik haritasındaki her konum için o noktadan kutunun dört kenarına olan uzaklıklar doğrudan kestirilir. Bu sayede veri setine özgü çapa boyutu ayarlamasına gerek kalmaz; bu durum, boyutları üç büyüklük mertebesine yayılan İHA kutuları (Bölüm 3.3) için kullanışlıdır. Kenar uzaklıkları tek bir sayı olarak değil, 16 ayrık değer üzerinde bir olasılık dağılımı olarak temsil edilir (`reg_max = 16`); nihai uzaklık bu dağılımın beklenen değeridir [K2-6]. Eğitim sırasında hangi tahminlerin hangi gerçek kutuyla eşleşeceği, sınıflandırma skoru ile IoU'yu birlikte gözeten görev hizalı atayıcı (Task-Aligned Assigner, TAL) [K2-7] ile belirlenir.

**Model ölçekleri.** YOLO11'in n, s, m, l ve x sürümleri aynı mimariyi farklı derinlik ve genişlik katsayılarıyla ölçekler. Model tanımına göre YOLO11n'de derinlik katsayısı 0,50 ve genişlik katsayısı 0,25, YOLO11s'te ise derinlik 0,50 ve genişlik 0,50'dir; yani s sürümü aynı sayıda katmana sahip olup her katmanda iki kat kanal kullanır. 80 sınıflı COCO yapılandırmasında bu, YOLO11n için yaklaşık 2,6 milyon parametre ve 6,6 GFLOP, YOLO11s için yaklaşık 9,5 milyon parametre ve 21,7 GFLOP'a karşılık gelir [K1-8]. Ultralytics belgelerinde COCO val2017 üzerinde bildirilen mAP50-95 değerleri YOLO11n için 39,5, YOLO11s için 47,0'dır [K2-1].

### 4.3. Transfer Öğrenme

Her iki model de sıfırdan değil, 80 sınıflı COCO veri setinde [K1-12] önceden eğitilmiş Ultralytics ağırlıklarından (`yolo11n.pt`, `yolo11s.pt`) başlatılarak İHA veri setimizle ince ayara (fine-tuning) tabi tutulmuştur. Evrişimli ağların ilk katmanlarında öğrenilen kenar, köşe ve doku gibi düşük seviyeli özelliklerin büyük ölçüde göreve bağımsız olduğu, üst katmanlara doğru ise özelliklerin kaynak göreve özelleştiği gösterilmiştir [K2-8]. Aynı çalışma, aktarılan ağırlıklarla başlatmanın, hedef veride ince ayar yapıldıktan sonra bile genellemeyi iyileştirebildiğini raporlamaktadır [K2-8]. Bu nedenle COCO'da öğrenilmiş omurga ve boyun ağırlıkları, yaklaşık 8 bin eğitim görüntüsünden oluşan veri setimizde sıfırdan eğitime göre çok daha hızlı yakınsama ve daha iyi genelleme sağlar. COCO'nun "kuş" ve "uçak" gibi gökyüzü sahnesi içeren sınıfları da, hedef nesnemize görsel olarak yakın örnekler sunmaktadır. Ultralytics, sınıf sayısı farklı olduğunda ön-eğitimli ağırlıkları uyumlu katmanlara aktarır ve tespit başlığının sınıflandırma çıkışını tek sınıfa (`drone`) göre yeniden oluşturur; bu katmanlar ince ayar sırasında sıfırdan öğrenilir. Çalışmada hiçbir katman dondurulmamış, tüm ağ uçtan uca güncellenmiştir.

### 4.4. Kayıp Fonksiyonları

YOLO11'in tespit kaybı üç bileşenin ağırlıklı toplamıdır:

$$L = \lambda_{box} L_{CIoU} + \lambda_{cls} L_{BCE} + \lambda_{dfl} L_{DFL}$$

Ağırlıklar Ultralytics varsayılanlarıdır ve eğitimde değiştirilmemiştir: $\lambda_{box} = 7{,}5$, $\lambda_{cls} = 0{,}5$, $\lambda_{dfl} = 1{,}5$ (`results/metrics/egitim/yolo11{n,s}_args.yaml`).

- **Kutu kaybı (CIoU).** Tahmin edilen kutu ile gerçek kutu arasındaki örtüşmeyi ölçen IoU'ya dayanır. Tam IoU (Complete IoU, CIoU), örtüşmenin yanı sıra iki kutunun merkezleri arasındaki normalize uzaklığı ve en-boy oranlarındaki farkı da cezalandırır [K2-5]. Böylece kutular hiç örtüşmediğinde bile anlamlı bir gradyan elde edilir; bu özellik, birkaç piksellik İHA'larda küçük bir konum hatasının bile IoU'yu sıfıra düşürebildiği durumlarda önemlidir.
- **Sınıflandırma kaybı (BCE).** Her tahmin için sınıf skoru, ikili çapraz entropi (binary cross-entropy) ile öğrenilir. Hedef değer sabit 1 değil, TAL atayıcısının hesapladığı ve kutu kalitesini yansıtan hizalama skorudur [K2-7]; böylece sınıf skoru aynı zamanda tahminin konum kalitesini de temsil eder. Tek sınıflı problemimizde bu kayıp, pratikte "bu konumda İHA var mı?" sorusuna karşılık gelir.
- **Dağılım odak kaybı (DFL).** Kutu kenar uzaklıklarının ayrık dağılım olarak temsil edilmesiyle birlikte kullanılır; dağılımın olasılık kütlesini gerçek uzaklığa en yakın iki ayrık değere yoğunlaştırarak sınırların daha keskin öğrenilmesini sağlar [K2-6].

### 4.5. Çıkarım Sonrası İşlemler: Güven Eşiği ve NMS

Ağ, her görüntü için üç ölçekteki tüm konumlardan binlerce aday kutu üretir. Bu adayların çoğu düşük skorludur ve aynı nesne etrafında çok sayıda örtüşen kutu bulunur. Bu nedenle çıkarımdan sonra iki adım uygulanır. Önce, güven skoru belirlenen bir **güven eşiğinin** (`conf`) altında kalan adaylar elenir. Ardından **maksimum olmayanı bastırma** (Non-Maximum Suppression, NMS) [K2-9] uygulanır: en yüksek skorlu kutu tutulur, onunla IoU'su belirli bir eşiği aşan diğer kutular aynı nesneye ait sayılarak silinir ve işlem kalan kutular için tekrarlanır. Çalışmamızda takip ve hız ölçümlerinde Ultralytics'in çıkarım varsayılanı olan `conf = 0,25` kullanılmıştır. Doğrulama ve test değerlendirmesinde ise Ultralytics, hassasiyet–duyarlılık eğrisinin tamamını çizebilmek için çok düşük bir güven eşiği (`conf = 0,001`) ve NMS IoU eşiği olarak 0,7 kullanmaktadır (kullanılan Ultralytics 8.4 sürümünün varsayılanları; eğitim argümanlarında `conf` ve `iou` boş bırakılmıştır). Bu ayrım, Bölüm 5.5'teki karışıklık matrisinin yorumlanmasında önem taşımaktadır.

## 5. Deneyler ve Tespit Sonuçları

### 5.1. Eğitim Ortamı ve Veri

Eğitimler Google Colab üzerinde, GPU çalışma zamanında, Ultralytics YOLO11 kütüphanesi ile yapılmıştır. Kullanılan GPU modeli eğitim argümanlarında kayıtlı olmadığından burada belirtilmemiştir. Kayıp riskine karşı eğitim çıktıları doğrudan Google Drive'a yazılmıştır. Eğitimde Kişi 1 tarafından hazırlanan, drone-vs-bird-detection v3 [K1-24] ile UAV_tv [K1-26] kaynaklarının birleştirilmesiyle oluşturulan tek sınıflı (`drone`) veri seti kullanılmıştır. Bu set; eğitim için 8.257 görüntü ve 6.078 kutu, doğrulama için 2.648 görüntü ve 1.656 kutu, test için ise 1.417 görüntü ve 893 kutu içermektedir. Veri setinin kaynakları, video bazında yeniden bölme ve HUD temizliği gibi hazırlık adımları Bölüm 3'te ayrıntılı olarak anlatılmıştır. Test kümesi eğitim boyunca hiç kullanılmamış, yalnızca son değerlendirmede kullanılmıştır.

Bir eğitimin toplam süresi, Ultralytics'in epoch günlüğündeki (`results.csv`) birikimli `time` sütununa göre YOLO11n için 7.525 s (yaklaşık 2,1 saat), YOLO11s için 8.225 s (yaklaşık 2,3 saat) olmuştur. Her iki model de 50 epoch'un tamamını tamamlamış, erken durdurma ölçütü (`patience = 10`) tetiklenmemiştir. Doğrulama kümesindeki uygunluk ölçütüne (fitness) göre en iyi ağırlıklar her iki modelde de 49. epoch'ta elde edilmiş ve `best.pt` olarak kaydedilmiştir. Epoch bazındaki tüm değerler `results/metrics/egitim/yolo11{n,s}_results.csv` dosyalarında bulunmaktadır.

### 5.2. Hiperparametreler

İki model, karşılaştırmanın adil olması için yalnızca başlangıç ağırlıkları farklı olacak şekilde, birebir aynı ayarlarla eğitilmiştir (Tablo 5.1). Ayarların büyük bölümü Ultralytics varsayılanlarıdır [K2-10]. Tam argüman listesi `results/metrics/egitim/yolo11{n,s}_args.yaml` dosyalarında yer almaktadır.

**Tablo 5.1.** Eğitim hiperparametreleri (YOLO11n ve YOLO11s için aynı).

| Grup | Parametre | Değer |
|---|---|---|
| Model | Başlangıç ağırlıkları | `yolo11n.pt` / `yolo11s.pt` (COCO ön-eğitimli) |
| Eğitim | Epoch / erken durdurma sabrı (`patience`) | 50 / 10 |
| | Yığın boyutu (`batch`) / görüntü boyutu (`imgsz`) | 16 / 640 |
| | Karışık hassasiyet (AMP) / tohum (`seed`) | açık / 0 |
| Optimizasyon | `optimizer` | `auto` (fiilen AdamW, lr 0,002; aşağıya bkz.) |
| | `lr0` / `lrf` | 0,01 / 0,01 |
| | `momentum` / `weight_decay` | 0,937 / 0,0005 |
| | Isınma (`warmup_epochs`) | 3 |
| Kayıp ağırlıkları | `box` / `cls` / `dfl` | 7,5 / 0,5 / 1,5 |
| Veri artırma | Mozaik (`mosaic`) / son *k* epoch'ta kapat (`close_mosaic`) | 1,0 / 10 |
| | Yatay çevirme (`fliplr`) | 0,5 |
| | HSV: ton / doygunluk / parlaklık | 0,015 / 0,7 / 0,4 |
| | Öteleme (`translate`) / ölçekleme (`scale`) | 0,1 / 0,5 |
| | MixUp (`mixup`) / döndürme (`degrees`) | 0 / 0 |

**Optimizatör seçimi üzerine not.** `optimizer = auto` ayarında Ultralytics, toplam yineleme sayısına göre optimizatörü ve öğrenme oranını kendisi belirler; bu durumda `lr0` ve `momentum` argümanları dikkate alınmaz. Yineleme sayısı, nominal yığın boyutu 64 üzerinden ⌈8.257 / 64⌉ × 50 = 6.500 olarak hesaplanır. Bu değer 10.000'in altında kaldığı için AdamW [K2-11] seçilmiş, öğrenme oranı tek sınıf için 0,002 × 5 / (4 + 1) = 0,002 ve momentum (β₁) 0,9 olarak atanmıştır. Bu durum epoch günlüğüyle de doğrulanmaktadır: 10. epoch'ta kaydedilen öğrenme oranı 0,0016436'dır ve bu değer, 0,002 başlangıç değerine doğrusal azalma çarpanının (1 − 9/50) × (1 − 0,01) + 0,01 = 0,8218 uygulanmasıyla birebir elde edilmektedir. Dolayısıyla Tablo 5.1'deki `lr0 = 0,01` ve `momentum = 0,937` kayıtlı argüman değerleri olup fiilen kullanılan değerler değildir.

**Veri artırma.** Mozaik artırma [K1-7] dört eğitim görüntüsünü tek bir karede birleştirir; bu, modelin farklı ölçek ve arka planlarda nesne görmesini sağlar ve küçük nesneler için yararlıdır. Mozaik, Ultralytics varsayılanı olarak son 10 epoch'ta kapatılarak modelin gerçek görüntü dağılımına uyum sağlaması amaçlanmıştır. Döndürme ve MixUp kullanılmamıştır. Ön işleme ve artırma adımlarının veri tarafındaki gerekçeleri Bölüm 3.6'da verilmiştir.

### 5.3. Değerlendirme Metrikleri

- **IoU (Intersection over Union):** Tahmin edilen kutu $B_p$ ile gerçek kutu $B_g$ için $\mathrm{IoU} = |B_p \cap B_g| \, / \, |B_p \cup B_g|$. Bir tahmin, aynı sınıftan ve henüz eşleşmemiş bir gerçek kutuyla IoU'su eşik değerini (ör. 0,5) aştığında doğru pozitif (TP) sayılır. Eşleşmeyen tahminler yanlış pozitif (FP), eşleşmeyen gerçek kutular ise yanlış negatif (FN, kaçırma) olarak değerlendirilir.
- **Hassasiyet (Precision):** $P = TP / (TP + FP)$; modelin "İHA" dediği kutuların ne kadarının gerçekten İHA olduğunu gösterir.
- **Duyarlılık (Recall):** $R = TP / (TP + FN)$; gerçek İHA'ların ne kadarının bulunduğunu gösterir.
- **AP ve mAP@0.5:** Güven eşiği değiştirildikçe elde edilen hassasiyet–duyarlılık eğrisinin altında kalan alan Ortalama Hassasiyettir (Average Precision, AP). mAP, AP'nin sınıflar üzerinden ortalamasıdır; tek sınıflı problemimizde mAP = AP'dir. mAP50, IoU eşiği 0,5 iken hesaplanır.
- **mAP@0.5:0.95 (mAP50-95):** IoU eşiği 0,50'den 0,95'e kadar 0,05 adımlarla değiştirildiğinde elde edilen 10 AP değerinin ortalamasıdır [K1-12]. Bu metrik, konumlandırmanın hassasiyetini de ölçtüğü için mAP50'den her zaman düşüktür. Birkaç piksellik kutularda bir piksellik kayma bile IoU'yu belirgin biçimde düşürdüğünden, küçük nesneler bu metriği özellikle aşağı çeker.
- **F1 skoru:** $F_1 = 2PR / (P + R)$; belirli bir güven eşiğinde hassasiyet ile duyarlılığın harmonik ortalamasıdır.
- **FPS (saniyedeki kare):** Modelin bir saniyede işleyebildiği kare sayısıdır.

Ultralytics'in bu metrikleri hesaplama biçimi [K2-2]'de belgelenmiştir. Ultralytics, tabloda verilen tekil P ve R değerlerini, F1 skorunu en yüksek yapan güven eşiğinde raporlamaktadır.

### 5.4. Sonuç Tablosu

Doğrulama kümesinde, en iyi epoch'a ait sonuçlar Tablo 5.2'de verilmiştir. Tablodaki tüm değerler `results/metrics/metrics.csv` dosyasından birebir alınmıştır.

**Tablo 5.2.** YOLO11n ve YOLO11s tespit sonuçları (`results/metrics/metrics.csv`).

| Model | mAP50 | mAP50-95 | Precision | Recall | FPS |
|---|---|---|---|---|---|
| YOLO11n | 0,8365 | 0,5214 | 0,9133 | 0,7941 | 109,3 |
| YOLO11s | 0,8518 | 0,5311 | 0,9247 | 0,8050 | 66,0 |

*Not:* mAP50, mAP50-95, Precision ve Recall sütunları **doğrulama (val) kümesine** (2.648 görüntü, 1.656 kutu) ve en iyi epoch'a (49) aittir. FPS yalnızca modelin çıkarım hızıdır (`predict`, 640 piksel, `conf = 0,25`). Bu değer, Apple M4 işlemcili bir bilgisayarda PyTorch MPS arka ucu ile test videoları üzerinde ölçülen ortalamadır ve video okuma/yazma, takip ile çizim sürelerini içermez.

Ayrı tutulan **test kümesi** (1.417 görüntü, 893 kutu) üzerinde yapılan değerlendirmede mAP50 değeri YOLO11n için 0,814, YOLO11s için 0,820 olarak elde edilmiştir (Şekil 5.2'deki PR eğrilerinden). Test kümesine ait hassasiyet, duyarlılık ve mAP50-95 değerleri henüz sayısal olarak kaydedilmemiştir:

> [SAYI BEKLENİYOR: test seti P/R/mAP50-95 — evaluate.py]

Test kümesindeki mAP50 değerlerinin doğrulama kümesine göre bir miktar düşük olması (n: 0,8365 → 0,814; s: 0,8518 → 0,820), en iyi epoch'un doğrulama kümesine göre seçilmesinden kaynaklanan hafif iyimserlikle uyumludur. Ayrıca iki küme farklı videolardan oluştuğu için (Bölüm 3.4), sahne dağılımlarındaki farklar da bu düşüşe katkıda bulunmuş olabilir.

### 5.5. Grafikler

**Eğitim eğrileri.** Şekil 5.1'de iki modelin eğitim ve doğrulama kayıpları ile doğrulama metriklerinin epoch'a göre değişimi verilmiştir.

| YOLO11n | YOLO11s |
|---|---|
| ![YOLO11n eğitim eğrileri](../../results/figures/model_yolo11n_egitim_egrileri.png) | ![YOLO11s eğitim eğrileri](../../results/figures/model_yolo11s_egitim_egrileri.png) |

**Şekil 5.1.** Eğitim (üst satırda ilk üç grafik) ve doğrulama (alt satırda ilk üç grafik) kayıpları (kutu, sınıf, DFL) ile doğrulama kümesindeki hassasiyet, duyarlılık, mAP50 ve mAP50-95 değerlerinin epoch'a göre değişimi. Sol: YOLO11n, sağ: YOLO11s.

Eğrilerden şu gözlemler çıkarılmaktadır:

- Eğitim ve doğrulama kayıplarının üçü de eğitim boyunca birlikte azalmıştır. Doğrulama kaybının yükselişe geçtiği bir nokta yoktur; bu nedenle 50 epoch boyunca belirgin bir aşırı öğrenme (overfitting) gözlenmemiştir.
- İlk epoch'larda doğrulama sınıflandırma kaybında görülen büyük sıçrama (`results.csv`'ye göre 1. epoch'ta n: 22,6, s: 36,5), yeni oluşturulan tek sınıflı başlığın henüz kalibre edilmemiş olmasından ve ısınma (warmup) evresinden kaynaklanmaktadır. Bu değer birkaç epoch içinde 1–2 düzeyine inmiştir.
- 41. epoch'ta eğitim sınıflandırma kaybında ani bir düşüş vardır (n: 0,80 → 0,67). Bu düşüş, `close_mosaic = 10` ayarı gereği mozaik artırmanın kapatıldığı ana denk gelir. Mozaiksiz görüntüler daha kolay örnekler sunduğundan eğitim kaybı düşmüş, aynı noktada doğrulama mAP50-95 değeri de artmıştır (n: 0,499 → 0,509).
- mAP50 yaklaşık 20. epoch'tan sonra yavaş artarken mAP50-95 son epoch'lara kadar artmaya devam etmiştir. Erken durdurmanın tetiklenmemesi ve en iyi epoch'un 49 olması, modelin tam olarak doygunluğa ulaşmadığını göstermektedir. Daha uzun bir eğitim, özellikle konumlandırma hassasiyetinde (mAP50-95) ek kazanım sağlayabilir.

**Hassasiyet–duyarlılık (PR) eğrisi.** Şekil 5.2'de test kümesi üzerindeki PR eğrileri verilmiştir.

| YOLO11n | YOLO11s |
|---|---|
| ![YOLO11n PR eğrisi](../../results/figures/model_yolo11n_PR_egrisi.png) | ![YOLO11s PR eğrisi](../../results/figures/model_yolo11s_PR_egrisi.png) |

**Şekil 5.2.** Test kümesinde hassasiyet–duyarlılık eğrileri (IoU = 0,5). Sol: YOLO11n (mAP50 = 0,814), sağ: YOLO11s (mAP50 = 0,820).

Her iki eğri de yaklaşık 0,6–0,7 duyarlılığa kadar hassasiyeti 0,95'in üzerinde tutmaktadır. Başka bir deyişle model, bulduğu İHA'ların büyük çoğunluğunda yüksek güvenle doğru karar vermektedir. Eğrinin sağ ucu ise duyarlılığın yaklaşık 0,91'de kesildiğini göstermektedir: güven eşiği 0,001'e kadar düşürüldüğünde bile test kutularının yaklaşık %9'u hiçbir tahminle 0,5 IoU üzerinde eşleşmemektedir. Bu kesim, aşağıdaki karışıklık matrisindeki kaçırma sayılarıyla tutarlıdır (n: 812/893 ≈ 0,909). Dolayısıyla modelin ana zayıflığı yanlış alarmdan çok **kaçırmadır**. Kaçırılan nesnelerin, veri setinin %43,8'ini oluşturan küçük nesneler arasında yoğunlaşması beklenmektedir; ancak bu beklenti boyut bazında bir analizle henüz doğrulanmamıştır (bkz. Bölüm 5.8).

**Karışıklık matrisi.** Şekil 5.3'te test kümesine ait karışıklık matrisleri verilmiştir.

| YOLO11n | YOLO11s |
|---|---|
| ![YOLO11n karışıklık matrisi](../../results/figures/model_yolo11n_karisiklik_matrisi.png) | ![YOLO11s karışıklık matrisi](../../results/figures/model_yolo11s_karisiklik_matrisi.png) |

**Şekil 5.3.** Test kümesinde karışıklık matrisleri (satır: tahmin, sütun: gerçek). Sol: YOLO11n, sağ: YOLO11s.

Test kümesindeki 893 gerçek kutunun YOLO11n tarafından 812'si doğru tespit edilmiş, 81'i kaçırılmıştır; YOLO11s için bu sayılar 811 ve 82'dir. Matrisin "tahmin: drone / gerçek: background" hücresindeki büyük değerler (n: 5.833, s: 5.012) ise yanlış pozitif oranı olarak **yorumlanmamalıdır**. Ultralytics, karışıklık matrisini doğrulama sırasındaki güven eşiğiyle, yani 0,001 ile oluşturmaktadır (Bölüm 4.5). Bu eşikte, normal çıkarımda (`conf = 0,25`) zaten elenecek olan çok düşük skorlu binlerce aday kutu da matrise yanlış pozitif olarak girmektedir. Gerçek çalışma koşullarındaki yanlış pozitif davranışı, tabloda verilen hassasiyet değeri (doğrulamada 0,91–0,92) ve PR eğrisinin yüksek hassasiyet bölgesi daha doğru yansıtmaktadır. Aynı nedenle doğru tespit ve kaçırma sayıları da, pratik eşikte elde edilecek değerlerin bir üst sınırı olarak okunmalıdır.

**F1–güven eşiği eğrisi.** Şekil 5.4'te F1 skorunun güven eşiğine göre değişimi verilmiştir.

| YOLO11n | YOLO11s |
|---|---|
| ![YOLO11n F1 eğrisi](../../results/figures/model_yolo11n_F1_egrisi.png) | ![YOLO11s F1 eğrisi](../../results/figures/model_yolo11s_F1_egrisi.png) |

**Şekil 5.4.** Test kümesinde F1–güven eşiği eğrileri. Sol: YOLO11n, sağ: YOLO11s.

Eğrilerin göstergesine göre test kümesinde en yüksek F1 değeri YOLO11n için 0,347 güven eşiğinde 0,80, YOLO11s için 0,330 eşiğinde 0,81'dir. Her iki eğri de yaklaşık 0,2–0,5 aralığında geniş ve düz bir tepeye sahiptir. Bu nedenle takipte kullanılan varsayılan `conf = 0,25` eşiği, en iyi F1 noktasına yakın ve duyarlılığı biraz daha koruyan makul bir seçimdir. Eşiğin 0,7'nin üzerine çıkarılması ise F1'i hızla düşürmektedir.

### 5.6. Yorum: Hız ve Doğruluk Dengesi

Doğrulama kümesinde YOLO11s, YOLO11n'ye göre tüm doğruluk metriklerinde daha iyidir. Ancak fark küçüktür: mAP50'de +1,53 puan (0,8365 → 0,8518), mAP50-95'te +0,97 puan (0,5214 → 0,5311), hassasiyette +1,14 ve duyarlılıkta +1,09 puan. Test kümesinde mAP50 farkı daha da daralarak +0,6 puana (0,814 → 0,820) inmekte, kaçırılan kutu sayısı ise iki modelde neredeyse aynı kalmaktadır (81 ve 82). Buna karşılık YOLO11s, yaklaşık 3,6 kat parametre ve 3,3 kat hesaplama yükü nedeniyle saniyede 66,0 kare işleyebilmekte ve YOLO11n'den (109,3 FPS) yaklaşık 1,7 kat daha yavaş çalışmaktadır.

Bu sonuç, problemimizde başarımı sınırlayan etkenin model kapasitesinden çok verinin kendisi olduğuna işaret etmektedir. Kanal sayısının iki katına çıkarılması, çok küçük ve düşük kontrastlı İHA'ların kaçırılmasını belirgin biçimde azaltmamıştır. Bu tür nesneleri tespit etmek için daha yüksek girdi çözünürlüğü (ör. `imgsz = 960`) ya da dilimleyerek çıkarım (SAHI [K1-15]) gibi yöntemler, model büyütmekten daha etkili olabilir; bu deneyler zaman kısıtı nedeniyle yapılmamıştır. Gerçek zamanlı takip uygulamamızda, ByteTrack ve görselleştirme adımları da kare başına ek süre harcadığından, hız payı yüksek olan **YOLO11n** daha uygun bir seçimdir. Takip sisteminde varsayılan model olarak YOLO11n kullanılmıştır. İki modelin test videoları üzerindeki karşılaştırması ve internetten alınan hazır bir İHA modeliyle kıyaslama Bölüm 8'de verilmektedir.

### 5.7. Örnek Tahminler

Şekil 5.5'te YOLO11n'nin test kümesinden bir yığın üzerindeki tahminleri gösterilmektedir. Bu yığındaki kareler UAV_tv kaynağından gelmektedir ve pus nedeniyle düşük kontrastlı gökyüzü önünde birkaç piksel büyüklüğünde İHA'lar içermektedir. Model bu karelerdeki İHA'ları 0,6–0,8 güven skoruyla bulmuş, bina ve anten direği gibi dikey yapıları İHA olarak işaretlememiştir. Bu görüntülerde İHA'nın, etiket kutusundan çok daha büyük olan güven etiketi yazısının köşesinde kalan küçük bir nokta olarak görülmesi, veri setindeki ölçek zorluğunu açıkça ortaya koymaktadır.

![Şekil 5.5](../../results/figures/model_yolo11n_ornek_tahmin.jpg)

**Şekil 5.5.** YOLO11n'nin test kümesindeki örnek tahminleri (Ultralytics doğrulama çıktısı; kutu üzerindeki sayı güven skorudur). YOLO11s'e ait karşılık gelen görsel `results/figures/model_yolo11s_ornek_tahmin.jpg` dosyasındadır.

Şekil 5.5 yalnızca doğru tespitleri içermektedir. Kaçırılan ve yanlış tespit edilen örneklerin görsel analizi henüz hazırlanmamıştır:

> [GÖRSEL BEKLENİYOR: test kümesinden kaçırılan (FN) ve yanlış pozitif (FP) örnekleri gösteren hata analizi görseli — `results/figures/model_hata_*` (evaluate.py)]

Gerçek videolardaki tipik hata türleri (kuşların İHA sanılması, örtülme sonrası kaçırmalar) Bölüm 8'deki takip hata analizinde ele alınmaktadır.

### 5.8. Henüz Yapılmamış Değerlendirmeler

Aşağıdaki analizler planlanmış ancak bu raporun yazıldığı sırada tamamlanmamıştır:

- **Kaynağa göre ayrı test metrikleri.** Veri seti iki farklı kaynaktan oluştuğu ve bu kaynaklar ölçek ile görüntü koşulları bakımından belirgin biçimde farklılaştığı için (Bölüm 3.2), test başarımının drone-vs-bird-detection v3 ve UAV_tv alt kümeleri için ayrı ayrı raporlanması gerekmektedir. Böylece genel metriklerin hangi kaynak tarafından aşağı çekildiği görülebilecektir.

  > [SAYI BEKLENİYOR: test seti mAP50 / mAP50-95 / P / R — kaynak = drone-vs-bird-detection v3 ve kaynak = UAV_tv, ayrı ayrı — evaluate.py]

- **Kısayol öğrenmesi (inpainting) testi.** Bölüm 3.5'te açıklanan HUD temizliğinin, modelin ekran üstü katman kalıntılarını İHA ipucu olarak kullanmasını engelleyip engellemediği test edilmelidir. Bunun için, temizlenmiş UAV_tv karelerinde inpainting yapılan bölgelerde sistematik yanlış pozitif oluşup oluşmadığı ve HUD'suz kaynaklardaki başarımın HUD'lu kaynaktakine göre düşüp düşmediği karşılaştırılmalıdır.

  > [SAYI BEKLENİYOR: kısayol testi — inpainting bölgelerindeki yanlış pozitif sayısı / oranı]

- **Nesne boyutuna göre başarım.** Kaçırmaların küçük nesnelerde yoğunlaştığı yönündeki beklentinin (Bölüm 5.5) doğrulanması için COCO boyut aralıklarına göre (küçük < 32², orta, büyük) ayrı AP değerleri hesaplanmalıdır.

  > [SAYI BEKLENİYOR: test seti boyuta göre mAP (küçük / orta / büyük)]
