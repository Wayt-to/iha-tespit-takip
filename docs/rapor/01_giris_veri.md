# Bölüm 1–3: Giriş, İlgili Çalışmalar, Veri Seti

> **SORUMLU: Kişi 1 (Veri)** · Toplam ~4 sayfa

> Atıf notu: Metin içi atıflar birleştirmede çakışmasın diye geçici olarak [K1-n] biçimindedir; künyeler `04_sonuc_kaynakca.md` içindeki "Kişi 1" listesindedir. Nihai IEEE numaralandırması (ilk geçiş sırasına göre [1], [2], ...) birleştirme aşamasında yapılacaktır.

## 1. Giriş

İnsansız hava araçları (İHA), son on yılda maliyetlerinin düşmesi ve kullanım kolaylıklarının artmasıyla birlikte tarım, haritacılık, lojistik, medya ve hobi amaçlı uygulamalarda yaygın biçimde kullanılır hâle gelmiştir. Ancak aynı yaygınlık, ciddi güvenlik ve mahremiyet sorunlarını da beraberinde getirmektedir: havalimanı çevresinde izinsiz uçuşlar hava trafiğini tehlikeye atabilmekte, enerji santralleri ve askerî alanlar gibi kritik tesisler izinsiz gözetime açık hâle gelebilmekte, kişisel alanlarda izinsiz görüntü kaydı yapılabilmektedir. Bu nedenle küçük İHA'ların otomatik olarak tespit edilmesi ve tanımlanması, kamu ve özel sektördeki pek çok paydaş için acil bir ihtiyaç olarak tanımlanmaktadır [K1-1], [K1-17].

İHA tespiti için radar, radyo frekansı (RF) ve akustik algılayıcılara dayalı çözümler bulunsa da kamera tabanlı görsel tespit, düşük maliyeti, yaygın donanım desteği ve sonuçların bir operatör tarafından doğrudan yorumlanabilmesi nedeniyle öne çıkmaktadır [K1-1]. Bununla birlikte görsel İHA tespiti, genel amaçlı nesne tespitine göre belirgin biçimde daha zordur. İHA'lar görüntüde çoğunlukla yalnızca birkaç düzine piksel kaplayan **küçük** nesnelerdir; hızlı ve düzensiz hareket ederler; bulutlu gökyüzü, ağaçlar ve binalar gibi karmaşık arka planların önünde görünürler ve uzaktan bakıldığında kuşlar ya da uçaklarla kolayca karıştırılabilirler [K1-17]. Ayrıca güvenlik uygulamalarında yalnızca tek bir karede İHA'nın varlığını saptamak yeterli değildir; aynı İHA'nın zaman içinde izlenmesi, yörüngesinin çıkarılması ve sahnedeki birden fazla İHA'nın birbirinden ayırt edilmesi gerekir.

Bu çalışmanın amacı, bir video akışında İHA'ları gerçek zamanlıya yakın hızda tespit eden ve her birine kalıcı bir kimlik (ID) atayarak kareler boyunca takip eden uçtan uca bir sistem geliştirmektir. Sistem, tespit için Ultralytics YOLO11 [K1-8] ailesinin en hafif modeli olan YOLO11n'i, takip için ise ByteTrack [K1-22] algoritmasını kullanmaktadır. Çalışmanın başlıca katkıları şunlardır:

- Herkese açık bir İHA veri setinin seçilmesi, tek sınıflı (`drone`) YOLO formatına dönüştürülmesi, doğrulanması ve istatistiksel olarak analiz edilmesi (toplam [SAYI BEKLENİYOR] görüntü, [SAYI BEKLENİYOR] sınırlayıcı kutu);
- COCO üzerinde ön-eğitimli YOLO11 modellerinin bu veri setiyle ince ayar (fine-tuning) yöntemiyle eğitilmesi ve mAP, kesinlik (precision), duyarlılık (recall) ve FPS metrikleriyle değerlendirilmesi;
- Eğitilen dedektörün ByteTrack ile birleştirilerek İHA'ların video boyunca kimlikleriyle takip edilmesi ve farklı zorluk düzeylerindeki test videolarında nitel olarak incelenmesi;
- Kullanıcının video yükleyip güven eşiği ve takip algoritmasını seçebildiği, Streamlit tabanlı etkileşimli bir web arayüzünün geliştirilmesi.

Raporun geri kalanı şu şekilde düzenlenmiştir: Bölüm 2'de nesne tespiti, çoklu nesne takibi ve İHA tespitine özgü ilgili çalışmalar özetlenmektedir. Bölüm 3'te kullanılan veri seti, analizi ve test videoları tanıtılmaktadır. Bölüm 4'te YOLO11 tabanlı tespit yöntemi, Bölüm 5'te ise eğitim deneyleri ve tespit sonuçları sunulmaktadır. Bölüm 6'da ByteTrack ile takip yöntemi, Bölüm 7'de sistemin genel yapısı ve arayüz, Bölüm 8'de takip sonuçları ve hata analizi anlatılmaktadır. Son olarak Bölüm 9'da sonuçlar tartışılmakta ve gelecek çalışmalar için öneriler verilmektedir.

## 2. İlgili Çalışmalar

### 2.1. Klasik İHA Tespit Yöntemleri

İHA tespiti üzerine yapılan ilk çalışmalar ağırlıklı olarak radar, RF ve akustik algılayıcılara dayanmaktadır. Taha ve Shoufan [K1-1], bu yaklaşımları kapsamlı biçimde inceledikleri derlemelerinde her algılama kipinin kendine özgü sınırlamaları olduğunu vurgular: küçük ve plastik gövdeli İHA'ların radar kesit alanı düşüktür ve kuşlarla karışabilir; RF tabanlı yöntemler İHA ile kumandası arasındaki haberleşmeye bağımlıdır ve önceden programlanmış otonom uçuşlarda etkisiz kalabilir; akustik yöntemlerin menzili ise ortam gürültüsü nedeniyle kısıtlıdır. Görsel yöntemlerde erken dönemde arka plan çıkarma ve hareket analizi gibi teknikler kullanılmış, ancak bu teknikler hareketli kamera, dinamik arka plan ve kuş gibi hareketli dikkat dağıtıcılar karşısında yüksek yanlış alarm oranları üretmiştir. Svanström vd. [K1-18], görünür bölge kamerası, termal kamera ve mikrofonu birleştiren çok algılayıcılı bir sistem önermiş; termal kameranın daha düşük çözünürlüğe rağmen görünür bölge kamerası kadar başarılı olduğunu ve algılayıcı füzyonunun yanlış tespitleri azalttığını göstermiştir.

### 2.2. Derin Öğrenme ile Nesne Tespiti

Derin öğrenme tabanlı nesne tespit yöntemleri genel olarak iki gruba ayrılır. **İki aşamalı** yöntemlerin öncüsü olan R-CNN [K1-2], önce görüntüden aday bölgeler çıkarır, ardından her bölgeyi bir evrişimli sinir ağı (CNN) ile sınıflandırır. Bu yaklaşım doğruluğu önemli ölçüde artırmış, ancak her aday bölgenin ayrı işlenmesi nedeniyle oldukça yavaş kalmıştır. Faster R-CNN [K1-3], aday bölge üretimini de ağın içine alan Bölge Önerme Ağı (Region Proposal Network, RPN) ile bu süreci uçtan uca eğitilebilir hâle getirmiş ve hızı belirgin biçimde artırmıştır; yine de iki aşamalı yapı, gömülü ve gerçek zamanlı uygulamalar için çoğu zaman yeterince hızlı değildir.

**Tek aşamalı** yöntemler ise tespiti tek bir ileri geçişte çözülen bir regresyon problemi olarak ele alır. Redmon vd. tarafından önerilen YOLO (You Only Look Once) [K1-4], görüntüyü bir ızgaraya bölerek her hücre için sınırlayıcı kutuları ve sınıf olasılıklarını aynı anda tahmin etmiş ve gerçek zamanlı tespiti mümkün kılmıştır. Aynı dönemde önerilen SSD [K1-5], farklı çözünürlükteki öznitelik haritaları üzerinde varsayılan kutular kullanarak çok ölçekli tespit yapmıştır. YOLO ailesi sonraki sürümlerde hızla gelişmiştir: YOLOv3 [K1-6] üç farklı ölçekte tahmin yaparak küçük nesnelerdeki başarıyı artırmış, YOLOv4 [K1-7] ise CSPDarknet53 omurgası ve mozaik veri artırma gibi tekniklerle hız-doğruluk dengesini iyileştirmiştir. Ultralytics tarafından geliştirilen YOLOv8 ve ardından Eylül 2024'te yayımlanan YOLO11 [K1-8], çapasız (anchor-free) tespit başlığı ve kolay kullanılan bir Python arayüzü ile eğitim, doğrulama ve takip işlemlerini tek bir kütüphanede birleştirmiştir. Khanam ve Hussain [K1-9], YOLO11'in C3k2 blokları, SPPF ve C2PSA (paralel uzamsal dikkat) bileşenleri sayesinde öznitelik çıkarımını iyileştirdiğini ve nano'dan ekstra büyüğe kadar farklı model boyutlarıyla uç cihazlardan yüksek başarımlı sunuculara kadar geniş bir kullanım yelpazesi sunduğunu belirtmektedir.

Son yıllarda **Transformer tabanlı** dedektörler de öne çıkmıştır. DETR [K1-10], tespiti bir küme tahmini problemi olarak ele alarak çapa kutularına ve maksimum olmayanı bastırma (NMS) adımına duyulan ihtiyacı ortadan kaldırmış, ancak yavaş yakınsama ve yüksek hesaplama maliyeti nedeniyle gerçek zamanlı uygulamalarda sınırlı kalmıştır. RT-DETR [K1-11] ise verimli bir hibrit kodlayıcı ile Transformer tabanlı tespiti gerçek zamanlı hızlara taşımış ve NMS gerektirmeyen yapısıyla YOLO modellerine güçlü bir alternatif sunmuştur.

### 2.3. Küçük Nesne Tespiti

COCO veri setinin [K1-12] standart değerlendirme protokolünde alanı 32×32 pikselden küçük nesneler "küçük" olarak sınıflandırılır [K1-13] ve modern dedektörlerin bu gruptaki başarımı orta ve büyük nesnelere göre belirgin biçimde düşüktür. Bunun temel nedeni, ağın derin katmanlarında art arda yapılan örnek azaltma (downsampling) işlemleri sonucunda küçük nesnelere ait bilginin büyük ölçüde kaybolmasıdır. Öznitelik Piramidi Ağları (FPN) [K1-14], derin katmanlardaki anlamsal bilgiyi yukarıdan aşağıya bir yolla yüksek çözünürlüklü katmanlara aktararak farklı ölçeklerde tespiti iyileştirmiştir; YOLO ailesinin "boyun" (neck) bölümü de bu fikre dayanmaktadır. Akyon vd. tarafından önerilen SAHI [K1-15] ise yüksek çözünürlüklü görüntüyü örtüşen dilimlere bölüp her dilimde ayrı çıkarım yaparak, modeli yeniden tasarlamadan küçük nesnelerdeki başarımı artıran pratik bir yöntem sunmaktadır. Uzaktaki İHA'lar tipik olarak bu "küçük nesne" sınıfına girdiğinden, bu teknikler çalışmamız açısından doğrudan önem taşımaktadır.

### 2.4. İHA Tespitine Özgü Çalışmalar ve Veri Setleri

Görsel İHA tespiti alanındaki en bilinen ortak değerlendirme girişimlerinden biri, ilk kez IEEE AVSS 2017 konferansı kapsamında düzenlenen Drone-vs-Bird Tespit Yarışması'dır [K1-16]. Yarışmanın amacı, kuşların ve diğer dikkat dağıtıcı nesnelerin de bulunduğu video dizilerinde yalnızca İHA'lar için alarm üretmek ve konumlarını kestirmektir. Yarışmanın 2020 edisyonunda öne çıkan derin öğrenme yaklaşımlarını karşılaştıran Coluccia vd. [K1-17], hareketli kamerayla kaydedilmiş dizilerin ve çok uzaktaki İHA'ların en zorlu durumlar olduğunu raporlamıştır. Jiang vd. [K1-19] tarafından yayımlanan Anti-UAV veri seti ise 300'ü aşkın görünür bölge–kızılötesi video çifti ve 580 binden fazla elle etiketlenmiş sınırlayıcı kutu içermekte olup görüntü tabanlı İHA takibi için büyük ölçekli bir kıyaslama ortamı sunmaktadır. Svanström vd. [K1-18] de İHA, kuş, uçak ve helikopter sınıflarını içeren 650 etiketli kızılötesi ve görünür bölge videosundan oluşan bir veri seti yayımlamıştır. Bu çalışmalar, İHA tespitinde asıl zorluğun küçük hedef boyutu ve kuş gibi benzer görünümlü nesnelerden kaynaklanan yanlış alarmlar olduğunu ortaya koymaktadır.

### 2.5. Çoklu Nesne Takibi

Güncel çoklu nesne takibi (multi-object tracking, MOT) yöntemlerinin çoğu, her karede bir dedektörle tespit yapıp ardından bu tespitleri kareler arasında ilişkilendiren **tespit ile takip** (tracking-by-detection) yaklaşımını benimser. SORT [K1-20], her izin hareketini Kalman filtresiyle öngörüp tahmin edilen kutular ile yeni tespitleri kesişim/birleşim oranına (IoU) göre Macar algoritmasıyla eşleştiren, basit ama çok hızlı bir yöntemdir. DeepSORT [K1-21], eşleştirmeye derin bir görünüm (yeniden tanıma) özniteliği ekleyerek örtülme sonrası kimlik değişimlerini azaltmıştır. ByteTrack [K1-22], önceki yöntemlerin aksine düşük güven skorlu tespitleri atmayıp ikinci bir eşleştirme aşamasında kullanarak örtülmüş ya da bulanık nesnelerin izlerinin kopmasını engellemiştir. BoT-SORT [K1-23] ise kamera hareketi telafisi, iyileştirilmiş Kalman filtresi durum vektörü ve isteğe bağlı görünüm öznitelikleri ekleyerek ByteTrack'i geliştirmiştir. ByteTrack ve BoT-SORT, Ultralytics kütüphanesinde hazır olarak sunulmaktadır.

### 2.6. Çalışmamızın Konumu

Literatürdeki İHA tespit çalışmalarının önemli bir kısmı ya çok algılayıcılı pahalı donanımlara ya da yalnızca tek karelik tespite odaklanmaktadır. Bu çalışmada, güncel ve hafif bir tek aşamalı dedektör olan YOLO11n'i herkese açık bir İHA veri setiyle ince ayar yaparak eğitiyor, ByteTrack ile birleştirerek tek bir görünür bölge kamerası videosundan kimlik bilgisi içeren takip çıktısı üretiyor ve bu süreci son kullanıcıya bir web arayüzüyle sunuyoruz. Amacımız yeni bir mimari önermek değil; mevcut ve olgun araçları birleştirerek düşük maliyetli donanımlarda çalışabilen, uçtan uca ve tekrarlanabilir bir İHA tespit ve takip sistemi oluşturmak ve bu sistemin güçlü ve zayıf yönlerini deneysel olarak ortaya koymaktır.

## 3. Veri Seti (~1,5–2 sayfa)
- **Kaynak:** Roboflow Universe'teki veri setinin adı, linki, lisansı
- **Tablo:** train / val / test görüntü sayısı ve toplam kutu (bbox) sayısı
- **Örnek görseller:** etiketli 4–6 görüntüden oluşan bir ızgara (`results/figures/veri_ornekler.png`)
- **Analiz grafikleri:**
  - bbox boyut dağılımı (İHA'ların ne kadar küçük olduğunu gösterir)
  - görüntü başına nesne sayısı
- **Ön işleme ve veri artırma:** 640px yeniden boyutlandırma; Ultralytics varsayılanları (mosaic, flip, HSV) kısaca
- **Test videoları:** 2–3 video, kaynak, süre, neden seçildi (kolay/zor)
- **Sınırlamalar:** veri setinin eksikleri (ör. gece görüntüsü yok, tek tip drone)
