# Bölüm 1–3: Giriş, İlgili Çalışmalar, Veri Seti

> **SORUMLU: Kişi 1 (Veri)** · Toplam ~4 sayfa

> Atıf notu: Metin içi atıflar birleştirmede çakışmasın diye geçici olarak [K1-n] biçimindedir; künyeler `04_sonuc_kaynakca.md` içindeki "Kişi 1" listesindedir. Nihai IEEE numaralandırması (ilk geçiş sırasına göre [1], [2], ...) birleştirme aşamasında yapılacaktır.

## 1. Giriş

İnsansız hava araçları (İHA), son on yılda maliyetlerinin düşmesi ve kullanım kolaylıklarının artmasıyla birlikte tarım, haritacılık, lojistik, medya ve hobi amaçlı uygulamalarda yaygın biçimde kullanılır hâle gelmiştir. Ancak aynı yaygınlık, ciddi güvenlik ve mahremiyet sorunlarını da beraberinde getirmektedir: havalimanı çevresinde izinsiz uçuşlar hava trafiğini tehlikeye atabilmekte, enerji santralleri ve askerî alanlar gibi kritik tesisler izinsiz gözetime açık hâle gelebilmekte, kişisel alanlarda izinsiz görüntü kaydı yapılabilmektedir. Bu nedenle küçük İHA'ların otomatik olarak tespit edilmesi ve tanımlanması, kamu ve özel sektördeki pek çok paydaş için acil bir ihtiyaç olarak tanımlanmaktadır [K1-1], [K1-17].

İHA tespiti için radar, radyo frekansı (RF) ve akustik algılayıcılara dayalı çözümler bulunsa da kamera tabanlı görsel tespit, düşük maliyeti, yaygın donanım desteği ve sonuçların bir operatör tarafından doğrudan yorumlanabilmesi nedeniyle öne çıkmaktadır [K1-1]. Bununla birlikte görsel İHA tespiti, genel amaçlı nesne tespitine göre belirgin biçimde daha zordur. İHA'lar görüntüde çoğunlukla yalnızca birkaç düzine piksel kaplayan **küçük** nesnelerdir; hızlı ve düzensiz hareket ederler; bulutlu gökyüzü, ağaçlar ve binalar gibi karmaşık arka planların önünde görünürler ve uzaktan bakıldığında kuşlar ya da uçaklarla kolayca karıştırılabilirler [K1-17]. Ayrıca güvenlik uygulamalarında yalnızca tek bir karede İHA'nın varlığını saptamak yeterli değildir; aynı İHA'nın zaman içinde izlenmesi, yörüngesinin çıkarılması ve sahnedeki birden fazla İHA'nın birbirinden ayırt edilmesi gerekir.

Bu çalışmanın amacı, bir video akışında İHA'ları gerçek zamanlıya yakın hızda tespit eden ve her birine kalıcı bir kimlik (ID) atayarak kareler boyunca takip eden uçtan uca bir sistem geliştirmektir. Sistem, tespit için Ultralytics YOLO11 [K1-8] ailesinin en hafif modeli olan YOLO11n'i, takip için ise ByteTrack [K1-22] algoritmasını kullanmaktadır. Çalışmanın başlıca katkıları şunlardır:

- Yakın çekim ağırlıklı bir İHA–kuş veri seti ile küçük/uzak İHA'lar içeren ikinci bir herkese açık veri setinin tek sınıflı (`drone`) YOLO formatında birleştirilmesi, veri sızıntısına karşı video bazında yeniden bölünmesi, doğrulanması ve istatistiksel olarak analiz edilmesi (toplam [SAYI BEKLENİYOR] görüntü, [SAYI BEKLENİYOR] sınırlayıcı kutu);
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

## 3. Veri Seti

### 3.1. Veri Kaynağı ve Sürüm Seçimi

Modelin eğitimi ve değerlendirilmesi için Roboflow Universe platformunda herkese açık olarak yayımlanan, `drone-detection-project` çalışma alanına ait `drone-vs-bird-detection` veri seti kullanılmıştır [K1-24]. Veri seti, adından da anlaşılacağı üzere İHA ve kuş örneklerini birlikte içermekte olup Bölüm 2.4'te değinilen İHA–kuş karışıklığı sorununu doğrudan ele almaya elverişlidir. Veri seti CC BY 4.0 lisansı ile yayımlanmıştır; bu nedenle kaynak gösterilmek koşuluyla değiştirilerek kullanılabilmektedir.

Roboflow, aynı veri setinin farklı ön işleme ve veri artırma ayarlarıyla üretilmiş birden fazla sürümünü sunmaktadır. En büyük sürüm olan v5, toplam 16.755 görüntüden (eğitim 13.798, doğrulama 1.975, test 982) oluşmaktadır; ancak bu sürümde eğitim kümesindeki her görüntü için ±15° döndürme, görüntülerin %15'ine gri tonlama ve %0,1 oranında tuz-biber gürültüsü uygulanarak iki ek kopya çevrimdışı olarak üretilmiştir. Ultralytics YOLO, eğitim sırasında her yığında (batch) mozaik, yatay çevirme ve HSV renk uzayı değişimleri gibi çevrimiçi veri artırma işlemlerini zaten uyguladığından, çevrimdışı üretilmiş kopyalar modele yeni bilgi katmaktan çok birbirine çok benzeyen tekrar eden örnekler oluşturmakta ve her dönemin (epoch) süresini gereksiz yere uzatmaktadır. Bu nedenle çalışmada çevrimdışı veri artırma içermeyen **v3** sürümü tercih edilmiştir.

Bölüm 3.3'te ayrıntılı olarak gösterildiği üzere drone-vs-bird-detection veri seti ağırlıklı olarak İHA'nın kareyi büyük ölçüde kapladığı yakın çekim görüntülerden oluşmakta ve gerçek gözetim senaryolarında en sık karşılaşılan uzak/küçük İHA durumunu yeterince temsil etmemektedir. Bu eksikliği gidermek amacıyla eğitim verisine ikinci bir kaynak olarak, yine Roboflow Universe'te `antiuav-hab1g` çalışma alanında yayımlanan `uav_tv` veri setinin 12 Kasım 2025 tarihli 10. sürümü (bundan sonra UAV_tv) eklenmiştir [K1-26]. Bu veri seti de CC BY 4.0 lisanslıdır. UAV_tv, tek bir sınıf (`uav`) altında etiketlenmiş toplam 14.469 RGB görüntüden oluşmaktadır (eğitim 10.746, doğrulama 3.723; test kümesi bulunmamaktadır). Görüntülerin çoğu 1920×1080 çözünürlüktedir ve bu sürümde çevrimdışı veri artırma uygulanmamıştır. Karelerin önemli bir kısmı, ekran üstü yazı ve nişangâh içeren, Anti-UAV kayıtlarına benzeyen video dizilerinden oluşmaktadır; ancak bu karelerin özgün kaynağı veri setinin sayfasında belirtilmediğinden doğrulanamamıştır. Ek set seçimi sırasında Roboflow Universe'teki DetFly ve anti_UAV adlı adaylar da incelenmiş; DetFly görüntülerin en-boy oranının bozulmuş olması ve tek bir video dizisinden oluşması, anti_UAV ise görünür bölge yerine termal/kızılötesi görüntüler içermesi nedeniyle elenmiştir. Çalışmada UAV_tv'nin tamamı değil, Bölüm 3.4'te açıklanan sızıntı analizine dayanarak oluşturulan bir alt kümesi kullanılmaktadır.

### 3.2. Veri Setinin Özellikleri

İndirilen v3 sürümüne ait temel istatistikler Tablo 3.1'de verilmiştir. Veri seti toplam 9.781 görüntü ve 10.094 sınırlayıcı kutu içermekte olup kutuların 4.975'i `Drones`, 5.119'u `Birds` sınıfına aittir. Görüntüler 416×416 ve 640×640 piksel olmak üzere iki farklı çözünürlüktedir. Etiket dosyaları üzerinde yapılan doğrulamada bozuk satır ya da koordinatı [0, 1] aralığı dışında kalan etiket bulunmamıştır.

**Tablo 3.1.** Roboflow v3 sürümünün (orijinal, dönüştürülmemiş) bölünmelere göre görüntü sayıları.

| Bölünme | Görüntü sayısı | Oran |
|---|---:|---:|
| Eğitim (train) | 6.847 | %70,0 |
| Doğrulama (val) | 1.961 | %20,0 |
| Test | 973 | %9,9 |
| **Toplam** | **9.781** | **%100** |

Projenin arayüz sözleşmesi gereği model yalnızca tek bir sınıfı (`drone`, sınıf kimliği `0`) tespit edecektir. Bu doğrultuda `Drones` sınıfı `0` olarak yeniden etiketlenmiş, `Birds` sınıfına ait kutular ise silinmiştir. Kuş içeren görüntüler veri setinden çıkarılmamış, etiketsiz **arka plan görüntüleri** olarak korunmuştur. Bu görüntüler modele "İHA'ya benzeyen ama İHA olmayan" sert negatif (hard negative) örnekler sunarak, kuşların İHA olarak algılanmasından kaynaklanan yanlış pozitifleri azaltmayı amaçlamaktadır. Ne var ki tek sınıfa dönüştürmenin ardından v3'teki görüntülerin yaklaşık %52'si etiketsiz arka plan görüntüsüne dönüşmüştür. Eğitim kümesinin yarıdan fazlasının hedef içermemesi, modeli "tespit yok" yönünde yanlı hâle getirerek duyarlılığı düşürebileceğinden, eğitim kümesindeki arka plan oranı en çok %30 olacak şekilde sınırlandırılmıştır. Bunun için yalnızca video kaynaklı olmayan kuş görüntüleri arasından, sabit bir rastgele tohum (seed) ile seçilen görüntüler eğitim kümesinden çıkarılmıştır; böylece işlem tekrarlanabilir kalmaktadır. Doğrulama ve test kümelerine ise dokunulmamıştır: bu kümelerde kuş görüntülerinin tamamının korunması, yanlış pozitif oranının gerçekçi biçimde ölçülmesini ve kuş sürüsü içeren test senaryolarıyla tutarlı bir değerlendirme yapılmasını sağlamaktadır. Bu işlem sonucunda eğitim kümesindeki arka plan oranı %[SAYI BEKLENİYOR], doğrulama ve test kümelerindeki oranlar ise sırasıyla %[SAYI BEKLENİYOR] ve %[SAYI BEKLENİYOR] olmuştur (eğitim kümesinden çıkarılan kuş görüntüsü sayısı: [SAYI BEKLENİYOR]). UAV_tv'den alınan alt küme ile birleştirilmiş nihai veri setinin bölünme başına görüntü, kutu ve arka plan görüntüsü sayıları Tablo 3.2'de verilmiştir.

**Tablo 3.2.** Tek sınıfa dönüştürülmüş, UAV_tv alt kümesiyle birleştirilmiş ve video bazında yeniden bölünmüş nihai veri seti.

| Bölünme | Görüntü | `drone` kutusu | Arka plan (etiketsiz) görüntü |
|---|---:|---:|---:|
| Eğitim | [SAYI BEKLENİYOR] | [SAYI BEKLENİYOR] | [SAYI BEKLENİYOR] |
| Doğrulama | [SAYI BEKLENİYOR] | [SAYI BEKLENİYOR] | [SAYI BEKLENİYOR] |
| Test | [SAYI BEKLENİYOR] | [SAYI BEKLENİYOR] | [SAYI BEKLENİYOR] |
| **Toplam** | [SAYI BEKLENİYOR] | [SAYI BEKLENİYOR] | [SAYI BEKLENİYOR] |

Veri setinden rastgele seçilmiş, etiketleri çizilmiş örnek görüntüler Şekil 3.1'de gösterilmiştir.

[ŞEKİL BEKLENİYOR: Şekil 3.1 — etiketli 4–6 örnek görüntüden oluşan ızgara, `../../results/figures/veri_ornekler.png`]

### 3.3. Nesne Boyutu Analizi

v3 sürümündeki kutuların medyan genişliği görüntü genişliğinin yaklaşık %80'i, medyan yüksekliği ise görüntü yüksekliğinin yaklaşık %77'sidir. COCO değerlendirme protokolündeki tanıma göre [K1-13] alanı 32×32 pikselden küçük olan "küçük nesne"lerin oranı yalnızca %6,2'dir. Dolayısıyla veri seti ağırlıklı olarak İHA'nın kareyi büyük ölçüde kapladığı yakın çekim görüntülerden oluşmaktadır. Bu durum, Bölüm 1 ve Bölüm 2.3'te vurgulanan ve gerçek gözetim senaryolarında en sık karşılaşılan uzak ve küçük İHA durumunun bu veri setinde yeterince temsil edilmediğini göstermektedir. Bu eksikliği gidermek amacıyla eklenen UAV_tv veri setinde (Bölüm 3.1) ise tablo tamamen farklıdır: görüntüler eğitimde kullanılan 640 piksellik boyuta ölçeklendiğinde kutu kenar uzunluğunun medyanı yalnızca yaklaşık 14 pikseldir ve kutuların %82,5'i 32 pikselden küçüktür (drone-vs-bird-detection v3'te bu oran %6,2'dir). Dolayısıyla UAV_tv, ilk veri setinin eksik bıraktığı uzak ve küçük İHA örneklerini sağlamakta; iki veri setinin birleşimi yakın çekimden çok uzak mesafeye uzanan daha dengeli bir boyut dağılımı sunmaktadır. Kutu boyutlarının dağılımı Şekil 3.2'de, görüntü başına düşen nesne sayısının dağılımı ise Şekil 3.3'te verilmiştir.

[ŞEKİL BEKLENİYOR: Şekil 3.2 — sınırlayıcı kutu genişlik/yükseklik dağılımı, `../../results/figures/veri_*`]

[ŞEKİL BEKLENİYOR: Şekil 3.3 — görüntü başına nesne sayısı histogramı, `../../results/figures/veri_*`]

### 3.4. Veri Sızıntısı Analizi ve Yeniden Bölme

Veri seti incelenirken, görüntülerin bir kısmının videolardan çıkarılmış ardışık kareler olduğu ve dosya adlarının `video<N>_<kare>` biçiminde olduğu görülmüştür. v3 sürümünde altı videodan çıkarılmış kareler, üç bölünmeye birden dağıtılmıştır: bu karelerin 1.503'ü eğitim, 420'si doğrulama ve 200'ü test kümesindedir. Başka bir deyişle doğrulama ve test kümelerinin yaklaşık %21'i, eğitim kümesinde de karesi bulunan videolardan gelmektedir; örneğin `video18` videosunun 612. karesi eğitim, 607. karesi ise doğrulama kümesinde yer almaktadır. Birbirine yalnızca birkaç kare uzaklıktaki görüntüler neredeyse özdeş olduğundan, model doğrulama ve test sırasında aslında "gördüğü" sahneleri değerlendirmekte; bu da genelleme başarımının olduğundan yüksek ölçülmesine yol açmaktadır. Kapoor ve Narayanan [K1-25], eğitim ve test örnekleri arasındaki bu tür bağımsızlık ihlalini ve kümeler arası yinelenen örnekleri, makine öğrenmesi tabanlı çalışmalarda başarımın olduğundan iyi raporlanmasına neden olan başlıca veri sızıntısı (data leakage) türleri arasında saymaktadır. Bunlara ek olarak v3'te, video numarası içermeyen ikinci bir adlandırma kalıbı (`video<kare>`) bulunmaktadır; bu kalıba uyan toplam 129 kare de üç bölünmeye dağılmıştır (eğitim 94, doğrulama 20, test 15). Böylece bölünmeler arasında sızıntı riski taşıyan video karelerinin toplamı 2.123 + 129 = 2.252'ye ulaşmaktadır. Görüntülerin ortalama özet (average hash) değerleri karşılaştırıldığında ise bölünmeler arasında 18 görsel eşleşme bulunmuştur (eğitim–doğrulama 10, eğitim–test 4, doğrulama–test 4). Bu eşleşmelerin 16'sı aynı videonun birbirine komşu kareleridir; yani ayrı bir sorun değil, yukarıda açıklanan video kaynaklı sızıntının bir parçasıdır. Yalnızca 2'si gerçek kopyadır: aynı stok fotoğraf, bir kez eğitim–doğrulama, bir kez de doğrulama–test kümeleri arasında yinelenmektedir.

Bu sorunu gidermek için video kareleri **video bazında** yeniden bölünmektedir; video numarası içermeyen `video<kare>` kalıbındaki 129 kare de tek bir video grubu olarak ele alınmaktadır. Her videonun tüm kareleri yalnızca tek bir bölünmeye atanmakta ve atama, kare sayıları bakımından yaklaşık %70 eğitim, %20 doğrulama ve %10 test hedefini tutturacak şekilde yapılmaktadır. Video kaynaklı olmayan görüntüler ise orijinal bölünmelerinde bırakılmaktadır. Böylece aynı videonun kareleri hem eğitimde hem de değerlendirmede bulunamaz ve raporlanan doğrulama/test başarımı modelin daha önce görmediği sahnelerdeki performansını yansıtır. Orijinal veri seti değiştirilmemekte; tek sınıfa dönüştürülmüş ve yeniden bölünmüş veri seti ayrı bir klasöre yazılmaktadır. Videoların bölünmelere atanmasını gösteren nihai tablo Tablo 3.3'te verilmiştir. Ortalama özet ile bulunan 18 eşleşmeden komşu karelerden oluşan 16'sı bu yeniden bölme ile kendiliğinden giderilmektedir. Video kaynaklı olmayan görüntüler arasındaki kopyaları sistematik olarak ayıklamak için ise birleştirilmiş veri setinde her görüntünün 16×16 boyutlu algısal ortalama özeti (average hash) hesaplanmış; Hamming mesafesi 3 veya daha az olan ve farklı bölünmelerde bulunan video dışı görüntü çiftlerinde, eğitim > doğrulama > test önceliğiyle yalnızca bir örnek tutulmuş, diğeri çıkarılmıştır. Böylece eğitimdeki örnek korunurken değerlendirme kümelerinin eğitimde görülmüş görüntüler içermesi engellenmiştir. Bu adımda çıkarılan görüntü sayısı: [SAYI BEKLENİYOR].

UAV_tv veri setinde sızıntı sorunu çok daha belirgindir. Bu veri setinde doğrulama karelerinin neredeyse tamamının, eğitim kümesinde ±2 kare uzaklıkta bir komşusu bulunmaktadır; Anti-UAV kayıtlarına benzeyen (ekran üstü yazı ve nişangâh içeren) 227 sekansın 220'si hem eğitim hem de doğrulama kümesinde yer almaktadır. Bu nedenle UAV_tv'nin orijinal bölünmesi kullanılmamış, veri setinden aşağıdaki kurallarla bir alt küme oluşturulmuştur:

- Yalnızca dosya adından video/sekansı belirlenebilen kareler alınmıştır. Dosya adı salt numaradan oluşan ve sekansı belirlenemeyen 7.534 kare, doğrulama veya test kümesine sızıntı riski taşıdığından tamamen dışarıda bırakılmıştır.
- Ekran üstü yazı içermeyen sekansların tüm kareleri alınmış; yalnızca bunlar arasındaki tek büyük grup (1.199 kare) eşit aralıklarla 600 kareye indirilmiştir.
- Anti-UAV kayıtlarına benzeyen sekanslardan sekans başına eşit aralıklarla 8 kare alınmıştır. Bu seyreltme, modelin ekran üstü yazıya ve nişangâha aşırı uyum sağlamasını sınırlarken sahne çeşitliliğinin korunmasını amaçlamaktadır.

Elde edilen alt kümedeki tüm kareler, drone-vs-bird-detection videolarıyla aynı yöntemle video (sekans) bazında yaklaşık %70 eğitim, %20 doğrulama ve %10 test olacak şekilde bölünmüştür. UAV_tv alt kümesi toplam [SAYI BEKLENİYOR] görüntüden (eğitim [SAYI BEKLENİYOR], doğrulama [SAYI BEKLENİYOR], test [SAYI BEKLENİYOR]) ve [SAYI BEKLENİYOR] sınırlayıcı kutudan oluşmaktadır; `uav` sınıfı da `drone` (sınıf kimliği `0`) olarak yeniden etiketlenmiştir.

**Tablo 3.3.** drone-vs-bird-detection video karelerinin video bazında bölünmelere atanması (UAV_tv sekansları çok sayıda olduğundan tabloda tek tek değil, bölünme başına toplam olarak verilmiştir).

| Video | Kare sayısı | Atandığı bölünme |
|---|---:|---|
| [SAYI BEKLENİYOR] | [SAYI BEKLENİYOR] | [SAYI BEKLENİYOR] |

### 3.5. Ön İşleme ve Veri Artırma

Eğitimde tüm görüntüler, en-boy oranı korunarak ve dolgu (letterbox) uygulanarak 640×640 piksele yeniden boyutlandırılmaktadır. Veri artırma için Ultralytics'in varsayılan çevrimiçi artırma işlemleri (mozaik, yatay çevirme, HSV renk uzayında ton/doygunluk/parlaklık değişimi, ölçekleme ve öteleme) kullanılmakta; Bölüm 3.1'de açıklandığı üzere ayrıca çevrimdışı artırma uygulanmamaktadır. Eğitim ayarlarının ayrıntıları Bölüm 4–5'te verilmiştir.

### 3.6. Test Videoları

Veri setindeki görüntülerden bağımsız olarak, uçtan uca tespit ve takip sisteminin nitel değerlendirmesi için 2–3 kısa test videosu kullanılmaktadır. Bu videolar eğitimde kullanılmamakta, yalnızca test ve demo amacıyla işlenmektedir. Videolar, farklı zorluk düzeylerini temsil edecek biçimde seçilmiştir: açık gökyüzünde tek bir İHA içeren "kolay" senaryo ve küçük/uzak ya da birden fazla İHA içeren "zor" senaryo. Videoların kaynakları, süreleri ve çözünürlükleri Tablo 3.4'te verilmiştir.

**Tablo 3.4.** Test videoları.

| Video | Kaynak | Süre (sn) | Çözünürlük | Senaryo |
|---|---|---:|---|---|
| [SAYI BEKLENİYOR] | [SAYI BEKLENİYOR] | [SAYI BEKLENİYOR] | [SAYI BEKLENİYOR] | [SAYI BEKLENİYOR] |

### 3.7. Sınırlılıklar

Kullanılan verinin başlıca sınırlılıkları şöyle özetlenebilir: (i) drone-vs-bird-detection görüntülerinin büyük çoğunluğu yakın çekimdir; küçük/uzak İHA'lar UAV_tv alt kümesiyle eklenmiş olsa da bu örneklerin önemli bir kısmı ekran üstü yazı ve nişangâh içeren, benzer çekim koşullarındaki kayıtlardan gelmektedir ve kaynakları doğrulanamamıştır; (ii) görüntülerin bir kısmı az sayıda videodan çıkarılmış ardışık karelerden oluştuğundan sahne çeşitliliği görüntü sayısının düşündürdüğünden daha düşüktür ve bu durum Bölüm 3.4'te açıklanan veri sızıntısı riskini doğurmaktadır; (iii) negatif örnekler yalnızca kuşlardan oluşmakta, uçak, helikopter gibi diğer dikkat dağıtıcı nesneler bulunmamaktadır. Gece/termal görüntü ve İHA türü çeşitliliğine ilişkin değerlendirme, veri analizi tamamlandığında eklenecektir [SAYI BEKLENİYOR].
