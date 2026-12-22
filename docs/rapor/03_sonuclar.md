# Bölüm 6–8: Takip, Sistem/Arayüz, Takip Sonuçları

> **SORUMLU: Kişi 3 (Takip & Arayüz)** · Toplam ~3,5 sayfa
>
> Not: Bu bölümdeki köşeli parantezli atıflar ([K3-1] vb.) `04_sonuc_kaynakca.md` dosyasındaki Kişi 3 kaynaklarına karşılık gelir; nihai IEEE numaraları birleştirme aşamasında (Gün 7) verilecektir.

## 6. Yöntem: ByteTrack ile Takip

### 6.1 Takip-tespit (tracking-by-detection) yaklaşımı

Bu çalışmada çoklu nesne takibi, *takip-tespit* (tracking-by-detection) paradigmasıyla gerçekleştirilmiştir. Bu yaklaşımda problem iki bağımsız alt probleme ayrılır: (i) her karede nesnelerin bir dedektör tarafından konumlandırılması ve (ii) ardışık karelerdeki tespitlerin aynı fiziksel nesneye ait olanlarının birbirine bağlanarak her nesneye zaman içinde sabit kalan bir kimlik (ID) atanması. Birinci adımda, kendi veri setimizle ince ayar yapılmış YOLO11n modeli kullanılmış; ikinci adım ise ByteTrack [K3-1] algoritmasıyla yürütülmüştür. Bu ayrım sayesinde dedektör ve takipçi birbirinden bağımsız olarak değiştirilebilir; nitekim aynı dedektörle BoT-SORT [K3-2] takipçisi de denenebilmektedir (bkz. §6.5).

Takip-tespit yaklaşımının klasik örnekleri SORT [K3-6] ve DeepSORT [K3-7]'tur. SORT, her izin hareketini bir Kalman filtresi [K3-3] ile modelleyip tahmin edilen kutular ile yeni tespitler arasında IoU (Intersection over Union) tabanlı bir maliyet matrisi kurar ve bu matrisi Macar algoritması [K3-4] ile çözer. DeepSORT bu şemaya bir görünüm (re-identification, Re-ID) öznitelik ağı ekler. Bu yöntemlerin ortak özelliği, dedektörün yalnızca belirli bir güven eşiğinin üzerindeki kutularını kullanmaları ve eşiğin altında kalan kutuları tamamen atmalarıdır.

### 6.2 ByteTrack'in temel fikri: her tespit kutusunu ilişkilendirmek

Zhang vd. [K3-1], düşük güven skorlu tespitlerin kör biçimde atılmasının iki soruna yol açtığını göstermiştir: örtülme (occlusion), hareket bulanıklığı veya nesnenin küçülmesi gibi durumlarda gerçek nesnelerin skoru geçici olarak düşer; bu kutular atıldığında ilgili iz kopar (kaçırılan tespit, *false negative*) ve nesne yeniden görüldüğünde yeni bir kimlik alır (kimlik değişimi, *ID switch*). Öte yandan eşiğin genel olarak düşürülmesi yanlış pozitifleri artırır.

ByteTrack bu ikilemi, tespitleri güven skoruna göre **yüksek** ve **düşük** olmak üzere iki gruba ayırıp **iki aşamalı bir ilişkilendirme** uygulayarak çözer. Yüksek skorlu kutular önce tüm izlerle eşleştirilir; ardından eşleşmeden kalan izler, düşük skorlu kutularla ikinci kez eşleştirilir. Düşük skorlu bir kutu, mevcut bir izin tahmini konumuyla uzamsal olarak örtüşüyorsa gerçek bir nesnenin zayıf görünümü olarak kabul edilir ve izi sürdürmek için kullanılır; hiçbir izle örtüşmeyen düşük skorlu kutular ise arka plan (yanlış pozitif) olarak kabul edilip atılır. Böylece algoritma, ek bir görünüm modeli gerektirmeden yalnızca hareket ve konum bilgisiyle düşük skorlu tespitlerden yararlanır. İHA takibi açısından bu özellik önemlidir; çünkü uzaktaki küçük bir İHA'nın ya da hızlı manevra sırasında bulanıklaşan bir İHA'nın tespit skoru birkaç kare boyunca eşiğin altına düşebilmektedir.

### 6.3 Algoritmanın adımları

Her yeni karede ByteTrack aşağıdaki adımları uygular [K3-1]:

1. **Tespitlerin ayrılması.** Dedektörden gelen kutular, skorlarına göre yüksek güvenli küme \(D_{yüksek}\) (skor ≥ `track_high_thresh`) ve düşük güvenli küme \(D_{düşük}\) (`track_low_thresh` < skor < `track_high_thresh`) olarak ikiye ayrılır; `track_low_thresh` ve altındaki kutular kullanılmaz.
2. **Hareket tahmini (Kalman filtresi).** Mevcut her iz için bir sonraki karedeki konum, sabit hız varsayımına dayanan doğrusal bir Kalman filtresi [K3-3] ile tahmin edilir. Ultralytics uygulamasında ByteTrack için durum vektörü 8 boyutludur: kutu merkezi \((x, y)\), en-boy oranı \(a\), yükseklik \(h\) ve bunların hızları \((\dot{x}, \dot{y}, \dot{a}, \dot{h})\) (`KalmanFilterXYAH` sınıfı).
3. **Birinci ilişkilendirme (yüksek skorlu kutular).** Tahmin edilen iz kutuları ile \(D_{yüksek}\) arasında \(1 - \text{IoU}\) tabanlı bir maliyet matrisi kurulur ve doğrusal atama problemi olarak en düşük toplam maliyetli eşleştirme bulunur. Bu problem klasik olarak Macar algoritmasıyla [K3-4] çözülür; Ultralytics uygulaması aynı problemi `lap` kütüphanesindeki Jonker–Volgenant (LAPJV) algoritmasıyla [K3-5] çözmektedir. Maliyeti `match_thresh` değerini aşan eşleşmeler reddedilir. `fuse_score` etkin olduğunda IoU benzerliği tespit skoruyla çarpılarak maliyete dahil edilir. Eşleşen izlerin Kalman durumu yeni ölçümle güncellenir.
4. **İkinci ilişkilendirme (düşük skorlu kutular).** Birinci aşamada eşleşmeyen *aktif* izler, \(D_{düşük}\) kümesindeki kutularla yalnızca IoU kullanılarak yeniden eşleştirilir (Ultralytics uygulamasında bu aşamanın eşiği sabit 0,5'tir ve skor birleştirme uygulanmaz). Bu adım ByteTrack'i SORT ailesinden ayıran adımdır. Eşleşmeyen düşük skorlu kutular atılır.
5. **İz yaşam döngüsü.** İkinci aşamadan sonra da eşleşmeyen izler "kayıp" (lost) olarak işaretlenir ve hemen silinmez; `track_buffer` kare boyunca saklanır. Bu süre içinde nesne yeniden tespit edilirse iz **aynı kimlikle** yeniden etkinleştirilir; süre dolarsa iz kalıcı olarak silinir. Herhangi bir izle eşleşmeyen yüksek skorlu bir kutunun skoru `new_track_thresh` değerinden büyük veya eşitse bu kutu için yeni bir kimlikle yeni bir iz başlatılır. Yeni başlatılan izler bir sonraki karede de doğrulanana kadar "onaylanmamış" durumda tutulur; bu, tek karelik yanlış pozitiflerin kalıcı kimlik almasını engeller.

Şekil 6.1'de bu akış özetlenmektedir.

```mermaid
flowchart TD
    A["Yeni kare: YOLO11n tespitleri<br/>(kutu + güven skoru)"] --> B{"Skor ayrımı"}
    B -->|"skor ≥ track_high_thresh"| H["D_yüksek"]
    B -->|"track_low_thresh < skor < track_high_thresh"| L["D_düşük"]
    B -->|"skor ≤ track_low_thresh"| X["Atılır"]
    T["Mevcut izler<br/>(aktif + kayıp)"] --> K["Kalman filtresi ile<br/>konum tahmini"]
    K --> M1["1. ilişkilendirme<br/>IoU (+skor) maliyeti, doğrusal atama<br/>eşik: match_thresh"]
    H --> M1
    M1 -->|"eşleşen"| U["İz güncellenir<br/>(aynı ID)"]
    M1 -->|"eşleşmeyen aktif izler"| M2["2. ilişkilendirme<br/>yalnız IoU, eşik 0,5"]
    L --> M2
    M2 -->|"eşleşen"| U
    M2 -->|"eşleşmeyen düşük skorlu kutu"| X
    M2 -->|"eşleşmeyen iz"| LO["Kayıp (lost) izi<br/>track_buffer kare saklanır"]
    LO -->|"süre doldu"| R["İz silinir"]
    LO -.->|"sonraki karelerde yeniden eşleşirse"| U
    M1 -->|"eşleşmeyen yüksek skorlu kutu"| N{"skor ≥ new_track_thresh?"}
    N -->|"evet"| NT["Yeni iz, yeni ID"]
    N -->|"hayır"| X
```

*Şekil 6.1. ByteTrack'in bir karedeki çalışma akışı (Zhang vd. [K3-1] ve Ultralytics uygulamasına göre). Şemada sadelik için onaylanmamış izlerin ayrı eşleştirme adımı gösterilmemiştir.*

### 6.4 Kullanılan parametreler

Çalışmada ByteTrack'in Ultralytics kütüphanesindeki hazır uygulaması [K3-8], [K3-9] kullanılmıştır. Kütüphanenin `bytetrack.yaml` dosyası değiştirilmemiş; yalnızca aşağıda açıklanan iki eşik, çalışma anında üretilen geçici bir kopyada kullanıcının seçtiği güven eşiğine göre ayarlanmıştır. Tablo 6.1'deki varsayılan değerler, projenin sanal ortamında kurulu `ultralytics` 8.4.226 paketindeki `ultralytics/cfg/trackers/bytetrack.yaml` dosyasından doğrudan okunmuştur.

*Tablo 6.1. ByteTrack parametreleri (Ultralytics 8.4.226 varsayılanları).*

| Parametre | Değer | Anlamı |
|---|---|---|
| `track_high_thresh` | 0,25 | Birinci ilişkilendirmeye girecek "yüksek güvenli" tespitlerin alt skor sınırı |
| `track_low_thresh` | 0,1 | İkinci ilişkilendirmeye girecek "düşük güvenli" tespitlerin alt skor sınırı (bu değer ve altı atılır) |
| `new_track_thresh` | 0,25 | Eşleşmeyen bir tespitten yeni iz (yeni ID) başlatmak için gereken en düşük skor |
| `track_buffer` | 30 | Kayıp bir izin silinmeden önce saklandığı kare sayısı (ör. 30 fps videoda yaklaşık 1 sn) |
| `match_thresh` | 0,8 | Birinci ilişkilendirmede kabul edilen en yüksek eşleştirme maliyeti (\(1-\text{IoU}\) tabanlı) |
| `fuse_score` | True | Birinci ilişkilendirmede IoU benzerliğinin tespit skoruyla birleştirilmesi |

**Dedektör güven eşiği ile takipçi eşiklerinin ilişkisi.** Takipçi yalnızca dedektörün `conf` eşiğini geçen kutuları görür. Ultralytics'in `model.track()` yöntemi `conf` açıkça verilmediğinde bu eşiği 0,1 alır; ancak `conf` verildiğinde (ör. 0,25) bu değer doğrudan dedektöre uygulanır. Dedektöre `track_high_thresh` değerine (0,25) eşit veya ondan büyük bir eşik verilirse \(D_{düşük}\) kümesi (\(0{,}1 < s < 0{,}25\)) her zaman boş kalır, ikinci ilişkilendirme aşaması fiilen devre dışı kalır ve algoritma SORT benzeri tek aşamalı bir eşleştirmeye indirgenir.

Bu sorunu önlemek için `scripts/track.py` içindeki `_tracker_cfg` fonksiyonu, kullanıcının seçtiği güven eşiğini \(c\) dedektörden takipçiye taşır. Fonksiyon seçilen takipçinin YAML dosyasını okur, aşağıdaki değişiklikleri işletim sisteminin geçici dizininde oluşturulan bir kopyaya yazar ve `model.track()` çağrısına bu kopyayı verir:

- Dedektöre verilen eşik: `track_low_thresh` (0,1). Böylece \(0{,}1\) ile \(c\) arasındaki kutular takipçiye ulaşır.
- `track_high_thresh` \(\leftarrow c\): birinci ilişkilendirmeye yalnızca skoru \(c\) ve üzeri olan kutular girer.
- `new_track_thresh` \(\leftarrow \max(c,\ 0{,}25)\): yeni kimlik başlatmak için gereken skor, kullanıcının eşiğinin ve YAML'daki varsayılan değerin büyüğüdür; dolayısıyla \(c < 0{,}25\) seçildiğinde yeni iz eşiği 0,25'te kalır.
- \(c \le 0{,}1\) ise (arayüzdeki en düşük değer 0,1'dir) dosya değiştirilmez, varsayılan yapılandırma \(c\) eşiğiyle kullanılır.

*Tablo 6.2. Kullanıcının güven eşiği \(c\)'ye göre çalışma anında geçerli olan eşikler (`_tracker_cfg`).*

| Büyüklük | \(c \le 0{,}1\) | \(0{,}1 < c < 0{,}25\) | \(c \ge 0{,}25\) (varsayılan \(c = 0{,}25\)) |
|---|---|---|---|
| Dedektör `conf` | \(c\) | 0,1 | 0,1 |
| `track_high_thresh` | 0,25 | \(c\) | \(c\) |
| `track_low_thresh` | 0,1 | 0,1 | 0,1 |
| `new_track_thresh` | 0,25 | 0,25 | \(c\) |

Sonuç olarak varsayılan \(c = 0{,}25\) için takipçi eşikleri Tablo 6.1'deki değerlerle aynıdır; tek fark dedektörün 0,1 eşiğiyle çalışmasıdır ve bu sayede ikinci ilişkilendirme fiilen çalışır. Kullanıcının eşiği iki yerde belirleyici olmaya devam eder: birinci ilişkilendirmeye hangi kutuların gireceği ve hangi kutuların yeni kimlik başlatabileceği. Skoru \(c\)'nin altında kalan bir kutu ise yalnızca mevcut bir izin tahmini konumuyla örtüşüyorsa (ikinci ilişkilendirme) çıktıda görünür; hiçbir izle eşleşmeyen düşük skorlu kutular takipçi tarafından atıldığı için çıktıya yansımaz. Bu nedenle çıktı videosunda, devam eden bir izin kutusu üzerinde seçilen eşiğin altında bir güven değeri görülebilir; bu beklenen davranıştır.

BoT-SORT aynı eşik adlarını kullandığından (§6.5) `_tracker_cfg` aynı dönüşümü `botsort.yaml` için de uygular.

### 6.5 BoT-SORT ile karşılaştırma

BoT-SORT [K3-2], ByteTrack'in ilişkilendirme şeması üzerine inşa edilmiş bir takipçidir ve Ultralytics'te `botsort.yaml` ile hazır olarak sunulmaktadır. ByteTrack ile aynı temel eşikleri (`track_high_thresh`, `track_low_thresh`, `new_track_thresh`, `track_buffer`, `match_thresh`, `fuse_score`) paylaşır; ancak üç noktada ondan ayrılır:

- **Kalman durum vektörü:** BoT-SORT, en-boy oranı yerine kutunun genişlik ve yüksekliğini doğrudan tahmin eden bir durum vektörü kullanır (Ultralytics'te `KalmanFilterXYWH`); yazarlar bunun kutu boyutu tahminini iyileştirdiğini belirtmektedir [K3-2].
- **Kamera hareketi telafisi (GMC):** Ardışık kareler arasındaki global kamera hareketini kestirip iz tahminlerini buna göre düzeltir. Ultralytics varsayılanı `gmc_method: sparseOptFlow`'dur. Hareketli bir kameradan çekilmiş İHA videolarında bu özelliğin kimlik sürekliliğine katkı sağlaması beklenir; ancak ek hesaplama maliyeti getirir.
- **Görünüm (Re-ID) bilgisi:** İsteğe bağlı olarak IoU maliyetini görünüm benzerliğiyle birleştirir (`proximity_thresh: 0.5`, `appearance_thresh: 0.8`). Ultralytics varsayılan yapılandırmasında bu özellik kapalıdır (`with_reid: False`).

Bu çalışmada temel takipçi olarak ByteTrack seçilmiştir; çünkü yalnızca hareket ve konum bilgisine dayanır, ek model gerektirmez ve hesaplama maliyeti düşüktür. İki takipçinin test videolarımızdaki kimlik değişimi sayıları ve hızları §8.3'te karşılaştırılmıştır.

### 6.6 Hareket vektörü: yön ve hız tahmini

Takipçinin her iz için tuttuğu Kalman durumu yalnızca kutunun konumunu değil, sabit hız modeli [K3-3] gereği konumun zamana göre değişimini de içerir. Bu çalışmada söz konusu hız bilgisi, ek bir model ya da optik akış hesabı gerektirmeden her İHA'nın görüntü düzlemindeki hareket yönünü ve hızını görselleştirmek için kullanılmıştır. İlgili kod `scripts/track.py` içindeki `_kalman_hizlari`, `_hareket_hesapla` ve `_ok_ciz` fonksiyonlarıdır. Hareket vektörü yalnızca okuma ve çizim amaçlıdır; takipçinin durumunu ya da eşleştirme kararlarını değiştirmez.

**Hızın Kalman durumundan okunması.** Ultralytics uygulamasında ByteTrack'in durum vektörü XYAH, BoT-SORT'unki XYWH biçimindedir [K3-1], [K3-2], [K3-9]:

$$
\mathbf{x}_{\text{ByteTrack}} = [\,x,\ y,\ a,\ h,\ \dot{x},\ \dot{y},\ \dot{a},\ \dot{h}\,]^\top, \qquad
\mathbf{x}_{\text{BoT-SORT}} = [\,x,\ y,\ w,\ h,\ \dot{x},\ \dot{y},\ \dot{w},\ \dot{h}\,]^\top
$$

Her iki durumda da (sıfırdan başlayan) 4. ve 5. elemanlar kutu merkezinin hızı \((\dot{x}, \dot{y})\)'dir. Kalman filtresinin zaman adımı bir karedir (Ultralytics'te `dt = 1.0`); dolayısıyla bu değerlerin birimi piksel/kare'dir. Hız, her karede takipçinin güncelleme adımından sonra, etkin (`is_activated`) ve "izleniyor" durumundaki izler (`tracked_stracks`) için okunur; yani ölçümle düzeltilmiş (sonsal) kestirim kullanılır. Kalman filtresi ölçüm gürültüsünü zaten süzdüğü için bu kestirim, ardışık kutu merkezlerinin ham farkından daha kararlıdır. Kayıp (lost) durumundaki izler için hız okunmaz.

**Birim dönüşümü.** Piksel/kare cinsinden hız, kaynak videonun kare hızı \(f\) (FPS) ile çarpılarak piksel/saniyeye çevrilir:

$$
v_x = f\,\dot{x}, \qquad v_y = f\,\dot{y} \qquad [\text{px/sn}]
$$

Burada \(f\), işleme hızı değil kaynak videonun meta verisindeki FPS değeridir; böylece hız, videonun kendi zaman eksenine göre ifade edilir ve bilgisayarın ne kadar hızlı işlediğinden etkilenmez. FPS okunamayan kaynaklarda (ör. webcam) \(f = 30\) varsayılır.

**Yumuşatma.** Kalman kestiriminde kareden kareye kalan küçük salınımları azaltmak için hız vektörüne üstel hareketli ortalama uygulanır:

$$
\tilde{\mathbf{v}}_t = \alpha\,\mathbf{v}_t + (1-\alpha)\,\tilde{\mathbf{v}}_{t-1}, \qquad \alpha = 0{,}5 \ (\texttt{HIZ\_YUMUSATMA})
$$

Aynı kimlik bir önceki karede hesaplanmamışsa (yeni iz ya da yeniden bulunan iz) \(\tilde{\mathbf{v}}_t = \mathbf{v}_t\) alınır.

**Hız büyüklüğü ve yön açısı.**

$$
s = \sqrt{\tilde{v}_x^{\,2} + \tilde{v}_y^{\,2}}, \qquad
\theta = \operatorname{atan2}\!\left(-\tilde{v}_y,\ \tilde{v}_x\right) \bmod 360^\circ
$$

Açı, matematikteki alışılmış yönelimle tanımlanmıştır: \(0^\circ\) = sağa, \(90^\circ\) = yukarı, \(180^\circ\) = sola, \(270^\circ\) = aşağı; açı saat yönünün tersine artar. Görüntü koordinatlarında \(y\) ekseni aşağı doğru arttığı için \(\tilde{v}_y\)'nin işareti çevrilmiştir. Arayüzdeki tabloda \(\theta\), \(45^\circ\)'lik sekiz dilime bölünerek pusula adlarıyla ("DOĞU", "KD", "KUZEY" vb.; görüntüde yukarı = kuzey) da gösterilir.

**Okun çizimi.** Ok, takipçinin çıktısındaki kutunun merkezi \((c_x, c_y)\)'den başlar; ucu ise sabit hız varsayımıyla İHA'nın \(T\) saniye sonraki tahmini konumudur:

$$
(u_x,\ u_y) = \left(c_x + \tilde{v}_x\,T,\ \ c_y + \tilde{v}_y\,T\right), \qquad T = 0{,}5\ \text{sn} \ (\texttt{VEKTOR\_SURE})
$$

Böylece okun uzunluğu \(s\,T\) piksel olur, yani hızla doğru orantılıdır. Okun yanına hız (px/s) ve açı (derece) etiketi yazılır; ok, her arka planda seçilebilmesi için beyaz kontur üzerine izin kimlik rengiyle çizilir. \(s < 15\) px/sn (`MIN_HIZ`) olduğunda yön kestirimi gürültüye baskın olduğundan ok çizilmez; merkezde bir nokta gösterilir ve arayüz tablosunda yön "SABİT" olarak yazılır.

Şekil 6.2'de yöntemin iki örnek kare üzerindeki çıktısı görülmektedir.

![Şekil 6.2](../../results/figures/takip_vektor_ornek.png)

*Şekil 6.2. Hareket vektörü görselleştirmesi örneği. Sol: yukarıdan çekilmiş bir quadcopter; iz çizgisi İHA'nın görüntünün üst kısmından geldiğini, ok ise aşağı-sol yönde hareketini sürdürdüğünü göstermektedir. Sağ: gökyüzünde uçan bir İHA. Her kutuda kimlik ve güven skoru, okun yanında görüntü düzlemindeki hız ve açı etiketi yer almaktadır. **Bu görsel ekibin eğittiği model ile üretilmemiştir; Hugging Face'teki topluluk modeli SkyGuardAI/drone-detection-yolov11 [K3-10] ile, internetten alınmış deneme videolarında yalnızca yöntemi göstermek amacıyla üretilmiştir.** Şekildeki sayısal etiketler bir deney sonucu olarak yorumlanmamalıdır.*

#### Sınırlamalar

1. **Burun yönü değil, hareket yönü.** Ok, kutu merkezinin yer değiştirme yönünü gösterir; İHA'nın gövdesinin (burnunun) baktığı yönü göstermez. Çok rotorlu İHA'lar yana doğru ("yengeç" uçuşu) ya da geri geri uçabildiğinden bu iki yön birbirinden farklı olabilir. Burun yönünün kestirimi, yönelimli kutu (OBB) ya da poz kestirimi gibi ek bir model gerektirir.
2. **Görüntü düzleminde, piksel cinsinden hız.** Hesaplanan büyüklük, İHA'nın görüntü düzlemine izdüşen hızıdır (px/sn). Kamera kalibrasyonu ve nesne uzaklığı bilinmediğinden gerçek hız (m/sn) elde edilemez; aynı gerçek hızla uçan uzak bir İHA, yakındakinden daha yavaş görünür. Kameraya doğru yaklaşma ya da uzaklaşma hareketi görüntü düzleminde büyük ölçüde kutu boyutundaki değişime dönüştüğünden, merkez hızına dayanan bu okla ölçülemez.
3. **Hareketli kamera.** Kamera hareket ediyorsa (ör. başka bir İHA'dan ya da elde çekim), ok kamera hareketi ile İHA hareketinin bileşkesini gösterir. BoT-SORT'un kamera hareketi telafisi (GMC, §6.5) her karede kestirdiği global dönüşümü izlerin tahmini durumuna uyguladığından bu etkiyi kısmen giderir; telafinin başarısı ise arka planda izlenebilir yeterli doku bulunmasına bağlıdır. ByteTrack'te böyle bir telafi bulunmadığından, hareketli kamera görüntülerinde ok yorumlanırken dikkatli olunmalıdır.
4. **Yeni izlerde başlangıç gecikmesi.** Kalman filtresi yeni bir izi sıfır hızla başlatır; hız kestirimi ancak birkaç ölçümden sonra gerçek değere yaklaşır. Üstel ortalama da bu yakınsamaya ek bir gecikme getirir. Bu nedenle bir İHA ilk kez tespit edildiğinde ya da kimlik değişimiyle yeni bir iz başlatıldığında, ilk karelerde ok olduğundan kısa çizilir ya da "SABİT" gösterilir.

## 7. Sistem ve Arayüz

Bu bölümde, Bölüm 6'da anlatılan yöntemin yazılım olarak nasıl gerçekleştirildiği açıklanmaktadır. Sistem iki dosyadan oluşur: tespit, takip, çizim ve video yazımını yapan `scripts/track.py` ile bu işlevleri bir web arayüzü üzerinden sunan `app.py` (Streamlit). Takip mantığının tamamı `track.py` içindedir; arayüz yalnızca bu modülü içe aktarıp çağırır.

### 7.1 Uçtan uca sistem mimarisi

Şekil 7.1'de bir video karesinin sistem içindeki yolu gösterilmektedir.

```mermaid
flowchart TD
    S["Kaynak<br/>video dosyası (data/videos/ ya da yüklenen) · webcam (0)"] --> G["Giriş noktası<br/>app.py (Streamlit) · CLI: python scripts/track.py"]
    G --> TA["takip_akisi() üreteci"]
    TA --> W["Ağırlık seçimi (_agirlik_bul)<br/>models/weights/best.pt<br/>yoksa uyarı + yolo11n.pt"]
    TA --> C["Cihaz seçimi<br/>cuda → mps → cpu"]
    TA --> Y["_tracker_cfg<br/>geçici YAML: track_high_thresh = c<br/>dedektör conf = 0,1 (§6.4)"]
    W --> MT["model.track(stream=True, persist=True)<br/>YOLO11 tespiti + ByteTrack / BoT-SORT"]
    C --> MT
    Y --> MT
    MT --> K["Her kare: kutular + ID + güven"]
    K --> B["Benzersiz ID kümesi"]
    MT --> KH["Kalman hızları → px/sn,<br/>yumuşatma, açı (§6.6)"]
    K --> CZ["Çizim: kutu, 'ID n güven',<br/>30 karelik iz, hareket oku"]
    KH --> CZ
    CZ --> VW["Video yazıcı (geçici dosya)<br/>avc1 (H.264), olmazsa mp4v"]
    CZ --> YD["yield: çizimli kare + kare no +<br/>benzersiz ID + hız/yön sözlüğü"]
    YD --> AC["app.py: canlı gösterim,<br/>canlı hız/yön tablosu"]
    VW --> F["Video bitti:<br/>mp4v ise ffmpeg → libx264<br/>geçici dosya atomik taşınır"]
    F --> O["results/videos/&lt;video&gt;_&lt;tracker&gt;.mp4"]
    F --> ST["son_cikti() · son_istatistik()"]
    O --> AR["app.py: kayıtlı sonucu oynat,<br/>indir, metrikler"]
    ST --> AR
```

*Şekil 7.1. Sistemin veri akışı. "Video bitti" kutusu ve sonrasındaki adımlar kaynak tükendiğinde bir kez, diğer adımlar her karede çalışır.*

### 7.2 Takip betiği (`scripts/track.py`)

**Programlama arayüzü.** Modülün dışa açık arayüzü, ekip içi sözleşmede (AGENTS.md §4) tanımlanan imzayı değiştirmeden korur:

```python
run_tracking(source, weights="models/weights/best.pt", conf=0.25,
             tracker="bytetrack.yaml") -> Path      # çıktı videosunun yolu
son_istatistik() -> {"benzersiz_id": n, "fps": x, "kare": k}
son_cikti() -> Path                                 # son tamamlanan takibin çıktısı
takip_akisi(source, weights=..., conf=0.25, tracker="bytetrack.yaml", vektor=True)  # üreteç
```

Asıl iş `takip_akisi` üretecinde (generator) yapılır: her işlenen kare için çizimli kareyi, kare numarasını, (biliniyorsa) toplam kare sayısını, kaynak videonun FPS'ini, o ana kadarki benzersiz kimlik sayısını, ortalama işleme hızını ve her iz için hız/yön bilgisini içeren bir sözlük döndürür (`yield`). Bu tasarım, arayüzün kareleri işlendikçe göstermesine olanak tanır. `run_tracking` aynı üreteci sonuna kadar tüketip çıktı videosunun yolunu döndüren ince bir sarmalayıcıdır; böylece sözleşmedeki toplu (batch) kullanım biçimi değişmeden korunmuştur. Kaynak tükendiğinde üreteç, son çalıştırmanın çıktı yolunu ve istatistiklerini modül düzeyinde saklar; bunlar `son_cikti()` ve `son_istatistik()` ile okunur. Ancak bu değerler süreç genelinde tektir; Streamlit'te iki oturum aynı anda video işlerse biri diğerinin sonucunu okuyabilir. Bu yarışı önlemek için üretecin her sözlüğü çıktı dosyasının yolunu (`cikti`) da içerir ve arayüz, sonuçları modül düzeyindeki bu fonksiyonlar yerine kendi oturumunun son karesinden alır (§7.3). İstatistiklerdeki benzersiz kimlik sayısı, video boyunca atanan farklı ID'lerin sayısıdır; bir İHA'nın kimliği takip sırasında değişirse aynı İHA birden fazla sayılacağından, bu değer gerçek İHA sayısının bir üst sınırı olarak yorumlanmalıdır.

**Model ve cihaz.** Ağırlık dosyası önce çalışma dizinine, sonra depo köküne göre aranır; bulunamazsa standart hata akışına uyarı yazılır ve COCO üzerinde eğitilmiş `yolo11n.pt` kullanılır (bu modelde drone sınıfı bulunmadığından yalnızca boru hattının çalıştığını doğrulamaya yarar). Hesaplama cihazı CUDA → MPS (Apple Silicon) → CPU sırasıyla, kullanılabilir olan ilk seçenek olarak otomatik belirlenir. Takip, Ultralytics'in `model.track(..., stream=True, persist=True)` çağrısıyla yapılır; `persist=True` izlerin kareler arasında korunmasını, `stream=True` ise videonun belleğe toplu yüklenmeden kare kare işlenmesini sağlar. Takipçiye §6.4'te açıklanan geçici yapılandırma dosyası verilir.

**Çizim.** Her iz için kutu, "ID n güven" etiketi ve son 30 karedeki kutu merkezlerini birleştiren, yeni noktalara doğru kalınlaşan bir iz çizgisi çizilir. Renk, kimlik numarasından türetilen sabit bir HSV tonudur; böylece bir İHA video boyunca aynı renkte kalır ve renk değişimi kimlik değişiminin görsel bir göstergesi olur. Hareket vektörü (§6.6) varsayılan olarak çizilir; komut satırında `--vektor-yok` seçeneğiyle ya da arayüzdeki anahtarla kapatılabilir.

**Video yazımı.** Çıktı videosu kaynak videonun FPS'i ve ilk karenin çözünürlüğüyle yazılır; böylece çıktı, kaynakla aynı hızda oynar. Tarayıcıda oynatılabilmesi için önce OpenCV'nin `avc1` (H.264) kodeki denenir; bu kodek kullanılamıyorsa `mp4v` ile yazılır ve sistemde `ffmpeg` bulunuyorsa video bitiminde `libx264`, `yuv420p` piksel biçimi ve `+faststart` seçeneğiyle H.264'e dönüştürülür. `ffmpeg` yoksa uyarı verilir ve dosya `mp4v` olarak bırakılır.

**Geçici dosya ve atomik taşıma.** Çıktı adı `results/videos/<girdi_adı>_<tracker>.mp4` biçimindedir (webcam için `webcam0_...`). Aynı video aynı takipçiyle eşzamanlı olarak iki kez işlenirse (ör. iki tarayıcı sekmesi ya da arayüz ile komut satırı) iki işlemin aynı dosyaya yazması dosyayı bozabilir. Bu nedenle her çalıştırma önce süreç numarası ve rastgele bir ek içeren gizli bir geçici dosyaya yazar; video tamamlanıp gerekiyorsa H.264'e dönüştürüldükten sonra dosya tek bir `Path.replace` işlemiyle (aynı dosya sisteminde atomik) asıl adına taşınır. Bir hata oluşursa ya da hiç kare okunamazsa geçici dosya silinir; böylece yarım kalmış bir çıktı dosyası bırakılmaz. Süreç dışarıdan sonlandırıldığında (ör. sunucunun yeniden başlatılması) silinemeyen geçici dosyalar ise sonraki her çalıştırmanın başında, bir saatten eski olanlar temizlenerek ortadan kaldırılır.

**Komut satırı.** Betik doğrudan da çalıştırılabilir:

```bash
python scripts/track.py --source data/videos/<video>.mp4                       # ByteTrack, conf 0,25
python scripts/track.py --source data/videos/<video>.mp4 --tracker botsort.yaml --conf 0.3
python scripts/track.py --source 0                                             # webcam
python scripts/track.py --source data/videos/<video>.mp4 --vektor-yok          # hareket oku yok
```

Çalışma sonunda çıktı dosyasının yolu, benzersiz kimlik sayısı ve ortalama FPS ekrana yazılır. Buradaki FPS, işlenen kare sayısının toplam süreye oranıdır ve model çıkarımı, takip, çizim ve video yazımını kapsar (H.264 dönüşümü hariç).

### 7.3 Streamlit demo arayüzü (`app.py`)

Arayüz, sistemi kod yazmadan denemek ve sunumda canlı göstermek amacıyla Streamlit ile geliştirilmiştir. Başlıca işlevleri şunlardır:

- **Video kaynağı:** `data/videos/` klasöründeki hazır videolardan biri seçilebilir ya da `mp4`, `avi` veya `mov` biçiminde bir dosya yüklenebilir. Yüklenen dosya, içeriğinin MD5 özetiyle adlandırılan geçici bir klasöre kaydedilir; aynı dosya tekrar yüklendiğinde diske yeniden yazılmaz.
- **Kenar çubuğu ayarları:** güven eşiği (0,1–0,9, adım 0,05, varsayılan 0,25; §6.4'teki dönüşümle takipçiye aktarılır), takip algoritması (ByteTrack ya da BoT-SORT), hareket vektörü anahtarı (varsayılan açık) ve model seçici. Model seçici `models/weights/` klasöründeki tüm `.pt` dosyalarını listeler; `best.pt` varsa varsayılan olarak o seçilir. Ekibin eğittiği ağırlıklar (`best.pt` = YOLO11n, `best_s.pt` = YOLO11s) "eğitilmiş model" olarak işaretlenir, başka bir dosya (ör. §8.2'deki hazır model) seçildiğinde arayüz bunun ekibin modeli olmadığını belirten bir uyarı gösterir. Klasörde ağırlık yoksa `yolo11n.pt` kullanılacağı uyarısı görüntülenir.
- **Canlı takip:** Video seçilir seçilmez, ayrı bir "başlat" düğmesine gerek kalmadan takip başlatılır ve işlenen kareler sayfada videonun kendi hızında canlı olarak gösterilir (mekanizma aşağıda §7.3.1'de açıklanmıştır). Gösterim sırasında oynatma konumu, benzersiz İHA sayısı, kaynak/ekran FPS'i ve kare sayacı güncellenir; hareket vektörü açıksa her iz için kimlik, hız (px/sn), açı (°) ve yön adını ("KD", "SABİT" vb.) içeren bir tablo da canlı olarak yenilenir. Metin ve tablo, tarayıcı yükünü azaltmak için her karede değil en fazla 0,5 saniyede bir (`METRIK_ARALIGI`) güncellenir.
- **Önbellek:** Her sonuç, (video özeti, güven eşiği, takipçi, ağırlık dosyası, hareket vektörü anahtarı) beşlisiyle oturum belleğinde saklanır. Aynı video aynı ayarlarla yeniden seçildiğinde tekrar işlenmez, kayıtlı sonuç doğrudan gösterilir; canlı akışı yeniden görmek için "▶ CANLI TEKRAR OYNAT" düğmesi sunulur. Aynı video ve takipçi için farklı güven eşikleri diskte aynı dosya adına yazıldığından, sonuç videosunun kendisi de bellekte tutulur; böylece farklı ayarların sonuçları birbirini ezmez.
- **Sonuç ve indirme:** Video bittiğinde kayıtlı çıktı videosu sayfada oynatılır ve "Sonuç videosunu indir" düğmesiyle indirilebilir. Benzersiz İHA (ID) sayısı, ortalama işleme FPS'i, toplam süre ve kare sayısı metrik olarak gösterilir. Arayüzdeki ortalama işleme FPS'i, arka plan iş parçacığının yalnızca kare üretmekle geçirdiği süreye (model + takip + çizim + video yazımı + JPEG kodlama; kuyrukta bekleme hariç) göre hesaplanır; bu nedenle gerçek zamanlı oynatma için yapılan beklemelerden etkilenmez. Ayrıca durum satırında ekrana basılan kare sayısı da gösterilir.
- **Hata yönetimi:** İşleme sırasında oluşan bir istisna uygulamayı çökertmez; hata mesajı arayüzde gösterilir.

#### 7.3.1 Canlı gösterim mekanizması

Streamlit'te bir görüntünün tarayıcıya gönderilmesi ve model çıkarımı aynı iş parçacığında sırayla yapılırsa, yavaş işlenen tek bir kare görüntüyü dondurur ve oynatma hızı işleme hızındaki dalgalanmaları doğrudan yansıtır. Bu nedenle canlı gösterim bir **üretici–tüketici** (producer–consumer) yapısıyla gerçekleştirilmiştir (`app.py` içindeki `_uretici` ve `_canli_oynat` fonksiyonları):

- **Üretici (arka plan iş parçacığı, `_uretici`):** `takip_akisi` üretecini çalıştırır; böylece model çıkarımı, takip, çizim ve kayıt dosyasına yazma bu iş parçacığında yapılır. Her kare, tarayıcıya giden veri miktarını azaltmak için genişliği en fazla 960 piksel (`EKRAN_GENISLIGI`) olacak biçimde küçültülür ve %80 kaliteyle (`JPEG_KALITE`) JPEG'e kodlanır; büyük ham görüntü dizisi kuyruğa konmaz. Kare, en fazla 60 kare (`KUYRUK_KARE`) alan sınırlı bir kuyruğa yerleştirilir. Kuyruk doluysa üretici bekler; bu **geri basınç** (backpressure) sayesinde işleme gösterimden çok öne geçip belleği doldurmaz. Video bittiğinde kuyruğa çıktı yolu ve istatistikleri içeren bir "bitti" iletisi, hata oluşursa bir "hata" iletisi konur.
- **Tüketici (ana iş parçacığı, `_canli_oynat`):** Kuyruktan sıradaki kareyi alır ve kaynak videonun FPS'ine göre zamanlar. İlk kare geldiğinde saat başlatılır (model yükleme süresi oynatma süresine sayılmaz) ve işlemedeki ilk dalgalanmaları emmek için 0,3 saniyelik bir başlangıç tamponu (`BASLANGIC_TAMPON`) eklenir. \(n\). karenin ekranda görünmesi gereken an

$$
t_n = t_0 + \frac{n-1}{f}
$$

  olarak hesaplanır (\(f\): kaynak FPS). Kare erken hazırsa bu ana kadar beklenir; böylece video kendi hızında oynar.
- **Geride kalınca kare atlama:** Tüketici bir karenin hedef anından bir kare süresinden (\(1/f\)) daha fazla gerideyse ve kuyrukta daha yeni bir kare bekliyorsa, gecikmenin birikmemesi için bu kareyi ekranda göstermeden atlar. Videonun son karesi hiçbir zaman atlanmaz.
- **Yüksek FPS'li videolarda seyreltme:** Ekran en fazla yaklaşık 30 kez/sn (`EKRAN_FPS`) güncellenir. Bunun için her \(k = \max(1, \operatorname{round}(f / 30))\). kare gösterilir; örneğin 60 FPS'lik bir videoda her 2. kare ekrana basılır, 30 FPS ve altındaki videolarda seyreltme yapılmaz. Saate dayalı bir sınır yerine eşit aralıklı seyreltme seçilmiştir; böylece gösterilen kareler arasındaki aralık sabit kalır ve hareket akıcı görünür.
- **Kayıt bütünlüğü:** Atlama ve seyreltme yalnızca ekran gösterimini etkiler. Kayıt dosyasına yazma üretici tarafında, `takip_akisi` içinde yapıldığından çıktı videosunda kaynak videonun bütün kareleri bulunur. Takipçi de bütün kareleri işler; dolayısıyla kimlik ataması ekranda atlanan karelerden etkilenmez.
- **Temiz durdurma:** Kullanıcı sayfayı yenilerse ya da bir ayarı değiştirirse Streamlit betiği yeniden çalıştırır ve süren `_canli_oynat` çağrısı kesilir. Bu durumda `finally` bloğunda bir `threading.Event` işaretlenir; üretici her kuyruk denemesinde bu işareti kontrol ederek döngüden çıkar ve üreteci kapatır. Üretecin kapanması, `track.py`'nin yarım kalan geçici çıktı dosyasını silmesini sağlar (§7.2).
- **Oturuma özgü sonuçlar:** Çıktı yolu, benzersiz kimlik sayısı ve kare sayısı, `track.py`'nin modül düzeyindeki `son_cikti()`/`son_istatistik()` fonksiyonlarından değil, bu oturumun üreticisine gelen son karenin sözlüğünden alınır. Böylece aynı anda video işleyen iki tarayıcı oturumu birbirinin sonucunu almaz.

**Sistem davranışı gözlemi.** Aşağıdaki değerler bir doğruluk sonucu değil, canlı gösterim mekanizmasının beklendiği gibi çalıştığını gösteren işlevsel gözlemlerdir. Ölçümler ekibin modeliyle değil, deneme amaçlı hazır bir modelle, Apple M4 üzerinde Streamlit'in `AppTest` test aracıyla yapılmıştır:

- 25 FPS'lik, 14,3 saniyelik bir video yaklaşık 14,3 saniyede oynatılmış; 358 karenin 352'si ekrana basılmış, geri kalanı gecikme biriktiği anlarda atlanmıştır.
- 60 FPS'lik, 30 saniyelik bir video 30 saniyede, yaklaşık 30 FPS'lik ekran hızıyla oynatılmış; seyreltme nedeniyle 1800 karenin 901'i ekrana basılmıştır.
- Profil ölçümünde kare başına takip + çizim + video yazımı süresinin medyanı yaklaşık 10–12 ms, JPEG kodlama süresi yaklaşık 1 ms olmuştur.

Ekibin modeliyle yapılan hız ölçümleri §7.4'te verilmiştir.

![Şekil 7.2. Streamlit arayüzü](../../results/figures/takip_arayuz.png)

*Şekil 7.2. Streamlit arayüzü, `best.pt` (ekip YOLO11n) ve ByteTrack ile `ek_iki_drone_bulutlu.mp4` videosu canlı işlenirken. Solda görev parametreleri (güven eşiği, takip algoritması, otomatik döngü, hareket vektörü, model seçimi), ortada canlı görüntü, sağda telemetri ve hedef listesi yer almaktadır. Üst çubukta yüklü modelin ekip modeli olduğu ("EĞİTİLMİŞ") ve MPS cihazı görülmektedir. Görüntüdeki iki İHA'nın kutusu, kimlik numarası, iz çizgisi ve yarım saniye sonraki konumu gösteren hareket oku; tabloda ise aynı izlerin piksel/saniye hızı ve yönü vardır. Ekran görüntüsü headless Chrome ile 1600×1000 piksel pencerede alınmıştır.*

### 7.4 Çalıştırma ortamı ve hız

Geliştirme ve yerel çıkarım şu ortamda yapılmıştır: Apple M4 işlemcili bilgisayar (macOS 27.2.1), PyTorch MPS arka ucu; Python 3.12.16, `ultralytics` 8.4.226, PyTorch 2.15.0, OpenCV 5.1.0, Streamlit 1.68.0; H.264 dönüşümü için sistemde `ffmpeg` kurulu.

**Hız.** 11 test videosunun (720p) tamamında, ekibin YOLO11n modeliyle (`best.pt`) ölçülen ortalama tespit + takip hızı **ByteTrack ile 63,8 FPS, BoT-SORT ile 57,0 FPS**'tir (`track_buffer=30`; çizim ve video yazımı hariç; §8.3). Yalnızca model çıkarımı ölçüldüğünde YOLO11n 109 FPS, YOLO11s 66 FPS'e ulaşmaktadır (§8.2). Aradaki fark takipçinin, video okumanın ve Ultralytics'in ön/son işlemesinin payıdır. Kişi 2'nin `results/metrics/metrics.csv` dosyasındaki FPS değerleri de yalnızca model çıkarımını kapsar (Bölüm 5). Arayüzde çizim, video yazımı ve JPEG kodlama da eklendiğinden işleme hızı biraz daha düşüktür. Yine de 25–30 FPS'lik videolar için gerçek zamanın iki katından hızlıdır.

## 8. Takip Sonuçları ve Hata Analizi

Bu bölümde sistem 11 test videosunda (≈5,6 dakika, 10.137 kare) değerlendirilmiştir. Videolar eğitimde kullanılmamıştır. Hiçbir videonun kare düzeyinde etiketi (gerçek kutu ya da kimlik) bulunmadığından, takip doğruluğu MOTA/IDF1 gibi standart metriklerle ölçülememiştir. Bunun yerine aşağıda tanımlanan **vekil metrikler** kullanılmış ve sayısal sonuçlar nitel kare incelemesiyle birlikte yorumlanmıştır. Tüm ölçümler `conf=0,25` ve 640 px giriş boyutuyla, §7.4'teki donanımda yapılmıştır.

### 8.1 Test videoları

Tablo 8.1'deki videolar üç gruptan oluşur: Kişi 1'in seçtiği resmi test videoları (Bölüm 3), Kişi 3'ün eklediği ek videolar ve modelleri ayırt edebilmek için sonradan eklenen, daha zor sahneler içeren "yeni" videolar. Yeni videolar, yüksek çözünürlüklü (1080p–4K) kaynaklardan 720p'ye indirgenmiş 30 saniyelik kesitlerdir. İki video yalnızca kuş içerir (drone yok); bunlarda üretilen her tespit yanlış pozitiftir.

*Tablo 8.1. Test videoları (720p; kaynaklar [K3-11]–[K3-18] ve Bölüm 3).*

| Video | Süre (sn) | Kare | Tür | Zorluk |
|---|---|---|---|---|
| `kolay_tek_drone_acik_gokyuzu` | 15,7 | 936 | pozitif | açık gökyüzünde tek, büyük drone |
| `zor_kucuk_drone_cati_arkasi` | 30,0 | 1.799 | pozitif | küçük drone, çatı arkasına girip çıkıyor |
| `negatif_kus_surusu` | 18,2 | 544 | negatif | kuş sürüsü |
| `ek_iki_drone_bulutlu` | 30,0 | 900 | pozitif | bulutlu gökyüzünde iki drone |
| `ek_kucuk_drone_uzak` | 30,0 | 900 | pozitif | uzak, küçük drone |
| `ek_kus_ikili_negatif` | 30,0 | 750 | negatif | iki kuş |
| `yeni_tek_drone_4k_uzak_yakin` | 30,0 | 1.800 | pozitif | 4K kaynak; drone uzaktan yakına, arazi ve gökyüzü önünde |
| `yeni_iki_drone_cimen_onunde` | 30,0 | 900 | pozitif | çimen ve tepe önünde iki drone |
| `yeni_suru_kucuk_dronelar` | 29,9 | 898 | pozitif | ağaç/zemin önünde küçük drone sürüsü |
| `yeni_cok_kucuk_drone_cimen` | 30,0 | 750 | pozitif | çimen üzerinde çok küçük, uzak dronelar |
| `yeni_tarla_ev_yanlis_pozitif` | 30,0 | 900 | pozitif | tarla/köy manzarası; ev çatıları drone'a benziyor |

### 8.2 Tespit modellerinin karşılaştırılması

Takip kalitesi doğrudan tespit kalitesine bağlı olduğundan, önce üç tespit modeli aynı videolarda karşılaştırılmıştır: ekibin eğittiği YOLO11n ve YOLO11s (Bölüm 5) ve geliştirme sürecinde deneme amacıyla kullanılan, Hugging Face'te yayımlanmış hazır bir YOLO11n modeli [K3-10]. Hazır model de tek sınıflı (`drone`) bir YOLO11n ince ayarıdır (≈2,6 M parametre, 100 epoch, 640 px); ancak hangi veri setiyle eğitildiği model dosyasında ve model sayfasında belirtilmemiştir.

Ölçüm `python scripts/track.py --model-karsilastir` ile yapılmıştır: her videonun her ikinci karesinde yalnızca tespit (takip yok) çalıştırılır. Vekil metrikler şunlardır:

- **Tespitli kare oranı (%):** en az bir kutu bulunan karelerin yüzdesi. Pozitif videolarda yüksek değer iyidir, ancak yanlış pozitifleri de içerebilir. Negatif videolarda doğrudan yanlış alarm oranıdır.
- **Ortalama güven:** üretilen kutuların ortalama güven skoru.
- **FPS:** yalnızca model çıkarımı (video okuma ve çizim hariç).

*Tablo 8.2. Tespitli kare oranı (%), model başına (`results/figures/takip_model_karsilastirma.csv`).*

| Video | Hazır HF YOLO11n | Ekip YOLO11n | Ekip YOLO11s |
|---|---|---|---|
| `kolay_tek_drone_acik_gokyuzu` | 100,0 | 100,0 | 100,0 |
| `ek_iki_drone_bulutlu` | 100,0 | 100,0 | 100,0 |
| `yeni_iki_drone_cimen_onunde` | **89,6** | 84,4 | 84,7 |
| `yeni_tek_drone_4k_uzak_yakin` | **85,3** | 67,3 | 69,2 |
| `yeni_cok_kucuk_drone_cimen` | **92,0** | 61,6 | 31,5 |
| `yeni_tarla_ev_yanlis_pozitif` | **70,2** | 44,2 | 62,0 |
| `zor_kucuk_drone_cati_arkasi` | **62,6** | 43,3 | 41,9 |
| `ek_kucuk_drone_uzak` | **53,8** | 30,2 | 18,4 |
| `yeni_suru_kucuk_dronelar` | 52,6 | 32,1 | **52,8** |
| **Pozitif videolar ortalaması** | **78,5** | 62,6 | 62,3 |
| `negatif_kus_surusu` (negatif) | 91,9 | **83,8** | 97,4 |
| `ek_kus_ikili_negatif` (negatif) | 98,7 | 98,9 | **76,0** |
| **Negatif videolar ortalaması** (düşük iyi) | 95,3 | 91,3 | **86,7** |
| Ortalama çıkarım FPS'i | 106,3 | 109,3 | 66,0 |

![Şekil 8.1. Üç modelin video başına tespitli kare oranı](../../results/figures/takip_model_karsilastirma.png)

*Şekil 8.1. Video başına tespitli kare oranı. Gölgeli sütunlar negatif (yalnızca kuş içeren) videolardır; orada yüksek değer yanlış alarm demektir.*

**Bulgular.**

1. **Hazır model, drone içeren videolarda ekibin iki modelinden de belirgin biçimde daha başarılıdır.** Pozitif videolarda ortalama tespitli kare oranı hazır modelde %78,5, ekibin YOLO11n ve YOLO11s modellerinde sırasıyla %62,6 ve %62,3'tür (≈16 puan fark). Fark özellikle küçük ve uzak hedeflerde büyür: `yeni_cok_kucuk_drone_cimen` videosunda %92,0'a karşı %61,6 ve %31,5, `ek_kucuk_drone_uzak` videosunda %53,8'e karşı %30,2 ve %18,4. Kolay videolarda (büyük, açık gökyüzündeki drone) üç model de her karede tespit yapmaktadır. Hazır model aynı zamanda daha yüksek güvenle tespit yapar (pozitif videolarda ortalama güven çoğunlukla 0,75–0,85; ekip modellerinde 0,45–0,70), bu da güven eşiğinin yükseltilmesine daha dayanıklı olduğunu gösterir. Şekil 8.2'deki örnek karelerde hazır modelin, ekip modellerinin kaçırdığı küçük dronelardan birini ya da ikisini bulduğu görülmektedir.
2. **Ekibin YOLO11s modeli ortalamada YOLO11n'den iyi değildir.** Test setinde s, n'den yalnızca 0,6 puan yüksek mAP50 almıştı (Bölüm 5). Videolarda da ortalama fark yoktur (%62,3'e karşı %62,6). s modeli sürü videosunda belirgin biçimde iyidir (%52,8'e karşı %32,1), ancak en küçük hedeflerde (`yeni_cok_kucuk_drone_cimen`, `ek_kucuk_drone_uzak`) daha çok kaçırır ve `yeni_tarla_ev_yanlis_pozitif` videosunda bir ev çatısını drone olarak işaretler (Şekil 8.2). Buna karşılık ≈1,7 kat yavaştır (66 FPS'e karşı 109 FPS). Bu nedenle ekip modelleri arasında gerçek zamanlı takip için YOLO11n tercih edilmiştir.
3. **Kuşlar üç model için de ortak zayıflıktır.** Negatif videolarda karelerin %87–95'inde en az bir kuş drone olarak işaretlenmiştir. Hazır modelin daha yüksek tespit oranı bu nedenle "daha seçici" olduğu anlamına gelmez; kuş videolarında en yüksek yanlış alarm oranı (%95,3) da ondadır. Kuşlara karşı en az hata yapan model YOLO11s'tir (%86,7), fakat fark kullanım açısından anlamlı değildir.

| | |
|---|---|
| ![Küçük dronelar](../../results/figures/takip_model_ornek_kucuk_drone.png) | ![Sürü](../../results/figures/takip_model_ornek_suru.png) |
| ![Ev çatısı yanlış pozitifi](../../results/figures/takip_model_ornek_yanlis_pozitif_ev.png) | ![Kuş yanlış pozitifi](../../results/figures/takip_model_ornek_kus.png) |

*Şekil 8.2. Aynı karede üç model (her görselde soldan sağa: hazır HF YOLO11n, ekip YOLO11n, ekip YOLO11s). Sol üst: çimen üzerinde çok küçük dronelar; sağ üst: zemine yakın küçük drone sürüsü; sol alt: YOLO11s'in ev çatısını drone sanması; sağ alt: kuşların üç model tarafından da drone sanılması.*

4. **Etiketli test kümesinde ise tablo tersine dönmektedir.** Aynı üç model, ekibin veri setinin etiketli test kümesinde (1.417 görüntü, 893 kutu) `scripts/evaluate.py` ile de değerlendirilmiştir (Tablo 8.2b, Bölüm 5.8). Orada hazır model, ekibin iki modelinin de belirgin biçimde gerisindedir. Hazır model daha fazla yanlış pozitif üretmekte (`conf = 0,25`'te 323'e karşı 128) ve daha fazla İHA'yı kaçırmaktadır (duyarlılık 0,623'e karşı 0,759).

*Tablo 8.2b. Etiketli test kümesinde üç model (`results/metrics/metrics.csv`, `kaynak_metrikleri.csv`).*

| Model | mAP50 | mAP50-95 | Precision | Recall | mAP50 (drone-vs-bird v3) | mAP50 (UAV_tv) |
|---|---|---|---|---|---|---|
| Hazır HF YOLO11n | 0,600 | 0,290 | 0,779 | 0,556 | 0,468 | 0,863 |
| Ekip YOLO11n | **0,814** | 0,507 | **0,888** | 0,730 | 0,739 | 0,895 |
| Ekip YOLO11s | **0,820** | **0,521** | 0,882 | **0,746** | **0,746** | **0,898** |

**İki bulgunun birlikte yorumu.** Hazır model, ekibin veri setinin dağılımından gelen etiketli görüntülerde açıkça daha kötüdür. Buna karşılık bu dağılımın dışında kalan, yer seviyesinden çekilmiş YouTube videolarında drone'ları daha sık ve daha yüksek güvenle bulmaktadır. Bu durum, iki modelin farklı veri dağılımlarına uyum sağladığını göstermektedir. Ekibin modeli kendi veri setine iyi uyum sağlamış, ancak test videolarındaki sahnelere daha zayıf genellenmiştir. Hazır modelin eğitim verisi ise muhtemelen bu videolara daha çok benzemektedir. İki ölçüm de modellerden birinin lehine yanlıdır: test kümesi ekibin modelleriyle aynı dağılımdan gelir, videolardaki ölçüm ise etiketsizdir ve yanlış pozitifleri de içerir. Bu nedenle hangi modelin "daha iyi" olduğu kullanım senaryosuna bağlıdır. Yer seviyesinden gökyüzüne bakan bir kamerayla gerçek zamanlı takip senaryosunda, eldeki videolarda hazır model daha fazla İHA bulmuştur.

**Olası nedenler.** Hazır modelin videolardaki üstünlüğü için kesin bir açıklama verilemez, çünkü eğitim verisi bilinmemektedir. Olası etkenler: (i) daha uzun eğitim (100 epoch'a karşı 50); (ii) eğitim verisinin bizim test videolarımıza benzeyen yer seviyesinden çekilmiş drone görüntülerini daha çok içermesi. Bizim veri setimizin önemli bir kısmı (UAV_tv) farklı bir dağılımdan gelir ve küçük nesne oranı %43,8'dir (Bölüm 3). (iii) Hazır modelin eğitim verisinde bu videolarla aynı ya da çok benzer kareler bulunması, yani bir veri sızıntısı olasılığı da dışlanamaz. Bu nedenle sonuç, hazır modelin "genel olarak daha iyi" olduğu şeklinde değil, **bu 11 videodaki drone'ları daha sık ve daha yüksek güvenle bulduğu** şeklinde yorumlanmalıdır; etiketli test kümesinde ise ekibin modelleri açıkça daha iyidir. Ekibin modelini iyileştirmek için daha uzun eğitim, daha büyük giriş boyutu (`imgsz=960`) ve yer seviyesinden çekilmiş drone görüntüleri eklenmesi önerilir (§8.4).

### 8.3 ByteTrack ve BoT-SORT karşılaştırması

İki takipçi, ekibin YOLO11n modeli (`best.pt`) ile, `track_buffer` 30 ve 60 kare değerleriyle bütün videolarda çalıştırılmıştır (`python scripts/track.py --karsilastir`). Vekil metrikler §7.2'de tanımlanmıştır: benzersiz ID sayısı, kısa iz sayısı (15 kareden kısa izler), parçalanma (ölen bir izin yakınında kısa süre içinde doğan yeni ID) ve tespit + takip FPS'i (çizim hariç).

*Tablo 8.3. Takipçi karşılaştırması, 9 pozitif video toplamı ve 2 negatif video (`results/figures/takip_tracker_karsilastirma.csv`).*

| Koşul | Benzersiz ID (pozitif) | Kısa iz (pozitif) | Parçalanma (pozitif) | Benzersiz ID (negatif) | Ort. FPS |
|---|---|---|---|---|---|
| ByteTrack, tb=30 | 72 | 32 | 22 | 61 | 63,8 |
| ByteTrack, tb=60 | 71 | 30 | 21 | 61 | 62,7 |
| BoT-SORT, tb=30 | 67 | 26 | 18 | 81 | 57,0 |
| BoT-SORT, tb=60 | 67 | 26 | 18 | 79 | 57,3 |

![Şekil 8.3. ByteTrack ve BoT-SORT karşılaştırması](../../results/figures/takip_tracker_karsilastirma.png)

*Şekil 8.3. Video başına benzersiz ID, kısa iz, parçalanma ve FPS (YOLO11n, `best.pt`).*

Pozitif videoların çoğunda yalnızca bir ya da iki drone bulunduğu hâlde 9 videoda toplam 67–72 benzersiz ID üretilmesi, kimlik değişimlerinin ve kısa ömürlü yanlış pozitif izlerinin önemli olduğunu gösterir. BoT-SORT pozitif videolarda biraz daha az parçalanma üretmiştir (18'e karşı 22). Fark büyük ölçüde `ek_iki_drone_bulutlu` videosundan gelir (3'e karşı 8). Buna karşılık `yeni_iki_drone_cimen_onunde` videosunda tersine daha çok parçalanmıştır (5'e karşı 1) ve kuş sürüsünde çok daha fazla kısa iz açmıştır (57'ye karşı 26). Kamera hareketi telafisi nedeniyle ≈%10 daha yavaştır. `track_buffer` değerini 30'dan 60'a çıkarmak sonuçları neredeyse hiç değiştirmemiştir; kimlik kopmalarının çoğu kısa süreli kayıplardan değil, uzun süre tespit edilemeyen hedeflerden kaynaklanmaktadır. Bu sonuçlar, daha hızlı ve daha öngörülebilir olan ByteTrack'in varsayılan takipçi olarak seçilmesini (§6.5) desteklemektedir.

### 8.4 Hata analizi

**(a) Yanlış pozitif: kuş ve yapılar drone sanılıyor.** En sık hata türüdür. Kuşlar, uzaktan bakıldığında koyu, küçük ve kanatlı bir siluet olarak drone'a çok benzer. Kuş sürüsü videosunda YOLO11n + ByteTrack 39 benzersiz ID açmıştır. YOLO11s ayrıca ev çatıları gibi sabit, kenarları belirgin yapıları da zaman zaman drone olarak işaretlemektedir (Şekil 8.4). *Olası çözümler:* eğitim setine zor negatif (kuş, uçak, çatı) görüntüleri eklemek; kuş sınıfı ekleyerek iki sınıflı eğitim yapmak; takip düzeyinde birkaç kareden kısa ömürlü izleri göstermemek (en az N kare doğrulama).

![Şekil 8.4. Yanlış pozitif örnekleri](../../results/figures/takip_hata_yanlis_pozitif.png)

*Şekil 8.4. Sol: kuş sürüsünde ekip YOLO11n'in bir kuşu drone sanması. Sağ: YOLO11s'in ev çatısını drone sanması.*

**(b) Kaçırma: küçük ve uzak dronelar.** Görüntüde birkaç piksel boyutuna inen dronelar, özellikle doku açısından zengin (çimen, ağaç, tarla) bir arka plan önünde, ekip modelleri tarafından sıklıkla kaçırılmaktadır (Şekil 8.5; Tablo 8.2'de `ek_kucuk_drone_uzak` için %30,2 ve %18,4). *Olası çözümler:* daha büyük giriş boyutu (`imgsz=960` ya da 1280); görüntüyü parçalara bölerek tespit (SAHI); P2 ölçekli küçük nesne başlığı; daha fazla küçük nesne örneği.

![Şekil 8.5. Kaçırma örnekleri](../../results/figures/takip_hata_kacirma.png)

*Şekil 8.5. Sol: zemine yakın küçük drone sürüsünde ekip YOLO11n hiçbir drone'u bulamıyor (aynı karede hazır model iki drone buluyor, Şekil 8.2). Sağ: çimen üzerindeki iki küçük drone'u ekip YOLO11s bulamıyor.*

**(c) Kimlik değişimi (ID switch).** Tespit birkaç kare boyunca kesildiğinde ya da kutu boyutu ve konumu hızla değiştiğinde aynı drone yeni bir kimlik alır. Şekil 8.6'da tek drone içeren 4K videoda drone uzakta ve küçükken önce birkaç kare kaçırılmış (bu sırada gölün üzerindeki bir yanlış pozitif ayrı bir iz açmıştır), ardından yeniden bulunduğunda ID 22 almış ve yalnızca ≈11 kare sonra aynı drone ID 23 ile izlenmeye başlanmıştır. Drone görüntüden çıkıp geri girdiğinde de (çatı arkası videosu: ID 6 → 15 → 19) kimlik korunamamaktadır. ByteTrack yalnızca hareket bilgisi kullandığından, uzun kayıplardan sonra hedefi yeniden tanıyamaz. *Olası çözümler:* daha kararlı tespit (yukarıdaki iyileştirmeler); görünüm tabanlı yeniden tanıma (Re-ID; BoT-SORT'ta `with_reid`); kısa izlerin ardışık izlerle birleştirilmesi.

![Şekil 8.6. Kimlik değişimi](../../results/figures/takip_hata_id_degisimi.png)

*Şekil 8.6. `yeni_tek_drone_4k_uzak_yakin` videosunda YOLO11n + ByteTrack. Kare 180'de drone kaçırılmış ve gölde bir yanlış pozitif (ID 13) oluşmuş; kare 192'de drone ID 22 ile, kare 205'te aynı drone ID 23 ile izlenmektedir.*

**(d) Hızlı hareket ve bulanıklık.** Hızlı manevralarda hareket bulanıklığı tespit güvenini düşürür ve iz geçici olarak kopar. Test videolarımızda bu etki ayrıca ölçülmemiştir; ancak kameranın da hareket ettiği sahnelerde (ör. `yeni_tek_drone_4k_uzak_yakin`) kısa iz sayısının yüksek olması (Tablo 8.3'ün kaynağı CSV'de 6 kısa iz) bu yöndedir. *Olası çözüm:* eğitimde bulanıklık artırımı (blur augmentation) ve daha yüksek kare hızı.

### 8.5 Sınırlılıklar

- Test videolarının etiketi yoktur; Tablo 8.2 ve 8.3'teki değerler vekil metriktir ve doğruluk/kesinlik yerine kullanılamaz. Pozitif videolardaki tespitli kare oranı yanlış pozitifleri de içerir.
- Videolar YouTube'dan alınmış az sayıda (11) kesittir ve olası kullanım senaryolarının tamamını temsil etmez.
- Hazır modelin eğitim verisi bilinmediğinden, karşılaştırmada veri sızıntısı olasılığı dışlanamaz (§8.2). Tersine, etiketli test kümesi ekibin modelleriyle aynı dağılımdan geldiği için o karşılaştırma da ekibin modellerinin lehinedir (Tablo 8.2b).
- Takip FPS'i Apple M4 (MPS) üzerinde ölçülmüştür; farklı donanımda değişir.
