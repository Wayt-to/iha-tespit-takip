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

Çalışmada ByteTrack'in Ultralytics kütüphanesindeki hazır uygulaması [K3-8], [K3-9] kullanılmış ve varsayılan yapılandırma dosyası `bytetrack.yaml` değiştirilmemiştir. Tablo 6.1'deki değerler, projenin sanal ortamında kurulu `ultralytics` 8.4.226 paketindeki `ultralytics/cfg/trackers/bytetrack.yaml` dosyasından doğrudan okunmuştur.

*Tablo 6.1. ByteTrack parametreleri (Ultralytics 8.4.226 varsayılanları).*

| Parametre | Değer | Anlamı |
|---|---|---|
| `track_high_thresh` | 0,25 | Birinci ilişkilendirmeye girecek "yüksek güvenli" tespitlerin alt skor sınırı |
| `track_low_thresh` | 0,1 | İkinci ilişkilendirmeye girecek "düşük güvenli" tespitlerin alt skor sınırı (bu değer ve altı atılır) |
| `new_track_thresh` | 0,25 | Eşleşmeyen bir tespitten yeni iz (yeni ID) başlatmak için gereken en düşük skor |
| `track_buffer` | 30 | Kayıp bir izin silinmeden önce saklandığı kare sayısı (ör. 30 fps videoda yaklaşık 1 sn) |
| `match_thresh` | 0,8 | Birinci ilişkilendirmede kabul edilen en yüksek eşleştirme maliyeti (\(1-\text{IoU}\) tabanlı) |
| `fuse_score` | True | Birinci ilişkilendirmede IoU benzerliğinin tespit skoruyla birleştirilmesi |

Bu parametrelerin dedektörün güven eşiğiyle etkileşimi göz önünde bulundurulmalıdır. Takipçi yalnızca dedektörün `conf` eşiğini geçen kutuları görür. Ultralytics'in `model.track()` yöntemi, `conf` açıkça verilmediğinde bu eşiği takipçiye düşük skorlu kutuların ulaşabilmesi için 0,1 olarak ayarlar. Buna karşılık `conf`, `track_high_thresh` değerine (0,25) eşit veya ondan büyük seçilirse \(D_{düşük}\) kümesi boş kalır ve ByteTrack'in ikinci ilişkilendirme aşaması fiilen devre dışı kalır; bu durumda algoritma davranış olarak SORT benzeri tek aşamalı bir eşleştirmeye yaklaşır. Deneylerde kullanılan `conf` değeri ve bunun sonuçlara etkisi Bölüm 7–8'de raporlanacaktır.

<!-- TODO (Kişi 3): track.py'nin model.track()'e geçirdiği nihai conf değeri kesinleşince yukarıdaki paragrafın son cümlesini somut değerle güncelle. -->

### 6.5 BoT-SORT ile karşılaştırma

BoT-SORT [K3-2], ByteTrack'in ilişkilendirme şeması üzerine inşa edilmiş bir takipçidir ve Ultralytics'te `botsort.yaml` ile hazır olarak sunulmaktadır. ByteTrack ile aynı temel eşikleri (`track_high_thresh`, `track_low_thresh`, `new_track_thresh`, `track_buffer`, `match_thresh`, `fuse_score`) paylaşır; ancak üç noktada ondan ayrılır:

- **Kalman durum vektörü:** BoT-SORT, en-boy oranı yerine kutunun genişlik ve yüksekliğini doğrudan tahmin eden bir durum vektörü kullanır (Ultralytics'te `KalmanFilterXYWH`); yazarlar bunun kutu boyutu tahminini iyileştirdiğini belirtmektedir [K3-2].
- **Kamera hareketi telafisi (GMC):** Ardışık kareler arasındaki global kamera hareketini kestirip iz tahminlerini buna göre düzeltir. Ultralytics varsayılanı `gmc_method: sparseOptFlow`'dur. Hareketli bir kameradan çekilmiş İHA videolarında bu özelliğin kimlik sürekliliğine katkı sağlaması beklenir; ancak ek hesaplama maliyeti getirir.
- **Görünüm (Re-ID) bilgisi:** İsteğe bağlı olarak IoU maliyetini görünüm benzerliğiyle birleştirir (`proximity_thresh: 0.5`, `appearance_thresh: 0.8`). Ultralytics varsayılan yapılandırmasında bu özellik kapalıdır (`with_reid: False`).

Bu çalışmada temel takipçi olarak ByteTrack seçilmiştir; çünkü yalnızca hareket ve konum bilgisine dayanır, ek model gerektirmez ve hesaplama maliyeti düşüktür. İki takipçinin test videolarımızdaki kimlik değişimi sayıları ve hızları Bölüm 8'de karşılaştırılacaktır.

## 7. Sistem ve Arayüz

> **İSKELET** — `scripts/track.py` ve `app.py` geliştirme aşamasındadır. Bu bölüm, kod tamamlanıp test edildikten sonra `k3-takip-gelistirici` raporu ve `results/figures/takip_*` görselleri esas alınarak doldurulacaktır. Aşağıdaki maddeler yazılacak içeriğin planıdır; kesin iddia değildir.

### 7.1 Uçtan uca sistem mimarisi

<!-- TODO: Akış şeması (Mermaid): Video/webcam → kare okuma → YOLO11n (best.pt; yoksa yolo11n.pt'ye düşüş) → ByteTrack/BoT-SORT → kutu + ID (+ iz çizgisi) çizimi → H.264 .mp4 çıktı (results/videos/). Şema, track.py'nin son hâline birebir uygun olmalı. -->
<!-- TODO: Sözleşmedeki arayüz: run_tracking(source, weights="models/weights/best.pt", conf=0.25, tracker="bytetrack.yaml") -> Path ve CLI kullanımı (python scripts/track.py --source X.mp4). Varsayılan değerler kodla doğrulanarak yazılacak. -->

[GÖRSEL BEKLENİYOR: sistem akış şeması]

### 7.2 Takip betiği (`scripts/track.py`)

<!-- TODO: Girdi/çıktı biçimi, cihaz seçimi (cuda → mps → cpu), çıktı dosya adlandırması, iz çizimi, H.264 kodlama. Yalnızca kodda gerçekten bulunan özellikler yazılacak. -->

### 7.3 Streamlit demo arayüzü (`app.py`)

<!-- TODO: Arayüz özellikleri (planlanan: video yükleme, güven eşiği, takipçi seçimi, benzersiz İHA sayısı, çıktı videosunu izleme/indirme). Hangilerinin gerçekleştiği app.py tamamlanınca doğrulanacak. -->

[GÖRSEL BEKLENİYOR: results/figures/takip_arayuz_*.png — arayüz ekran görüntüsü]

### 7.4 Çalıştırma ortamı ve hız

<!-- TODO: Donanım (ör. Apple Silicon / MPS), işletim sistemi, Python ve ultralytics (8.4.226) sürümleri. -->
<!-- TODO: FPS ölçümü — yalnızca k3-takip-gelistirici raporundaki gerçek ölçümler; Kişi 2'nin results/metrics/metrics.csv FPS değeriyle karşılaştırma. -->

[SAYI BEKLENİYOR: ortalama FPS]

## 8. Takip Sonuçları ve Hata Analizi (~1,5 sayfa)
- **Test videoları tablosu:** video, süre, drone sayısı, ortalama FPS, ID değişimi (gözle sayım)
- **Nitel sonuçlar:** her videodan 2–3 kare (ID'li kutular, iz çizgisi)
- **Başarısız durumlar (önemli!):**
  - çok küçük/uzak drone kaçırılıyor
  - kuş/uçak drone sanılıyor (yanlış pozitif)
  - drone kadrajdan çıkıp girince ID değişiyor
  - hızlı hareket/bulanıklık
- Her hata için olası çözüm (daha büyük imgsz, SAHI, daha fazla veri, Re-ID)
