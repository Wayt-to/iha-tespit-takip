# Kişi 1 — Slaytlar 1–4 (Giriş, İlgili Çalışmalar, Veri Seti)

> **SORUMLU: Kişi 1 (Veri)**

> İçerik kaynağı: `docs/rapor/01_giris_veri.md` Bölüm 1–3 (tüm sayılar Tablo 3.2, Bölüm 3.3–3.5'ten birebir alınmıştır); künyeler `docs/rapor/04_sonuc_kaynakca.md` içindeki [K1-n] girdileridir.
> Her slayt: başlık · 3–5 madde · önerilen görsel · konuşmacı notu (~45 sn).
> `[İSİM ...]`, `[DERS ADI]`, `[TARİH]` gibi köşeli parantezli yer tutucular sunumdan önce ekip tarafından doldurulacaktır. Kişi 2 ve Kişi 3'ün sonuçlarına (mAP, FPS, takip başarımı) bu slaytlarda değinilmez; onlar slayt 5–11'de sunulur.

---

## Slayt 1 — Başlık ve Ekip

**Başlık:** İHA Tespit ve Takip Sistemi: YOLO11 + ByteTrack

- **Ders:** [DERS ADI] — Derin Öğrenme dersi dönem ödevi
- **Ekip:**
  - [İSİM 1 — Veri]: veri seti, veri analizi, literatür
  - [İSİM 2 — Model]: YOLO11 eğitimi ve değerlendirme
  - [İSİM 3 — Takip & Arayüz]: ByteTrack ile takip, Streamlit arayüzü
- **Tarih:** [TARİH]

**Önerilen görsel:** Arka planda sade bir gökyüzü/İHA fotoğrafı ya da `results/figures/veri_ornekler.png` (1832×1036 px) içinden tek bir örnek karenin kırpılmış hâli. Ayrı bir görsel üretilmeyecekse yalnızca başlık ve isimler yeterlidir.

**Konuşmacı notu:**
> Herkese merhaba. Bu dönem Derin Öğrenme dersi kapsamında, videoda insansız hava araçlarını, yani İHA'ları ya da günlük dilde drone'ları tespit eden ve takip eden bir sistem geliştirdik. Tespit için YOLO11 modelini kendi oluşturduğumuz veri setiyle yeniden eğittik, takip için de ByteTrack algoritmasını kullandık. Ekibimiz üç kişiden oluşuyor ve işi de üç parçaya böldük: ben veri tarafını, yani veri setini, analizini ve literatürü üstlendim. [İSİM 2] modelin eğitimini ve değerlendirmesini, [İSİM 3] ise takip kısmını ve demo arayüzünü yaptı. Sunumu da bu sırayla yapacağız: önce problemi ve veriyi anlatacağım, sonra arkadaşlarım devam edecek.

---

## Slayt 2 — Problem: Neden İHA Tespiti?

**Başlık:** İHA'lar yaygınlaştı, güvenlik riski de büyüdü

- **Yaygınlaşma:** Ucuzlayan ve kolay kullanılan İHA'lar tarım, haritacılık, lojistik, medya ve hobi alanlarına yayıldı.
- **Güvenlik riskleri:** Havalimanı çevresinde izinsiz uçuşlar, enerji santralleri ve askerî alanlar gibi kritik tesislerin izinsiz gözetimi, kişisel alanlarda izinsiz görüntü kaydı → otomatik tespit acil bir ihtiyaç [K1-1], [K1-17].
- **Neden kamera?** Radar, RF ve akustik algılayıcıların kendi sınırları var (küçük plastik gövde → düşük radar kesit alanı; RF otonom uçuşta etkisiz kalabilir; akustik menzil kısa). Kamera ucuz, yaygın ve çıktısını operatör doğrudan yorumlayabiliyor [K1-1].
- **Görsel tespit neden zor?** İHA'lar çoğu zaman yalnızca birkaç düzine piksellik **küçük** nesneler; hızlı hareket ediyorlar, karmaşık arka planın önünde görünüyorlar ve uzaktan **kuşlarla** karışıyorlar [K1-17].
- **Tek karede bulmak yetmez:** Aynı İHA'yı zaman içinde izlemek ve birden fazla İHA'yı birbirinden ayırmak gerekir → **tespit + takip**.

**Önerilen görsel:** Sol tarafta ikonlarla üç risk alanı (havalimanı, kritik tesis, mahremiyet); sağ tarafta "küçük İHA" ve "kuş" karışıklığını gösteren iki kare. İki kare için `results/figures/veri_ornekler.png` (1832×1036 px) içinden küçük İHA'lı üst sol örnek kırpılabilir. İkon kullanılırsa lisanssız/serbest ikon seti seçilmelidir.

**Konuşmacı notu:**
> Peki neden İHA tespiti? İHA'lar son on yılda hem ucuzladı hem de kullanımı çok kolaylaştı; tarımdan kargoya kadar her yerdeler. Ama aynı kolaylık ciddi riskler de getiriyor: havalimanı yakınında izinsiz bir uçuş hava trafiğini tehlikeye atabiliyor, santraller ya da askerî alanlar izinsiz gözetlenebiliyor. Literatürde bu yüzden otomatik İHA tespiti acil bir ihtiyaç olarak tanımlanıyor. Radar, radyo frekansı ve ses tabanlı çözümler var, ama her birinin sınırı var; örneğin plastik gövdeli küçük bir İHA'yı radar zor görüyor. Kamera ise ucuz ve sonucu bir insan doğrudan yorumlayabiliyor. Zorluk şu: İHA görüntüde genelde çok küçük ve uzaktan bakınca bir kuştan ayırt etmek zor. Üstelik güvenlik için tek karede bulmak yetmiyor, onu takip etmek de gerekiyor. Projemiz tam olarak bunu hedefliyor.

---

## Slayt 3 — Sistemin Genel Yapısı

**Başlık:** Uçtan uca sistem: Video → YOLO11n → ByteTrack → Arayüz

- **Girdi:** Video dosyası ya da webcam görüntüsü; test videoları eğitimde kullanılmaz, yalnızca test ve demo içindir.
- **Tespit — YOLO11n:** COCO üzerinde ön-eğitimli, YOLO11 ailesinin en hafif modeli [K1-8]; tek sınıf (`drone`) için kendi veri setimizle ince ayar (fine-tuning) yapıldı (ayrıntılar slayt 5–7).
- **Takip — ByteTrack:** Her karedeki kutuları kareler arasında eşleştirip her İHA'ya kalıcı bir kimlik (ID) verir; düşük skorlu kutuları da kullanarak izlerin kopmasını azaltır [K1-22] (ayrıntılar slayt 8).
- **Çıktı:** Kutu + ID çizilmiş çıktı videosu ve kullanıcının video yükleyip güven eşiği ile takip algoritmasını seçebildiği Streamlit web arayüzü (ayrıntılar slayt 9–10).
- **İlke:** Yeni bir mimari önermek değil, olgun ve hazır araçları (Ultralytics) birleştirerek düşük maliyetli donanımda çalışan, tekrarlanabilir bir sistem kurmak.

**Önerilen görsel:** Soldan sağa basit blok şeması (dört kutu, aralarında ok). Kutuların altında hangi kişinin sorumlu olduğu küçük yazıyla belirtilebilir (Veri → Kişi 1, Model → Kişi 2, Takip & Arayüz → Kişi 3). Mermaid taslağı:

```mermaid
flowchart LR
    D["Veri seti<br/>(12.322 görüntü, tek sınıf: drone)"] -. "ince ayar" .-> Y
    V["Video / webcam"] --> Y["YOLO11n<br/>(tespit: kutu + skor)"]
    Y --> T["ByteTrack<br/>(takip: kalıcı ID)"]
    T --> O["Çıktı videosu<br/>(kutu + ID)"]
    T --> A["Streamlit<br/>arayüzü"]
```

**Konuşmacı notu:**
> Sistemin genel yapısı bu şemadaki gibi. Girdi olarak bir video dosyası ya da kamera görüntüsü alıyoruz. Her kare önce YOLO11n modeline giriyor; bu, YOLO11 ailesinin en küçük ve en hızlı modeli. Modeli sıfırdan eğitmedik; genel nesneler üzerinde önceden eğitilmiş hâlini, birazdan anlatacağım veri setimizle İHA'ya özel olarak yeniden eğittik. Model her karede İHA'nın etrafına bir kutu çiziyor ama hangi kutunun hangi İHA olduğunu bilmiyor. Bu işi ByteTrack yapıyor: kutuları kareler arasında eşleştirip her İHA'ya sabit bir numara veriyor. Sonuçta kutuların ve numaraların çizildiği bir çıktı videosu ve bunu kolayca kullanmayı sağlayan bir web arayüzü elde ediyoruz. Amacımız yeni bir model icat etmek değil, hazır ve güvenilir araçları birleştirip uçtan uca çalışan bir sistem kurmaktı. Model ve takip ayrıntılarını arkadaşlarım anlatacak.

---

## Slayt 4 — Veri Seti

**Başlık:** Veri seti: iki açık kaynak, 12.322 görüntü, sızıntısız bölme

- **Kaynaklar (CC BY 4.0):** Roboflow "Drone vs Bird Detection" v3 (yakın çekim ağırlıklı) [K1-24] + "UAV_tv" v10 alt kümesi (küçük/uzak İHA) [K1-26]; tek sınıfa (`drone`, id `0`) dönüştürüldü. Kuş kutuları silindi, kuşlu görüntüler etiketsiz **arka plan** (hard negative) olarak tutuldu.
- **Nihai sayılar:** 12.322 görüntü → eğitim 8.257 / doğrulama 2.648 / test 1.417; toplam 8.627 `drone` kutusu. Arka plan oranı toplamda %32,6, eğitimde %30,0 (üst sınır).
- **Küçük nesne:** 640 piksel eşdeğerinde kutuların %43,8'i COCO tanımına göre küçük (< 32×32 piksel) [K1-13]; bu oran v3'te %12,5, UAV_tv'de %86,2.
- **Veri sızıntısı önlendi:** Ardışık video kareleri bölünmelere dağılmıştı → **video bazında** yeniden bölme [K1-25]; 244 video/sekans grubunun hiçbiri birden fazla bölünmede yer almıyor.
- **HUD temizliği:** UAV_tv'deki ekran üstü yazı ve nişangâh, kısayol öğrenmesini [K1-30] önlemek için Navier–Stokes inpainting [K1-31] ile silindi; yalnızca mor tonlu B düzenine gri dünya beyaz dengesi [K1-33] uygulandı.

**Önerilen görsel:** Ana görsel `results/figures/veri_ornekler.png` (1832×1036 px; rapordaki Şekil 3.1, etiketli altı örnek, üst sol UAV_tv, diğerleri v3). Yer kalırsa sağ alta küçük olarak `results/figures/veri_bbox_dagilimi.png` (1933×736 px; Şekil 3.2) ya da yalnızca bölünme sayılarını gösteren küçük bir tablo (Tablo 3.2'nin "Görüntü", "`drone` kutusu" ve "Arka plan" sütunları). Slayt kalabalıklaşırsa ikinci görsel yerine yalnızca "%43,8 küçük nesne" vurgusu yeterlidir.

**Konuşmacı notu:**
> Veri setimizi Roboflow'daki iki açık lisanslı kaynaktan oluşturduk. İlki "Drone vs Bird" veri seti; İHA'ların yanında kuşları da içeriyor, ama görüntülerin çoğu yakın çekim. Gerçek gözetimde İHA genelde uzakta ve küçük olduğu için ikinci kaynak olarak küçük İHA'lar içeren UAV_tv veri setinden bir alt küme ekledik. Tek sınıfa indirdik; kuş kutularını sildik ama kuşlu görüntüleri boş arka plan olarak bıraktık, böylece model "kuş İHA değildir" demeyi öğreniyor. Sonuçta 12.322 görüntü ve 8.627 İHA kutusu var. Kutuların yaklaşık %44'ü 640 pikselde COCO tanımına göre küçük nesne. İki önemli düzeltme yaptık. Birincisi: aynı videonun neredeyse özdeş kareleri hem eğitimde hem testte vardı; bu, başarımı olduğundan yüksek gösterirdi. Bölmeyi video bazında yeniden yaptık, artık hiçbir video iki kümede birden yok. İkincisi: UAV_tv karelerinde ekran yazıları ve nişangâh vardı; model İHA yerine bunları öğrenebilirdi. Bunları görüntü onarma yöntemiyle sildik.

---

## Kaynaklar (slayt)

**Test videoları**
- Royalty Free Content, "Drone Flying Against Clear Blue Sky," YouTube — https://www.youtube.com/watch?v=-iASFN-Xj6c (CC BY; özgün kaynak Pexels 32368171) [K1-27]
- StoreWorldwide, "White Quadcopter Flyover: Drone Passes Right Over the Rooftop," YouTube — https://www.youtube.com/watch?v=urAZW6IM77c (Standart YouTube lisansı — yalnızca eğitim amaçlı) [K1-28]
- Free Stock Footage 4K, "Flying Birds 4K Video - Free HD Stock Footage - No Copyright - Bird Animals Sky," YouTube — https://www.youtube.com/watch?v=KLezgwLA_94 (CC BY) [K1-29]

**Veri setleri**
- Drone Detection Project, "Drone vs Bird Detection Dataset," Roboflow Universe, v3 — https://universe.roboflow.com/drone-detection-project/drone-vs-bird-detection [K1-24]
- antiuav-hab1g, "uav_tv Dataset," Roboflow Universe, v10 — https://universe.roboflow.com/antiuav-hab1g/uav_tv [K1-26]

**Literatür (slayt 2–4'te atıf yapılanlar; tam IEEE künyeleri `docs/rapor/04_sonuc_kaynakca.md`)**
- [K1-1] B. Taha and A. Shoufan, "Machine learning-based drone detection and classification: State-of-the-art in research," *IEEE Access*, vol. 7, pp. 138669–138682, 2019.
- [K1-8] G. Jocher and J. Qiu, *Ultralytics YOLO11*, 2024. https://github.com/ultralytics/ultralytics
- [K1-13] COCO Consortium, "COCO API — pycocotools/cocoeval.py" (küçük nesne: alan < 32²). https://github.com/cocodataset/cocoapi
- [K1-17] A. Coluccia *et al.*, "Drone vs. Bird detection: Deep learning algorithms and results from a grand challenge," *Sensors*, vol. 21, no. 8, Art. no. 2824, 2021.
- [K1-22] Y. Zhang *et al.*, "ByteTrack: Multi-object tracking by associating every detection box," in *ECCV 2022*, LNCS vol. 13682, pp. 1–21.
- [K1-25] S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, vol. 4, no. 9, Art. no. 100804, 2023.
- [K1-30] R. Geirhos *et al.*, "Shortcut learning in deep neural networks," *Nature Machine Intelligence*, vol. 2, no. 11, pp. 665–673, 2020.
- [K1-31] M. Bertalmio, A. L. Bertozzi, and G. Sapiro, "Navier-Stokes, fluid dynamics, and image and video inpainting," in *Proc. CVPR*, 2001, vol. 1, pp. I-355–I-362.
- [K1-33] G. Buchsbaum, "A spatial processor model for object colour perception," *Journal of the Franklin Institute*, vol. 310, no. 1, pp. 1–26, 1980.
