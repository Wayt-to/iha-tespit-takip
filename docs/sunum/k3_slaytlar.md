# Sunum — Slayt 8–11 (Kişi 3: Takip & Arayüz)

> **SORUMLU: Kişi 3** · İçerik kaynağı: `docs/rapor/03_sonuclar.md` Bölüm 6–8, `scripts/track.py`, `app.py`.
> Her slayt: başlık · 3–5 madde · önerilen görsel · konuşmacı notu (~45–60 sn).
> Sayılar `best.pt` (YOLO11n), `best_s.pt` (YOLO11s) ve `data/videos/` içindeki test videolarıyla ölçülmüştür; kaynakları rapor Bölüm 5 ve 8'dir.

---

## Slayt 8 — Takip Yöntemi: ByteTrack

**Başlık:** Tespitten takibe: ByteTrack ile kimlik atama

- **Takip-tespit yaklaşımı:** YOLO11n her karede kutuları bulur, ByteTrack bu kutuları kareler arasında bağlayıp her İHA'ya sabit bir **ID** verir.
- **Kalman filtresi:** Her izin bir sonraki karedeki konumu sabit hız varsayımıyla tahmin edilir (durum: merkez, en-boy oranı, yükseklik + hızları).
- **İki aşamalı eşleştirme:** (1) yüksek skorlu kutular ↔ tüm izler (IoU + skor), (2) eşleşmeyen izler ↔ **düşük skorlu** kutular (yalnız IoU). Bulanık ya da uzak bir İHA'nın düşük skorlu kutusu atılmaz, izi sürdürür.
- **İz yaşam döngüsü:** Kaybolan iz `track_buffer = 30` kare (30 FPS'de ≈1 sn) saklanır; geri gelirse **aynı ID** ile devam eder.
- **Bizim düzeltmemiz:** Dedektör 0,1 eşiğiyle çalışır, kullanıcının `conf` değeri `track_high_thresh` olur; aksi halde ikinci aşama hiç çalışmaz.

**Önerilen görsel:** Rapordaki Şekil 6.1 (Mermaid akış şeması, `03_sonuclar.md` §6.3) sadeleştirilmiş hali: *Tespitler → skor ayrımı (yüksek / düşük) → 1. eşleştirme → 2. eşleştirme → güncelle / kayıp / yeni ID*. İsteğe bağlı küçük tablo: `track_high_thresh 0,25 · track_low_thresh 0,1 · new_track_thresh 0,25 · track_buffer 30 · match_thresh 0,8` (Ultralytics 8.4.226 varsayılanları).

**Konuşmacı notu:**
> Modelimiz her karede İHA'yı bulur ama hangi kutunun hangi İHA olduğunu bilmez. Bu işi ByteTrack yapıyor; Zhang ve arkadaşlarının ECCV 2022 makalesindeki yöntem, Ultralytics içinde hazır. Klasik yöntemler düşük skorlu kutuları atar; ByteTrack ise onları ikinci bir eşleştirmede kullanır. Bu bizim için önemli, çünkü uzaktaki küçük ya da hızlı dönüş yapan bir İHA'nın skoru birkaç kare boyunca düşebiliyor. Kalman filtresi izin bir sonraki konumunu tahmin ediyor, eşleştirme IoU ile yapılıyor. İz kaybolursa yaklaşık bir saniye bekletiliyor, İHA geri gelirse aynı numarayla devam ediyor. Bir de küçük bir hata bulup düzelttik: güven eşiğini doğrudan modele verince ikinci aşama boşa çıkıyordu; şimdi eşik takipçiye aktarılıyor.

---

## Slayt 9 — Hareket Vektörü: Yön ve Hız

**Başlık:** Kalman hızından hareket vektörü

- **Ek model yok:** Takipçinin Kalman durumundaki merkez hızı \((\dot{x}, \dot{y})\) (px/kare) okunur, kaynak FPS ile çarpılarak **px/sn**'ye çevrilir.
- **Yumuşatma ve çizim:** Üstel ortalama (α = 0,5); ok ucu = İHA'nın **0,5 sn sonraki** tahmini konumu, yanında hız ve açı etiketi. 15 px/sn altında ok yerine "sabit" noktası.
- **Arayüzde:** Hedef listesinde her iz için hız (px/s), açı (°) ve 8 yönlü rota (görüntü düzleminde yukarı = KUZEY).
- **Sınırlamalar:** Burun yönünü değil **hareket yönünü** gösterir; hız görüntü düzleminde px/sn'dir, m/sn değil; kamera hareket ediyorsa ok kamera hareketini de içerir; yeni izde hız sıfırdan başlar, ilk karelerde ok kısa kalır.

**Önerilen görsel:** `results/figures/takip_vektor_ornek.png` (dosya mevcut, 1543×432 px).
Görselin altına mutlaka şu not yazılmalı: *"Deneme görseli: ekibin modeliyle değil, Hugging Face topluluk modeli SkyGuardAI/drone-detection-yolov11 ile, internetten alınmış deneme videolarında üretildi. Yalnızca yöntemi gösterir; sayılar sonuç değildir."*

**Konuşmacı notu:**
> Kalman filtresi konumla birlikte hızı da tahmin ediyor. Biz bu hızı okuyup her İHA'nın üzerine bir ok çiziyoruz. Okun ucu, İHA bu hızla devam ederse yarım saniye sonra nerede olacağını gösteriyor. Ek bir ağ ya da optik akış yok, maliyeti neredeyse sıfır. Sınırlarını da söylemek gerekiyor. Ok, İHA'nın burnunun baktığı yönü değil, nereye kaydığını gösteriyor. Hız piksel cinsinden, gerçek metre/saniye değil. Kamera da hareket ediyorsa ok onu da içeriyor. Bu görsel deneme modeliyle üretildi, üzerindeki sayıları sonuç olarak sunmuyoruz.

---

## Slayt 10 — Sistem Mimarisi ve Arayüz

**Başlık:** Uçtan uca sistem: videodan canlı takibe

- **Boru hattı:** Video / webcam → YOLO11n (`best.pt`; yoksa uyarıyla `yolo11n.pt`) → ByteTrack ya da BoT-SORT → kutu + ID + iz çizgisi + hareket oku → H.264 `.mp4` çıktısı.
- **Tek modül:** Takip mantığı `scripts/track.py` içinde (`run_tracking`, canlı akış için `takip_akisi` üreteci); arayüz bu modülü içe aktarıp çağırır. Komut satırından da çalışır.
- **Streamlit "yer kontrol istasyonu" arayüzü:** Kaynak seçimi (ARŞİV / DOSYA YÜKLE / CANLI KAMERA); yan panelde güven eşiği, algoritma, hareket vektörü, otomatik döngü ve model seçimi; sağda telemetri ve hedef listesi.
- **Canlı işleme:** Video seçilince "başlat" düğmesine gerek kalmadan işleme başlar. İşleme arka plan iş parçacığında yapılır (üretici–tüketici kuyruğu); video kendi hızında oynar, ekran en fazla 30 FPS güncellenir. Kayda tüm kareler yazılır.
- **Webcam:** "GÖREVİ BAŞLAT / DURDUR" ile canlı tespit ve takip yapılır, durdurulunca kayıt korunur ve indirilebilir.

**Önerilen görsel:**
1. Sadeleştirilmiş mimari şeması (aşağıdaki Mermaid ya da rapordaki Şekil 7.1'in kısaltılmışı).
2. `results/figures/takip_arayuz.png`: arayüz ekran görüntüsü (`best.pt` seçili, iki hedef, hareket okları ve hedef listesi dolu; rapor Şekil 7.2).

```mermaid
flowchart LR
    V["Video / webcam"] --> Y["YOLO11n<br/>(best.pt)"]
    Y --> T["ByteTrack<br/>(Kalman + 2 aşamalı eşleştirme)"]
    T --> C["Çizim: kutu, ID,<br/>iz, hareket oku"]
    C --> O["H.264 .mp4<br/>results/videos/"]
    C --> A["Streamlit arayüzü<br/>canlı gösterim + tablo"]
```

**Konuşmacı notu:**
> Sistem tek bir boru hattı. Video ya da kamera görüntüsü önce modelimize, sonra takipçiye giriyor. Her karede kutu, kimlik, son 30 karenin iz çizgisi ve hareket oku çiziliyor, sonuç tarayıcıda oynayan bir mp4 olarak kaydediliyor. Bütün takip kodu tek bir dosyada; arayüz sadece onu çağırıyor. Arayüzü bir yer kontrol istasyonu gibi tasarladık. Video seçtiğiniz anda işleme başlıyor ve gerçek zamanlı akıyor. Bunu sağlamak için işleme arka planda ayrı bir iş parçacığında yapılıyor, ekran sadece zamanı gelen kareyi gösteriyor. Ekranda kare atlansa bile kayda bütün kareler yazılıyor. Birazdan canlı göstereceğim.

---

## Slayt 11 — Takip Sonuçları ve Başarısız Örnekler

**Başlık:** Takip sonuçları: neyi iyi yapıyor, nerede zorlanıyor

- **Test videoları:** 11 video (9 drone'lu, 2 yalnız kuş), ≈5,6 dk, 720p; etiket yok, vekil metrikler (rapor §8).
- **Model karşılaştırması (drone'lu videolarda tespitli kare oranı):** hazır HF YOLO11n **%78,5**, ekip YOLO11n %62,6, ekip YOLO11s %62,3. Hazır model özellikle küçük/uzak drone'larda belirgin şekilde daha iyi. Kuş videolarında üçü de %87–95 yanlış alarm veriyor.
- **Ama etiketli test kümesinde tersi:** mAP50 hazır model 0,60, ekip YOLO11n 0,81, YOLO11s 0,82. Hazır model bizim veri dağılımımızda zayıf, YouTube videolarında güçlü; hangisi "daha iyi" kullanım senaryosuna bağlı.
- **ByteTrack ve BoT-SORT (ekip YOLO11n):** drone'lu videolarda parçalanma 22'ye karşı 18, kuş sürüsünde kısa iz 26'ya karşı 57; FPS 63,8'e karşı 57,0. `track_buffer` 30→60 neredeyse fark yaratmıyor. Varsayılan: ByteTrack.
- **İşleme hızı (Apple M4, MPS):** tespit + takip ≈64 FPS (ByteTrack); yalnız model çıkarımı YOLO11n 109, YOLO11s 66 FPS.
- **Gözlenen hata türleri** (ekip modeliyle, rapor §8.4):
  - Kuşlar (ve YOLO11s'te ev çatısı) drone sanılıyor (yanlış pozitif). Olası çözüm: veri setine zor negatifler, kuş sınıfı, kısa izleri bastırma.
  - Küçük ya da uzak drone kaçırılıyor. Olası çözüm: daha büyük `imgsz` ya da SAHI (dilimli çıkarım).
  - Tespit kesilince ya da kadrajdan çıkıp girişte ID değişiyor. Olası çözüm: daha kararlı tespit, Re-ID.

**Görseller** (ekip modeliyle, test videolarından):
- `results/figures/takip_model_karsilastirma.png`: üç modelin video başına tespitli kare oranı.
- `results/figures/takip_hata_yanlis_pozitif.png`: kuş ve ev çatısı drone sanılıyor.
- `results/figures/takip_hata_kacirma.png`: küçük drone sürüsü ve çimen üzerindeki küçük drone'lar kaçırılıyor.
- `results/figures/takip_hata_id_degisimi.png`: aynı drone'un ID 22 → ID 23 olması.
- (İsteğe bağlı) `results/figures/takip_model_ornek_suru.png`: aynı karede üç model.

**Konuşmacı notu:**
> 11 test videosunda çalıştırdık. Etiketimiz olmadığı için sonuçları "en az bir tespit olan kare oranı" gibi vekil metriklerle veriyoruz. İlginç bir bulgu: geliştirme sırasında deneme için kullandığımız internetteki hazır model, drone'lu videolarda bizim iki modelimizden de daha sık ve daha yüksek güvenle tespit yapıyor (%78,5'e karşı %62). Fark küçük ve uzak drone'larda büyüyor. Ama aynı modeli kendi etiketli test kümemizde ölçtüğümüzde tablo tersine dönüyor: mAP50 0,60'a karşı bizim modelimizde 0,81. Yani bizim model kendi veri dağılımımıza iyi uymuş ama YouTube'daki yer seviyesi sahnelere daha zayıf genelleniyor; hazır model ise muhtemelen bu tür görüntülerle eğitilmiş. Bu yüzden "genel olarak daha iyi" değil, "bu videolarda daha iyi" diyoruz. Bizim için çıkarımı: daha uzun eğitim, daha büyük giriş boyutu ve yer seviyesinden çekilmiş drone görüntüleri. Takipçilerde ByteTrack saniyede yaklaşık 64 kare işliyor; BoT-SORT biraz daha az kimlik kopması yapıyor ama daha yavaş ve kuşlarda çok daha fazla iz açıyor.
> Başarısız örnekleri özellikle göstermek istiyoruz. Üç tip hata gördük. Birincisi kuşların drone sanılması: modelin gökyüzündeki küçük, koyu her nesneye drone deme eğilimi var. Çözüm, eğitime kuş ve uçak içeren negatif örnekler eklemek. İkincisi çok küçük ve uzak drone'ların kaçırılması: 640 piksele küçültülünce drone birkaç piksele iniyor. Daha büyük giriş boyutu ya da görüntüyü dilimleyerek tarama bunu iyileştirebilir. Üçüncüsü sahne kesmesinde ya da drone kadrajdan çıkıp girdiğinde kimliğin değişmesi. ByteTrack yalnız konuma baktığı için uzun kayıplarda İHA'yı tanıyamıyor; görünüm bilgisi kullanan Re-ID ya da kamera hareketini telafi eden BoT-SORT burada yardımcı olabilir.
