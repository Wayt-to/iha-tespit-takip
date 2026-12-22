# Canlı Demo Senaryosu (Kişi 3) · 2–3 dakika

> **SORUMLU: Kişi 3** · Slayt 10'dan sonra yapılır, ardından Slayt 11'e geçilir.
> Arayüz etiketleri `app.py`'deki gerçek adlarla yazılmıştır (ARŞİV, GÖREV PARAMETRELERİ vb.).
> Videolar `data/videos/` içindedir (Git'e girmez; kaynaklar `data/videos/KAYNAKLAR.txt`). Adım 5'teki oranlar `best.pt` ile ölçülmüştür (her ikinci kare).

## 0. Sunumdan önce hazırlık (sunumdan ~15 dk önce)

| Kontrol | Komut / işlem |
|---|---|
| Ortam | `source venv/bin/activate` (repo kökünde) |
| Model | `models/weights/best.pt` var mı? `ls models/weights/` |
| Videolar | `data/videos/` içinde demo videoları var mı? `ls data/videos/` |
| Uygulamayı başlat | `streamlit run app.py --server.maxUploadSize 500` → tarayıcıda http://localhost:8501 |
| Isınma | Demo videosunu **bir kez** aç ve sonuna kadar oynat (model belleğe yüklenir, ilk açılış gecikmesi sunumda yaşanmaz). Sonra başka bir videoya geç. |
| Kamera izni | ARŞİV yerine CANLI KAMERA seç, bir kez GÖREVİ BAŞLAT / DURDUR yap (macOS kamera izni sunumdan önce verilmiş olsun). |
| Yedek | Yedek ekran kaydı (bkz. §3) masaüstünde, oynatıcıda açık ve duraklatılmış. |
| Ekran | Tarayıcı tam ekran, yakınlaştırma %110–125 (arka sıralardan okunsun); bildirimler kapalı. |

**Demo videoları:**
- **Video A (kolay):** `kolay_tek_drone_acik_gokyuzu.mp4` (Kişi 1): tek drone, açık gökyüzü. `best.pt` her karede buluyor; kutu, ID ve hareket oku net görünüyor.
- **Video B (zor):** `zor_kucuk_drone_cati_arkasi.mp4` (Kişi 1): çatı arkasında küçük, uzak drone. Eşiğin etkisi burada en iyi görülüyor.
- **Video C (isteğe bağlı, yanlış alarm):** `negatif_kus_surusu.mp4`: yalnızca kuş sürüsü; eşik yükseltilince yanlış alarmların azaldığını göstermek için.
- Resmi videolar ve `best.pt` gelmezse: deneme videoları ve deneme modeli kullanılabilir, ancak bunun **söylenmesi zorunludur** (arayüzün üst çubuğunda zaten "DENEME" etiketi görünür). Deneme modelinin sonuçları ekibin sonucu olarak sunulmaz.

## 1. Akış (adım adım)

Toplam hedef: **~2,5 dk**. Süreler yaklaşıktır.

| # | Süre | Ne yapılır (tıklama) | Ne söylenir |
|---|---|---|---|
| 1 | 0:00–0:15 | Arayüz açık. Ekranı kısaca göster: solda **GÖREV PARAMETRELERİ** paneli, üstte durum çubuğu (MODEL · EĞİTİLMİŞ, CİHAZ, EŞİK), sağda **TELEMETRİ** ve **HEDEF LİSTESİ**. | "Arayüzümüz bir yer kontrol istasyonu gibi tasarlandı. Üst çubukta ekibin eğittiği modelin yüklü olduğunu görüyorsunuz. Solda ayarlar, sağda canlı telemetri ve hedef listesi var." |
| 2 | 0:15–0:45 | **Sensör kaynağı → ARŞİV**, **Arşiv kaydı** listesinden **Video A**'yı seç. Ayrıca bir düğmeye basmaya gerek yok; işleme hemen başlar. | "Videoyu seçtiğim anda işleme başlıyor. Gördüğünüz görüntü önceden hazırlanmış bir kayıt değil, şu anda bu bilgisayarda işleniyor. Her İHA'nın kutusu, kimlik numarası ve güven skoru var. Arkasındaki çizgi son 30 karedeki izi gösteriyor. Sağda benzersiz İHA sayısı ve işleme hızı canlı güncelleniyor." |
| 3 | 0:45–1:05 | Bir İHA'nın üzerindeki oku göster. Sağdaki **HEDEF LİSTESİ**'nde aynı izin satırını göster (İZ, HIZ px/s, YÖN, ROTA). | "Bu ok Kalman filtresinin hız tahmininden geliyor. Ucu, İHA'nın yarım saniye sonra nerede olacağını gösteriyor. Tabloda aynı izin piksel/saniye hızı ve yönü var. Hatırlatayım, bu hareket yönü; burnun baktığı yön değil." |
| 4 | 1:05–1:20 | Sol panelde **Hareket vektörü** anahtarını **kapat**, birkaç saniye bekle, tekrar **aç**. | "Vektörü kapatınca sadece kutu ve iz kalıyor. Ayar değişince video yeni ayarla baştan işleniyor." |
| 5 | 1:20–1:50 | **Video B**'ye geç. **Güven eşiği (conf)** kaydırıcısını 0,25'ten **0,50**'ye çek; sonra **0,15**'e indir. | "Bu videoda drone çok küçük. Eşik 0,25'teyken karelerin yaklaşık %43'ünde buluyoruz; 0,50'ye çıkarınca bu oran %24'e düşüyor, yani uzaktaki İHA'yı kaçırmaya başlıyoruz. 0,15'e indirince %50'ye çıkıyor. Bedeli yanlış alarm: sadece kuş olan bir videoda eşik 0,25'te karelerin %84'ünde bir kuşu drone sanıyoruz, 0,50'de bu %38'e iniyor. Bu eşik takipçiye de aktarılıyor; eşiğin altındaki kutular sadece var olan bir izi sürdürmek için kullanılıyor." (Süre varsa eşik 0,50'deyken **Video C**'ye geçip kuşlardaki farkı göster.) |
| 6 | 1:50–2:20 | **Sensör kaynağı → CANLI KAMERA**, **Kamera no** = 0, **▶ GÖREVİ BAŞLAT**. Kameraya telefonda açık bir drone videosu ya da fotoğrafı tut. ~10 sn sonra **⏹ GÖREVİ DURDUR**. | "Sistem webcam ile de çalışıyor. Salonda drone uçuramadığımız için telefondaki bir drone görüntüsünü gösteriyorum. Durdurduğumda kayıt korunuyor ve indirilebiliyor." |
| 7 | 2:20–2:30 | (İsteğe bağlı) **⬇ KAYDI İNDİR** düğmesini göster. Slayt 11'e dön. | "Çıktı tarayıcıda oynayan bir mp4. Şimdi sonuçlara ve sistemin zorlandığı örneklere bakalım." |

**Süre sıkışırsa:** Adım 4 ve 6 atlanır. 2 → 3 → 5 → 7 sırası yaklaşık 1,5 dk sürer.

## 2. Bilinen tuzaklar

- **Otomatik döngü açık** (varsayılan): Video bitince baştan işlenir, demo boyunca görüntü durmaz. Sonuç ekranını (kayıt, indir düğmesi) göstermek istersen önce bu anahtarı kapat.
- **Ayar değişikliği** (eşik, algoritma, vektör, model) sayfayı yeniden çalıştırır ve video baştan işlenir. Bu beklenen davranış; "baştan başladı" diye panik yapma.
- **İlk açılış** birkaç saniye "MODEL YÜKLENİYOR" gösterebilir. Isınma adımı bunu önler.
- **Webcam'de** drone dışı nesneler (ör. el, telefon kenarı) tespit edilebilir. Bu, Slayt 11'deki yanlış pozitif tartışmasına bağlanabilir.
- Üst çubukta **"DENEME"** ya da **"COCO"** yazıyorsa yanlış model seçili demektir. **Ağırlık dosyası** listesinden `best.pt`'yi seç.

## 3. B planı: canlı demo çökerse

**Yedek kayıt (insan hazırlar, sunumdan önce):**
1. `best.pt` ve resmi videolarla, yukarıdaki 2 → 3 → 4 → 5 adımlarını izleyen **60–90 sn**'lik bir ekran kaydı al (macOS: `Cmd+Shift+5` → "Tüm ekranı kaydet"; ses gerekmez, anlatım canlı yapılır).
2. Dosya adı: `k3_demo_yedek.mp4`. **Git'e girmez** (`*.mp4`); Drive'daki ekip klasörüne ve sunum bilgisayarının masaüstüne konur. Ayrıca USB bellekte bir kopya bulunur.
3. Kayıtta üst çubukta "MODEL · BEST · EĞİTİLMİŞ" görünmeli. Deneme modeliyle çekildiyse sunumda bunu söyle.
4. Ek yedek: `results/videos/` altındaki işlenmiş çıktı videoları (ör. `<video>_bytetrack.mp4`) da doğrudan oynatılabilir.

**Ne zaman B planına geçilir:**
- Uygulama 15 sn içinde açılmazsa, hata mesajı verirse ya da görüntü donarsa **beklemeden** geç. Hata ayıklamaya çalışma.
- Kamera izni ya da kamera hatası olursa sadece Adım 6 atlanır; demonun geri kalanı canlı devam eder.

**B planında söylenecek:**
> "Canlı demoda bir sorun çıktı; aynı akışı önceden aldığımız kayıttan gösteriyorum. Bu kayıt aynı arayüzle ve aynı modelle çekildi."

Ardından kayıt oynatılırken Adım 2–5'teki cümleler aynen söylenir.
