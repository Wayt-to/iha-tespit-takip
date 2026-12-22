# İHA Tespit ve Takip Sistemi

Videoda insansız hava araçlarını (İHA, drone) **YOLO11** ile tespit eden, **ByteTrack** ile kareler arasında takip eden ve sonucu canlı bir **Streamlit** arayüzünde gösteren sistem. Derin Öğrenme dersi dönem ödevi olarak geliştirilmiştir.

![İki drone'un takibi: kutu, kimlik (ID), güven skoru ve hareket oku](results/figures/takip_yeni_iki_drone_cimen_onunde_1.png)

**Neler yapıyor?**

- Video dosyası, yüklenen video ya da webcam üzerinde gerçek zamanlı drone tespiti (tek sınıf: `drone`)
- Her drone'a kalıcı bir kimlik (ID) verip iz çizgisiyle takip (ByteTrack veya BoT-SORT)
- Kalman filtresinin hız tahmininden hareket yönü ve hız (px/s) hesaplama, yarım saniye sonraki konumu gösteren ok
- Tarayıcıda oynayan, indirilebilir H.264 mp4 çıktısı
- Apple M4 dizüstünde YOLO11n ile yaklaşık **109 FPS** çıkarım hızı, test kümesinde **0,814 mAP50**

## İçindekiler

- [Sistem](#sistem)
- [Kurulum](#kurulum)
- [Kullanım](#kullanım)
- [Sonuçlar](#sonuçlar)
- [Kendi modelini eğitmek ve değerlendirmek](#kendi-modelini-eğitmek-ve-değerlendirmek)
- [Klasör yapısı](#klasör-yapısı)
- [Kaynaklar ve lisanslar](#kaynaklar-ve-lisanslar)
- [Ekip](#ekip)

## Sistem

```
Video / webcam ─► YOLO11n (drone veri setiyle ince ayar) ─► ByteTrack (ID + Kalman) ─► kutu + ID + hareket oku
                                                                                     ├► çıktı videosu (results/videos/)
                                                                                     └► Streamlit arayüzü
```

| Bileşen | Ayrıntı |
|---|---|
| Tespit | YOLO11n (2,6 M parametre), COCO ağırlıklarından 50 epoch ince ayar, 640 px |
| Veri | 12.322 görüntü, 8.627 drone kutusu; Drone vs Bird v3 + UAV_tv v10 alt kümesi, video bazında sızıntısız bölme |
| Takip | Ultralytics içindeki ByteTrack (varsayılan) veya BoT-SORT; güven eşiği takipçiye aktarılır, düşük skorlu kutular ikinci eşleştirmede kullanılır |
| Arayüz | Streamlit; arşiv videosu, dosya yükleme ve webcam; canlı telemetri ve hedef listesi |

![Streamlit arayüzü](results/figures/takip_arayuz.png)

*Arayüz: solda ayarlar (güven eşiği, takip algoritması, hareket vektörü, model), ortada canlı görüntü, sağda telemetri ve her iz için hız/yön tablosu.*

## Kurulum

Gereksinim: **Python 3.10+**. GPU şart değil; sırasıyla CUDA → Apple Silicon (MPS) → CPU otomatik seçilir.

```bash
git clone https://github.com/Wayt-to/iha-tespit-takip.git
cd iha-tespit-takip

# macOS / Linux: sanal ortam + paketler + klasörler
bash scripts/setup_env.sh
source venv/bin/activate

# Windows (PowerShell)
# scripts\setup_env.ps1
# venv\Scripts\activate
```

Elle kurmak istersen: `python -m venv venv`, ortamı etkinleştir, `pip install -r requirements.txt`.

### Model ağırlıkları

Eğitilmiş ağırlık dosyaları boyutları nedeniyle Git'te tutulmaz; [v1.0 sürümünden](https://github.com/Wayt-to/iha-tespit-takip/releases/tag/v1.0) indirilir:

```bash
curl -L -o models/weights/best.pt   https://github.com/Wayt-to/iha-tespit-takip/releases/download/v1.0/best.pt
curl -L -o models/weights/best_s.pt https://github.com/Wayt-to/iha-tespit-takip/releases/download/v1.0/best_s.pt
```

| Dosya | Model | Test mAP50 | Hız (M4, MPS) |
|---|---|---|---|
| `models/weights/best.pt` | YOLO11n (varsayılan) | 0,814 | ~109 FPS |
| `models/weights/best_s.pt` | YOLO11s | 0,820 | ~66 FPS |

`best.pt` bulunamazsa kod uyarı verip genel amaçlı `yolo11n.pt` (COCO) modeline düşer. Bu model drone'a özel eğitilmediği için sonuçları zayıf olur.

### Test videoları

Videolar repoda yok. Kendi `.mp4` dosyanı `data/videos/` klasörüne koyabilir ya da arayüzden yükleyebilirsin. Projede kullanılan YouTube kesitlerinin bağlantıları [aşağıdaki tabloda](#test-videoları-ve-görsellerin-kaynağı). İndirmek için:

```bash
yt-dlp -f "mp4[height<=720]" -o data/videos/ornek.mp4 "<YouTube bağlantısı>"
```

## Kullanım

### 1. Web arayüzü

```bash
streamlit run app.py --server.maxUploadSize 500
```

Tarayıcıda **http://localhost:8501** açılır.

1. **Sensör kaynağı** olarak *Arşiv* (`data/videos/` içindeki videolar), *Dosya yükle* veya *Canlı kamera* seç.
2. Video seçildiği anda işleme başlar; kutular, kimlikler, iz çizgileri ve hareket okları canlı çizilir.
3. Sol panelden güven eşiğini, takip algoritmasını (ByteTrack / BoT-SORT), hareket vektörünü ve ağırlık dosyasını değiştirebilirsin. Ayar değişince video baştan işlenir.
4. İşlenmiş videoyu **Kaydı indir** düğmesiyle indir.

### 2. Komut satırı

```bash
# Video dosyası (çıktı: results/videos/<video>_bytetrack.mp4)
python scripts/track.py --source data/videos/ornek.mp4

# Webcam
python scripts/track.py --source 0

# Seçenekli
python scripts/track.py --source data/videos/ornek.mp4 --weights models/weights/best_s.pt \
    --conf 0.35 --tracker botsort.yaml --vektor-yok
```

| Seçenek | Varsayılan | Açıklama |
|---|---|---|
| `--source` | | video yolu ya da webcam numarası (`0`) |
| `--weights` | `models/weights/best.pt` | ağırlık dosyası |
| `--conf` | `0.25` | güven eşiği (takipçiye aktarılır) |
| `--tracker` | `bytetrack.yaml` | `bytetrack.yaml` veya `botsort.yaml` |
| `--vektor-yok` | kapalı | hareket okunu çizme |

### 3. Python'dan

```python
import sys
sys.path.insert(0, "scripts")
from track import run_tracking, son_istatistik

cikti = run_tracking("data/videos/ornek.mp4", weights="models/weights/best.pt",
                     conf=0.25, tracker="bytetrack.yaml")
print(cikti)             # results/videos/ornek_bytetrack.mp4
print(son_istatistik())  # {"benzersiz_id": ..., "fps": ..., "kare": ...}
```

### Hareket vektörü

Her iz için ByteTrack'in Kalman filtresindeki hız bileşenlerinden yön ve piksel/saniye cinsinden hız hesaplanır. Ok, drone'un yarım saniye sonra bulunacağı tahmini konumu gösterir. Bu, drone'un burnunun baktığı yön değil, **hareket** yönüdür.

![Hareket vektörü örnekleri](results/figures/takip_vektor_ornek.png)

## Sonuçlar

### Tespit (ayrı tutulan test kümesi: 1.417 görüntü, 893 kutu)

| Model | mAP50 | mAP50-95 | Precision | Recall | FPS |
|---|---|---|---|---|---|
| YOLO11n | 0,814 | 0,507 | 0,888 | 0,730 | 109,3 |
| YOLO11s | 0,820 | 0,521 | 0,882 | 0,746 | 66,0 |

FPS: Apple M4, PyTorch MPS, yalnızca model çıkarımı, 640 px. Ham değerler `results/metrics/metrics.csv` dosyasında.

![YOLO11n ve YOLO11s karşılaştırması](results/figures/model_n_s_karsilastirma.png)

YOLO11s yalnızca küçük bir doğruluk farkı sağlarken YOLO11n yaklaşık 1,7 kat daha hızlı. Bu nedenle sistemde varsayılan model YOLO11n.

**Öne çıkan bulgular**

- **Başarımı kaynak belirliyor.** mAP50, çeşitli sahneler içeren Drone vs Bird alt kümesinde 0,739, UAV_tv'de 0,895 (`results/metrics/kaynak_metrikleri.csv`).
- **Kaçırmaların çoğu düşük güvenli.** `conf = 0,25` eşiğinde kaçırılan 215 kutunun 134'ünde model doğru yerde bir kutu buluyor ama güveni eşiğin altında kalıyor. ByteTrack bu kutuları ikinci eşleştirmede kullandığı için takipte işe yarıyor.
- **Kısayol öğrenmesi bulgusu yok.** UAV_tv'deki ekran yazıları inpainting ile silinmişti; yanlış alarmların yalnızca %2,6'sı bu bölgelere düşüyor (bölgelerin alanı %9).
- **Kuşlar ortak zayıflık.** Yalnızca kuş içeren videolarda karelerin büyük kısmında en az bir kuş drone sanılıyor.

| Kaçırılan drone'lar (turuncu) | Yanlış pozitifler (kırmızı) |
|---|---|
| ![Kaçırılan örnekler](results/figures/model_hata_fn.jpg) | ![Yanlış pozitif örnekleri](results/figures/model_hata_fp.jpg) |

### Takip (11 YouTube test videosu, etiketsiz)

| | ByteTrack | BoT-SORT |
|---|---|---|
| FPS (tespit + takip) | **63,8** | 57,0 |
| Benzersiz ID, drone videoları | 72 | **67** |
| Benzersiz ID, kuş videoları (düşük iyi) | **61** | 81 |

BoT-SORT drone videolarında biraz daha az kimlik kopması yapıyor, ama daha yavaş ve kuşlarda çok daha fazla sahte iz açıyor. Bu yüzden varsayılan takipçi ByteTrack.

### Hazır bir modelle karşılaştırma

Hugging Face'teki hazır bir YOLO11n drone modeli ([SkyGuardAI/drone-detection-yolov11](https://huggingface.co/SkyGuardAI/drone-detection-yolov11)) ile yapılan karşılaştırma iki farklı sonuç verdi:

- YouTube test videolarında hazır model drone'ları daha sık buluyor: drone olan karelerin %78,5'inde, bizim modelimizde %62,6.
- Etiketli test kümesinde ise belirgin şekilde geride: mAP50 0,600'e karşı 0,814.

Yani modelimiz kendi veri dağılımına iyi uyum sağlıyor, ama yerden çekilmiş farklı sahnelere daha zayıf genelleniyor. Ayrıntılar `docs/rapor/03_sonuclar.md` §8.2'de.

![Aynı karede üç model](results/figures/takip_model_ornek_kucuk_drone.png)

## Kendi modelini eğitmek ve değerlendirmek

- **Eğitim:** `notebooks/02_egitim_colab.ipynb` (Google Colab, T4 GPU, model başına ~2 saat). Notebook, veri setini `/content/datasets/drone` altına kopyalar, YOLO11n veya YOLO11s'i eğitir ve test kümesinde doğrular.
- **Veri seti:** Ultralytics YOLO formatında, tek sınıf `drone`; `data/data.yaml` dosyası `../datasets/drone` yolunu kullanır (`train/`, `valid/`, `test/` altında `images/` ve `labels/`).
- **Değerlendirme:**

  ```bash
  python scripts/evaluate.py                     # üç modeli test kümesinde değerlendirir
  python scripts/evaluate.py --weights models/weights/best.pt
  ```

  Çıktılar: `results/metrics/` altında metrics, kaynak, boyut, kısayol testi ve hata türleri CSV'leri; `results/figures/model_hata_*.jpg`.
- **Tracker ve model karşılaştırması:**

  ```bash
  python scripts/track.py --karsilastir          # ByteTrack vs BoT-SORT
  python scripts/track.py --model-karsilastir    # modelleri aynı videolarda karşılaştırır
  ```

## Klasör yapısı

```
app.py                  Streamlit arayüzü
scripts/track.py        tespit + takip hattı (run_tracking, CLI, karşılaştırmalar)
scripts/evaluate.py     test kümesi değerlendirmesi
scripts/setup_env.*     ortam kurulumu (macOS/Linux, Windows)
notebooks/              eğitim (Colab) notebook'u
data/videos/            test videoları (Git dışı)
models/weights/         best.pt, best_s.pt (Git dışı, Releases'ten)
results/metrics/        metrik CSV'leri
results/figures/        rapor ve README görselleri
results/videos/         işlenmiş çıktı videoları (Git dışı)
docs/rapor/             proje raporu (Markdown)
docs/sunum/             sunum metinleri ve demo senaryosu
```

## Kaynaklar ve lisanslar

- **YOLO11:** G. Jocher and J. Qiu, *Ultralytics YOLO11*, 2024, https://github.com/ultralytics/ultralytics (AGPL-3.0)
- **ByteTrack:** Y. Zhang *et al.*, "ByteTrack: Multi-object tracking by associating every detection box," *ECCV 2022*
- **BoT-SORT:** N. Aharon, R. Orfaig, and B.-Z. Bobrovsky, arXiv:2206.14651, 2022
- **Veri setleri (CC BY 4.0):** [Drone vs Bird Detection v3](https://universe.roboflow.com/drone-detection-project/drone-vs-bird-detection), [uav_tv v10](https://universe.roboflow.com/antiuav-hab1g/uav_tv) (Roboflow Universe)

Tam kaynakça: `docs/rapor/04_sonuc_kaynakca.md`. Ultralytics kütüphanesi AGPL-3.0 lisanslıdır.

### Test videoları ve görsellerin kaynağı

Test videoları eğitimde kullanılmadı; yalnızca takip ve demo için YouTube'dan 30 saniyelik kesitler alındı. Videolar repoda yok. `results/figures/takip_*` görselleri bu videolardan alınmış, sistemin çıktısını gösteren tekil karelerdir ve **yalnızca eğitim amaçlı, atıfla** kullanılmıştır. Hak sahibiyseniz ve kaldırılmasını istiyorsanız bir Issue açmanız yeterli.

| Video (repo içi ad) | Kaynak | Lisans |
|---|---|---|
| `kolay_tek_drone_acik_gokyuzu` | [YouTube -iASFN-Xj6c](https://www.youtube.com/watch?v=-iASFN-Xj6c) | CC BY |
| `negatif_kus_surusu` | [YouTube KLezgwLA_94](https://www.youtube.com/watch?v=KLezgwLA_94) | CC BY |
| `zor_kucuk_drone_cati_arkasi` | [YouTube urAZW6IM77c](https://www.youtube.com/watch?v=urAZW6IM77c) | Standart YouTube lisansı |
| `ek_iki_drone_bulutlu` | [YouTube oZjSGuwNfj8](https://www.youtube.com/watch?v=oZjSGuwNfj8) | Standart YouTube lisansı |
| `ek_kus_ikili_negatif` | [YouTube wZVbPe5HVvg](https://www.youtube.com/watch?v=wZVbPe5HVvg) | Standart YouTube lisansı |
| `ek_kucuk_drone_uzak` | [YouTube 2gGMJJTsRO0](https://www.youtube.com/watch?v=2gGMJJTsRO0) | Standart YouTube lisansı |
| `yeni_tek_drone_4k_uzak_yakin` | [YouTube W0Zvscn5cY4](https://www.youtube.com/watch?v=W0Zvscn5cY4) | Standart YouTube lisansı |
| `yeni_iki_drone_cimen_onunde` | [YouTube Eu5Fh1Xgpd0](https://www.youtube.com/watch?v=Eu5Fh1Xgpd0) | Standart YouTube lisansı |
| `yeni_suru_kucuk_dronelar` | [YouTube 1Y-3kiM6S_w](https://www.youtube.com/watch?v=1Y-3kiM6S_w) | Standart YouTube lisansı |
| `yeni_cok_kucuk_drone_cimen` | [YouTube UWI7QV980tU](https://www.youtube.com/watch?v=UWI7QV980tU) | Standart YouTube lisansı |
| `yeni_tarla_ev_yanlis_pozitif` | [YouTube 5RPgChF6CVg](https://www.youtube.com/watch?v=5RPgChF6CVg) | Standart YouTube lisansı |

## Ekip

| Ad Soyad | Öğrenci No | Rol |
|---|---|---|
| Mehmet Ayberk Güneş | 152120211053 | Veri: veri seti, veri analizi, literatür |
| Enes Buğra Damar | 152120221068 | Model: YOLO11 eğitimi ve değerlendirme |
| Vahit Furkan Bozdemir | 152120231179 | Takip ve arayüz: ByteTrack, Streamlit |

---

<sub>Geliştirme süreci: proje 3 kişilik bir ekip tarafından (veri, model, takip ve arayüz) ayrı branch'lerde geliştirildi. Ekip içi çalışma düzeni `AGENTS.md`, `ROADMAP.md` ve `GOREV_DAGILIMI.md` dosyalarında.</sub>
