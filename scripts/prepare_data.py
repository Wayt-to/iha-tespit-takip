r"""SAHİBİ: Kişi 1 (Veri)

Roboflow'dan indirilen (YOLOv8 formatı) drone veri setini kontrol eder ve özet basar.

Ne yapar:
- train / val (valid) / test için görüntü, etiket dosyası, kutu sayısı tablosu
- Etiketsiz görüntüler, boş etiket dosyaları (= arka plan / sert negatif adayları)
- Bozuk etiket satırları, 0-1 dışı koordinatlar, görüntüsü olmayan etiket dosyaları,
  açılamayan görüntüler
- Sınıf id dağılımı ve kutu boyutu özeti (ortalama oran, küçük nesne yüzdesi)
- --tek-sinif: tüm sınıf id'lerini 0 yapar (dosyaları YERİNDE değiştirir).
  Güvenlik için tek başına sadece ne değişeceğini gösterir; gerçekten yazmak için
  --onayla bayrağı da verilmelidir.

- --birlestir: bir ya da daha fazla ham kaynak seti (kaynaklara HİÇ yazmadan) tek sınıflı
  (0: drone) yeni bir sete kopyalar:
    * Her kaynağın data.yaml'ındaki sınıf adlarından drone'a karşılık gelenler 0 olur
      (DRONE_SINIF_ADLARI + --drone-sinif); diğer sınıfların kutuları silinir, görüntü kalır
      (boş etiket = arka plan). Eşleşme yoksa ya da belirsizse hata verip durur.
    * Video kareleri (--video-desen, varsayılan VARSAYILAN_VIDEO_DESENLERI) VİDEO BAZINDA
      yeniden bölünür (her video tek bir split'e; sızıntı önlenir). Bölme katmanlıdır: her
      (kaynak, desen etiketi) katmanı kendi içinde --oran'a göre bölünür. Gruplanamayan
      görüntüler kaynaktaki orijinal split'lerinde kalır, --gruplanamayan ile tek bir split'e
      gider ya da 'at' ile hiç alınmaz.
    * Desen biçimi [ONEK=]REGEX[->SABIT_AD][@UST][#ETIKET]: '@UST' grup (video/sekans) başına
      en fazla UST kare alır (doğal ad sırasına göre eşit aralıklı, deterministik seçim);
      '#ETIKET' o desenin karelerini etiketler (raporda kaynak içi ve split başına oranı yazılır).
    * Split'ler arası kopyalar (16x16 ortalama hash, Hamming mesafesi <= --kopya-esik,
      varsayılan 0) bulunur; train > val > test önceliğiyle yalnızca biri tutulur. Aynı kaynağın
      iki video karesi arasındaki çiftler hariç tüm çiftler karşılaştırılır (kaynaklar arası
      kopyalar video kareleri dahil yakalanır). Eşiğe yakın (atılmayan) çiftler raporlanır.
    * --arka-plan-ust ORAN: bölme ve kopya ayıklamadan sonra YALNIZCA train'de arka plan (boş
      etiket) oranı ORAN'ı aşıyorsa video DIŞI arka planlardan tohumla rastgele atar (atılan
      dosyalar raporda). val/test'e dokunulmaz.
    * --hud-temizle [ONEK=]evet: bölmeden SONRA kare başına ekran düzeni sınıflandırılır
      (A = Anti-UAV nişangâhı, B = cihaz HUD'u; kenar şablon skoru > 0.4). Maske HUD_* sabit
      geometrisinden üretilir (yazı dikdörtgenleri ×1.3; B'nin kırmızı artısı kare başına
      inceltilir); drone kutusu + 4 px hariç inpaint edilir (--hud-inpaint ns|telea; varsayılan
      ns: ortalama görüntü testinde TELEA HUD olmayan bölgede de parlaklık sapması üretiyor).
      --hud-kesisen at: kutusu (pay dahil) HUD maskesiyle kesişen kareler atılır.
    * --renk-dengele [ONEK=]gri-dunya: gri dünya beyaz dengesi YALNIZCA B düzeni karelerine.
    * --iz-notrle ONEK: B düzeni dolgu izi (yazı bantları ×1.3 + kayıt dairesi + kare başına
      inceltilmiş kırmızı artı; yani B karelerine uygulanan maskenin tamamı) ONEK kaynağının
      karelerinin bir alt kümesine de aynı yöntemle (--hud-inpaint) uygulanır; böylece iz drone
      varlığıyla ilişkisiz olur. EN SON adımdır (arka plan kırpmasından sonra, nihai küme üzerinde).
      Her hedef kareye tohumla bir B "verici" karesinin maskesi atanır; maske uzun kenar oranıyla
      (s = max(W,H)/max(Wb,Hb)) ölçeklenip görüntü MERKEZİNE yerleştirilir (letterbox'lı ağ
      girdisinde B'dekiyle aynı yer ve boyut). Ham etiketteki TÜM kutular (drone + diğer sınıflar,
      ör. kuş) + 4 px korunur; maskenin < IZ_UYGULANMA_MIN'i doldurulabilen kareler aday olmaz.
      Split başına seçim çözümle: iz taşıyan (B + seçilen) ve taşımayan karelerin drone oranları
      eşit, seçilenlerin drone oranı ONEK kaynağının o split'teki oranına eşit; video/video dışı
      orantılı. Gerçekleşen fark --iz-fark-esik'i (varsayılan 0.05) aşarsa raporda KALDI yazar.
    * İşlenen kareler JPEG (kalite JPEG_KALITE) yazılır, diğerleri byte-byte kopyalanır; kopya
      ayıklama işlenmiş kareden hash'lenir. Sonda işlenmiş kareler çıktıdan yeniden okunup
      doğrulanır (şablon skoru, mor ölçütü, kenar frekansı haritası; raporda).
    * Dosya adlarına kaynak öneki eklenir; <cikti>/BOLUNME_RAPORU.md yazılır; sonunda
      çıktı üzerinde normal doğrulama otomatik çalışır.

Not: data/data.yaml bu script tarafından ÜRETİLMEZ (scripts/download_data.py üretir).

Çalıştırma (repo kökünden):
    python scripts/prepare_data.py --dataset ../datasets/drone
    python scripts/prepare_data.py --dataset ../datasets/drone --tek-sinif            # kuru çalıştırma
    python scripts/prepare_data.py --dataset ../datasets/drone --tek-sinif --onayla   # yerinde değiştirir
    python scripts/prepare_data.py --birlestir --kaynak ../datasets/raw/drone-vs-bird-v3 \
        [--kaynak ../datasets/aday/X ...] --cikti ../datasets/drone \
        [--oran 0.7 0.2 0.1] [--tohum 42] [--video-desen [ONEK=]REGEX[->AD][@UST][#ETIKET] ...] \
        [--gruplanamayan [ONEK=]{orijinal,train,val,test,at}] [--drone-sinif AD ...] \
        [--kopya-esik 0] [--arka-plan-ust 0.30] [--hud-temizle [ONEK=]{yok,evet}]
        [--hud-kesisen {koru,at}] [--hud-inpaint {ns,telea}] [--renk-dengele [ONEK=]{yok,gri-dunya}]
        [--iz-notrle ONEK] [--iz-fark-esik 0.05] [--uzerine-yaz]
    NİHAİ KOMUT (v3 + UAV_tv; Anti-UAV sekansı başına 8 kare ve 'antiuav' etiketi, UAV_WImage en
    fazla 600 kare, gruplanamayan UAV_tv kareleri atılır; UAV_tv'de HUD temizliği (NS), HUD'a değen
    kutulu kareler atılır, B düzenine gri dünya; B dolgu izi v3 karelerinin bir alt kümesine):
        python scripts/prepare_data.py --birlestir --kaynak ../datasets/raw/drone-vs-bird-v3 \
            --kaynak ../datasets/aday/uav_tv \
            --video-desen 'uav_tv=^(\d{8}_\d{6}_\d+_\d+)_visibleI\d+_jpg\.rf\.@8#antiuav' \
            --video-desen 'uav_tv=^(\d+)_Image\d+_jpg\.rf\.->Image_\1' \
            --video-desen 'uav_tv=^\d+Image\d+_jpg\.rf\.->ImageBitisik' \
            --video-desen 'uav_tv=^UAV_WImage_->UAV_WImage@600' \
            --gruplanamayan uav_tv=at --kopya-esik 3 --arka-plan-ust 0.30 \
            --hud-temizle uav_tv=evet --hud-kesisen at --hud-inpaint ns \
            --renk-dengele uav_tv=gri-dunya --iz-notrle drone-vs-bird-v3 --iz-fark-esik 0.05 \
            --cikti ../datasets/drone
    (ONEK = kaynak klasör adı; harf/rakam dışı karakterler '-' yapılır, iki yazım da kabul
    edilir: uav_tv = uav-tv. Önekli desen verilen kaynakta varsayılan desenler kullanılmaz;
    önek verilmeyen kaynak varsayılanı alır.)

Notebook'tan da kullanılabilir: `from prepare_data import kutulari_oku, split_klasorleri`.
"""

import argparse
import hashlib
import math
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image

VARSAYILAN_DATASET = Path("../datasets/drone")
SPLITLER = {"train": ["train"], "val": ["valid", "val"], "test": ["test"]}
GORUNTU_UZANTILARI = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
EGITIM_BOYUTU = 640          # imgsz; kutuların eğitimde göründüğü boyut
KUCUK_ESIK_PX = 32           # COCO tanımı: alan < 32x32 px -> küçük nesne
ORTA_ESIK_PX = 96            # COCO tanımı: 32x32 <= alan < 96x96 -> orta
ORNEK_GOSTER = 10            # her sorun türünden en fazla kaç dosya adı basılsın

# --- Birleştirme modu sabitleri ---
# Sınıf adı (küçük harfe çevrilip boşluk/-/_ atıldıktan sonra) TAM olarak bunlardan biriyse
# drone sayılır ve 0'a eşlenir. Ek adlar (ör. drone modeli adları) için --drone-sinif kullanın.
DRONE_SINIF_ADLARI = {"drone", "drones", "uav", "uavs", "uas", "suas", "iha", "quadcopter",
                      "quadrotor", "multirotor", "multicopter"}
# Tam eşleşmeyen ama bunları İÇEREN sınıf adları belirsiz sayılır (ör. "drone_or_bird") -> hata.
BELIRSIZ_ANAHTARLAR = ("drone", "uav")
# Video karesi desenleri (sırayla denenir, ilk eşleşen kazanır): (regex, sabit grup adı).
# Sabit ad None ise regex'in 1. yakalama grubu video adıdır.
#   video16_123_jpg.rf.<hash>.jpg -> "video16"   (video numarası + kare numarası)
#   video1361_jpg.rf.<hash>.jpg   -> "videoX"    (video numarası yok, sadece kare numarası;
#                                                 komşu kareler birbirine çok benzer -> tek grup)
VARSAYILAN_VIDEO_DESENLERI = [(r"^(video\d+)_\d+_", None), (r"^video\d+_jpg\.", "videoX")]
# Hiçbir video desenine uymayan görüntüler: orijinal split'inde kalır ya da tamamı bir split'e.
GRUPLANAMAYAN_SECENEKLERI = ("orijinal", "train", "val", "test", "at")
AHASH_BOYUT = 16             # split'ler arası kopya tespiti: 16x16 gri ortalama hash
VARSAYILAN_KOPYA_ESIK = 0    # bu Hamming mesafesine kadar olanlar kopya sayılıp atılır
YAKIN_KOPYA_BILGI_ESIK = 4   # bundan küçük/eşit (ama atılmayan) split'ler arası çiftler raporda listelenir
VARSAYILAN_ORAN = (0.7, 0.2, 0.1)
VARSAYILAN_TOHUM = 42
CIKTI_SPLIT_KLASORU = {"train": "train", "val": "valid", "test": "test"}
RAPOR_ADI = "BOLUNME_RAPORU.md"

# --- HUD temizliği (--hud-temizle) ve renk dengeleme (--renk-dengele) sabitleri ---
# İki ekran düzeni (UAV_tv kaynağında): A = Anti-UAV kamerası (köşe çerçeveli nişangâh + Çince
# yazılar), B = cihaz HUD'u (kırmızı artı + üst/alt yazı bantları; kareler mor tonlu).
# Geometri 1920x1080 referans pikselinde (x, y, w, h); başka boyutta orantılı ölçeklenir.
# Konumlar tüm A (3968) ve B (2967) ham karelerinin kenar frekansı haritasından ölçüldü
# (değişken rakamlar dahil, frekans > 0.04 / 0.08); bu sabitler maskenin tek kaynağıdır.
HUD_REF = (1920, 1080)
HUD_A_CIZGI = [  # nişangâh: 4 köşe çerçevesi (yatay + dikey kollar) ve 4 tik çizgisi
    (575, 323, 194, 4), (1151, 323, 196, 4), (383, 539, 194, 4), (1343, 539, 194, 4),
    (575, 755, 194, 4), (1151, 755, 196, 4), (959, 215, 4, 110), (575, 323, 4, 110),
    (1343, 323, 4, 110), (575, 647, 4, 112), (1343, 647, 4, 112), (959, 755, 4, 110)]
HUD_A_YAZI = [(15, 17, 233, 46), (15, 105, 216, 44), (275, 105, 175, 45), (1507, 22, 391, 35),
              (22, 1006, 151, 38)]
HUD_B_CIZGI = [  # kırmızı artı (videolar arası birkaç px kayan dikey kol dahil) + iç kare
    (936, 463, 41, 154), (868, 535, 175, 10),
    (919, 503, 82, 10), (919, 567, 82, 10), (919, 503, 10, 74), (991, 503, 10, 74)]
HUD_B_YAZI = [(96, 24, 74, 74), (274, 32, 192, 66), (521, 32, 161, 66), (752, 32, 162, 66),
              (944, 32, 234, 74), (1240, 32, 162, 66), (1448, 32, 106, 66), (1575, 22, 75, 70),
              (1680, 17, 98, 73), (1808, 32, 82, 50), (96, 992, 138, 74), (368, 992, 138, 66),
              (930, 984, 62, 63),    # alt ortadaki daire
              (1512, 992, 170, 66)]
# B düzeninde kırmızı artı ve iç karesi (HUD_B_CIZGI) kare başına inceltilir: zarf (çizgi + pay)
# içinde R − max(G, B) > HUD_B_KIRMIZI_ESIK olan pikseller HUD_CIZGI_PAY yarıçaplı daireyle
# genişletilip maske yapılır (zarfın tamamını doldurmak ortalama görüntüde düz bir haç izi
# bırakıyordu). Kayıt dairesi HUD_B_YAZI dikdörtgeni olarak kalır (inceltme orada renkli
# lekeler bıraktı; dikdörtgen dolgu ortalama görüntü testinde daha iyi). Zarfta HUD_B_KIRMIZI_MIN_PX'ten az kırmızı varsa zarfın tamamı kullanılır.
HUD_B_KIRMIZI_ESIK = 20
HUD_B_KIRMIZI_MIN_PX = 50
HUD_YAZI_BUYUTME = 1.3       # yazı bandı dikdörtgenleri merkez sabit bu kat büyütülür
# Çizgilerin her yanına eklenen pay (ref. px), düzen bazında. Ortalama görüntü testiyle seçildi:
# A'da 8 (12/16/24'te dolgu bantları ortalama görüntüde seçilir hale geliyor), B'de 12
# (8'de kırmızı artının JPEG/renk halesi pembe-turuncu haç olarak kalıyor).
HUD_CIZGI_PAY = {"A": 8, "B": 12}
HUD_KUTU_PAY = 4             # drone kutusunun çevresinde korunan pay (görüntü pikseli)
HUD_INPAINT_YARICAP = 5      # cv2.inpaint(..., <yöntem>, 5)
HUD_INPAINT_YONTEMLERI = ("ns", "telea")   # --hud-inpaint; ns = cv2.INPAINT_NS (varsayılan)
VARSAYILAN_HUD_INPAINT = "ns"
HUD_ESIK = 0.4               # kenar şablon skoru ayrım eşiği
HUD_KENAR_BOYUT = (480, 270)  # şablon skoru bu boyutta (INTER_AREA) Sobel |g| > HUD_KENAR_ESIK
HUD_KENAR_ESIK = 60
HUD_SABIT_FREKANS = 0.5      # kenar frekansı bunu aşan piksel "sabit overlay" sayılır
HUD_B_SABLON_MIN_PX = 200    # B şablonu bundan az pikselse B sınıflandırması yapılmaz
MOR_ESIK = 20                # kare ortalamasında (R+B)/2 - G > 20 -> mor
JPEG_KALITE = 97             # işlenen karelerin kayıt kalitesi
HUD_GECICI = ".hud_isleme"   # çıktı içinde geçici klasör (sonunda silinir)
HUD_SECENEKLERI = ("yok", "evet")
# --- İz-nötrleme (--iz-notrle) ---
IZ_UYGULANMA_MIN = 0.5       # maskenin en az bu oranı (korunan kutular dışında) doldurulabilmeli
VARSAYILAN_IZ_FARK_ESIK = 0.05
IZ_MASKE_ESIK = 0.5          # verici maskesi INTER_AREA ile küçültülür; kaplama >= bu -> maske
RENK_SECENEKLERI = ("yok", "gri-dunya")


def split_klasorleri(dataset: Path) -> dict:
    """{'train': Path, 'val': Path, 'test': Path} — bulunamayan split atlanır.
    'val' için hem 'valid' (Roboflow) hem 'val' klasör adını kabul eder."""
    bulunan = {}
    for split, adaylar in SPLITLER.items():
        for ad in adaylar:
            klasor = dataset / ad
            if (klasor / "images").is_dir():
                bulunan[split] = klasor
                break
    return bulunan


def _satiri_coz(satir: str):
    """Bir etiket satırını çözer.
    Dönüş: (tur, sinif, [x, y, w, h]) — tur: 'kutu', 'poligon' ya da 'bozuk'.
    Poligon satırları (segmentasyon formatı) kapsayan kutuya çevrilir."""
    parcalar = satir.split()
    try:
        sayilar = [float(p) for p in parcalar]
    except ValueError:
        return "bozuk", None, None
    if not sayilar or sayilar[0] < 0 or sayilar[0] != int(sayilar[0]):
        return "bozuk", None, None
    sinif = int(sayilar[0])
    if len(sayilar) == 5:
        return "kutu", sinif, sayilar[1:]
    if len(sayilar) >= 7 and (len(sayilar) - 1) % 2 == 0:
        xs, ys = sayilar[1::2], sayilar[2::2]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        return "poligon", sinif, [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]
    return "bozuk", None, None


def _koordinat_gecerli(xywh) -> bool:
    x, y, w, h = xywh
    return all(0.0 <= v <= 1.0 for v in xywh) and w > 0 and h > 0


def _goruntuler(klasor: Path) -> list:
    return sorted(p for p in (klasor / "images").iterdir()
                  if p.suffix.lower() in GORUNTU_UZANTILARI)


def splitleri_tara(dataset: Path, boyut_oku: bool = True) -> dict:
    """Her split için sayıları ve sorunları toplar. Notebook ve CLI ortak kullanır."""
    sonuc = {}
    for split, klasor in split_klasorleri(dataset).items():
        etiket_klasoru = klasor / "labels"
        goruntuler = _goruntuler(klasor)
        stemler = {p.stem for p in goruntuler}
        etiket_dosyalari = sorted(etiket_klasoru.glob("*.txt")) if etiket_klasoru.is_dir() else []

        s = {
            "klasor": klasor, "goruntu": len(goruntuler), "etiket_dosyasi": len(etiket_dosyalari),
            "kutu": 0, "poligon": 0, "etiketsiz": [], "bos_etiket": [], "bozuk_satir": [],
            "disarida": [], "yetim_etiket": [], "acilamayan": [], "siniflar": Counter(),
            "kutular": [],  # (dosya, sinif, x, y, w, h, img_w, img_h)
        }
        s["yetim_etiket"] = [e.name for e in etiket_dosyalari if e.stem not in stemler]

        for img in goruntuler:
            img_w = img_h = None
            if boyut_oku:
                try:
                    with Image.open(img) as im:
                        img_w, img_h = im.size
                except Exception:
                    s["acilamayan"].append(img.name)

            etiket = etiket_klasoru / f"{img.stem}.txt"
            if not etiket.exists():
                s["etiketsiz"].append(img.name)
                continue
            satirlar = [l for l in etiket.read_text(errors="replace").splitlines() if l.strip()]
            if not satirlar:
                s["bos_etiket"].append(etiket.name)
                continue
            for no, satir in enumerate(satirlar, 1):
                tur, sinif, xywh = _satiri_coz(satir)
                if tur == "bozuk":
                    s["bozuk_satir"].append(f"{etiket.name}:{no}: {satir.strip()[:60]}")
                    continue
                if not _koordinat_gecerli(xywh):
                    s["disarida"].append(f"{etiket.name}:{no}: {satir.strip()[:60]}")
                    continue
                s["kutu"] += 1
                if tur == "poligon":
                    s["poligon"] += 1
                s["siniflar"][sinif] += 1
                s["kutular"].append((img.name, sinif, *xywh, img_w, img_h))
        sonuc[split] = s
    return sonuc


def kutulari_oku(dataset: Path) -> pd.DataFrame:
    """Tüm geçerli kutuları DataFrame olarak döner (notebook için).
    Kolonlar: split, dosya, sinif, x, y, w, h, img_w, img_h (w, h görüntüye oranla)."""
    satirlar = []
    for split, s in splitleri_tara(dataset).items():
        satirlar += [(split, *k) for k in s["kutular"]]
    return pd.DataFrame(satirlar, columns=["split", "dosya", "sinif", "x", "y", "w", "h",
                                           "img_w", "img_h"])


def sayi_tablosu(tarama: dict) -> pd.DataFrame:
    """Split başına özet tablo (+ TOPLAM satırı)."""
    satirlar = []
    for split, s in tarama.items():
        satirlar.append({
            "split": split,
            "görüntü": s["goruntu"],
            "etiket dosyası": s["etiket_dosyasi"],
            "kutu": s["kutu"],
            "boş etiket": len(s["bos_etiket"]),
            "etiketsiz görüntü": len(s["etiketsiz"]),
            "arka plan (toplam)": len(s["bos_etiket"]) + len(s["etiketsiz"]),
            "bozuk satır": len(s["bozuk_satir"]),
            "0-1 dışı": len(s["disarida"]),
        })
    df = pd.DataFrame(satirlar)
    if not df.empty:
        toplam = df.drop(columns="split").sum()
        df.loc[len(df)] = {"split": "TOPLAM", **toplam.to_dict()}
    return df


def boyut_ozeti(kutular: pd.DataFrame) -> dict:
    """Kutu boyutu özet istatistikleri (oranlar ve piksel bazlı küçük nesne yüzdesi)."""
    if kutular.empty:
        return {}
    oz = {
        "ortalama_w_oran": kutular["w"].mean(),
        "ortalama_h_oran": kutular["h"].mean(),
        "medyan_w_oran": kutular["w"].median(),
        "medyan_h_oran": kutular["h"].median(),
        "ortalama_alan_oran": (kutular["w"] * kutular["h"]).mean(),
        "medyan_alan_oran": (kutular["w"] * kutular["h"]).median(),
    }
    olculu = kutular.dropna(subset=["img_w", "img_h"])
    if not olculu.empty:
        alan_px = olculu["w"] * olculu["img_w"] * olculu["h"] * olculu["img_h"]
        oz["kucuk_yuzde_orijinal"] = 100 * (alan_px < KUCUK_ESIK_PX ** 2).mean()
        oz["orta_yuzde_orijinal"] = 100 * ((alan_px >= KUCUK_ESIK_PX ** 2)
                                           & (alan_px < ORTA_ESIK_PX ** 2)).mean()
        # Eğitimde görüntü uzun kenarı EGITIM_BOYUTU'na ölçeklenir (letterbox)
        olcek = EGITIM_BOYUTU / olculu[["img_w", "img_h"]].max(axis=1)
        alan_640 = alan_px * olcek ** 2
        oz["kucuk_yuzde_640"] = 100 * (alan_640 < KUCUK_ESIK_PX ** 2).mean()
    return oz


def _listele(baslik: str, ogeler: list):
    if not ogeler:
        return
    print(f"  - {baslik}: {len(ogeler)}")
    for o in ogeler[:ORNEK_GOSTER]:
        print(f"      {o}")
    if len(ogeler) > ORNEK_GOSTER:
        print(f"      ... (+{len(ogeler) - ORNEK_GOSTER} tane daha)")


def rapor_bas(dataset: Path, tarama: dict):
    pd.set_option("display.width", 200)
    print(f"\nVeri seti: {dataset.resolve()}")
    print(f"Bulunan split'ler: " + ", ".join(f"{k} ({v['klasor'].name}/)" for k, v in tarama.items()))
    eksik = [k for k in SPLITLER if k not in tarama]
    if eksik:
        print(f"UYARI: Bulunamayan split: {', '.join(eksik)}")

    print("\n=== Sayı tablosu ===")
    print(sayi_tablosu(tarama).to_string(index=False))

    print("\n=== Sorunlar ===")
    sorun_var = False
    for split, s in tarama.items():
        if not (s["etiketsiz"] or s["bozuk_satir"] or s["disarida"] or s["yetim_etiket"]
                or s["acilamayan"]):
            continue
        sorun_var = True
        print(f"[{split}]")
        _listele("Etiket dosyası olmayan görüntü (arka plan sayılır)", s["etiketsiz"])
        _listele("Bozuk etiket satırı (atlandı)", s["bozuk_satir"])
        _listele("0-1 dışı / sıfır boyutlu koordinat (atlandı)", s["disarida"])
        _listele("Görüntüsü olmayan etiket dosyası", s["yetim_etiket"])
        _listele("Açılamayan görüntü", s["acilamayan"])
    if not sorun_var:
        print("Sorun bulunmadı.")

    print("\n=== Arka plan (boş etiket) görüntüler ===")
    for split, s in tarama.items():
        print(f"  {split}: {len(s['bos_etiket'])} boş etiket dosyası + "
              f"{len(s['etiketsiz'])} etiketsiz görüntü")
    print("  (Ultralytics ikisini de 'arka plan' olarak kullanır; sert negatif için kullanışlı.)")

    print("\n=== Sınıf id dağılımı ===")
    toplam_sinif = Counter()
    for split, s in tarama.items():
        toplam_sinif += s["siniflar"]
        print(f"  {split}: {dict(sorted(s['siniflar'].items()))}")
    print(f"  TOPLAM: {dict(sorted(toplam_sinif.items()))}")
    if set(toplam_sinif) - {0}:
        print("  UYARI: 0 dışında sınıf id'si var. Proje tek sınıf (0: drone) kullanır; "
              "gerekirse --tek-sinif ile düzeltin.")

    poligon = sum(s["poligon"] for s in tarama.values())
    if poligon:
        print(f"\nNOT: {poligon} etiket satırı poligon (segmentasyon) formatında; "
              "kapsayan kutuya çevrilerek sayıldı.")

    kutular = pd.DataFrame([k for s in tarama.values() for k in s["kutular"]],
                           columns=["dosya", "sinif", "x", "y", "w", "h", "img_w", "img_h"])
    oz = boyut_ozeti(kutular)
    if oz:
        print("\n=== Kutu boyutu özeti (görüntüye oranla) ===")
        print(f"  Ortalama genişlik × yükseklik oranı: {oz['ortalama_w_oran']:.4f} × "
              f"{oz['ortalama_h_oran']:.4f}  (medyan {oz['medyan_w_oran']:.4f} × "
              f"{oz['medyan_h_oran']:.4f})")
        print(f"  Ortalama alan oranı: {oz['ortalama_alan_oran']:.5f}  "
              f"(medyan {oz['medyan_alan_oran']:.5f})")
        if "kucuk_yuzde_orijinal" in oz:
            print(f"  Küçük nesne (< {KUCUK_ESIK_PX}x{KUCUK_ESIK_PX} px, orijinal çözünürlük): "
                  f"%{oz['kucuk_yuzde_orijinal']:.1f}   orta: %{oz['orta_yuzde_orijinal']:.1f}")
            print(f"  Küçük nesne ({EGITIM_BOYUTU}px'e ölçeklenince): %{oz['kucuk_yuzde_640']:.1f}")


def tek_sinif_yap(tarama: dict, onayla: bool):
    """Tüm geçerli etiket satırlarının sınıf id'sini 0 yapar. Bozuk satırlara dokunmaz."""
    degisecek = {}  # Path -> (yeni içerik, değişen satır sayısı)
    for s in tarama.values():
        etiket_klasoru = s["klasor"] / "labels"
        if not etiket_klasoru.is_dir():
            continue
        for etiket in sorted(etiket_klasoru.glob("*.txt")):
            satirlar = etiket.read_text(errors="replace").splitlines()
            yeni, sayac = [], 0
            for satir in satirlar:
                tur, sinif, _ = _satiri_coz(satir) if satir.strip() else ("bos", None, None)
                if tur in ("kutu", "poligon") and sinif != 0:
                    parcalar = satir.split()
                    yeni.append(" ".join(["0"] + parcalar[1:]))
                    sayac += 1
                else:
                    yeni.append(satir)
            if sayac:
                degisecek[etiket] = ("\n".join(yeni) + "\n", sayac)

    toplam = sum(n for _, n in degisecek.values())
    print(f"\n=== --tek-sinif ===")
    if not degisecek:
        print("Değiştirilecek satır yok; tüm sınıf id'leri zaten 0.")
        return
    print(f"{len(degisecek)} dosyada {toplam} satırın sınıf id'si 0 yapılacak.")
    if not onayla:
        print("KURU ÇALIŞTIRMA: Hiçbir dosya değiştirilmedi. Dosyaları yerinde değiştirmek için "
              "kullanıcı onayı alındıktan sonra --tek-sinif --onayla ile tekrar çalıştırın.")
        return
    for etiket, (icerik, _) in degisecek.items():
        etiket.write_text(icerik)
    print(f"Tamam: {len(degisecek)} etiket dosyası güncellendi.")


# =====================================================================================
# Birleştirme modu (--birlestir)
# =====================================================================================

def _normal_ad(ad) -> str:
    return re.sub(r"[\s\-_]+", "", str(ad).strip().lower())


def _sinif_adlari(kaynak: Path) -> dict:
    """Kaynağın data.yaml'ındaki names alanını {id: ad} olarak döner (liste ya da sözlük)."""
    import yaml
    yaml_yolu = kaynak / "data.yaml"
    if not yaml_yolu.is_file():
        sys.exit(f"HATA: {yaml_yolu} bulunamadı; sınıf adları okunamıyor.")
    names = (yaml.safe_load(yaml_yolu.read_text()) or {}).get("names")
    if isinstance(names, list):
        return dict(enumerate(names))
    if isinstance(names, dict):
        return {int(k): v for k, v in names.items()}
    sys.exit(f"HATA: {yaml_yolu} içinde 'names' alanı yok ya da tanınmayan biçimde.")


def sinif_eslemesi(kaynak: Path, ek_adlar) -> tuple:
    """(drone sınıf id kümesi, {id: ad}) döner. Eşleşme yoksa ya da belirsizse durur."""
    adlar = _sinif_adlari(kaynak)
    kabul = DRONE_SINIF_ADLARI | {_normal_ad(a) for a in ek_adlar}
    drone_idler, belirsiz = set(), []
    for sid, ad in adlar.items():
        n = _normal_ad(ad)
        if n in kabul:
            drone_idler.add(sid)
        elif any(a in n for a in BELIRSIZ_ANAHTARLAR):
            belirsiz.append(f"{sid}={ad!r}")
    if belirsiz:
        sys.exit(f"HATA: {kaynak.name}: belirsiz sınıf adı(ları): {', '.join(belirsiz)}. "
                 "Drone mu değil mi otomatik karar verilmedi. Drone ise --drone-sinif ile "
                 "açıkça belirtin; değilse DRONE_SINIF_ADLARI/BELIRSIZ_ANAHTARLAR'ı gözden geçirin.")
    if not drone_idler:
        sys.exit(f"HATA: {kaynak.name}: sınıflar {adlar} içinde drone'a karşılık gelen ad yok "
                 f"(kabul edilen: {sorted(kabul)}). Gerekirse --drone-sinif <ad> ekleyin.")
    return drone_idler, adlar


def _onek_normal(ad: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", ad).strip("-") or "kaynak"


def _kaynak_oneki(kaynak: Path) -> str:
    return _onek_normal(kaynak.name)


def _ic_ice(a: Path, b: Path) -> bool:
    """a ile b aynı mı ya da biri diğerinin içinde mi? (yollar resolve edilmiş olmalı)"""
    return a == b or a in b.parents or b in a.parents


def video_bol(videolar: dict, oran, tohum: int) -> dict:
    """{video: kare_sayısı} -> {video: split}. Deterministik açgözlü atama: videolar büyükten
    küçüğe (eşit boyutlularda sıra tohumla karıştırılır), her biri hedef kare sayısına en uzak
    (en büyük açığı olan) split'e verilir."""
    splitler = list(CIKTI_SPLIT_KLASORU)
    adlar = sorted(videolar)
    random.Random(tohum).shuffle(adlar)
    adlar.sort(key=lambda v: -videolar[v])          # stabil sıralama: eşitlerde tohum sırası
    toplam = sum(videolar.values())
    hedef = {s: o * toplam for s, o in zip(splitler, oran)}
    atanan = {s: 0 for s in splitler}
    sonuc = {}
    for v in adlar:
        s = max(splitler, key=lambda s: hedef[s] - atanan[s])
        sonuc[v] = s
        atanan[s] += videolar[v]
    return sonuc


def _etiket_donustur(etiket: Path, drone_idler: set):
    """Etiket dosyasını tek sınıfa çevirir. (yeni satırlar, sayaç) döner.
    Drone kutuları -> '0 x y w h'; diğer sınıflar silinir; bozuk / 0-1 dışı satırlar atılır;
    poligonlar kapsayan kutuya çevrilir."""
    say = Counter()
    yeni = []
    if not etiket.exists():
        say["etiketsiz"] += 1
        return yeni, say
    for satir in etiket.read_text(errors="replace").splitlines():
        if not satir.strip():
            continue
        tur, sinif, xywh = _satiri_coz(satir)
        if tur == "bozuk":
            say["bozuk"] += 1
            continue
        if sinif not in drone_idler:
            say[f"silinen_sinif_{sinif}"] += 1
            continue
        if not _koordinat_gecerli(xywh):
            say["disarida"] += 1
            continue
        if tur == "poligon":
            say["poligon"] += 1
        say["kutu"] += 1
        if tur == "kutu":      # koordinatları kaynaktaki metniyle aynen koru
            yeni.append("0 " + " ".join(satir.split()[1:]))
        else:
            yeni.append("0 " + " ".join(f"{v:.6f}" for v in xywh))
    return yeni, say


class Desen:
    """Bir video karesi deseni: regex, sabit grup adı (\1 gibi geri başvurular olabilir),
    grup başına üst sınır (None = sınırsız) ve isteğe bağlı etiket (raporda oran için)."""
    def __init__(self, regex: str, sabit=None, ust=None, etiket=None):
        self.regex, self.sabit, self.ust, self.etiket = re.compile(regex), sabit, ust, etiket

    def __repr__(self):
        return (f"`{self.regex.pattern}`" + (f" → `{self.sabit}`" if self.sabit else "")
                + (f" @{self.ust}" if self.ust else "") + (f" #{self.etiket}" if self.etiket else ""))


def _desen_coz(d: str):
    """'REGEX[->SABIT_AD][@UST][#ETIKET]' -> Desen; 'yok' -> None."""
    etiket = ust = None
    m = re.search(r"#([A-Za-z0-9_\-]+)$", d)
    if m:
        etiket, d = m.group(1), d[:m.start()]
    m = re.search(r"@(\d+)$", d)
    if m:
        ust, d = int(m.group(1)), d[:m.start()]
        if ust < 1:
            sys.exit(f"HATA: --video-desen üst sınırı en az 1 olmalı: @{ust}")
    regex, _, sabit = d.rpartition("->") if "->" in d else (d, "", "")
    if regex.strip().lower() == "yok":
        return None
    desen = Desen(regex, sabit or None, ust, etiket)
    if desen.sabit is None and desen.regex.groups == 0:
        sys.exit(f"HATA: --video-desen '{d}': yakalama grubu yok; ya '(...)' ile video adını "
                 "yakalayın ya da '->SABIT_AD' ile tüm eşleşmelere tek grup adı verin.")
    return desen


def _video_desenleri(desenler, onekler) -> list:
    """--video-desen değerlerini kaynak başına [Desen, ...] listesine çevirir.
    Biçim: [ONEK=]REGEX[->SABIT_AD][@UST][#ETIKET]. ONEK= yoksa önek verilmemiş tüm kaynaklara
    uygulanır. REGEX 'yok' ise o kaynakta video gruplaması yapılmaz. Hiç verilmeyen kaynak
    varsayılanı alır."""
    ozel = defaultdict(list)
    genel = []
    for d in desenler or []:
        hedef = None
        bas, esit, kalan = d.partition("=")
        if esit and re.fullmatch(r"[\w.\-]+", bas):
            if _onek_normal(bas) not in onekler:
                sys.exit(f"HATA: --video-desen '{d}': bilinmeyen kaynak öneki '{bas}'. "
                         f"Önekler: {onekler}")
            hedef, d = _onek_normal(bas), kalan
        oge = _desen_coz(d)
        (ozel[hedef] if hedef else genel).append(oge)
    sonuc = []
    for onek in onekler:
        liste = ozel.get(onek) or genel or [Desen(r, a) for r, a in VARSAYILAN_VIDEO_DESENLERI]
        sonuc.append([o for o in liste if o is not None])
    return sonuc


def _kaynak_secenegi(degerler, onekler, gecerli, varsayilan) -> list:
    """[ONEK=]DEGER biçimli tekrarlanabilir seçeneği kaynak başına değere çevirir."""
    genel, ozel = varsayilan, {}
    for d in degerler or []:
        bas, esit, kalan = d.partition("=")
        hedef, deger = (_onek_normal(bas), kalan) if esit else (None, d)
        if hedef is not None and hedef not in onekler:
            sys.exit(f"HATA: '{d}': bilinmeyen kaynak öneki '{hedef}'. Önekler: {onekler}")
        if deger not in gecerli:
            sys.exit(f"HATA: '{d}': geçersiz değer; seçenekler: {gecerli}")
        if hedef:
            ozel[hedef] = deger
        else:
            genel = deger
    return [ozel.get(o, genel) for o in onekler]


def _video_grubu(ad: str, desenler):
    """(grup adı, Desen) ya da (None, None). İlk eşleşen desen kazanır."""
    for desen in desenler:
        m = desen.regex.search(ad)
        if m:
            return (m.expand(desen.sabit) if desen.sabit else m.group(1)), desen
    return None, None


def _dogal_anahtar(ad: str):
    """Kök adı ('.rf.' öncesi) sayıları sayı olarak karşılaştıracak şekilde böler
    (kare2 < kare10). Eşitlikte tam ad belirleyicidir."""
    kok = ad.split(".rf.")[0]
    return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.split(r"(\d+)", kok)], ad


def esit_aralikli_sec(adlar: list, ust: int) -> set:
    """Doğal sıraya göre dizilmiş adlardan en fazla `ust` tanesini eşit aralıkla (stride)
    seçer; deterministiktir. Her aralığın ortasındaki kare alınır."""
    sirali = sorted(adlar, key=_dogal_anahtar)
    n = len(sirali)
    if n <= ust:
        return set(sirali)
    return {sirali[int((i + 0.5) * n / ust)] for i in range(ust)}


def _ortalama_hash(img: Path) -> str | None:
    """16x16 gri ortalama (average) hash; açılamazsa None."""
    try:
        with Image.open(img) as im:
            g = im.convert("L").resize((AHASH_BOYUT, AHASH_BOYUT), Image.BILINEAR)
            pikseller = list(g.tobytes())
    except Exception:
        return None
    ort = sum(pikseller) / len(pikseller)
    bitler = "".join("1" if p > ort else "0" for p in pikseller)
    return f"{int(bitler, 2):0{AHASH_BOYUT * AHASH_BOYUT // 4}x}"


def _yakin_ciftler(hashler: list, esik: int) -> list:
    """Hamming mesafesi <= esik olan (i, j, mesafe) çiftleri (i < j). numpy ile parça parça."""
    import numpy as np
    if len(hashler) < 2:
        return []
    bit = np.unpackbits(np.array([np.frombuffer(bytes.fromhex(h), dtype=np.uint8)
                                  for h in hashler]), axis=1).astype(np.float32)
    ters = 1.0 - bit
    ciftler = []
    for bas in range(0, len(bit), 1000):
        parca = bit[bas:bas + 1000]
        d = parca @ ters.T + (1.0 - parca) @ bit.T          # (parça, N) Hamming mesafesi
        for i, j in zip(*np.nonzero(d <= esik + 0.5)):
            i = int(i) + bas
            if i < j:
                ciftler.append((i, int(j), int(round(d[i - bas, j]))))
    return ciftler


def _md_tablo(basliklar, satirlar) -> str:
    out = ["| " + " | ".join(basliklar) + " |", "|" + "---|" * len(basliklar)]
    out += ["| " + " | ".join(str(x) for x in s) + " |" for s in satirlar]
    return "\n".join(out)


# ----- HUD temizliği / renk dengeleme yardımcıları -----

def _dikdortgen_maske(cizgiler, yazilar, W: int, H: int, pay: float = 0.0,
                      buyutme: float = 1.0):
    """Referans geometriden WxH uint8 maske. Çizgilere her yandan `pay` (ref. px) eklenir;
    yazı dikdörtgenleri merkez sabit `buyutme` katına çıkarılır."""
    import numpy as np
    sx, sy = W / HUD_REF[0], H / HUD_REF[1]
    m = np.zeros((H, W), np.uint8)

    def ciz(x0, y0, x1, y1):
        x0, y0 = max(0, math.floor(x0 * sx)), max(0, math.floor(y0 * sy))
        x1, y1 = min(W, math.ceil(x1 * sx)), min(H, math.ceil(y1 * sy))
        m[y0:y1, x0:x1] = 1
    for x, y, w, h in cizgiler:
        ciz(x - pay, y - pay, x + w + pay, y + h + pay)
    for x, y, w, h in yazilar:
        cx, cy, yw, yh = x + w / 2, y + h / 2, w * buyutme / 2, h * buyutme / 2
        ciz(cx - yw, cy - yh, cx + yw, cy + yh)
    return m


_MASKE_ONBELLEK = {}


def hud_maskesi(duzen: str, W: int, H: int):
    """Düzen ('A'/'B') için temizlenecek HUD maskesi (uint8, HxW)."""
    anahtar = (duzen, W, H)
    if anahtar not in _MASKE_ONBELLEK:
        cizgi, yazi = (HUD_A_CIZGI, HUD_A_YAZI) if duzen == "A" else (HUD_B_CIZGI, HUD_B_YAZI)
        _MASKE_ONBELLEK[anahtar] = _dikdortgen_maske(cizgi, yazi, W, H, HUD_CIZGI_PAY[duzen],
                                                    HUD_YAZI_BUYUTME)
    return _MASKE_ONBELLEK[anahtar]


def _a_sablonu():
    """A düzeni kenar şablonu (HUD_KENAR_BOYUT): nişangâh çizgilerinin küçültülmüş haldeki
    çekirdeğinin iki yanındaki pikseller (ince çizginin Sobel kenarları buraya düşer)."""
    import cv2
    import numpy as np
    W, H = HUD_KENAR_BOYUT
    tam = _dikdortgen_maske(HUD_A_CIZGI, [], *HUD_REF).astype(np.float32)
    cekirdek = (cv2.resize(tam, (W, H), interpolation=cv2.INTER_AREA) >= 0.5).astype(np.uint8)
    return (cv2.dilate(cekirdek, np.ones((3, 3), np.uint8)) > 0) & (cekirdek == 0)


def _sablon_skoru(kenarlar, sablon):
    """kenarlar: (N, H*W) bool. Skor = şablondaki kenar oranı − şablonu çevreleyen halkadaki
    kenar oranı (dokulu arka plan cezalandırılır). Şablon boşsa 0."""
    import cv2
    import numpy as np
    if not sablon.any():
        return np.zeros(len(kenarlar))
    t = sablon.astype(np.uint8)
    halka = (cv2.dilate(t, np.ones((9, 9), np.uint8)) > 0) & ~(cv2.dilate(t, np.ones((3, 3), np.uint8)) > 0)
    return kenarlar[:, sablon.ravel()].mean(1) - kenarlar[:, halka.ravel()].mean(1)


def _hud_olc(yol: str):
    """Kare ölçümü: (W, H, packbits kenar haritası, (R, G, B) ortalaması)."""
    import cv2
    import numpy as np
    im = cv2.imread(yol, cv2.IMREAD_COLOR)
    if im is None:
        return None
    H, W = im.shape[:2]
    sm = cv2.resize(im, HUD_KENAR_BOYUT, interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    kenar = np.packbits((np.sqrt(gx * gx + gy * gy) > HUD_KENAR_ESIK).ravel())
    b, gg, r = im.reshape(-1, 3).astype(np.float64).mean(0)
    return W, H, kenar, (r, gg, b)


def _mor_olcutu(rgb) -> float:
    r, g, b = rgb
    return (r + b) / 2 - g


def _kutu_pikselleri(satirlar, W: int, H: int, pay: int):
    """YOLO satırlarından (x0, y0, x1, y1) piksel kutuları (pay dahil, görüntüye kırpılmış)."""
    out = []
    for s in satirlar:
        _, x, y, w, h = (float(t) for t in s.split())
        out.append((max(0, math.floor((x - w / 2) * W) - pay), max(0, math.floor((y - h / 2) * H) - pay),
                    min(W, math.ceil((x + w / 2) * W) + pay), min(H, math.ceil((y + h / 2) * H) + pay)))
    return out


def _b_yazi_maskesi(W: int, H: int):
    """B düzeni yazı bantları + kayıt dairesi maskesi (×HUD_YAZI_BUYUTME), önbellekli."""
    anahtar = ("B_yazi", W, H)
    if anahtar not in _MASKE_ONBELLEK:
        _MASKE_ONBELLEK[anahtar] = _dikdortgen_maske([], HUD_B_YAZI, W, H, 0, HUD_YAZI_BUYUTME)
    return _MASKE_ONBELLEK[anahtar]


def _b_arti_maskesi(im, W: int, H: int):
    """B düzeni kırmızı artı (+ iç kare) maskesi: zarf içinde kare başına kırmızı piksel tespitiyle
    inceltilmiş (bkz. HUD_B_KIRMIZI_ESIK); kırmızı azsa zarfın tamamı."""
    import cv2
    import numpy as np
    pay = max(1, round(HUD_CIZGI_PAY["B"] * W / HUD_REF[0]))
    cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pay + 1, 2 * pay + 1))
    i = im.astype(np.int16)
    kirmizi = (i[..., 2] - np.maximum(i[..., 1], i[..., 0])) > HUD_B_KIRMIZI_ESIK
    zarf = _dikdortgen_maske(HUD_B_CIZGI, [], W, H, HUD_CIZGI_PAY["B"]) > 0
    k = (kirmizi & zarf).astype(np.uint8)
    return cv2.dilate(k, cekirdek) if k.sum() >= HUD_B_KIRMIZI_MIN_PX else zarf.astype(np.uint8)


def _b_inceltilmis_maske(im, W: int, H: int):
    """B düzeni maskesi: yazı dikdörtgenleri (×HUD_YAZI_BUYUTME, daire dahil) + inceltilmiş artı."""
    return _b_yazi_maskesi(W, H) | _b_arti_maskesi(im, W, H)


def _arti_kirpimi(arti, W: int, H: int):
    """Artı maskesini, iz-nötrlemede verici olarak kullanılmak üzere küçük bir kırpıma çevirir:
    (W, H, x0, y0, h, w, packbits)."""
    import numpy as np
    ys, xs = np.nonzero(arti)
    if not len(ys):
        return (W, H, 0, 0, 0, 0, b"")
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    return (W, H, x0, y0, y1 - y0, x1 - x0, np.packbits(arti[y0:y1, x0:x1] > 0).tobytes())


def _hud_isle_kare(is_):
    """Tek kareyi işler: HUD inpaint (kutular+pay korunur) ve/veya gri dünya. JPEG yazar.
    Dönüş: işlenmiş karenin (R, G, B) ortalaması + B düzeninde artı maskesi kırpımı (yoksa None)."""
    import cv2
    import numpy as np
    kaynak, hedef, duzen, temizle, dengele, satirlar, yontem = is_
    im = cv2.imread(kaynak, cv2.IMREAD_COLOR)
    H, W = im.shape[:2]
    kirpim = None
    if temizle:
        m = hud_maskesi(duzen, W, H).copy()
        if duzen == "B":
            arti = _b_arti_maskesi(im, W, H)
            kirpim = _arti_kirpimi(arti, W, H)
            m = _b_yazi_maskesi(W, H) | arti
        for x0, y0, x1, y1 in _kutu_pikselleri(satirlar, W, H, HUD_KUTU_PAY):
            m[y0:y1, x0:x1] = 0
        if m.any():
            im = cv2.inpaint(im, m, HUD_INPAINT_YARICAP,
                             cv2.INPAINT_NS if yontem == "ns" else cv2.INPAINT_TELEA)
    if dengele:
        f = im.astype(np.float32)
        ort = f.reshape(-1, 3).mean(0)
        im = np.clip(f * (ort.mean() / np.maximum(ort, 1e-3)), 0, 255).round().astype(np.uint8)
    if not cv2.imwrite(hedef, im, [cv2.IMWRITE_JPEG_QUALITY, JPEG_KALITE]):
        raise RuntimeError(f"Yazılamadı: {hedef}")
    b, g, r = im.reshape(-1, 3).astype(np.float64).mean(0)
    return r, g, b, kirpim


def _paralel(f, ogeler):
    """Sıralı sonuç döndüren süreç havuzu (deterministik)."""
    from concurrent.futures import ProcessPoolExecutor
    if not ogeler:
        return []
    with ProcessPoolExecutor() as ex:
        return list(ex.map(f, ogeler, chunksize=8))


def _yuzdelik(degerler, q):
    import numpy as np
    return float(np.percentile(degerler, q)) if len(degerler) else float("nan")


def hud_siniflandir_ve_isle(kayitlar, hud_sec, renk_sec, kesisen: str, gecici: Path,
                            yontem: str = VARSAYILAN_HUD_INPAINT) -> dict:
    """Seçili kaynakların (bölmeden SONRA kalan) karelerini düzen A/B/yok diye sınıflandırır,
    HUD'u temizler / renk dengeler, işlenen kareyi `gecici` altına yazar (r['islenmis']).
    kesisen == 'at' ise drone kutusu (pay dahil) HUD maskesiyle kesişen kareler atılır."""
    import numpy as np
    hedefler = [r for r in kayitlar if hud_sec[r["no"]] != "yok" or renk_sec[r["no"]] != "yok"]
    print(f"\nHUD/renk: {len(hedefler)} kare ölçülüyor (düzen sınıflandırması)...")
    olcum = _paralel(_hud_olc, [str(r["img"]) for r in hedefler])
    bozuk = [r["ad"] for r, o in zip(hedefler, olcum) if o is None]
    if bozuk:
        sys.exit(f"HATA: açılamayan görüntü(ler): {bozuk[:5]}")
    kenar = np.unpackbits(np.stack([o[2] for o in olcum]), axis=1).astype(bool)
    sablon_a = _a_sablonu()
    skor_a = _sablon_skoru(kenar, sablon_a)
    # B şablonu: A olmayan ölçülen karelerin kenar frekansı > 0.5 olan, B yazı dikdörtgenleri
    # içindeki pikseller (sabit glifler). Geometri sabittir; glif deseni kaynaktan yeniden üretilir.
    W, H = HUD_KENAR_BOYUT
    a_degil = skor_a <= HUD_ESIK
    frekans_b = kenar[a_degil].mean(0).reshape(H, W) if a_degil.any() else np.zeros((H, W))
    sablon_b = (frekans_b > HUD_SABIT_FREKANS) & (_dikdortgen_maske([], HUD_B_YAZI, W, H) > 0)
    if sablon_b.sum() < HUD_B_SABLON_MIN_PX:
        print(f"UYARI: B şablonu çok küçük ({int(sablon_b.sum())} px); B düzeni aranmıyor.")
        sablon_b[:] = False
    skor_b = _sablon_skoru(kenar, sablon_b)

    isler, sayac = [], Counter()
    gecici.mkdir(parents=True, exist_ok=True)
    for i, (r, o) in enumerate(zip(hedefler, olcum)):
        duzen = ("A" if skor_a[i] > HUD_ESIK and skor_a[i] >= skor_b[i]
                 else "B" if skor_b[i] > HUD_ESIK else None)
        Wi, Hi = o[0], o[1]
        r.update(duzen=duzen, skor_a=float(skor_a[i]), skor_b=float(skor_b[i]),
                 mor_once=_mor_olcutu(o[3]), kenar_once=o[2])
        sayac[f"duzen_{duzen}"] += 1
        if duzen is None:
            continue
        temizle = hud_sec[r["no"]] == "evet"
        dengele = renk_sec[r["no"]] == "gri-dunya" and duzen == "B"
        if temizle:
            m = hud_maskesi(duzen, Wi, Hi)
            r["hud_kesisen"] = any(m[y0:y1, x0:x1].any() for x0, y0, x1, y1
                                   in _kutu_pikselleri(r["satirlar"], Wi, Hi, HUD_KUTU_PAY))
            if r["hud_kesisen"] and kesisen == "at":
                r["atildi"] = "hud_kesisen"
                continue
        if temizle or dengele:
            r["islenmis"] = gecici / r["ad"]
            r["islem"] = "+".join(x for x, v in (("HUD", temizle), ("gri-dünya", dengele)) if v)
            isler.append((str(r["img"]), str(r["islenmis"]), duzen, temizle, dengele,
                          r["satirlar"], yontem))
    print(f"HUD/renk: düzen A {sayac['duzen_A']}, B {sayac['duzen_B']}, yok {sayac['duzen_None']}; "
          f"HUD-kesişen atılan {sum(1 for r in hedefler if r.get('atildi') == 'hud_kesisen')}; "
          f"{len(isler)} kare işleniyor (inpaint/renk)...")
    for r, sonuc in zip([r for r in hedefler if r.get("islenmis")], _paralel(_hud_isle_kare, isler)):
        r["mor_sonra_islem"] = _mor_olcutu(sonuc[:3])
        r["b_arti"] = sonuc[3]
    return {"hedefler": hedefler, "sablon_a": sablon_a, "sablon_b": sablon_b, "yontem": yontem}


def hud_dogrula(hud: dict, cikti: Path) -> list:
    """Çıktıya YAZILMIŞ işlenmiş kareleri yeniden okuyup ölçer; rapor satırları (md) döner."""
    import numpy as np
    yazilan = [r for r in hud["hedefler"] if r.get("islenmis") and not r.get("atildi")]
    print(f"\nHUD/renk doğrulaması: {len(yazilan)} işlenmiş kare çıktıdan yeniden ölçülüyor...")
    olcum = _paralel(_hud_olc, [str(r["cikti_yolu"]) for r in yazilan])
    kenar = np.unpackbits(np.stack([o[2] for o in olcum]), axis=1).astype(bool) if olcum else \
        np.zeros((0, HUD_KENAR_BOYUT[0] * HUD_KENAR_BOYUT[1]), bool)
    sa, sb = _sablon_skoru(kenar, hud["sablon_a"]), _sablon_skoru(kenar, hud["sablon_b"])
    once = np.unpackbits(np.stack([r["kenar_once"] for r in yazilan]), axis=1).astype(bool) \
        if yazilan else kenar
    md = ["### Temizlik sonrası doğrulama (çıktıdaki dosyalar yeniden okunarak)\n",
          f"Kabul ölçütü: düzen bazında HUD şablon skoru > {HUD_ESIK} kalan kare oranı ≤ %0,5; "
          f"B karelerinde mor ölçütü ((R+B)/2−G > {MOR_ESIK}) taşıyan kare oranı ≤ %0,5.\n"]
    satirlar, kabul = [], True
    W, H = HUD_KENAR_BOYUT
    frekans_satir = []
    for duzen in ("A", "B"):
        idx = [i for i, r in enumerate(yazilan) if r["duzen"] == duzen]
        if not idx:
            continue
        kendi = (sa if duzen == "A" else sb)[idx]
        once_skor = np.array([yazilan[i]["skor_a" if duzen == "A" else "skor_b"] for i in idx])
        herhangi = np.maximum(sa[idx], sb[idx])
        asan = int((herhangi > HUD_ESIK).sum())
        oran = asan / len(idx)
        kabul &= oran <= 0.005
        satir = [duzen, len(idx), f"{np.median(once_skor):.3f} / {_yuzdelik(once_skor, 1):.3f}",
                 f"{np.median(kendi):.3f}", f"{_yuzdelik(kendi, 99):.3f}", f"{kendi.max():.3f}",
                 f"{asan} (%{100 * oran:.2f})"]
        if duzen == "B":
            mor = np.array([_mor_olcutu(olcum[i][3]) for i in idx])
            mor_once = np.array([yazilan[i]["mor_once"] for i in idx])
            n_mor = int((mor > MOR_ESIK).sum())
            kabul &= n_mor / len(idx) <= 0.005
            satir += [f"{int((mor_once > MOR_ESIK).sum())} (%{100 * (mor_once > MOR_ESIK).mean():.1f}); "
                      f"medyan {np.median(mor_once):.1f}, p1–p99 {_yuzdelik(mor_once, 1):.1f}–{_yuzdelik(mor_once, 99):.1f}",
                      f"{n_mor} (%{100 * n_mor / len(idx):.2f}); medyan {np.median(mor):.1f}, "
                      f"p1–p99 {_yuzdelik(mor, 1):.1f}–{_yuzdelik(mor, 99):.1f}, maks {mor.max():.1f}"]
        else:
            satir += ["-", "-"]
        satirlar.append(satir)
        fo = once[idx].mean(0).reshape(H, W)
        fs = kenar[idx].mean(0).reshape(H, W)
        maske = _dikdortgen_maske(*((HUD_A_CIZGI, HUD_A_YAZI) if duzen == "A" else (HUD_B_CIZGI, HUD_B_YAZI)),
                                  W, H, HUD_CIZGI_PAY[duzen], HUD_YAZI_BUYUTME) > 0
        sabit_o, sabit_s = fo > HUD_SABIT_FREKANS, fs > HUD_SABIT_FREKANS
        frekans_satir.append([duzen, len(idx), f"%{100 * sabit_o.mean():.3f}",
                              f"%{100 * sabit_s.mean():.3f}", f"%{100 * (sabit_s & ~maske).mean():.3f}",
                              f"%{100 * (fs > 0.25).mean():.3f}", f"%{100 * maske.mean():.1f}"])
        hud.setdefault("frekans", {})[duzen] = (fo, fs)
    md.append(_md_tablo(["düzen", "işlenmiş kare", "kendi şablon skoru ÖNCE (medyan / p1)",
                         "SONRA medyan", "SONRA p99", "SONRA maks",
                         f"herhangi bir şablonda skor > {HUD_ESIK}", "mor ÖNCE (B)", "mor SONRA (B)"],
                        satirlar) + "\n")
    md.append(f"Kenar frekansı haritası ({W}x{H}, Sobel |g| > {HUD_KENAR_ESIK}) işlenmiş karelerden "
              f"yeniden çıkarıldı. 'Sabit overlay' = frekansı > {HUD_SABIT_FREKANS} olan piksel.\n")
    md.append(_md_tablo(["düzen", "kare", "sabit overlay alanı ÖNCE", "sabit overlay alanı SONRA",
                         "SONRA, maske dışında kalan", "SONRA frekans > 0.25 alanı", "maske alanı"],
                        frekans_satir) + "\n")
    md.append(f"**Kabul (görünür HUD ≤ %0,5 ve B'de mor ≤ %0,5): {'GEÇTİ' if kabul else 'KALDI'}**\n")
    hud["kabul"] = kabul
    return md


def hud_rapor(hud: dict, hud_sec, renk_sec, kesisen: str, onekler, splitler) -> list:
    """BOLUNME_RAPORU için HUD/renk bölümü (sınıflandırma, atılanlar, işlem sayıları)."""
    import numpy as np
    h = hud["hedefler"]
    md = ["## HUD temizliği ve renk dengeleme\n",
          "Uygulanan kaynaklar: " + ", ".join(f"{o} (HUD: {hs}, renk: {rs})" for o, hs, rs
                                              in zip(onekler, hud_sec, renk_sec)
                                              if hs != "yok" or rs != "yok") + ".\n",
          f"Sıra: grupla → üst sınır → böl → **düzen sınıflandırması + HUD temizliği/atma + renk "
          f"dengeleme** → kopya ayıklama (hash işlenmiş kareden) → arka plan üst sınırı → "
          f"iz-nötrleme (verildiyse) → yaz → doğrula. Kaynaklar salt okunur; işlem yalnızca çıktıya "
          f"yazılan kopyada.\n",
          f"- Düzen sınıflandırması (kare başına): {HUD_KENAR_BOYUT[0]}x{HUD_KENAR_BOYUT[1]} "
          f"Sobel kenar haritasında şablon skoru = şablondaki kenar oranı − çevre halkasındaki kenar "
          f"oranı; skor > {HUD_ESIK} → düzen (A önceliği eşitlikte). A şablonu `HUD_A_CIZGI` "
          f"geometrisinden ({int(hud['sablon_a'].sum())} px), B şablonu bu çalıştırmadaki A olmayan "
          f"karelerin kenar frekansı > {HUD_SABIT_FREKANS} olan ve `HUD_B_YAZI` dikdörtgenleri "
          f"içindeki pikselleri ({int(hud['sablon_b'].sum())} px).\n",
          f"- Maske: `HUD_*_CIZGI` çizgileri ±{HUD_CIZGI_PAY} ref. px (B'de kırmızı artı kare başına "
          f"kırmızı piksel tespitiyle inceltilir, R−max(G,B) > {HUD_B_KIRMIZI_ESIK}), `HUD_*_YAZI` dikdörtgenleri "
          f"merkez sabit ×{HUD_YAZI_BUYUTME}. Drone kutusu + {HUD_KUTU_PAY} px maskeden çıkarılır; "
          f"`cv2.inpaint(..., INPAINT_{hud['yontem'].upper()}, {HUD_INPAINT_YARICAP})`. JPEG kalitesi {JPEG_KALITE}; "
          f"işlenmeyen görüntüler byte-byte kopyalandı.\n",
          f"- Renk: gri dünya beyaz dengesi YALNIZCA B düzeni karelerine (düzen sınıflandırmasına "
          f"göre; mor ölçütüne göre değil). A karelerine renk işlemi yapılmadı.\n",
          f"- HUD-kesişen: drone kutusu (pay dahil) maskeyle kesişen kare → "
          f"{'ATILDI' if kesisen == 'at' else 'tutuldu (kutu bölgesi inpaint dışında)'}.\n"]
    # split x düzen (çıktıya yazılanlar)
    sat = []
    for s in splitler + ["TOPLAM"]:
        rs = [r for r in h if not r.get("atildi") and (s == "TOPLAM" or r["hedef"] == s)]
        sat.append([s, len(rs), sum(r["duzen"] == "A" for r in rs), sum(r["duzen"] == "B" for r in rs),
                    sum(r["duzen"] is None for r in rs), sum(bool(r.get("islenmis")) for r in rs),
                    sum(r.get("hud_kesisen", False) for r in h if r.get("atildi") == "hud_kesisen"
                        and (s == "TOPLAM" or r["hedef"] == s))])
    md.append(_md_tablo(["split", "ölçülen kaynakların çıktıdaki karesi", "düzen A", "düzen B",
                         "düzen yok (dokunulmadı)", "işlenen", "HUD-kesişen atılan"], sat) + "\n")
    sa = np.array([r["skor_a"] for r in h]); sb = np.array([r["skor_b"] for r in h])
    md.append(f"Ölçülen tüm kareler ({len(h)}): A skoru > {HUD_ESIK}: {int((sa > HUD_ESIK).sum())}, "
              f"B skoru > {HUD_ESIK}: {int((sb > HUD_ESIK).sum())}, ikisi birden: "
              f"{int(((sa > HUD_ESIK) & (sb > HUD_ESIK)).sum())}. Eşiğe yakın (0.25–0.55) skorlu "
              f"kare: A {int(((sa > .25) & (sa < .55)).sum())}, B {int(((sb > .25) & (sb < .55)).sum())}.\n")
    atilan = sorted((r for r in h if r.get("atildi") == "hud_kesisen"), key=lambda r: r["ad"])
    if atilan:
        grup = Counter(r["grup"] for r in atilan)
        md.append(f"HUD-kesişen atılan: **{len(atilan)}** (düzen A {sum(r['duzen'] == 'A' for r in atilan)}, "
                  f"B {sum(r['duzen'] == 'B' for r in atilan)}); grup başına: "
                  + ", ".join(f"{g} {n}" for g, n in sorted(grup.items(), key=lambda x: -x[1])) + "\n")
        md.append("<details><summary>HUD-kesişen atılan dosyalar</summary>\n")
        md.extend(f"- `{r['ad']}` ({r['hedef']}, düzen {r['duzen']})" for r in atilan)
        md.append("\n</details>\n")
    return md


# ----- İz-nötrleme (--iz-notrle) -----

def _ham_kutu_satirlari(etiket: Path) -> list:
    """Ham etiketteki TÜM sınıfların geçerli kutuları ('0 x y w h' biçiminde; koruma için)."""
    out = []
    if not etiket.exists():
        return out
    for satir in etiket.read_text(errors="replace").splitlines():
        if not satir.strip():
            continue
        tur, _, xywh = _satiri_coz(satir)
        if tur != "bozuk" and _koordinat_gecerli(xywh):
            out.append("0 " + " ".join(f"{v:.6f}" for v in xywh))
    return out


def iz_maskesi(verici, W: int, H: int):
    """Verici B karesinin maskesini (yazı bantları ×1.3 + kayıt dairesi + o karenin inceltilmiş
    artısı) WxH hedef kareye taşır. Ölçek s = max(W,H)/max(Wb,Hb) (uzun kenar oranı = letterbox'lı
    ağ girdisinde aynı boyut); maske görüntü merkezine yerleştirilir, taşan kısım kırpılır.
    Küçültme INTER_AREA, kaplama >= IZ_MASKE_ESIK olan piksel maske."""
    import cv2
    import numpy as np
    Wb, Hb, x0, y0, h, w, bitler = verici
    tam = _b_yazi_maskesi(Wb, Hb).copy()
    if h and w:
        tam[y0:y0 + h, x0:x0 + w] |= np.unpackbits(np.frombuffer(bitler, np.uint8))[:h * w].reshape(h, w)
    s = max(W, H) / max(Wb, Hb)
    Wc, Hc = max(1, round(Wb * s)), max(1, round(Hb * s))
    k = (cv2.resize(tam.astype(np.float32), (Wc, Hc), interpolation=cv2.INTER_AREA)
         >= IZ_MASKE_ESIK).astype(np.uint8)
    m = np.zeros((H, W), np.uint8)
    ox, oy = (W - Wc) // 2, (H - Hc) // 2
    hx0, hy0, kx0, ky0 = max(0, ox), max(0, oy), max(0, -ox), max(0, -oy)
    gw, gh = min(W - hx0, Wc - kx0), min(H - hy0, Hc - ky0)
    m[hy0:hy0 + gh, hx0:hx0 + gw] = k[ky0:ky0 + gh, kx0:kx0 + gw]
    return m


def _iz_maske_ve_koruma(verici, korunan, W: int, H: int):
    """(maske, korunan kutular çıkarılmış maske)."""
    m = iz_maskesi(verici, W, H)
    u = m.copy()
    for x0, y0, x1, y1 in _kutu_pikselleri(korunan, W, H, HUD_KUTU_PAY):
        u[y0:y1, x0:x1] = 0
    return m, u


def _iz_olc(is_):
    """(yol, verici, korunan) -> (maske pikseli, doldurulabilir piksel)."""
    yol, verici, korunan = is_
    with Image.open(yol) as im:
        W, H = im.size
    m, u = _iz_maske_ve_koruma(verici, korunan, W, H)
    return int(m.sum()), int(u.sum())


def _iz_uygula(is_):
    """Kareye iz maskesini (korunan kutular hariç) inpaint eder, JPEG yazar; doldurulan oran döner."""
    import cv2
    kaynak, hedef, verici, korunan, yontem = is_
    im = cv2.imread(kaynak, cv2.IMREAD_COLOR)
    H, W = im.shape[:2]
    m, u = _iz_maske_ve_koruma(verici, korunan, W, H)
    if u.any():
        im = cv2.inpaint(im, u, HUD_INPAINT_YARICAP,
                         cv2.INPAINT_NS if yontem == "ns" else cv2.INPAINT_TELEA)
    if not cv2.imwrite(hedef, im, [cv2.IMWRITE_JPEG_QUALITY, JPEG_KALITE]):
        raise RuntimeError(f"Yazılamadı: {hedef}")
    return int(u.sum()) / max(1, int(m.sum()))


def _orantili_sec(havuz: list, n: int, rng) -> list:
    """havuzdan n kayıt: video karesi / video dışı katmanlarından orantılı (en büyük kalan),
    her katmanda rng ile rastgele. havuz ad sırasıyla verilmeli."""
    katmanlar = [[r for r in havuz if r["grup"]], [r for r in havuz if not r["grup"]]]
    n = max(0, min(n, len(havuz)))
    if not n:
        return []
    kota = [n * len(k) / len(havuz) for k in katmanlar]
    tam = [math.floor(q) for q in kota]
    for i in sorted(range(2), key=lambda i: -(kota[i] - tam[i]))[:n - sum(tam)]:
        tam[i] += 1
    return [r for k, q in zip(katmanlar, tam) for r in rng.sample(k, q)]


def _iz_hedef_sayilari(N, D, nB, dB, nV, dV, Pc, Nc):
    """Split için seçilecek (pozitif x, arka plan y) v3 karesi sayısı (gerçel, sonra yuvarlanır).
    Hedef: iz taşıyan (B + seçilen) drone oranı = split'in genel oranı p (o zaman taşımayan grup
    da p olur). Tek denklem, iki bilinmeyen: ek koşul olarak seçilenlerin drone oranı v3'ün o
    split'teki oranı q'ya eşit tutulur (iz v3 içinde de drone'la ilişkisiz kalır):
        T = (dB − p·nB) / (p − q),  x = q·T,  y = (1 − q)·T.
    Havuz yetmezse sınırda kalınıp denge denklemi diğer bilinmeyen için çözülür."""
    p = D / N if N else 0.0
    q = dV / nV if nV else 0.0
    fazla = dB - p * nB                    # B grubunun p'nin üstündeki pozitif fazlası
    notlar = []
    if fazla <= 0 or nB == 0:
        return 0.0, 0.0, p, q, ["B grubu zaten genel oranda ya da altında; seçim yok"]
    if p - q > 1e-9:
        T = fazla / (p - q)
        x, y = q * T, (1 - q) * T
    else:
        x, y = 0.0, fazla / p if p else 0.0
        notlar.append("v3 oranı q ≥ p; yalnızca arka plan seçildi (x = 0)")
    if y > Nc:
        notlar.append(f"arka plan havuzu yetmedi ({y:.1f} > {Nc}); y = {Nc}, x dengeden çözüldü")
        y = float(Nc)
        x = max(0.0, (p * (nB + y) - dB) / (1 - p)) if p < 1 else 0.0
    if x > Pc:
        notlar.append(f"pozitif havuz yetmedi ({x:.1f} > {Pc}); x = {Pc}, y dengeden çözüldü")
        x = float(Pc)
        y = min(float(Nc), max(0.0, (dB + x) / p - nB - x)) if p else 0.0
    return x, y, p, q, notlar


def iz_notrle(kayitlar, iz_no: int, tohum: int, splitler, gecici: Path, yontem: str) -> dict:
    """Nihai kare kümesi üzerinde: verici ata, uygulanabilirliği ölç, split başına seç, uygula."""
    donorler = sorted((r for r in kayitlar if not r.get("atildi") and r.get("duzen") == "B"
                       and r.get("b_arti")), key=lambda r: r["ad"])
    if not donorler:
        sys.exit("HATA: --iz-notrle: nihai kümede HUD temizliği uygulanmış B düzeni karesi yok "
                 "(--hud-temizle ile B kareleri işlenmiş olmalı).")
    v3 = sorted((r for r in kayitlar if not r.get("atildi") and r["no"] == iz_no),
                key=lambda r: r["ad"])
    rng = random.Random(tohum)
    for r in v3:
        d = donorler[rng.randrange(len(donorler))]
        r["iz_verici"], r["iz_verici_ad"] = d["b_arti"], d["ad"]
        r["iz_korunan"] = _ham_kutu_satirlari(r["img"].parent.parent / "labels" / f"{r['img'].stem}.txt")
    print(f"\nİz-nötrleme: {len(v3)} aday kare ölçülüyor ({len(donorler)} B vericisi)...")
    for r, (mp, up) in zip(v3, _paralel(_iz_olc, [(str(r.get("islenmis") or r["img"]), r["iz_verici"],
                                                  r["iz_korunan"]) for r in v3])):
        r["iz_maske_px"], r["iz_oran_olc"] = mp, up / max(1, mp)
        r["iz_uygun"] = r["iz_oran_olc"] >= IZ_UYGULANMA_MIN

    son = [r for r in kayitlar if not r.get("atildi")]
    tablo = {}
    secilen_tum = []
    for s in splitler:
        rs = [r for r in son if r["hedef"] == s]
        B = [r for r in rs if r.get("duzen") == "B"]
        V = [r for r in v3 if r["hedef"] == s]
        uygun = [r for r in V if r["iz_uygun"]]
        Pc = [r for r in uygun if r["satirlar"]]
        Nc = [r for r in uygun if not r["satirlar"]]
        N, D = len(rs), sum(bool(r["satirlar"]) for r in rs)
        nB, dB = len(B), sum(bool(r["satirlar"]) for r in B)
        x, y, p, q, notlar = _iz_hedef_sayilari(N, D, nB, dB, len(V), sum(bool(r["satirlar"]) for r in V),
                                                len(Pc), len(Nc))
        xi, yi = min(len(Pc), round(x)), min(len(Nc), round(y))
        sec = (_orantili_sec(Pc, xi, random.Random(f"iz-{tohum}-{s}-pozitif"))
               + _orantili_sec(Nc, yi, random.Random(f"iz-{tohum}-{s}-arka")))
        for r in sec:
            r["iz"] = True
        secilen_tum += sec
        tablo[s] = dict(N=N, D=D, nB=nB, dB=dB, nV=len(V), dV=sum(bool(r["satirlar"]) for r in V),
                        uygun_degil=[r for r in V if not r["iz_uygun"]], Pc=len(Pc), Nc=len(Nc),
                        x_hedef=x, y_hedef=y, p=p, q=q, notlar=notlar, x=xi, y=yi,
                        x_video=sum(bool(r["grup"]) for r in sec if r["satirlar"]),
                        y_video=sum(bool(r["grup"]) for r in sec if not r["satirlar"]))
    secilen_tum.sort(key=lambda r: r["ad"])
    print(f"İz-nötrleme: {len(secilen_tum)} kareye dolgu uygulanıyor ({yontem.upper()})...")
    gecici.mkdir(parents=True, exist_ok=True)
    isler = []
    for r in secilen_tum:
        hedef = gecici / r["ad"]
        isler.append((str(r.get("islenmis") or r["img"]), str(hedef), r["iz_verici"], r["iz_korunan"],
                      yontem))
        r["islenmis"] = hedef
        r["islem"] = "+".join(filter(None, [r.get("islem"), "iz-nötrleme"]))
    for r, oran in zip(secilen_tum, _paralel(_iz_uygula, isler)):
        r["iz_oran"] = oran
    # Gerçekleşen oranlar (seçimden sonra, nihai küme)
    for s, t in tablo.items():
        rs = [r for r in son if r["hedef"] == s]
        tas = [r for r in rs if r.get("duzen") == "B" or r.get("iz")]
        tasimaz = [r for r in rs if not (r.get("duzen") == "B" or r.get("iz"))]
        t["tas"], t["tasimaz"] = len(tas), len(tasimaz)
        t["oran_tas"] = sum(bool(r["satirlar"]) for r in tas) / len(tas) if tas else float("nan")
        t["oran_tasimaz"] = (sum(bool(r["satirlar"]) for r in tasimaz) / len(tasimaz)
                             if tasimaz else float("nan"))
        t["fark"] = abs(t["oran_tas"] - t["oran_tasimaz"])
    return {"tablo": tablo, "secilen": secilen_tum, "v3": v3, "donor_sayisi": len(donorler),
            "yontem": yontem}


def iz_rapor(iz: dict, esik: float, onek: str, kopya_md: list) -> list:
    tablo = iz["tablo"]
    md = ["## İz-nötrleme (B dolgu izi)\n",
          f"Kaynak: `{onek}`. Sıra: … arka plan üst sınırı → **iz-nötrleme (nihai kare kümesi "
          f"üzerinde)** → yaz → doğrula. Yöntem: `cv2.inpaint(..., INPAINT_{iz['yontem'].upper()}, "
          f"{HUD_INPAINT_YARICAP})`, JPEG kalitesi {JPEG_KALITE}.\n",
          f"- Maske: her v3 karesine tohum ile nihai kümedeki {iz['donor_sayisi']} B karesinden biri "
          f"\"verici\" atanır; maske = vericiye uygulanan B maskesinin tamamı (yazı bantları + kayıt "
          f"dairesi ×{HUD_YAZI_BUYUTME}, vericinin kare başına inceltilmiş kırmızı artısı / iç karesi). "
          f"Ölçek s = max(W,H)/max(Wb,Hb) (uzun kenar oranı; letterbox'lı ağ girdisinde B'dekiyle aynı "
          f"boyut), görüntü merkezine yerleştirilir: x' = (x − Wb/2)·s + W/2, y' = (y − Hb/2)·s + H/2; "
          f"küçültme INTER_AREA, kaplama ≥ {IZ_MASKE_ESIK} → maske. 1920×1080 → 640×640: s = 1/3, "
          f"maske 640×360 bandı y = 140…500; 416×416: s = 0,2167, y = 91…325.\n",
          f"- Koruma: ham etiketteki TÜM kutular (drone + kuş) + {HUD_KUTU_PAY} px doldurulmaz. "
          f"Maskenin < %{100 * IZ_UYGULANMA_MIN:.0f}'i doldurulabilen kareler aday listesinden "
          f"çıkarıldı (dolgu yapılmadı).\n",
          "- Seçim (split başına, çözümle): p = split'in drone oranı, q = v3'ün o split'teki drone "
          "oranı; iz taşıyan grubun oranı p olsun ve seçilen v3'lerin oranı q olsun: "
          "T = (dB − p·nB)/(p − q), x = q·T pozitif, y = (1 − q)·T arka plan. Video karesi / "
          "video dışı orantılı, sabit tohumla rastgele. İz taşıyan = B düzeni kareleri + dolgu "
          "uygulanan v3; taşımayan = geri kalan her şey.\n"]
    sat, kabul = [], True
    for s, t in tablo.items():
        ok = t["fark"] <= esik + 1e-12
        kabul &= ok
        sat.append([s, t["N"], f"{t['p']:.3f}", t["nV"], f"{t['q']:.3f}", f"{t['Pc']} / {t['Nc']}",
                    len(t["uygun_degil"]), f"{t['x_hedef']:.1f} / {t['y_hedef']:.1f}",
                    f"{t['nB']} ({t['dB']} drone'lu)", f"{t['x']} (video {t['x_video']})",
                    f"{t['y']} (video {t['y_video']})", t["tas"], t["tasimaz"],
                    f"{t['oran_tas']:.3f}", f"{t['oran_tasimaz']:.3f}",
                    f"{100 * t['fark']:.2f} puan", "GEÇTİ" if ok else "KALDI"])
    md.append(_md_tablo(["split", "kare", "p (genel drone oranı)", "v3 karesi", "q (v3 drone oranı)",
                         "uygun havuz pozitif / arka plan", "uygun değil (< %50 uygulanabilir)",
                         "hedef x / y", "iz: B", "iz: v3-pozitif", "iz: v3-arka plan",
                         "iz taşıyan toplam", "taşımayan", "drone oranı (taşıyan)",
                         "drone oranı (taşımayan)", "fark", f"≤ {100 * esik:.0f} puan"], sat) + "\n")
    for s, t in tablo.items():
        for n in t["notlar"]:
            md.append(f"- {s}: {n}")
    md.append(f"\n**Kabul 7B' (her split'te fark ≤ {100 * esik:.0f} puan): {'GEÇTİ' if kabul else 'KALDI'}**\n")
    iz["kabul"] = kabul
    sec = iz["secilen"]
    if sec:
        import numpy as np
        o = np.array([r["iz_oran"] for r in sec])
        md.append(f"Dolgu uygulanan {len(sec)} v3 karesinde fiilen doldurulan maske oranı: medyan "
                  f"%{100 * np.median(o):.1f}, min %{100 * o.min():.1f}; kuş kutusu korunan: "
                  f"{sum(1 for r in sec if len(r['iz_korunan']) > len(r['satirlar']))} kare.\n")
    ud = sorted((r for t in tablo.values() for r in t["uygun_degil"]), key=lambda r: r["ad"])
    md.append(f"Aday listesinden çıkarılan (maskenin < %{100 * IZ_UYGULANMA_MIN:.0f}'i doldurulabilir): "
              f"**{len(ud)}** (pozitif {sum(bool(r['satirlar']) for r in ud)}, arka plan "
              f"{sum(not r['satirlar'] for r in ud)})\n")
    if ud:
        md.append("<details><summary>Uygun olmayan v3 kareleri</summary>\n")
        md.extend(f"- `{r['ad']}` ({r['hedef']}, %{100 * r['iz_oran_olc']:.1f})" for r in ud)
        md.append("\n</details>\n")
    md += kopya_md
    md.append("<details><summary>Dolgu uygulanan v3 dosyaları (split, drone'lu mu, doldurulan oran, verici)</summary>\n")
    md.extend(f"- `{r['ad']}` ({r['hedef']}, {'pozitif' if r['satirlar'] else 'arka plan'}, "
              f"%{100 * r['iz_oran']:.1f}, verici `{r['iz_verici_ad']}`)" for r in sec)
    md.append("\n</details>\n")
    return md


def birlestir(kaynaklar, cikti: Path, oran, tohum: int, video_desen, gruplanamayan,
              ek_drone_adlari, uzerine_yaz: bool, kopya_esik: int = VARSAYILAN_KOPYA_ESIK,
              arka_plan_ust: float | None = None, hud_temizle=None, hud_kesisen: str = "koru",
              renk_dengele=None, hud_inpaint: str = VARSAYILAN_HUD_INPAINT, iz_notrle_onek=None,
              iz_fark_esik: float = VARSAYILAN_IZ_FARK_ESIK) -> Path:
    splitler = list(CIKTI_SPLIT_KLASORU)          # öncelik sırası: train > val > test
    # ---- 1. Girdi ve güvenlik kontrolleri (dosya sistemine yazmadan önce) ----
    kaynaklar = [Path(k).resolve() for k in kaynaklar]
    cikti = Path(cikti).resolve()
    if len(oran) != 3 or any(o < 0 for o in oran) or abs(sum(oran) - 1) > 1e-6:
        sys.exit(f"HATA: --oran üç negatif olmayan sayı olmalı ve toplamı 1 olmalı: {oran}")
    if arka_plan_ust is not None and not 0 <= arka_plan_ust < 1:
        sys.exit(f"HATA: --arka-plan-ust 0 ile 1 arasında olmalı (1 hariç): {arka_plan_ust}")
    for k in kaynaklar:
        if not k.is_dir() or not split_klasorleri(k):
            sys.exit(f"HATA: Kaynak bulunamadı ya da YOLO yapısında değil: {k}")
        if _ic_ice(k, cikti):
            sys.exit(f"HATA: Çıktı klasörü ({cikti}) bir kaynakla aynı ya da iç içe: {k}. "
                     "Kaynaklara asla yazılmaz.")
    onekler = [_kaynak_oneki(k) for k in kaynaklar]
    if len(set(onekler)) != len(onekler):
        sys.exit(f"HATA: Kaynak klasör adları (önekler) benzersiz değil: {onekler}")
    desenler = _video_desenleri(video_desen, onekler)
    grupsuz = _kaynak_secenegi(gruplanamayan, onekler, GRUPLANAMAYAN_SECENEKLERI, "orijinal")
    eslemeler = [sinif_eslemesi(k, ek_drone_adlari or []) for k in kaynaklar]
    hud_sec = _kaynak_secenegi(hud_temizle, onekler, HUD_SECENEKLERI, "yok")
    renk_sec = _kaynak_secenegi(renk_dengele, onekler, RENK_SECENEKLERI, "yok")
    hud_aktif = any(h != "yok" for h in hud_sec + renk_sec)
    iz_no = None
    if iz_notrle_onek:
        if _onek_normal(iz_notrle_onek) not in onekler:
            sys.exit(f"HATA: --iz-notrle '{iz_notrle_onek}': bilinmeyen kaynak öneki. Önekler: {onekler}")
        if "evet" not in hud_sec:
            sys.exit("HATA: --iz-notrle için en az bir kaynakta --hud-temizle evet olmalı (B vericileri).")
        iz_no = onekler.index(_onek_normal(iz_notrle_onek))
        if hud_sec[iz_no] != "yok" or renk_sec[iz_no] != "yok":
            sys.exit("HATA: --iz-notrle kaynağına HUD temizliği / renk dengeleme uygulanmamalı.")

    if cikti.exists() and (not cikti.is_dir() or any(cikti.iterdir())):
        if not uzerine_yaz:
            sys.exit(f"HATA: Çıktı klasörü zaten var ve boş değil: {cikti}. "
                     "Üzerine yazmak için --uzerine-yaz verin.")
        if not (cikti / RAPOR_ADI).is_file():
            sys.exit(f"HATA: {cikti} içinde {RAPOR_ADI} yok; bu klasörü bu script üretmemiş "
                     "görünüyor. Güvenlik için silinmedi; elle kontrol edip silin.")
        print(f"--uzerine-yaz: önceki çıktı siliniyor: {cikti}")
        shutil.rmtree(cikti)

    # ---- 2. Plan: her görüntü için grup, üst sınır seçimi, hedef split ----
    print("\n=== Sınıf eşlemesi ===")
    tum = []        # dict: no, split (kaynaktaki), img, grup, desen, ad, (sonra) hedef
    kaynak_say = [Counter() for _ in kaynaklar]
    for no, (k, onek, (drone_idler, adlar)) in enumerate(zip(kaynaklar, onekler, eslemeler)):
        for sid, ad in sorted(adlar.items()):
            durum = "-> 0 (drone)" if sid in drone_idler else "-> SİLİNİR (görüntü arka plan kalır)"
            print(f"  [{onek}] {sid}: {ad!r} {durum}")
        for split, klasor in split_klasorleri(k).items():
            for img in _goruntuler(klasor):
                g, desen = _video_grubu(img.name, desenler[no])
                tum.append({"no": no, "split": split, "img": img, "desen": desen,
                            "grup": f"{onek}/{g}" if g else None, "ad": f"{onek}__{img.name}"})
                kaynak_say[no]["kaynakta"] += 1

    # 2a. Gruplanamayan + 'at'
    kayitlar = []
    for r in tum:
        if not r["grup"] and grupsuz[r["no"]] == "at":
            kaynak_say[r["no"]]["gruplanamayan_atilan"] += 1
        else:
            kayitlar.append(r)

    # 2b. Grup başına üst sınır (desende @UST): doğal ad sırasına göre eşit aralıklı seçim
    grup_kayit = defaultdict(list)
    for r in kayitlar:
        if r["grup"]:
            grup_kayit[r["grup"]].append(r)
    grup_bilgi = {}   # grup -> {kaynakta, secilen, ust, etiket}
    secilen_adlar = set()
    for g, rs in grup_kayit.items():
        desen = rs[0]["desen"]
        secim = esit_aralikli_sec([r["ad"] for r in rs], desen.ust) if desen.ust else \
            {r["ad"] for r in rs}
        secilen_adlar |= secim
        grup_bilgi[g] = {"kaynakta": len(rs), "secilen": len(secim), "ust": desen.ust,
                         "etiket": desen.etiket, "no": rs[0]["no"]}
        kaynak_say[rs[0]["no"]]["ust_sinir_atilan"] += len(rs) - len(secim)
    kayitlar = [r for r in kayitlar if not r["grup"] or r["ad"] in secilen_adlar]

    # Katmanlı bölme: her (kaynak, etiket) katmanı kendi içinde oranlara göre bölünür; böylece
    # her split her kaynaktan ve etiketli (ör. antiuav) kareden oranında pay alır (küçük
    # etiketli sekanslar büyük videoların bıraktığı açığı doldurup test'te yığılmaz).
    videolar = Counter(r["grup"] for r in kayitlar if r["grup"])
    katmanlar = defaultdict(dict)
    for v, n in videolar.items():
        katmanlar[(grup_bilgi[v]["no"], grup_bilgi[v]["etiket"] or "")][v] = n
    video_split = {}
    for katman in sorted(katmanlar):
        video_split.update(video_bol(katmanlar[katman], oran, tohum))
    video_kaynak_split = defaultdict(Counter)   # video -> kaynaktaki eski split dağılımı
    for r in kayitlar:
        r["etiket"] = r["desen"].etiket if r["desen"] else None
        if r["grup"]:
            video_kaynak_split[r["grup"]][r["split"]] += 1
            r["hedef"] = video_split[r["grup"]]
        else:
            secim = grupsuz[r["no"]]
            r["hedef"] = r["split"] if secim == "orijinal" else secim
        r["satirlar"], r["say"] = _etiket_donustur(
            r["img"].parent.parent / "labels" / f"{r['img'].stem}.txt", eslemeler[r["no"]][0])

    # ---- 2b'. HUD temizliği / renk dengeleme (bölmeden sonra; kopya ayıklama işlenmiş kareyle) ----
    hud = None
    if hud_aktif:
        hud = hud_siniflandir_ve_isle(kayitlar, hud_sec, renk_sec, hud_kesisen, cikti / HUD_GECICI,
                                      hud_inpaint)

    # ---- 2c. Split'ler arası kopyalar (ortalama hash, Hamming <= kopya_esik) ----
    # Tüm (seçilmiş) görüntüler hash'lenir. Bir çift, AYNI kaynağın iki video karesi değilse
    # değerlendirilir (aynı video zaten tek split'te; aynı kaynağın farklı videoları arasındaki
    # benzerlik sabit kamera/sahne kaynaklı olabilir, video gruplaması bunu ele alır). Böylece
    # kaynaklar arası (ör. v3 <-> UAV_tv) kopyalar video kareleri dahil yakalanır.
    # Kopya bileşenlerinde train > val > test önceliğiyle en yüksek öncelikli split'tekiler tutulur.
    print(f"\nAlgısal hash hesaplanıyor ({len(kayitlar)} görüntü)...")
    adaylar, hashler = [], []
    for r in kayitlar:
        if r.get("atildi"):
            continue
        h = _ortalama_hash(r.get("islenmis") or r["img"])
        if h is not None and h.strip("0") and h.strip("f"):   # düz renkli görüntüleri atla
            r["ahash"] = h
            adaylar.append(r)
            hashler.append(h)

    def gecerli_cift(a, b):
        return not (a["grup"] and b["grup"] and a["no"] == b["no"])
    ciftler = [(i, j, d) for i, j, d in _yakin_ciftler(hashler, max(kopya_esik, YAKIN_KOPYA_BILGI_ESIK))
               if gecerli_cift(adaylar[i], adaylar[j])]
    ebeveyn = list(range(len(adaylar)))

    def kok(i):
        while ebeveyn[i] != i:
            ebeveyn[i] = ebeveyn[ebeveyn[i]]
            i = ebeveyn[i]
        return i
    for i, j, d in ciftler:
        if d <= kopya_esik:
            ebeveyn[kok(i)] = kok(j)
    bilesenler = defaultdict(list)
    for i, r in enumerate(adaylar):
        bilesenler[kok(i)].append(r)
    atilanlar = []   # (atılan kayıt, tutulan kayıt)
    for grup in bilesenler.values():
        hedefler = {r["hedef"] for r in grup}
        if len(hedefler) < 2:
            continue
        en_iyi = min(hedefler, key=splitler.index)
        tutulan = next(r for r in grup if r["hedef"] == en_iyi)
        for r in grup:
            if r["hedef"] == en_iyi:
                r["kopya_tutulan"] = True
            else:
                r["atildi"] = "kopya"
                atilanlar.append((r, tutulan))
    yakinlar = sorted(((adaylar[i], adaylar[j], d) for i, j, d in ciftler
                       if d > kopya_esik and adaylar[i]["hedef"] != adaylar[j]["hedef"]
                       and not adaylar[i].get("atildi") and not adaylar[j].get("atildi")),
                      key=lambda x: (x[2], x[0]["ad"]))

    # ---- 2d. Arka plan üst sınırı (yalnızca train; yalnızca video DIŞI arka planlar atılır) ----
    arka_plan_atilan, arka_plan_uyari = [], None
    if arka_plan_ust is not None:
        train = [r for r in kayitlar if r["hedef"] == "train" and not r.get("atildi")]
        bos = [r for r in train if not r["satirlar"]]
        n, b = len(train), len(bos)
        if b > arka_plan_ust * n:
            gerekli = math.ceil((b - arka_plan_ust * n) / (1 - arka_plan_ust) - 1e-9)
            adaylar_ap = sorted((r for r in bos if not r["grup"] and not r.get("kopya_tutulan")),
                                key=lambda r: r["ad"])
            if gerekli > len(adaylar_ap):
                arka_plan_uyari = (f"UYARI: train arka plan oranını {arka_plan_ust:.2f}'e indirmek "
                                   f"için {gerekli} görüntü atılmalıydı ama yalnızca "
                                   f"{len(adaylar_ap)} video dışı aday vardı; hepsi atıldı, "
                                   "sınır aşılıyor.")
                print(arka_plan_uyari)
                gerekli = len(adaylar_ap)
            arka_plan_atilan = sorted(random.Random(tohum).sample(adaylar_ap, gerekli),
                                      key=lambda r: r["ad"])
            for r in arka_plan_atilan:
                r["atildi"] = "arka_plan"

    # ---- 2e. İz-nötrleme (EN SON; nihai kare kümesi üzerinde) ----
    iz, iz_kopya_md = None, []
    if iz_no is not None:
        iz = iz_notrle(kayitlar, iz_no, tohum, splitler, cikti / HUD_GECICI, hud_inpaint)
        # Dolgu yeni bir split'ler arası kopya oluşturdu mu? (dolgulu karelerin hash'i yeniden)
        son = [r for r in kayitlar if not r.get("atildi") and (r.get("ahash") or r.get("iz"))]
        for r in son:
            if r.get("iz"):
                r["ahash"] = _ortalama_hash(r["islenmis"])
        son = [r for r in son if r["ahash"]]
        yeni = [(son[i], son[j], d) for i, j, d in _yakin_ciftler([r["ahash"] for r in son], kopya_esik)
                if (son[i].get("iz") or son[j].get("iz")) and son[i]["hedef"] != son[j]["hedef"]
                and gecerli_cift(son[i], son[j])]
        iz_kopya_md = [f"Dolgu sonrası split'ler arası kopya kontrolü (dolgulu karelerin hash'i "
                       f"yeniden, Hamming ≤ {kopya_esik}): **{len(yeni)}** çift.\n"]
        iz_kopya_md += [f"- {d}: `{a['ad']}` ({a['hedef']}) ~ `{b['ad']}` ({b['hedef']})"
                        for a, b, d in yeni[:ORNEK_GOSTER]]
        iz["yeni_kopya"] = len(yeni)

    # ---- 3. Kopyala + etiketleri yaz ----
    for d in CIKTI_SPLIT_KLASORU.values():
        (cikti / d / "images").mkdir(parents=True, exist_ok=True)
        (cikti / d / "labels").mkdir(parents=True, exist_ok=True)
    etiketler = sorted({r["etiket"] for r in kayitlar if r["etiket"]})
    split_say = {s: Counter() for s in splitler}
    grup_say = defaultdict(Counter)              # grup -> {yazilan, kopya_atilan}
    md5_split = defaultdict(set)
    for r in kayitlar:
        if r.get("atildi"):
            kaynak_say[r["no"]][f"{r['atildi']}_atilan"] += 1
            if r["grup"]:
                grup_say[r["grup"]][f"{r['atildi']}_atilan"] += 1
            continue
        hedef, ad, img, satirlar = r["hedef"], r["ad"], r["img"], r["satirlar"]
        d = cikti / CIKTI_SPLIT_KLASORU[hedef]
        veri = (r.get("islenmis") or img).read_bytes()   # işlenmemiş: byte-byte kopya
        r["cikti_yolu"] = d / "images" / ad
        r["cikti_yolu"].write_bytes(veri)
        md5_split[hashlib.md5(veri).hexdigest()].add((hedef, ad))
        (d / "labels" / f"{Path(ad).stem}.txt").write_text(
            "\n".join(satirlar) + ("\n" if satirlar else ""))
        kaynak_say[r["no"]] += r["say"]
        kaynak_say[r["no"]]["goruntu"] += 1
        if r["etiket"]:
            kaynak_say[r["no"]][f"etiket_{r['etiket']}"] += 1
        if r["grup"]:
            grup_say[r["grup"]]["yazilan"] += 1
        ss = split_say[hedef]
        ss["goruntu"] += 1
        ss["kutu"] += len(satirlar)
        ss["arka_plan"] += 0 if satirlar else 1
        ss["video_karesi" if r["grup"] else "video_disi"] += 1
        ss[f"kaynak_{r['no']}"] += 1
        if r["etiket"]:
            ss[f"etiket_{r['etiket']}"] += 1
    capraz_md5 = [sorted(s) for s in md5_split.values() if len({sp for sp, _ in s}) > 1]
    hud_md = hud_dogrula(hud, cikti) if hud else []
    if hud:
        shutil.rmtree(cikti / HUD_GECICI)

    # ---- 4. Rapor ----
    md = ["# Bölünme Raporu\n",
          f"Üretici: `scripts/prepare_data.py --birlestir` · oran (train/val/test) = "
          f"{'/'.join(str(o) for o in oran)} · tohum = {tohum} · kopya eşiği = {kopya_esik} · "
          f"train arka plan üst sınırı = {arka_plan_ust if arka_plan_ust is not None else 'yok'}\n",
          "Kaynaklar salt okunur kullanıldı; dosyalar kopyalandı, adlara `<önek>__` eklendi. "
          "Tek sınıf: `0: drone`. Diğer sınıfların kutuları silindi (görüntü arka plan olarak "
          "kaldı); bozuk ve 0-1 dışı satırlar atıldı.\n",
          "## Kaynaklar ve sınıf eşlemesi\n"]
    satirlar = []
    for no, k in enumerate(kaynaklar):
        drone_idler, adlar = eslemeler[no]
        say = kaynak_say[no]
        esleme = ", ".join(f"{sid}:{ad}{'→0' if sid in drone_idler else '→sil'}"
                           for sid, ad in sorted(adlar.items()))
        silinen = sum(v for kk, v in say.items() if kk.startswith("silinen_sinif_"))
        desen = "<br>".join(repr(ds) for ds in desenler[no]) or "yok"
        satirlar.append([onekler[no], f"`{k}`", esleme, say["kaynakta"], say["goruntu"],
                         say["kutu"], silinen, say["bozuk"], say["disarida"], say["etiketsiz"],
                         say["gruplanamayan_atilan"], say["ust_sinir_atilan"],
                         say["hud_kesisen_atilan"], say["kopya_atilan"], say["arka_plan_atilan"],
                         desen, grupsuz[no], f"{hud_sec[no]} / {renk_sec[no]}"])
    md.append(_md_tablo(["önek", "yol", "sınıf eşlemesi", "kaynaktaki görüntü",
                         "kopyalanan görüntü", "drone kutusu", "silinen kutu (diğer sınıf)",
                         "bozuk satır", "0-1 dışı", "etiketsiz görüntü",
                         "gruplanamayan (atılan)", "üst sınırla atılan", "HUD-kesişen atılan",
                         "kopya diye atılan", "arka plan kırpmada atılan",
                         "video desenleri (@üst sınır, #etiket)", "gruplanamayanlar",
                         "HUD temizle / renk dengele"], satirlar) + "\n")

    md.append("## Video / sekans → split\n")
    if video_split:
        def grup_satiri(v):
            gb, gs = grup_bilgi[v], grup_say[v]
            return [v, gb["etiket"] or "", video_split[v], gs["yazilan"], gb["kaynakta"],
                    gb["ust"] or "∞", gb["kaynakta"] - gb["secilen"], gs["hud_kesisen_atilan"],
                    gs["kopya_atilan"],
                    ", ".join(f"{s}:{n}" for s, n in sorted(video_kaynak_split[v].items()))]
        basliklar = ["video", "etiket", "yeni split", "çıktıdaki kare", "kaynaktaki kare",
                     "üst sınır", "üst sınırla atılan", "HUD-kesişen atılan", "kopya diye atılan",
                     "seçilenlerin kaynaktaki split'i"]
        sirali = sorted(videolar, key=lambda v: (-videolar[v], v))
        etiketsiz_g = [v for v in sirali if not grup_bilgi[v]["etiket"]]
        if etiketsiz_g:
            md.append(_md_tablo(basliklar, [grup_satiri(v) for v in etiketsiz_g]) + "\n")
        for et in etiketler:
            gruplar = [v for v in sirali if grup_bilgi[v]["etiket"] == et]
            md.append(f"### Etiket `{et}`: {len(gruplar)} sekans (özet)\n")
            ozet = []
            for s in splitler:
                gs_ = [v for v in gruplar if video_split[v] == s]
                ozet.append([s, len(gs_), sum(grup_say[v]["yazilan"] for v in gs_),
                             sum(grup_bilgi[v]["kaynakta"] for v in gs_)])
            ozet.append(["TOPLAM", len(gruplar), sum(r[2] for r in ozet),
                         sum(r[3] for r in ozet)])
            md.append(_md_tablo(["split", "sekans", "çıktıdaki kare", "kaynaktaki kare"],
                                ozet) + "\n")
            md.append(f"<details><summary>{et}: tüm sekanslar</summary>\n")
            md.append(_md_tablo(basliklar, [grup_satiri(v) for v in gruplar]) + "\n")
            md.append("</details>\n")
        vtop = sum(videolar.values())
        vsplit = Counter()
        for v, s in video_split.items():
            vsplit[s] += videolar[v]
        md.append("Video kareleri oranı (üst sınır sonrası, kopya ayıklama öncesi; hedef → "
                  "gerçekleşen): " + ", ".join(
                      f"{s} {o:.2f} → {vsplit[s] / vtop:.3f} ({vsplit[s]} kare)"
                      for s, o in zip(splitler, oran)) + "\n")
        md.append("Bölme katmanlıdır: her (kaynak, etiket) katmanı kendi içinde ayrı bölündü.\n")
        for (no, et) in sorted(katmanlar):
            ks = Counter()
            for v, n in katmanlar[(no, et)].items():
                ks[video_split[v]] += n
            kt = sum(ks.values())
            md.append(f"- {onekler[no]}{' #' + et if et else ''}: {len(katmanlar[(no, et)])} grup, "
                      + ", ".join(f"{s} {ks[s]} ({ks[s] / kt:.3f})" for s in splitler))
        md.append("")
    else:
        md.append("Video karesi bulunamadı (desen hiçbir dosyayla eşleşmedi).\n")

    md.append("## Split toplamları\n")
    gtop = sum(s["goruntu"] for s in split_say.values()) or 1

    def oran_str(pay, payda):
        return f"{pay / payda:.3f}" if payda else "-"
    bas = (["split", "görüntü", "oran", "kutu", "arka plan (boş etiket)", "arka plan oranı",
            "video karesi", "video dışı"] + [f"{o}" for o in onekler]
           + [x for et in etiketler for x in (f"{et} karesi", f"{et} oranı")])
    satirlar = []
    toplam = Counter()
    for s, c in split_say.items():
        toplam += c
        satirlar.append([s, c["goruntu"], oran_str(c["goruntu"], gtop), c["kutu"], c["arka_plan"],
                         oran_str(c["arka_plan"], c["goruntu"]), c["video_karesi"], c["video_disi"]]
                        + [c[f"kaynak_{no}"] for no in range(len(kaynaklar))]
                        + [x for et in etiketler for x in (c[f"etiket_{et}"],
                                                           oran_str(c[f"etiket_{et}"], c["goruntu"]))])
    satirlar.append(["TOPLAM", toplam["goruntu"], "1.000", toplam["kutu"], toplam["arka_plan"],
                     oran_str(toplam["arka_plan"], toplam["goruntu"]), toplam["video_karesi"],
                     toplam["video_disi"]]
                    + [toplam[f"kaynak_{no}"] for no in range(len(kaynaklar))]
                    + [x for et in etiketler for x in (toplam[f"etiket_{et}"],
                                                       oran_str(toplam[f"etiket_{et}"], toplam["goruntu"]))])
    md.append(_md_tablo(bas, satirlar) + "\n")
    for et in etiketler:
        for no in range(len(kaynaklar)):
            n_et = kaynak_say[no][f"etiket_{et}"]
            if n_et:
                md.append(f"Etiket `{et}`: {onekler[no]} çıktısındaki {kaynak_say[no]['goruntu']} "
                          f"görüntünün {n_et} tanesi (**{n_et / kaynak_say[no]['goruntu']:.3f}**); "
                          f"tüm çıktının {oran_str(toplam[f'etiket_{et}'], toplam['goruntu'])}'ü.\n")

    if hud:
        md += hud_rapor(hud, hud_sec, renk_sec, hud_kesisen, onekler, splitler) + hud_md
    if iz:
        md += iz_rapor(iz, iz_fark_esik, onekler[iz_no], iz_kopya_md)
    md.append("## Split'ler arası kopyalar\n")
    md.append(f"{AHASH_BOYUT}x{AHASH_BOYUT} gri ortalama hash ile Hamming mesafesi <= {kopya_esik} "
              "olan split'ler arası kopyalardan train > val > test önceliğiyle yalnızca biri tutuldu "
              "(düz renkli görüntüler hariç). Karşılaştırılan çiftler: aynı kaynağın iki video "
              "karesi DIŞINDAKİ tüm çiftler (kaynaklar arası çiftler video kareleri dahil). "
              f"Atılan görüntü sayısı: **{len(atilanlar)}** (video karesi: "
              f"{sum(1 for r, _ in atilanlar if r['grup'])}; kaynaklar arası: "
              f"{sum(1 for r, t in atilanlar if r['no'] != t['no'])})\n")
    if atilanlar:
        md.append(_md_tablo(["atılan (kaynak split → hedef)", "tutulan (hedef split)"], [
            [f"`{r['ad']}` ({r['split']} → {r['hedef']})", f"`{t['ad']}` ({t['hedef']})"]
            for r, t in sorted(atilanlar, key=lambda x: x[0]["ad"])]) + "\n")
    md.append(f"Eşiğe yakın, farklı split'lerde kalan çiftler (Hamming {kopya_esik + 1}–"
              f"{YAKIN_KOPYA_BILGI_ESIK}; ATILMADI, gözle incelenmeli): **{len(yakinlar)}**\n")
    if yakinlar:
        md.append(_md_tablo(["mesafe", "görüntü 1 (split)", "görüntü 2 (split)"], [
            [d, f"`{a['ad']}` ({a['hedef']})", f"`{b['ad']}` ({b['hedef']})"]
            for a, b, d in yakinlar[:3 * ORNEK_GOSTER]]) + "\n")
        if len(yakinlar) > 3 * ORNEK_GOSTER:
            md.append(f"... (+{len(yakinlar) - 3 * ORNEK_GOSTER} çift daha)\n")
    md.append(f"Son kontrol — çıktıda birebir aynı dosya içeriğinin (md5) birden fazla split'te "
              f"bulunduğu grup sayısı: **{len(capraz_md5)}**\n")
    for grup in capraz_md5[:ORNEK_GOSTER]:
        md.append("- " + " = ".join(f"{sp}/{ad}" for sp, ad in grup))

    md.append("## Arka plan üst sınırı (yalnızca train)\n")
    if arka_plan_ust is None:
        md.append("Uygulanmadı (--arka-plan-ust verilmedi).\n")
    else:
        md.append(f"Sınır: train'de arka plan oranı <= {arka_plan_ust:.2f}. Bölme ve kopya "
                  "ayıklamadan SONRA, yalnızca train'deki video DIŞI arka plan görüntülerinden "
                  f"tohum {tohum} ile rastgele seçilerek atıldı (video karelerine ve split'ler "
                  "arası kopya bileşeninde tutulan görüntülere dokunulmadı; val/test'e "
                  f"dokunulmadı). Atılan: **{len(arka_plan_atilan)}**\n")
        if arka_plan_uyari:
            md.append(f"**{arka_plan_uyari}**\n")
        if arka_plan_atilan:
            md.append("<details><summary>Atılan arka plan dosyaları</summary>\n")
            md.extend(f"- `{r['img'].relative_to(kaynaklar[r['no']].parent)}`"
                      for r in arka_plan_atilan)
            md.append("\n</details>\n")
    metin = "\n".join(md) + "\n"
    (cikti / RAPOR_ADI).write_text(metin)
    print("\n" + re.sub(r"<details>.*?</details>\n", "(ayrıntılı liste raporda)\n", metin,
                        flags=re.S))
    print(f"Rapor yazıldı: {cikti / RAPOR_ADI}")
    return cikti


def main():
    ap = argparse.ArgumentParser(description="YOLO drone veri setini kontrol eder.")
    ap.add_argument("--dataset", type=Path, default=VARSAYILAN_DATASET,
                    help=f"Veri seti kök klasörü (varsayılan: {VARSAYILAN_DATASET})")
    ap.add_argument("--tek-sinif", action="store_true",
                    help="Tüm sınıf id'lerini 0 yap (tek başına kuru çalıştırma yapar)")
    ap.add_argument("--onayla", action="store_true",
                    help="--tek-sinif ile birlikte: dosyaları gerçekten yerinde değiştir")
    b = ap.add_argument_group("birleştirme modu (--birlestir)")
    b.add_argument("--birlestir", action="store_true",
                   help="Kaynak setleri tek sınıflı yeni bir sete kopyala ve video bazında böl")
    b.add_argument("--kaynak", type=Path, action="append",
                   help="Ham kaynak set klasörü (data.yaml + train/valid/test). Tekrarlanabilir. "
                        "Kaynaklara asla yazılmaz.")
    b.add_argument("--cikti", type=Path, help="Yeni set klasörü (ör. ../datasets/drone)")
    b.add_argument("--oran", type=float, nargs=3, default=list(VARSAYILAN_ORAN),
                   metavar=("TRAIN", "VAL", "TEST"),
                   help="Video kareleri için hedef oran (varsayılan: 0.7 0.2 0.1)")
    b.add_argument("--tohum", type=int, default=VARSAYILAN_TOHUM,
                   help=f"Eşit boyutlu videoların sırası için tohum (varsayılan: {VARSAYILAN_TOHUM})")
    b.add_argument("--video-desen", action="append",
                   help="Video karesi regex'i (tam dosya adında aranır), tekrarlanabilir: "
                        "[ONEK=]REGEX[->SABIT_AD][@UST][#ETIKET]. 1. yakalama grubu video adıdır; "
                        "'->SABIT_AD' grup adını verir (\\1 gibi geri başvuru kullanılabilir); "
                        "'@UST' grup başına en fazla UST kare (eşit aralıklı seçim); '#ETIKET' "
                        "raporda oranı yazılacak etiket. ONEK (kaynak klasör adı) verilmezse önekli deseni olmayan tüm "
                        "kaynaklara uygulanır; 'yok' = gruplama yok. Varsayılan: "
                        + "; ".join(r + (f"->{a}" if a else "") for r, a in VARSAYILAN_VIDEO_DESENLERI))
    b.add_argument("--gruplanamayan", action="append",
                   help="Desene uymayan görüntüler: [ONEK=]{orijinal,train,val,test,at} "
                        "(varsayılan: orijinal = kaynaktaki split'inde kalır; at = hiç alınmaz)")
    b.add_argument("--drone-sinif", action="append",
                   help="Drone (0) sayılacak ek sınıf adı (tekrarlanabilir), ör. mavic")
    b.add_argument("--kopya-esik", type=int, default=VARSAYILAN_KOPYA_ESIK,
                   help="Split'ler arası kopya sayılacak en büyük ortalama-hash Hamming mesafesi "
                        f"(varsayılan: {VARSAYILAN_KOPYA_ESIK} = birebir aynı hash)")
    b.add_argument("--arka-plan-ust", type=float,
                   help="train'de arka plan (boş etiket) oranı üst sınırı, ör. 0.30. Bölme ve kopya "
                        "ayıklamadan sonra, sınır aşılıyorsa train'deki video DIŞI arka planlardan "
                        "tohumla rastgele atar. val/test'e dokunulmaz. (varsayılan: sınır yok)")
    b.add_argument("--hud-temizle", action="append",
                   help="[ONEK=]{yok,evet}: kare başına ekran düzeni (A = Anti-UAV, B = cihaz HUD'u) "
                        "kenar şablon skoruyla sınıflandırılır, HUD maskesi (HUD_* geometrisi) "
                        "drone kutusu + 4 px hariç inpaint edilir (--hud-inpaint). Yalnızca çıktıya.")
    b.add_argument("--hud-kesisen", choices=("koru", "at"), default="koru",
                   help="Drone kutusu (pay dahil) HUD maskesiyle kesişen kareler: 'at' = atılır, "
                        "'koru' = tutulur, kutu inpaint dışında kalır (varsayılan: koru)")
    b.add_argument("--hud-inpaint", choices=HUD_INPAINT_YONTEMLERI, default=VARSAYILAN_HUD_INPAINT,
                   help="HUD (ve iz-nötrleme) inpaint yöntemi: ns (cv2.INPAINT_NS) ya da telea "
                        "(cv2.INPAINT_TELEA). Not: ortalama görüntü testinde TELEA HUD olmayan "
                        "bölgede de ~+1 seviye parlaklık sapması üretir; NS üretmez. "
                        f"(varsayılan: {VARSAYILAN_HUD_INPAINT})")
    b.add_argument("--renk-dengele", action="append",
                   help="[ONEK=]{yok,gri-dunya}: gri dünya beyaz dengesi YALNIZCA B düzeni "
                        "karelerine (düzen sınıflandırması belirler). Yalnızca çıktıya.")
    b.add_argument("--iz-notrle", metavar="ONEK",
                   help="B düzeni dolgu izini (B maskesinin tamamı) bu kaynağın karelerinin bir alt "
                        "kümesine de uygula; split başına iz taşıyan / taşımayan drone oranları "
                        "eşitlenir. En son adım (nihai küme). --hud-temizle gerektirir.")
    b.add_argument("--iz-fark-esik", type=float, default=VARSAYILAN_IZ_FARK_ESIK,
                   help="İz taşıyan / taşımayan drone oranı farkı kabul eşiği "
                        f"(varsayılan: {VARSAYILAN_IZ_FARK_ESIK})")
    b.add_argument("--uzerine-yaz", action="store_true",
                   help="Çıktı klasörü bu script'in önceki çıktısıysa silip yeniden üret")
    args = ap.parse_args()

    if args.birlestir:
        if not args.kaynak or not args.cikti:
            sys.exit("HATA: --birlestir için en az bir --kaynak ve --cikti gerekli.")
        if args.tek_sinif or args.onayla:
            sys.exit("HATA: --birlestir zaten tek sınıf üretir; --tek-sinif/--onayla ile kullanılmaz.")
        cikti = birlestir(args.kaynak, args.cikti, args.oran, args.tohum, args.video_desen,
                          args.gruplanamayan, args.drone_sinif, args.uzerine_yaz,
                          args.kopya_esik, args.arka_plan_ust, args.hud_temizle,
                          args.hud_kesisen, args.renk_dengele, args.hud_inpaint, args.iz_notrle,
                          args.iz_fark_esik)
        print("\n\n########## Çıktı üzerinde otomatik doğrulama ##########")
        rapor_bas(cikti, splitleri_tara(cikti))
        return
    if any([args.kaynak, args.cikti, args.video_desen, args.gruplanamayan, args.drone_sinif,
            args.uzerine_yaz, args.arka_plan_ust is not None, args.hud_temizle,
            args.renk_dengele, args.hud_kesisen != "koru", args.hud_inpaint != VARSAYILAN_HUD_INPAINT,
            args.iz_notrle, args.iz_fark_esik != VARSAYILAN_IZ_FARK_ESIK]):
        sys.exit("HATA: --kaynak/--cikti/--video-desen/--gruplanamayan/--drone-sinif/--uzerine-yaz/--arka-plan-ust/--hud-*/--renk-dengele/--iz-* sadece "
                 "--birlestir ile kullanılır.")

    dataset = args.dataset
    if not dataset.is_dir():
        sys.exit(f"HATA: Veri seti klasörü bulunamadı: {dataset.resolve()}\n"
                 "Önce veri setini indirin: python scripts/download_data.py "
                 "(ya da Drive'dan ../datasets/drone içine kopyalayın).")
    if not split_klasorleri(dataset):
        sys.exit(f"HATA: {dataset.resolve()} içinde train/, valid/ (ya da val/) veya test/ "
                 "altında 'images/' klasörü bulunamadı. Beklenen YOLO yapısı:\n"
                 "  <dataset>/train/images, <dataset>/train/labels, "
                 "<dataset>/valid/images, ...")
    if args.onayla and not args.tek_sinif:
        sys.exit("HATA: --onayla sadece --tek-sinif ile birlikte kullanılır.")

    tarama = splitleri_tara(dataset)
    rapor_bas(dataset, tarama)
    if args.tek_sinif:
        tek_sinif_yap(tarama, args.onayla)


if __name__ == "__main__":
    main()
