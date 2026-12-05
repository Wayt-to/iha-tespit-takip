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
      yeniden bölünür (her video tek bir split'e; sızıntı önlenir). Gruplanamayan görüntüler
      kaynaktaki orijinal split'lerinde kalır (ya da --gruplanamayan ile tek bir split'e gider).
    * Video dışı görüntülerde split'ler arası kopyalar (16x16 ortalama hash, Hamming mesafesi
      <= --kopya-esik, varsayılan 0) bulunur; train > val > test önceliğiyle yalnızca biri
      tutulur. Eşiğe yakın (atılmayan) çiftler incelenmek üzere raporda listelenir.
    * Dosya adlarına kaynak öneki eklenir; <cikti>/BOLUNME_RAPORU.md yazılır; sonunda
      çıktı üzerinde normal doğrulama otomatik çalışır.

Not: data/data.yaml bu script tarafından ÜRETİLMEZ (scripts/download_data.py üretir).

Çalıştırma (repo kökünden):
    python scripts/prepare_data.py --dataset ../datasets/drone
    python scripts/prepare_data.py --dataset ../datasets/drone --tek-sinif            # kuru çalıştırma
    python scripts/prepare_data.py --dataset ../datasets/drone --tek-sinif --onayla   # yerinde değiştirir
    python scripts/prepare_data.py --birlestir --kaynak ../datasets/raw/drone-vs-bird-v3 \
        [--kaynak ../datasets/aday/X ...] --cikti ../datasets/drone \
        [--oran 0.7 0.2 0.1] [--tohum 42] [--video-desen [ONEK=]REGEX[->AD] ...] \
        [--gruplanamayan [ONEK=]{orijinal,train,val,test}] [--drone-sinif AD ...] [--kopya-esik 0] \
        [--uzerine-yaz]
    Örnek (UAV_tv'nin gruplanamayan kareleri train'e, kendi sekans deseniyle):
        ... --kaynak ../datasets/aday/uav_tv --gruplanamayan uav_tv=train \
            --video-desen 'uav_tv=<REGEX, 1. grup = sekans adı>'
    (ONEK = kaynak klasör adı, harf/rakam dışı karakterler '-' yapılır.)

Notebook'tan da kullanılabilir: `from prepare_data import kutulari_oku, split_klasorleri`.
"""

import argparse
import hashlib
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
GRUPLANAMAYAN_SECENEKLERI = ("orijinal", "train", "val", "test")
AHASH_BOYUT = 16             # split'ler arası kopya tespiti: 16x16 gri ortalama hash
VARSAYILAN_KOPYA_ESIK = 0    # bu Hamming mesafesine kadar olanlar kopya sayılıp atılır
YAKIN_KOPYA_BILGI_ESIK = 4   # bundan küçük/eşit (ama atılmayan) split'ler arası çiftler raporda listelenir
VARSAYILAN_ORAN = (0.7, 0.2, 0.1)
VARSAYILAN_TOHUM = 42
CIKTI_SPLIT_KLASORU = {"train": "train", "val": "valid", "test": "test"}
RAPOR_ADI = "BOLUNME_RAPORU.md"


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


def _kaynak_oneki(kaynak: Path) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", kaynak.name).strip("-") or "kaynak"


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


def _video_desenleri(desenler, onekler) -> list:
    """--video-desen değerlerini kaynak başına [(regex, sabit_ad|None), ...] listesine çevirir.
    Biçim: [ONEK=]REGEX[->SABIT_GRUP_ADI]. ONEK= yoksa önek verilmemiş tüm kaynaklara uygulanır.
    REGEX 'yok' ise o kaynakta video gruplaması yapılmaz. Hiç verilmeyen kaynak varsayılanı alır."""
    ozel = defaultdict(list)
    genel = []
    for d in desenler or []:
        hedef = None
        bas, esit, kalan = d.partition("=")
        if esit and bas in onekler:
            hedef, d = bas, kalan
        regex, ok, sabit = d.rpartition("->") if "->" in d else (d, "", "")
        oge = None if regex.strip().lower() == "yok" else (re.compile(regex), sabit or None)
        if oge and oge[1] is None and oge[0].groups == 0:
            sys.exit(f"HATA: --video-desen '{d}': yakalama grubu yok; ya '(...)' ile video adını "
                     "yakalayın ya da '->SABIT_AD' ile tüm eşleşmelere tek grup adı verin.")
        (ozel[hedef] if hedef else genel).append(oge)
    sonuc = []
    for onek in onekler:
        liste = ozel.get(onek) or genel or [(re.compile(r), a) for r, a in VARSAYILAN_VIDEO_DESENLERI]
        sonuc.append([o for o in liste if o is not None])
    return sonuc


def _kaynak_secenegi(degerler, onekler, gecerli, varsayilan) -> list:
    """[ONEK=]DEGER biçimli tekrarlanabilir seçeneği kaynak başına değere çevirir."""
    genel, ozel = varsayilan, {}
    for d in degerler or []:
        bas, esit, kalan = d.partition("=")
        hedef, deger = (bas, kalan) if esit else (None, d)
        if hedef is not None and hedef not in onekler:
            sys.exit(f"HATA: '{d}': bilinmeyen kaynak öneki '{hedef}'. Önekler: {onekler}")
        if deger not in gecerli:
            sys.exit(f"HATA: '{d}': geçersiz değer; seçenekler: {gecerli}")
        if hedef:
            ozel[hedef] = deger
        else:
            genel = deger
    return [ozel.get(o, genel) for o in onekler]


def _video_grubu(ad: str, desenler) -> str | None:
    for regex, sabit in desenler:
        m = regex.search(ad)
        if m:
            return sabit or m.group(1)
    return None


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


def birlestir(kaynaklar, cikti: Path, oran, tohum: int, video_desen, gruplanamayan,
              ek_drone_adlari, uzerine_yaz: bool, kopya_esik: int = VARSAYILAN_KOPYA_ESIK) -> Path:
    splitler = list(CIKTI_SPLIT_KLASORU)          # öncelik sırası: train > val > test
    # ---- 1. Girdi ve güvenlik kontrolleri (dosya sistemine yazmadan önce) ----
    kaynaklar = [Path(k).resolve() for k in kaynaklar]
    cikti = Path(cikti).resolve()
    if len(oran) != 3 or any(o < 0 for o in oran) or abs(sum(oran) - 1) > 1e-6:
        sys.exit(f"HATA: --oran üç negatif olmayan sayı olmalı ve toplamı 1 olmalı: {oran}")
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

    if cikti.exists() and (not cikti.is_dir() or any(cikti.iterdir())):
        if not uzerine_yaz:
            sys.exit(f"HATA: Çıktı klasörü zaten var ve boş değil: {cikti}. "
                     "Üzerine yazmak için --uzerine-yaz verin.")
        if not (cikti / RAPOR_ADI).is_file():
            sys.exit(f"HATA: {cikti} içinde {RAPOR_ADI} yok; bu klasörü bu script üretmemiş "
                     "görünüyor. Güvenlik için silinmedi; elle kontrol edip silin.")
        print(f"--uzerine-yaz: önceki çıktı siliniyor: {cikti}")
        shutil.rmtree(cikti)

    # ---- 2. Plan: her görüntü için hedef split ----
    print("\n=== Sınıf eşlemesi ===")
    kayitlar = []   # dict: no, split (kaynaktaki), img, grup, hedef, ad
    for no, (k, onek, (drone_idler, adlar)) in enumerate(zip(kaynaklar, onekler, eslemeler)):
        for sid, ad in sorted(adlar.items()):
            durum = "-> 0 (drone)" if sid in drone_idler else "-> SİLİNİR (görüntü arka plan kalır)"
            print(f"  [{onek}] {sid}: {ad!r} {durum}")
        for split, klasor in split_klasorleri(k).items():
            for img in _goruntuler(klasor):
                g = _video_grubu(img.name, desenler[no])
                kayitlar.append({"no": no, "split": split, "img": img,
                                 "grup": f"{onek}/{g}" if g else None,
                                 "ad": f"{onek}__{img.name}"})

    videolar = Counter(r["grup"] for r in kayitlar if r["grup"])
    video_split = video_bol(videolar, oran, tohum) if videolar else {}
    video_kaynak_split = defaultdict(Counter)   # video -> kaynaktaki eski split dağılımı
    for r in kayitlar:
        if r["grup"]:
            video_kaynak_split[r["grup"]][r["split"]] += 1
            r["hedef"] = video_split[r["grup"]]
        else:
            secim = grupsuz[r["no"]]
            r["hedef"] = r["split"] if secim == "orijinal" else secim

    # Video dışı görüntülerde split'ler arası kopya (ortalama hash, Hamming <= kopya_esik):
    # kopya bileşenlerinde train > val > test önceliğiyle en yüksek öncelikli split'tekiler tutulur.
    print("\nVideo dışı görüntülerde algısal hash hesaplanıyor...")
    adaylar, hashler = [], []
    for r in kayitlar:
        if not r["grup"]:
            h = _ortalama_hash(r["img"])
            if h is not None and h.strip("0") and h.strip("f"):   # düz renkli görüntüleri atla
                adaylar.append(r)
                hashler.append(h)
    ciftler = _yakin_ciftler(hashler, max(kopya_esik, YAKIN_KOPYA_BILGI_ESIK))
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
            if r["hedef"] != en_iyi:
                r["atildi"] = True
                atilanlar.append((r, tutulan))
    yakinlar = sorted(((adaylar[i], adaylar[j], d) for i, j, d in ciftler
                       if d > kopya_esik and adaylar[i]["hedef"] != adaylar[j]["hedef"]
                       and not adaylar[i].get("atildi") and not adaylar[j].get("atildi")),
                      key=lambda x: (x[2], x[0]["ad"]))

    # ---- 3. Kopyala + etiketleri dönüştür ----
    for d in CIKTI_SPLIT_KLASORU.values():
        (cikti / d / "images").mkdir(parents=True, exist_ok=True)
        (cikti / d / "labels").mkdir(parents=True, exist_ok=True)
    kaynak_say = [Counter() for _ in kaynaklar]
    split_say = {s: Counter() for s in splitler}
    md5_split = defaultdict(set)
    for r in kayitlar:
        if r.get("atildi"):
            kaynak_say[r["no"]]["kopya_atilan"] += 1
            continue
        hedef, ad, img = r["hedef"], r["ad"], r["img"]
        d = cikti / CIKTI_SPLIT_KLASORU[hedef]
        veri = img.read_bytes()
        (d / "images" / ad).write_bytes(veri)
        md5_split[hashlib.md5(veri).hexdigest()].add((hedef, ad))
        satirlar, say = _etiket_donustur(img.parent.parent / "labels" / f"{img.stem}.txt",
                                         eslemeler[r["no"]][0])
        (d / "labels" / f"{Path(ad).stem}.txt").write_text(
            "\n".join(satirlar) + ("\n" if satirlar else ""))
        kaynak_say[r["no"]] += say
        kaynak_say[r["no"]]["goruntu"] += 1
        ss = split_say[hedef]
        ss["goruntu"] += 1
        ss["kutu"] += len(satirlar)
        ss["arka_plan"] += 0 if satirlar else 1
        ss["video_karesi" if r["grup"] else "video_disi"] += 1
    capraz_md5 = [sorted(s) for s in md5_split.values() if len({sp for sp, _ in s}) > 1]

    # ---- 4. Rapor ----
    md = ["# Bölünme Raporu\n",
          f"Üretici: `scripts/prepare_data.py --birlestir` · oran (train/val/test) = "
          f"{'/'.join(str(o) for o in oran)} · tohum = {tohum}\n",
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
        desen = "<br>".join(f"`{rx.pattern}`" + (f" → `{s}`" if s else "")
                            for rx, s in desenler[no]) or "yok"
        satirlar.append([onekler[no], f"`{k}`", esleme, say["goruntu"], say["kutu"], silinen,
                         say["bozuk"], say["disarida"], say["etiketsiz"], say["kopya_atilan"],
                         desen, grupsuz[no]])
    md.append(_md_tablo(["önek", "yol", "sınıf eşlemesi", "kopyalanan görüntü", "drone kutusu",
                         "silinen kutu (diğer sınıf)", "bozuk satır", "0-1 dışı",
                         "etiketsiz görüntü", "kopya diye atılan", "video desenleri",
                         "gruplanamayanlar"], satirlar) + "\n")

    md.append("## Video → split\n")
    if video_split:
        satirlar = [[v, video_split[v], videolar[v],
                     ", ".join(f"{s}:{n}" for s, n in sorted(video_kaynak_split[v].items()))]
                    for v in sorted(videolar, key=lambda v: (-videolar[v], v))]
        md.append(_md_tablo(["video", "yeni split", "kare", "kaynaktaki eski dağılım"],
                            satirlar) + "\n")
        vtop = sum(videolar.values())
        vsplit = Counter()
        for v, s in video_split.items():
            vsplit[s] += videolar[v]
        md.append("Video kareleri oranı (hedef → gerçekleşen): " + ", ".join(
            f"{s} {o:.2f} → {vsplit[s] / vtop:.3f} ({vsplit[s]} kare)"
            for s, o in zip(splitler, oran)) + "\n")
    else:
        md.append("Video karesi bulunamadı (desen hiçbir dosyayla eşleşmedi).\n")

    md.append("## Split toplamları\n")
    gtop = sum(s["goruntu"] for s in split_say.values()) or 1
    satirlar = [[s, c["goruntu"], f"{c['goruntu'] / gtop:.3f}", c["kutu"], c["arka_plan"],
                 c["video_karesi"], c["video_disi"]] for s, c in split_say.items()]
    satirlar.append(["TOPLAM", gtop, "1.000", sum(c["kutu"] for c in split_say.values()),
                     sum(c["arka_plan"] for c in split_say.values()),
                     sum(c["video_karesi"] for c in split_say.values()),
                     sum(c["video_disi"] for c in split_say.values())])
    md.append(_md_tablo(["split", "görüntü", "oran", "kutu", "arka plan (boş etiket)",
                         "video karesi", "video dışı"], satirlar) + "\n")

    md.append("## Split'ler arası kopyalar\n")
    md.append(f"Video dışı görüntülerde {AHASH_BOYUT}x{AHASH_BOYUT} gri ortalama hash ile Hamming "
              f"mesafesi <= {kopya_esik} olan split'ler arası kopyalardan train > val > test "
              f"önceliğiyle yalnızca biri tutuldu (düz renkli görüntüler hariç). "
              f"Atılan görüntü sayısı: **{len(atilanlar)}**\n")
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
    metin = "\n".join(md) + "\n"
    (cikti / RAPOR_ADI).write_text(metin)
    print("\n" + metin)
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
                   help="Video karesi regex'i, tekrarlanabilir: [ONEK=]REGEX[->SABIT_AD]. "
                        "1. yakalama grubu video adıdır; '->SABIT_AD' tüm eşleşmeleri tek gruba "
                        "koyar. ONEK (kaynak klasör adı) verilmezse önekli deseni olmayan tüm "
                        "kaynaklara uygulanır; 'yok' = gruplama yok. Varsayılan: "
                        + "; ".join(r + (f"->{a}" if a else "") for r, a in VARSAYILAN_VIDEO_DESENLERI))
    b.add_argument("--gruplanamayan", action="append",
                   help="Desene uymayan görüntüler: [ONEK=]{orijinal,train,val,test} "
                        "(varsayılan: orijinal = kaynaktaki split'inde kalır)")
    b.add_argument("--drone-sinif", action="append",
                   help="Drone (0) sayılacak ek sınıf adı (tekrarlanabilir), ör. mavic")
    b.add_argument("--kopya-esik", type=int, default=VARSAYILAN_KOPYA_ESIK,
                   help="Split'ler arası kopya sayılacak en büyük ortalama-hash Hamming mesafesi "
                        f"(varsayılan: {VARSAYILAN_KOPYA_ESIK} = birebir aynı hash)")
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
                          args.kopya_esik)
        print("\n\n########## Çıktı üzerinde otomatik doğrulama ##########")
        rapor_bas(cikti, splitleri_tara(cikti))
        return
    if any([args.kaynak, args.cikti, args.video_desen, args.gruplanamayan, args.drone_sinif,
            args.uzerine_yaz]):
        sys.exit("HATA: --kaynak/--cikti/--video-desen/--gruplanamayan/--drone-sinif/--uzerine-yaz sadece "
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
