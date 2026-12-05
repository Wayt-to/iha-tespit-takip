"""SAHİBİ: Kişi 1 (Veri)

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

Not: data/data.yaml bu script tarafından ÜRETİLMEZ (scripts/download_data.py üretir).

Çalıştırma (repo kökünden):
    python scripts/prepare_data.py --dataset ../datasets/drone
    python scripts/prepare_data.py --dataset ../datasets/drone --tek-sinif            # kuru çalıştırma
    python scripts/prepare_data.py --dataset ../datasets/drone --tek-sinif --onayla   # yerinde değiştirir

Notebook'tan da kullanılabilir: `from prepare_data import kutulari_oku, split_klasorleri`.
"""

import argparse
import sys
from collections import Counter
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


def main():
    ap = argparse.ArgumentParser(description="YOLO drone veri setini kontrol eder.")
    ap.add_argument("--dataset", type=Path, default=VARSAYILAN_DATASET,
                    help=f"Veri seti kök klasörü (varsayılan: {VARSAYILAN_DATASET})")
    ap.add_argument("--tek-sinif", action="store_true",
                    help="Tüm sınıf id'lerini 0 yap (tek başına kuru çalıştırma yapar)")
    ap.add_argument("--onayla", action="store_true",
                    help="--tek-sinif ile birlikte: dosyaları gerçekten yerinde değiştir")
    args = ap.parse_args()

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
