"""SAHİBİ: Kişi 2 (Model)

Eğitilmiş modelleri ayrı tutulan TEST kümesinde değerlendirir.

Üretilenler:
  results/metrics/metrics.csv          model,mAP50,mAP50-95,precision,recall,fps  (test kümesi, sözleşme)
  results/metrics/kaynak_metrikleri.csv test metrikleri kaynağa göre (drone-vs-bird-v3 / uav-tv)
  results/metrics/boyut_metrikleri.csv  COCO boyut aralıklarına göre AP50 ve conf=0,25'te duyarlılık;
                                        olcek=orijinal (COCO, orijinal piksel) ve olcek=640 (modelin
                                        gördüğü 640 px eşdeğeri; Bölüm 3'teki %43,8 ile aynı tanım)
  results/metrics/kisayol_testi.csv     HUD (inpainting) bölgelerindeki yanlış pozitifler
  results/metrics/hata_turleri.csv      conf=0,25'te yanlış pozitif / kaçırma türleri
  results/figures/model_hata_fn.jpg, model_hata_fp.jpg   kaçırma / yanlış pozitif örnekleri
  results/figures/model_n_s_karsilastirma.png            YOLO11n ve YOLO11s test metrikleri + FPS

Notlar:
  * P/R/mAP Ultralytics `val(split="test")` ile hesaplanır (conf=0,001, iou=0,7; P ve R
    Ultralytics'in en yüksek F1 noktasındaki değerleridir).
  * Boyut, kısayol ve hata analizleri pratik eşikte (conf=0,25), IoU>=0,5 açgözlü eşleştirmeyle yapılır.
  * FPS: raporun tamamında kullanılan video tabanlı ölçüm alınır (scripts/track.py --model-karsilastir
    -> results/figures/takip_model_karsilastirma.csv, video ortalaması; 640 px, yalnızca çıkarım).
    O dosya yoksa tek bir 640x640 test görüntüsünde duvar saatiyle ölçülür. Not: MPS'te Ultralytics
    speed["inference"] GPU'yu beklemediği için kullanılamaz; tek görüntülü ölçüm de bu dizüstünde
    turdan tura ~2 kat dalgalandı.
  * Hata türleri (conf=0,25): yanlış pozitif "konum" = bir gerçek kutuyla 0,1 <= IoU < 0,5 (doğru nesne,
    hatalı kutu), "arka plan" = IoU < 0,1. Kaçırma "düşük güven" = conf < 0,25 ama IoU >= 0,5 olan bir
    tahmin var (eşik düşürülünce bulunur), "hiç" = hiçbir tahmin yok.
  * Kaynak, dosya adındaki `<önek>__` kısmından okunur (prepare_data.py --birlestir).
  * Kısayol testi: UAV_tv karelerinde HUD temizliğinde inpaint edilen bölge prepare_data.py'deki
    HUD_* geometrisinden (origin/veri) yeniden üretilir. Düzen A = antiuav sekansları
    (YYYYMMDD_HHMMSS_... adlı), düzen B = diğer UAV_tv kareleri (BOLUNME_RAPORU.md: test A 138, B 246).

Çalıştırma:
  python scripts/evaluate.py                       # varsayılan üç model
  python scripts/evaluate.py --weights models/weights/best.pt
Veri: data/data.yaml (path: ../datasets/drone). Veri seti Git'e girmez.
"""

import argparse
import csv
import re
import tempfile
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "data" / "data.yaml"
METRICS_DIR = ROOT / "results" / "metrics"
FIG_DIR = ROOT / "results" / "figures"
MODELLER = [  # (metrics.csv'deki ad, ağırlık) — dosyası olmayan atlanır
    ("yolo11n", "models/weights/best.pt"),
    ("yolo11s", "models/weights/best_s.pt"),
    ("hazir_hf_yolo11n", "models/weights/hazir_drone_yolo11.pt"),
]
HATA_MODELI = "yolo11n"   # FN/FP görselleri bu modelden (takipte kullanılan model)
IMGSZ = 640
CONF_PRATIK = 0.25
IOU_ESLESME = 0.5
KUCUK, ORTA = 32 ** 2, 96 ** 2   # COCO boyut sınırları (orijinal piksel alanı)
ISINMA = 20
FPS_TEKRAR = 200
HATA_ORNEK = 12                  # görsel başına örnek sayısı

# prepare_data.py (Kişi 1, origin/veri) HUD geometrisi: 1920x1080 referans, (x, y, w, h)
HUD_REF = (1920, 1080)
HUD_A_CIZGI = [(575, 323, 194, 4), (1151, 323, 196, 4), (383, 539, 194, 4), (1343, 539, 194, 4),
               (575, 755, 194, 4), (1151, 755, 196, 4), (959, 215, 4, 110), (575, 323, 4, 110),
               (1343, 323, 4, 110), (575, 647, 4, 112), (1343, 647, 4, 112), (959, 755, 4, 110)]
HUD_A_YAZI = [(15, 17, 233, 46), (15, 105, 216, 44), (275, 105, 175, 45), (1507, 22, 391, 35),
              (22, 1006, 151, 38)]
HUD_B_CIZGI = [(936, 463, 41, 154), (868, 535, 175, 10),
               (919, 503, 82, 10), (919, 567, 82, 10), (919, 503, 10, 74), (991, 503, 10, 74)]
HUD_B_YAZI = [(96, 24, 74, 74), (274, 32, 192, 66), (521, 32, 161, 66), (752, 32, 162, 66),
              (944, 32, 234, 74), (1240, 32, 162, 66), (1448, 32, 106, 66), (1575, 22, 75, 70),
              (1680, 17, 98, 73), (1808, 32, 82, 50), (96, 992, 138, 74), (368, 992, 138, 66),
              (930, 984, 62, 63), (1512, 992, 170, 66)]
HUD_CIZGI_PAY = {"A": 8, "B": 12}
HUD_YAZI_BUYUTME = 1.3
ANTIUAV_DESEN = re.compile(r"^uav-tv__\d{8}_\d{6}_")


# ---------------------------------------------------------------- yardımcılar
def cihaz_sec() -> str:
    """AGENTS.md §6: cuda -> mps -> cpu."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


CIHAZ = cihaz_sec()


def test_kumesi() -> tuple[Path, list[Path]]:
    if DATA_YAML.exists():
        cfg = yaml.safe_load(DATA_YAML.read_text())
    else:  # data.yaml henüz bu branch'te yoksa sözleşmedeki varsayılan yol (AGENTS.md §4)
        print(f"[uyarı] {DATA_YAML.relative_to(ROOT)} yok; ../datasets/drone kullanılıyor")
        cfg = {"path": "../datasets/drone", "test": "test/images"}
    kok = (ROOT / cfg["path"]).resolve()  # path repo köküne göre (komutlar kökten çalışır)
    goruntuler = sorted((kok / cfg["test"]).glob("*.*"))
    if not goruntuler:
        raise SystemExit(f"Test görüntüsü yok: {kok / cfg['test']} (veri setini ../datasets/drone'a açın)")
    return kok, goruntuler


def kaynak(yol: Path) -> str:
    return yol.name.split("__", 1)[0]


def etiketleri_oku(goruntu: Path, w: int, h: int) -> np.ndarray:
    lbl = goruntu.parent.parent / "labels" / (goruntu.stem + ".txt")
    kutular = []
    if lbl.exists():
        for satir in lbl.read_text().split("\n"):
            p = satir.split()
            if len(p) == 5:
                _, cx, cy, bw, bh = map(float, p)
                kutular.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.array(kutular, dtype=float).reshape(-1, 4)


def iou_matrisi(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    kes = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    alan = lambda k: (k[:, 2] - k[:, 0]) * (k[:, 3] - k[:, 1])
    return kes / (alan(a)[:, None] + alan(b)[None, :] - kes + 1e-9)


def eslestir(tahmin: np.ndarray, skor: np.ndarray, gercek: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Açgözlü eşleştirme (yüksek skor önce). Döner: tahmin->gercek indeksi (-1), gercek eşleşti mi."""
    t_es = -np.ones(len(tahmin), dtype=int)
    g_es = np.zeros(len(gercek), dtype=bool)
    iou = iou_matrisi(tahmin, gercek)
    for i in np.argsort(-skor):
        if len(gercek) == 0:
            break
        adaylar = np.where(~g_es & (iou[i] >= IOU_ESLESME))[0]
        if len(adaylar):
            j = adaylar[np.argmax(iou[i, adaylar])]
            t_es[i], g_es[j] = j, True
    return t_es, g_es


def ap101(skorlar: np.ndarray, dogru: np.ndarray, n_gercek: int) -> float:
    """COCO tarzı 101 noktalı enterpolasyonlu AP."""
    if n_gercek == 0:
        return float("nan")
    sira = np.argsort(-skorlar)
    tp = np.cumsum(dogru[sira]); fp = np.cumsum(~dogru[sira])
    rec = tp / n_gercek; prec = tp / np.maximum(tp + fp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
    return float(np.mean([prec[rec >= r].max() if np.any(rec >= r) else 0.0
                          for r in np.linspace(0, 1, 101)]))


def boyut_sinifi(kutular: np.ndarray, olcek: float = 1.0) -> np.ndarray:
    """0 küçük / 1 orta / 2 büyük. olcek: alan çarpanı (640 eşdeğeri için (640/max(w,h))^2)."""
    if len(kutular) == 0:
        return np.zeros(0, int)
    alan = (kutular[:, 2] - kutular[:, 0]) * (kutular[:, 3] - kutular[:, 1]) * olcek
    return np.where(alan < KUCUK, 0, np.where(alan < ORTA, 1, 2))


def hud_maskesi(goruntu: Path, w: int, h: int) -> np.ndarray | None:
    """UAV_tv karesinde inpaint edilen HUD bölgesinin yaklaşık maskesi (kırmızı artı tam zarf)."""
    if kaynak(goruntu) != "uav-tv":
        return None
    duzen = "A" if ANTIUAV_DESEN.match(goruntu.name) else "B"
    cizgi, yazi = (HUD_A_CIZGI, HUD_A_YAZI) if duzen == "A" else (HUD_B_CIZGI, HUD_B_YAZI)
    sx, sy = w / HUD_REF[0], h / HUD_REF[1]
    m = np.zeros((h, w), dtype=bool)
    pay = HUD_CIZGI_PAY[duzen]
    for x, y, bw, bh in cizgi:
        m[max(0, int((y - pay) * sy)):int((y + bh + pay) * sy), max(0, int((x - pay) * sx)):int((x + bw + pay) * sx)] = True
    for x, y, bw, bh in yazi:
        cx, cy = x + bw / 2, y + bh / 2
        bw, bh = bw * HUD_YAZI_BUYUTME, bh * HUD_YAZI_BUYUTME
        m[max(0, int((cy - bh / 2) * sy)):int((cy + bh / 2) * sy), max(0, int((cx - bw / 2) * sx)):int((cx + bw / 2) * sx)] = True
    return m


# ---------------------------------------------------------------- ölçümler
def ultralytics_test(model: YOLO, kok: Path, goruntuler: list[Path], tmp: Path, ad: str) -> dict:
    liste = tmp / f"{ad}.txt"
    liste.write_text("\n".join(str(p) for p in goruntuler))
    yml = tmp / f"{ad}.yaml"
    yml.write_text(yaml.safe_dump({"path": str(kok), "train": str(liste), "val": str(liste),
                                   "test": str(liste), "names": {0: "drone"}}))
    r = model.val(data=str(yml), split="test", imgsz=IMGSZ, batch=16, plots=False, verbose=False,
                  device=CIHAZ)
    return {"precision": r.box.mp, "recall": r.box.mr, "mAP50": r.box.map50, "mAP50-95": r.box.map,
            "goruntu": len(goruntuler)}


def tahmin_analizi(model: YOLO, goruntuler: list[Path]) -> dict:
    """Her test görüntüsünde conf=0,001 tahmin; boyut AP'si, pratik eşik hataları, HUD testi, FPS."""
    OLCEKLER = ("orijinal", "640")   # boyut: orijinal piksel (COCO) ve modelin gördüğü 640 eşdeğeri
    sk, dg = [], []                  # AP için: skor, doğru mu
    bt = {o: [] for o in OLCEKLER}   # tahmin başına boyut sınıfı
    g_boyut = {o: [] for o in OLCEKLER}
    g_bulundu = []                   # conf=0,25'te duyarlılık için
    hatalar = {"fn": [], "fp": []}
    hud = {"fp_toplam": 0, "fp_hud": 0, "maske_alan_orani": [], "uavtv_fp": 0}
    tur = {"fp_konum": 0, "fp_arka_plan": 0, "fn_dusuk_guven": 0, "fn_hic": 0}
    for yol in goruntuler:
        r = model.predict(str(yol), imgsz=IMGSZ, conf=0.001, max_det=300, verbose=False, device=CIHAZ)[0]
        h, w = r.orig_shape
        gercek = etiketleri_oku(yol, w, h)
        tah = r.boxes.xyxy.cpu().numpy().astype(float)
        skor = r.boxes.conf.cpu().numpy().astype(float)
        carpan = {"orijinal": 1.0, "640": (IMGSZ / max(w, h)) ** 2}
        gb = {o: boyut_sinifi(gercek, carpan[o]) for o in OLCEKLER}
        tb = {o: boyut_sinifi(tah, carpan[o]) for o in OLCEKLER}
        # AP: tüm tahminler (doğru tahmin eşleştiği gerçek kutunun, yanlış tahmin kendi boyutunun sınıfına)
        t_es, _ = eslestir(tah, skor, gercek)
        for i in range(len(tah)):
            sk.append(skor[i]); dg.append(t_es[i] >= 0)
            for o in OLCEKLER:
                bt[o].append(gb[o][t_es[i]] if t_es[i] >= 0 else tb[o][i])
        # pratik eşik
        p = skor >= CONF_PRATIK
        t25, s25 = tah[p], skor[p]
        t_es25, g_es25 = eslestir(t25, s25, gercek)
        for o in OLCEKLER:
            g_boyut[o].extend(gb[o].tolist())
        g_bulundu.extend(g_es25.tolist())
        iou_tum = iou_matrisi(tah, gercek)
        for j in np.where(~g_es25)[0]:
            hatalar["fn"].append((yol, gercek[j], None))
            tur["fn_dusuk_guven" if np.any(iou_tum[:, j] >= IOU_ESLESME) else "fn_hic"] += 1
        maske = hud_maskesi(yol, w, h)
        if maske is not None:
            hud["maske_alan_orani"].append(maske.mean())
        for i in np.where(t_es25 < 0)[0]:
            hatalar["fp"].append((yol, t25[i], s25[i]))
            en_iou = iou_matrisi(t25[i:i + 1], gercek).max() if len(gercek) else 0.0
            tur["fp_konum" if en_iou >= 0.1 else "fp_arka_plan"] += 1
            hud["fp_toplam"] += 1
            if maske is not None:
                hud["uavtv_fp"] += 1
                cx = int(np.clip((t25[i, 0] + t25[i, 2]) / 2, 0, w - 1))
                cy = int(np.clip((t25[i, 1] + t25[i, 3]) / 2, 0, h - 1))
                hud["fp_hud"] += bool(maske[cy, cx])
    sk, dg, g_bulundu = np.array(sk), np.array(dg, bool), np.array(g_bulundu, bool)
    boyut = {}
    for o in OLCEKLER:
        b_t, b_g = np.array(bt[o]), np.array(g_boyut[o])
        for b, ad in enumerate(("kucuk", "orta", "buyuk")):
            n = int((b_g == b).sum())
            boyut[(o, ad)] = {"gercek_kutu": n, "AP50": ap101(sk[b_t == b], dg[b_t == b], n),
                              "recall_conf025": float(g_bulundu[b_g == b].mean()) if n else float("nan")}
    boyut[("-", "tumu")] = {"gercek_kutu": len(g_bulundu), "AP50": ap101(sk, dg, len(g_bulundu)),
                            "recall_conf025": float(g_bulundu.mean())}
    hud["maske_alan_orani"] = float(np.mean(hud["maske_alan_orani"])) if hud["maske_alan_orani"] else 0.0
    return {"boyut": boyut, "hatalar": hatalar, "hud": hud, "tur": tur}


VIDEO_FPS_CSV = FIG_DIR / "takip_model_karsilastirma.csv"
VIDEO_FPS_ADI = {"yolo11n": "ekip_yolo11n", "yolo11s": "ekip_yolo11s", "hazir_hf_yolo11n": "hazir_hf_yolo11n"}


def video_fps(ad: str) -> float | None:
    if not VIDEO_FPS_CSV.exists() or ad not in VIDEO_FPS_ADI:
        return None
    with open(VIDEO_FPS_CSV) as f:
        d = [float(s["fps"]) for s in csv.DictReader(f) if s["model"] == VIDEO_FPS_ADI[ad]]
    return float(np.mean(d)) if d else None


def fps_olc(model: YOLO, goruntuler: list[Path]) -> float:
    import time
    import PIL.Image
    sabit = next(g for g in goruntuler if PIL.Image.open(g).size == (IMGSZ, IMGSZ))
    img = cv2.imread(str(sabit))
    sureler = []
    for k in range(ISINMA + FPS_TEKRAR):
        t = time.perf_counter()
        r = model.predict(img, imgsz=IMGSZ, conf=CONF_PRATIK, verbose=False, device=CIHAZ)[0]
        r.boxes.xyxy.cpu()  # GPU'nun bitmesini bekle
        if k >= ISINMA:
            sureler.append(time.perf_counter() - t)
    return 1.0 / float(np.mean(sureler))


# ---------------------------------------------------------------- görseller
def _kirp(yol: Path, kutu: np.ndarray, renk: tuple, yazi: str, boyut: int = 220) -> np.ndarray:
    img = cv2.imread(str(yol))
    h, w = img.shape[:2]
    x1, y1, x2, y2 = kutu
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    yari = max(x2 - x1, y2 - y1, 48) * 2.5 / 2
    a, b = int(max(0, cx - yari)), int(max(0, cy - yari))
    c, d = int(min(w, cx + yari)), int(min(h, cy + yari))
    parca = img[b:d, a:c].copy()
    cv2.rectangle(parca, (int(x1 - a), int(y1 - b)), (int(x2 - a), int(y2 - b)), renk, 2)
    parca = cv2.resize(parca, (boyut, boyut), interpolation=cv2.INTER_NEAREST if yari < 60 else cv2.INTER_AREA)
    cv2.rectangle(parca, (0, boyut - 22), (boyut, boyut), (0, 0, 0), -1)
    cv2.putText(parca, yazi, (4, boyut - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return parca


def hata_gorseli(ornekler: list, renk: tuple, yol: Path, tohum: int = 42):
    if not ornekler:
        return
    rng = np.random.default_rng(tohum)
    # kaynak başına dengeli örnek
    secilen = []
    for kay in ("drone-vs-bird-v3", "uav-tv"):
        aday = [o for o in ornekler if kaynak(o[0]) == kay]
        if aday:
            idx = rng.choice(len(aday), size=min(HATA_ORNEK // 2, len(aday)), replace=False)
            secilen += [aday[i] for i in sorted(idx)]
    parcalar = []
    for g, kutu, skor in secilen:
        kisa = "dvb" if kaynak(g) == "drone-vs-bird-v3" else "uavtv"
        alan = (kutu[2] - kutu[0]) * (kutu[3] - kutu[1])
        yazi = f"{kisa} {int(alan ** 0.5)}px" + (f" conf {skor:.2f}" if skor is not None else "")
        parcalar.append(_kirp(g, kutu, renk, yazi))
    while len(parcalar) % 6:
        parcalar.append(np.zeros_like(parcalar[0]))
    satirlar = [np.hstack(parcalar[i:i + 6]) for i in range(0, len(parcalar), 6)]
    cv2.imwrite(str(yol), np.vstack(satirlar), [cv2.IMWRITE_JPEG_QUALITY, 90])


def _virgul(v: float, adim: str) -> str:
    """Yarım yukarı yuvarlar (CSV'deki 4 basamaklı değerden), ondalık ayırıcı virgül."""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(str(v)).quantize(Decimal(adim), rounding=ROUND_HALF_UP)).replace(".", ",")


def n_s_grafigi(yol: Path = FIG_DIR / "model_n_s_karsilastirma.png"):
    """metrics.csv + kaynak_metrikleri.csv'den YOLO11n / YOLO11s karşılaştırma grafiği."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    oku = lambda f: list(csv.DictReader(open(METRICS_DIR / f)))
    ana = {s["model"]: s for s in oku("metrics.csv")}
    kay = {(s["model"], s["kaynak"]): s for s in oku("kaynak_metrikleri.csv")}
    modeller = [("yolo11n", "YOLO11n", "#257de0"), ("yolo11s", "YOLO11s", "#f47230")]
    etiketler = ["mAP50", "mAP50-95", "Precision", "Recall", "mAP50\ndrone-vs-bird v3", "mAP50\nUAV_tv"]
    def degerler(m):
        a = ana[m]
        return [float(a["mAP50"]), float(a["mAP50-95"]), float(a["precision"]), float(a["recall"]),
                float(kay[(m, "drone-vs-bird-v3")]["mAP50"]), float(kay[(m, "uav-tv")]["mAP50"])]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [4.2, 1]})
    x = np.arange(len(etiketler)); gen = 0.38
    for i, (m, ad, renk) in enumerate(modeller):
        d = degerler(m)
        cubuk = ax.bar(x + (i - 0.5) * (gen + 0.02), d, gen, color=renk, label=ad, zorder=2)
        ax.bar_label(cubuk, labels=[_virgul(v, "0.001") for v in d], fontsize=7.5,
                     color="#191919", padding=2)
        f = float(ana[m]["fps"])
        c2 = ax2.bar(i, f, 0.7, color=renk, zorder=2)
        ax2.bar_label(c2, labels=[_virgul(f, "0.1")], fontsize=8, color="#191919", padding=2)
    ax.set_xticks(x, etiketler, fontsize=8.5); ax.set_ylim(0, 1.05)
    ax.set_title("Test kümesi (1.417 görüntü, 893 kutu)", fontsize=10, color="#191919", loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncols=2)
    ax2.set_xticks([0, 1], [m[1] for m in modeller], fontsize=8.5)
    ax2.set_title("Çıkarım FPS (M4, MPS)", fontsize=10, color="#191919", loc="left")
    for a in (ax, ax2):
        a.grid(axis="y", color="#e6e6e6", zorder=0)
        a.spines[["top", "right"]].set_visible(False)
        a.spines[["left", "bottom"]].set_color("#999999")
        a.tick_params(colors="#666666")
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)
    print(f"yazıldı: {yol.relative_to(ROOT)}")


# ---------------------------------------------------------------- ana akış
def degerlendir(modeller: list[tuple[str, str]]):
    kok, goruntuler = test_kumesi()
    kaynaklar = {"drone-vs-bird-v3": [g for g in goruntuler if kaynak(g) == "drone-vs-bird-v3"],
                 "uav-tv": [g for g in goruntuler if kaynak(g) == "uav-tv"]}
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    ana, kay_satir, boy_satir, hud_satir, tur_satir = [], [], [], [], []
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        for ad, agirlik in modeller:
            if not (ROOT / agirlik).exists():
                print(f"[atlandı] {ad}: {agirlik} yok")
                continue
            model = YOLO(str(ROOT / agirlik))
            print(f"[{ad}] test kümesi ({len(goruntuler)} görüntü), cihaz: {CIHAZ}")
            genel = ultralytics_test(model, kok, goruntuler, tmp, f"{ad}_tumu")
            for kay, liste in kaynaklar.items():
                m = ultralytics_test(model, kok, liste, tmp, f"{ad}_{kay}")
                m["kutu"] = sum(len(etiketleri_oku(g, 1, 1)) for g in liste)
                kay_satir.append({"model": ad, "kaynak": kay, **m})
            analiz = tahmin_analizi(model, goruntuler)
            ana.append({"model": ad, "mAP50": genel["mAP50"], "mAP50-95": genel["mAP50-95"],
                        "precision": genel["precision"], "recall": genel["recall"],
                        "fps": video_fps(ad) or fps_olc(model, goruntuler)})
            for (o, b), v in analiz["boyut"].items():
                boy_satir.append({"model": ad, "olcek": o, "boyut": b, **v})
            hd = analiz["hud"]
            hud_satir.append({"model": ad, "fp_toplam_conf025": hd["fp_toplam"], "uavtv_fp": hd["uavtv_fp"],
                              "uavtv_fp_hud_bolgesinde": hd["fp_hud"],
                              "hud_maske_alan_orani": hd["maske_alan_orani"],
                              "fp_hud_orani": hd["fp_hud"] / hd["uavtv_fp"] if hd["uavtv_fp"] else 0.0})
            tur_satir.append({"model": ad, **analiz["tur"]})
            print(f"  {ana[-1]}\n  boyut: {analiz['boyut']}\n  hud: {hud_satir[-1]}")
            if ad == HATA_MODELI:
                FIG_DIR.mkdir(parents=True, exist_ok=True)
                hata_gorseli(analiz["hatalar"]["fn"], (0, 165, 255), FIG_DIR / "model_hata_fn.jpg")
                hata_gorseli(analiz["hatalar"]["fp"], (0, 0, 255), FIG_DIR / "model_hata_fp.jpg")
    yaz(METRICS_DIR / "metrics.csv", ana, ["model", "mAP50", "mAP50-95", "precision", "recall", "fps"])
    yaz(METRICS_DIR / "kaynak_metrikleri.csv", kay_satir,
        ["model", "kaynak", "goruntu", "kutu", "mAP50", "mAP50-95", "precision", "recall"])
    yaz(METRICS_DIR / "boyut_metrikleri.csv", boy_satir, ["model", "olcek", "boyut", "gercek_kutu", "AP50", "recall_conf025"])
    yaz(METRICS_DIR / "kisayol_testi.csv", hud_satir, list(hud_satir[0]) if hud_satir else [])
    yaz(METRICS_DIR / "hata_turleri.csv", tur_satir, ["model", "fp_konum", "fp_arka_plan", "fn_dusuk_guven", "fn_hic"])
    if {"yolo11n", "yolo11s"} <= {s["model"] for s in ana}:
        n_s_grafigi()


def yaz(yol: Path, satirlar: list[dict], alanlar: list[str]):
    with open(yol, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        for s in satirlar:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if k in alanlar})
    print(f"yazıldı: {yol.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Test kümesinde model değerlendirmesi")
    ap.add_argument("--weights", help="tek bir ağırlık (varsayılan: üç model)")
    ap.add_argument("--sadece-grafik", action="store_true", help="mevcut CSV'lerden yalnız n/s grafiğini çiz")
    a = ap.parse_args()
    if a.sadece_grafik:
        raise SystemExit(n_s_grafigi())
    degerlendir([(Path(a.weights).stem, a.weights)] if a.weights else MODELLER)
