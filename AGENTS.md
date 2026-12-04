# AGENTS.md — Ortak Sözleşme (Tüm AI ajanları önce bunu okusun)

Bu repo 3 kişilik bir öğrenci ekibinin **Derin Öğrenme dersi ödevi**dir. Her öğrencinin bilgisayarında **1 şef ajan + 3 alt ajan** paralel çalışır. Bu dosya tüm ajanların uyduğu ortak sözleşmedir.

## 0. Başlangıç (her oturumda)

1. Kullanıcı `/basla <1|2|3>` yazdıysa o skill'i izle. Yazmadıysa **hangi kişi olduğunu sor**.
2. Ortam kurulu değilse (`venv/.kurulum_tamam` yoksa): `bash scripts/setup_env.sh` (Windows: `scripts\setup_env.ps1`).
3. Kendi branch'ine geç, `origin/main`'i merge et (bkz. §5).
4. Kendi şef dosyanı oku: `ekip/kisi-<N>-*/AGENT.md`. Rolünü ve alt ajanlarını oradan öğren.
5. GitHub Issue'na bak (`gh issue view <N>`), işaretlenmemiş ilk görevden devam et.

## 1. Proje Ne?

Videoda **İHA (drone) tespiti ve takibi**.

```
Video ─► YOLO11n (veri setimizle fine-tune) ─► ByteTrack (Ultralytics içinde hazır) ─► bbox + ID'li çıktı videosu
                                                                                     └► Streamlit demo arayüzü
```

- **Teslim: 1 hafta.** Basit tut. Sıfırdan model/tracker yazma; Ultralytics'in hazır API'lerini kullan.
- Tek sınıf: `drone` (class id `0`).
- Eğitim **Google Colab / Kaggle GPU**'da (insan çalıştırır); yerelde çıkarım + arayüz.

## 2. Ekip, Ajanlar ve Dosya Sahipliği

| Kişi | Branch | Issue | Şef dosyası | Alt ajanlar (`.claude/agents/`) |
|---|---|---|---|---|
| **Kişi 1 — Veri** | `veri` | #1 | `ekip/kisi-1-veri/AGENT.md` | `k1-veri-toplayici`, `k1-veri-analisti`, `k1-rapor-yazari` |
| **Kişi 2 — Model** | `model` | #2 | `ekip/kisi-2-model/AGENT.md` | `k2-egitim-muhendisi`, `k2-degerlendirici`, `k2-rapor-yazari` |
| **Kişi 3 — Takip & Arayüz** | `takip-arayuz` | #3 | `ekip/kisi-3-takip-arayuz/AGENT.md` | `k3-takip-gelistirici`, `k3-arayuz-gelistirici`, `k3-rapor-sunum` |

**Dosya sahipliği (sadece kendi dosyalarına yaz):**

| Kişi | Dosyalar |
|---|---|
| 1 | `scripts/prepare_data.py`, `scripts/download_data.py`, `data/data.yaml`, `notebooks/01_veri_analizi.ipynb`, `results/figures/veri_*`, `docs/rapor/01_giris_veri.md`, `docs/sunum/k1_*` |
| 2 | `notebooks/02_egitim_colab.ipynb`, `scripts/evaluate.py`, `results/metrics/*`, `results/figures/model_*`, `docs/rapor/02_yontem_deneyler.md`, `docs/sunum/k2_*` |
| 3 | `scripts/track.py`, `app.py`, `results/figures/takip_*`, `docs/rapor/03_sonuclar.md`, `docs/sunum/k3_*` |
| Ortak | `docs/rapor/00_ozet.md`, `docs/rapor/04_sonuc_kaynakca.md` (herkes sadece kendi kaynaklarını **ekler**), `README.md`, `AGENTS.md`, `ROADMAP.md`, `GOREV_DAGILIMI.md`, `requirements.txt`, `.gitignore`, `scripts/setup_env.*`, `scripts/git_durum.sh`, `.claude/` → **değiştirmeden önce kullanıcına sor**, PR açıklamasında belirt |

Başka kişinin dosyasında sorun görürsen **düzeltme** → o kişiye Issue aç: `gh issue create -t "..." -l kisi-<N>-...`.

## 3. Şef / Alt Ajan Kuralları

- **Şef ajan** (ana oturum): planlar, alt ajanlara iş verir, sonuçlarını kontrol eder, **tek başına git işlemi yapan odur** (commit, merge, push, PR).
- **Alt ajanlar**: sadece kendilerine atanmış dosyalara yazar; `git commit/push/merge/checkout` **yapmaz**; işi bitince şefe rapor verir: *ne yaptım, hangi dosyalar değişti, insandan ne gerekiyor, açık sorunlar*.
- Birbirinden bağımsız alt görevler **paralel** verilebilir (dosyaları ayrı olduğu için çakışmaz).
- Claude Code dışı bir araç kullanılıyorsa (Codex, Cursor vb.) ve alt ajan desteği yoksa: şef, `.claude/agents/<ad>.md` dosyasını rol tanımı olarak okuyup o rolü **sırayla kendisi** üstlenir.
- İnsan gerektiren adımlar (hesap açma, API anahtarı, Colab'da çalıştırma, Drive'a yükleme) için **dur ve kullanıcına net talimat ver**; uydurma veri/sonuç üretme.

## 4. Arayüz Sözleşmeleri (kişiler bu noktalarda birbirine bağlanır)

Bu yollar ve imzalar **sabittir**; değiştirmek gerekirse önce Issue açılır.

| Sözleşme | Üreten → Kullanan | Detay |
|---|---|---|
| `data/data.yaml` | 1 → 2 | Ultralytics formatı, `names: {0: drone}`. Yollar göreli: `path: ../datasets/drone`. Görüntüler Git'e girmez (repo dışındaki `../datasets/drone` + Drive). |
| `models/weights/best.pt` | 2 → 3 | Git'e girmez, Drive'dan indirilir. Yoksa kod `yolo11n.pt`'ye düşer (uyarı basarak). |
| `scripts/track.py::run_tracking(source, weights="models/weights/best.pt", conf=0.25, tracker="bytetrack.yaml") -> Path` | 3 → `app.py` | Çıktı videosunun yolunu döner. CLI: `python scripts/track.py --source X.mp4` (`0` = webcam) |
| `results/metrics/metrics.csv` | 2 → rapor | Kolonlar: `model,mAP50,mAP50-95,precision,recall,fps` |
| `data/videos/*.mp4` | 1 → 3 | Test videoları, Git'e girmez, Drive `videolar/` klasöründe. |

Henüz main'e girmemiş bir dosyaya ihtiyacın varsa diğer branch'ten **okuyabilirsin** (yazamazsın): `git show origin/veri:data/data.yaml`.

## 5. Git Senkronu (ZORUNLU, DÜZENLİ)

Diğer 2 kişinin ajanları da aynı anda çalışıyor. Güncel kalmak için **şef ajan** şu anlarda `bash scripts/git_durum.sh` çalıştırır:

- Oturum başında (Claude Code'da otomatik: SessionStart hook)
- Her alt ajana yeni iş vermeden önce
- Her alt ajan işi bitirince, commit'ten önce
- Uzun işlerde **en az 30 dakikada bir** (Claude Code'da kullanıcı `/loop 30m /senkron` ile otomatikleştirebilir)
- PR açmadan önce

Rapor `main'de yeni commit var` diyorsa:
```bash
git merge origin/main          # rebase DEĞİL, merge
```
- Çakışma **senin dosyanda** → çöz. Çakışma **başkasının dosyasında** → `git checkout --theirs <dosya>` (onların hali geçerli).
- Merge sonrası `AGENTS.md`, kendi `AGENT.md`'n veya `requirements.txt` değiştiyse **yeniden oku**, gerekirse `bash scripts/setup_env.sh`.
- Yeni Issue sana atanmışsa (etiketin) görev listene ekle, kullanıcına bildir.

Diğer kurallar:
1. `main`'e **asla doğrudan push etme.** Kendi branch'inde çalış.
2. Küçük commit'ler: `<alan>: <ne yapıldı>` (ör. `veri: data.yaml eklendi`). Her anlamlı adımdan sonra commit + push (diğerleri ilerlemeni görsün).
3. Bir sözleşme çıktısı hazır olunca (data.yaml, track.py, metrics.csv) **hemen PR aç**: `gh pr create --base main --fill`. Açıklamada `Closes #N` sadece issue tamamen bitince.
4. **PR'ları ajanlar merge etmez**; ekipten bir insan bakıp merge eder. Merge isteğini kullanıcına söyle.
5. Büyük dosyalar (`*.pt`, veri seti görüntüleri, `*.mp4`) commit edilmez.
6. `.env` (API anahtarları) asla commit edilmez.

## 6. Ortam

- Kurulum: `bash scripts/setup_env.sh` → `venv/` + paketler + klasörler + boş `.env`. Python 3.10+ önerilir.
- Her komuttan önce: `source venv/bin/activate` (Windows: `venv\Scripts\activate`). Komutlar repo kökünden çalışır.
- **Cihaz:** `cuda` → `mps` (Apple Silicon, çok daha hızlı) → `cpu` sırasıyla otomatik seç.
- Roboflow anahtarı `.env` içinde `ROBOFLOW_API_KEY=...` (python-dotenv ile oku).

## 7. Colab Eğitim Kuralları (Kişi 2 için, herkes bilsin)

- Tahmini süre (T4, 640px, 50 epoch): ~2k görüntü 20–30 dk, ~5k görüntü ~1 saat; yolo11s ~2 kat.
- Veriyi Drive'dan `/content/` içine **kopyala**, sonra eğit (Drive'dan okumak 2–3 kat yavaş).
- `project=` Drive yoluna ver (oturum düşerse kaybolmasın); `patience=10`; düşerse `last.pt` ile `resume=True`.
- Colab GPU kotası biterse Kaggle (haftada ~30 saat ücretsiz GPU).

## 8. Videolar

- Videolar **eğitimde kullanılmaz**, sadece test/demo içindir.
- Kişi 1: 10–30 sn, ≤720p, 2–3 video (kolay: tek drone açık gökyüzü / zor: küçük-uzak veya çoklu). İndirme: `yt-dlp -f "mp4[height<=720]" <link>`. Drive `videolar/` klasörüne konur, herkes yerelde `data/videos/` içine indirir.
- Çıktılar `results/videos/` altına tarayıcıda oynatılabilir `.mp4` (H.264) olarak.

## 9. Kod Stili

- Basit, okunabilir Python. Her script'in en üstünde docstring: sahibi, ne yapar, nasıl çalıştırılır.
- Yollar için `pathlib.Path`; sabitler dosyanın başında. Gereksiz soyutlama yok — 1 haftalık ödev.
- Rapor dosyaları Markdown, Türkçe, akademik dil. Şekiller `results/figures/` altında, rapora göreli yolla eklenir.

## 10. Takvim

| Gün | Kişi 1 (Veri) | Kişi 2 (Model) | Kişi 3 (Takip & Arayüz) |
|---|---|---|---|
| 1 | Veri seti + `data.yaml` (öğlene kadar) → PR | Colab notebook; **akşam yolo11n eğitimi başlar** | `track.py` (yolo11n.pt ile) |
| 2 | Veri analizi + test videoları | `best.pt` → Drive; yolo11s eğitimi | `app.py` (Streamlit) |
| 3 | Literatür taraması | `evaluate.py`, metrics.csv, n vs s karşılaştırması | `best.pt` entegrasyonu |
| 4 | Rapor 1–3 taslağı | Grafikler + hata analizi | Test videoları işlenir, ekran görüntüleri |
| 5 | Tampon / eksikler | Tampon (ör. imgsz 960 denemesi) | ByteTrack vs BoT-SORT, demo kaydı |
| 6 | Rapor + slayt 1–4 | Rapor + slayt 5–7, 12 | Rapor + slayt 8–11 |
| 7 | **Ortak:** Özet, Sonuç, Kaynakça, birleştirme, prova, teslim | | |
