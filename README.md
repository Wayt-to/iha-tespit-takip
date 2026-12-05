# İHA Tespit ve Takip Sistemi

Derin Öğrenme dersi ödevi: YOLO11 ile videoda İHA tespiti, ByteTrack ile takip, Streamlit ile demo arayüzü.

- 🗺️ Plan: [`ROADMAP.md`](ROADMAP.md)
- 👥 Görevler ve ajan sistemi: [`GOREV_DAGILIMI.md`](GOREV_DAGILIMI.md)
- 📄 Rapor/sunum paylaşımı: [`docs/BOLUM_PAYLASIMI.md`](docs/BOLUM_PAYLASIMI.md)
- 🤖 Ajan sözleşmesi: [`AGENTS.md`](AGENTS.md) (`CLAUDE.md` bunu içe aktarır)

## 🚀 Ekip Üyesi İçin Başlangıç (3 adım)

```bash
git clone https://github.com/Wayt-to/iha-tespit-takip.git
cd iha-tespit-takip
claude
```
Claude Code açılınca yaz:
```
/basla 1        # Kişi 1 = Veri · 2 = Model · 3 = Takip & Arayüz
```
Şef ajan ortamı kurar (venv + paketler), senin branch'ine geçer, ekibin son durumunu çeker ve görevlerine başlar.
Düzenli git kontrolü için: `/loop 30m /senkron`

> Claude Code dışı ajan (Codex, Cursor vb.): "AGENTS.md'yi oku, ben Kişi N'im, ekip/kisi-N-*/AGENT.md'ye göre çalış" de.

## Elle Kurulum
```bash
bash scripts/setup_env.sh                                  # Windows: scripts\setup_env.ps1
source venv/bin/activate
```
`best.pt` ve test videolarını ekibin Google Drive klasöründen indirip `models/weights/` ve `data/videos/` içine koy.

## Kullanım
```bash
python scripts/track.py --source data/videos/test.mp4    # komut satırı
streamlit run app.py                                      # arayüz → http://localhost:8501
```

## Klasörler
```
.claude/agents/   9 alt ajan tanımı (k1-*, k2-*, k3-*)
.claude/skills/   /basla, /senkron
ekip/             her kişinin şef ajan talimatı (AGENT.md)
scripts/          setup_env, git_durum, download/prepare_data, evaluate, track
notebooks/        veri analizi, Colab eğitimi
data/             data.yaml (+ videos/, Git dışı)
models/weights/   best.pt (Git dışı)
results/          metrics/, figures/, videos/
docs/             rapor/, sunum/
```

## Veri ve Lisans Notu
Test videosu `data/videos/zor_kucuk_drone_cati_arkasi.mp4` ([YouTube: urAZW6IM77c](https://www.youtube.com/watch?v=urAZW6IM77c)) **standart YouTube lisanslıdır** ve yalnızca bu ders ödevinde eğitim amaçlı kullanılır. Videolar Git'e girmez. **Repo ileride public yapılırsa** bu video, ondan üretilen çıktılar (`results/videos/`, ekran görüntüleri) ve demo kaydındaki bölümleri kaldırılmalıdır. Diğer iki test videosu YouTube'da CC BY (Creative Commons Atıf) lisanslı, veri setleri (Roboflow) CC BY 4.0'dır; kaynakları `docs/rapor/04_sonuc_kaynakca.md` içindedir.
