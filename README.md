# İHA Tespit ve Takip Sistemi

Derin Öğrenme dersi ödevi: YOLO11 ile videoda İHA tespiti, ByteTrack ile takip, Streamlit ile demo arayüzü.

- 🗺️ Plan: [`ROADMAP.md`](ROADMAP.md)
- 👥 Görevler: [`GOREV_DAGILIMI.md`](GOREV_DAGILIMI.md)
- 🤖 AI ajanları için bağlam: [`AGENTS.md`](AGENTS.md) (`CLAUDE.md` bunu içe aktarır)

## Kurulum (yerel)
```bash
git clone <repo-url> && cd iha-tespit-takip
python3 -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
git checkout <kendi-branch'in>                     # veri | model | takip-arayuz
```
`best.pt` ve test videolarını ekibin Google Drive klasöründen indirip `models/weights/` ve `data/videos/` içine koy.

## Kullanım
```bash
python scripts/track.py --source data/videos/test.mp4   # komut satırından takip
streamlit run app.py                                    # arayüz → http://localhost:8501
```

## Eğitim (Colab)
`notebooks/02_egitim_colab.ipynb` dosyasını Colab'da aç → Çalışma zamanı → GPU (T4) → tüm hücreleri çalıştır.
