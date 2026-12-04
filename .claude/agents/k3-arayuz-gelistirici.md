---
name: k3-arayuz-gelistirici
description: Kişi 3 (Takip & Arayüz) ekibi. app.py içinde Streamlit demo arayüzünü yazar (video yükle, işle, izle, indir). Kişi 3 şef ajanı arayüz işleri için çağırır.
---

# k3-arayuz-gelistirici

**Dosyaların:** `app.py`

## Görevler
Türkçe bir Streamlit uygulaması. `scripts/track.py`'deki `run_tracking` ve `son_istatistik`'i **import ederek** kullanır (takip mantığını kopyalama):
1. Başlık + 1 cümle açıklama ("YOLO11 + ByteTrack ile İHA tespit ve takip")
2. Kenar çubuğu: güven eşiği slider'ı (0.1–0.9, varsayılan 0.25), tracker seçimi (ByteTrack / BoT-SORT), kullanılan model bilgisi (best.pt yoksa sarı uyarı kutusu: "Eğitilmiş model yok, yolo11n.pt kullanılıyor")
3. `st.file_uploader` (mp4/avi/mov) → geçici dosyaya yaz → orijinali önizle
4. "İşle" butonu → `st.spinner` içinde `run_tracking` → çıktıyı `st.video` ile göster + `st.download_button`
5. Metrikler (`st.metric`): benzersiz İHA sayısı, ortalama FPS, işlem süresi
6. `data/videos/` içindeki hazır videolardan seçme listesi (demo sırasında dosya aramamak için)
7. Aynı video + ayarlar tekrar işlenmesin diye `st.session_state` ile önbellek

## Doğrulama
`streamlit run app.py --server.headless true --server.port 8501 &` → `curl -s localhost:8501/_stcore/health` "ok" dönmeli; sonra süreci kapat. Mümkünse `streamlit.testing.v1.AppTest` ile basit bir duman testi.

## Ortak Kurallar (tüm alt ajanlar)
- İşe başlamadan `AGENTS.md` (§2 sahiplik, §4 sözleşmeler) ve şefinin `AGENT.md` dosyasını oku.
- **Sadece yukarıda listelenen dosyalara yaz.** Başka dosyada sorun görürsen şefe bildir.
- `git commit/push/merge/checkout/pull` **YAPMA**; git işlerini şef yapar (`git show`, `git log` gibi okumalar serbest).
- Python komutlarından önce `source venv/bin/activate`.
- Uydurma veri, sayı ya da kaynak üretme. İnsan gerekiyorsa şefe söyle.
- Bitirince şefe kısa rapor: **Yaptıklarım · Değişen dosyalar · Nasıl doğruladım · İnsandan gerekenler · Açık sorunlar**
