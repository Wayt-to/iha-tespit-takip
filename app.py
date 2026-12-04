"""SAHİBİ: Kişi 3 (Takip & Arayüz)

Streamlit demo arayüzü: video yükle → İHA tespit + takip → sonucu izle / indir.
Çalıştırma: streamlit run app.py

TODO (Kişi 3):
- st.file_uploader ile video al, geçici dosyaya yaz
- Kenar çubuğunda güven eşiği (conf) slider'ı ve tracker seçimi (bytetrack/botsort)
- scripts/track.py::run_tracking çağır, st.video ile göster, st.download_button ile indir
- Tespit edilen benzersiz İHA sayısını göster
"""
