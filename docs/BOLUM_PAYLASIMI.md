# 📄 Rapor ve Sunum Bölüm Paylaşımı

Kural: **Kod kimdeyse onun bölümünü o yazar.** Herkes yaptığı işi en iyi kendisi anlatır.
Her bölümün ayrıntılı taslağı `docs/rapor/` altındaki dosyalarda. Hedef uzunluk: rapor toplam **10–15 sayfa**.

## Rapor

| # | Bölüm | Sorumlu | Dosya | Uzunluk |
|---|---|---|---|---|
| 0 | Özet (Abstract) | **Ortak** (en son, Gün 7) | `00_ozet.md` | ½ sayfa |
| 1 | Giriş | Kişi 1 | `01_giris_veri.md` | 1 sayfa |
| 2 | İlgili Çalışmalar (Literatür) | Kişi 1 | `01_giris_veri.md` | 1–1,5 sayfa |
| 3 | Veri Seti | Kişi 1 | `01_giris_veri.md` | 1,5–2 sayfa |
| 4 | Yöntem: Tespit Modeli (YOLO11) | Kişi 2 | `02_yontem_deneyler.md` | 1,5 sayfa |
| 5 | Deneyler ve Tespit Sonuçları | Kişi 2 | `02_yontem_deneyler.md` | 2 sayfa |
| 6 | Yöntem: Takip (ByteTrack) | Kişi 3 | `03_sonuclar.md` | 1 sayfa |
| 7 | Sistem ve Arayüz | Kişi 3 | `03_sonuclar.md` | 1 sayfa |
| 8 | Takip Sonuçları ve Hata Analizi | Kişi 3 | `03_sonuclar.md` | 1,5 sayfa |
| 9 | Sonuç ve Gelecek Çalışmalar | **Ortak** | `04_sonuc_kaynakca.md` | ½–1 sayfa |
| 10 | Kaynakça | **Ortak** (herkes kendi kaynaklarını ekler) | `04_sonuc_kaynakca.md` | — |

## Sunum (~12 slayt, ~10–12 dakika)

| Slayt | İçerik | Sunan |
|---|---|---|
| 1 | Başlık, ekip üyeleri | Kişi 1 |
| 2 | Problem: neden İHA tespiti? (güvenlik, havalimanları, kritik tesisler) | Kişi 1 |
| 3 | Sistemin genel yapısı (Video → YOLO → ByteTrack → Arayüz) | Kişi 1 |
| 4 | Veri seti: kaynak, sayılar, örnek görseller | Kişi 1 |
| 5 | YOLO11 nasıl çalışır? (basit şema) | Kişi 2 |
| 6 | Eğitim ayarları + kayıp (loss) grafikleri | Kişi 2 |
| 7 | Sonuçlar: mAP / Precision / Recall tablosu, PR eğrisi | Kişi 2 |
| 8 | ByteTrack nasıl çalışır? (Kalman + eşleştirme, basit anlatım) | Kişi 3 |
| 9 | Arayüz ekran görüntüsü | Kişi 3 |
| 10 | **Demo** (canlı veya kayıtlı video) | Kişi 3 |
| 11 | Başarısız örnekler ve sınırlamalar | Kişi 3 |
| 12 | Sonuç + gelecek çalışmalar + teşekkürler | Kişi 2 |

## Takvim

| Gün | Ne |
|---|---|
| 1–5 | Çalışırken görselleri/sayıları **hemen** `results/` altına kaydedin (sonra aramayın) |
| 6 | Herkes kendi rapor bölümünü + kendi slaytlarını yazar |
| 7 sabah | Ortak bölümler (Özet, Sonuç), birleştirme, tek format (Word/LaTeX/Google Docs) |
| 7 akşam | 1 kez prova, teslim |
