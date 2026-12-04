# Bölüm 9–10: Sonuç ve Kaynakça

> **SORUMLU: Ortak** · Gün 7'de birlikte yazılır

## 9. Sonuç ve Gelecek Çalışmalar (~½–1 sayfa)
- **Ne yaptık:** 3–4 cümlelik özet
- **Ana sonuçlar:** mAP50 = __, FPS = __, takipte gözlemler
- **Sınırlamalar:** veri seti çeşitliliği, küçük nesneler, ID değişimleri
- **Gelecek çalışmalar:**
  - Termal kamera verisi (gece tespiti)
  - Kuş/uçak gibi negatif sınıflar eklemek
  - SAHI ile küçük nesne tespiti
  - Jetson gibi gömülü cihazda gerçek zamanlı çalıştırma
  - Drone türü sınıflandırma

## 10. Kaynakça
> Herkes kullandığı kaynağı **kendi bölümünü yazarken** buraya ekler. Tek format (ör. IEEE).

Önerilen temel kaynaklar:
- [ ] Redmon vd., "You Only Look Once: Unified, Real-Time Object Detection", CVPR 2016
- [ ] Ultralytics YOLO11 dokümantasyonu, https://docs.ultralytics.com
- [ ] Ren vd., "Faster R-CNN", NeurIPS 2015
- [ ] Carion vd., "End-to-End Object Detection with Transformers (DETR)", ECCV 2020
- [ ] Bewley vd., "Simple Online and Realtime Tracking (SORT)", ICIP 2016
- [ ] Wojke vd., "DeepSORT", ICIP 2017
- [ ] Zhang vd., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box", ECCV 2022
- [ ] Anti-UAV / Drone-vs-Bird yarışma makaleleri
- [ ] Kullanılan Roboflow veri setinin atıfı

### Kişi 3 (Takip & Arayüz) kaynakları — IEEE
> `03_sonuclar.md` içinde [K3-n] etiketiyle atıf yapılmıştır; nihai numaralandırma birleştirmede yapılacaktır. Künyeler Crossref/arXiv kayıtlarıyla doğrulanmıştır (4 Ara 2026).

- [K3-1] Y. Zhang, P. Sun, Y. Jiang, D. Yu, F. Weng, Z. Yuan, P. Luo, W. Liu, and X. Wang, "ByteTrack: Multi-object tracking by associating every detection box," in *Computer Vision – ECCV 2022*, Lecture Notes in Computer Science, vol. 13682. Cham, Switzerland: Springer, 2022, pp. 1–21, doi: 10.1007/978-3-031-20047-2_1.
- [K3-2] N. Aharon, R. Orfaig, and B.-Z. Bobrovsky, "BoT-SORT: Robust associations multi-pedestrian tracking," 2022, *arXiv:2206.14651*.
- [K3-3] R. E. Kalman, "A new approach to linear filtering and prediction problems," *J. Basic Eng.*, vol. 82, no. 1, pp. 35–45, 1960, doi: 10.1115/1.3662552.
- [K3-4] H. W. Kuhn, "The Hungarian method for the assignment problem," *Naval Res. Logist. Quart.*, vol. 2, no. 1–2, pp. 83–97, 1955, doi: 10.1002/nav.3800020109.
- [K3-5] R. Jonker and A. Volgenant, "A shortest augmenting path algorithm for dense and sparse linear assignment problems," *Computing*, vol. 38, no. 4, pp. 325–340, 1987, doi: 10.1007/BF02278710.
- [K3-6] A. Bewley, Z. Ge, L. Ott, F. Ramos, and B. Upcroft, "Simple online and realtime tracking," in *Proc. IEEE Int. Conf. Image Process. (ICIP)*, 2016, pp. 3464–3468, doi: 10.1109/ICIP.2016.7533003.
- [K3-7] N. Wojke, A. Bewley, and D. Paulus, "Simple online and realtime tracking with a deep association metric," in *Proc. IEEE Int. Conf. Image Process. (ICIP)*, 2017, pp. 3645–3649, doi: 10.1109/ICIP.2017.8296962.
- [K3-8] Ultralytics, "Multi-object tracking with Ultralytics YOLO," *Ultralytics Docs*. [Online]. Available: https://docs.ultralytics.com/modes/track/ (accessed Dec. 4, 2026).
- [K3-9] Ultralytics, *ultralytics* (Python package), ver. 8.4.226. [Online]. Available: https://github.com/ultralytics/ultralytics
- [K3-10] SkyGuardAI, "drone-detection-yolov11," Hugging Face model repository (Ultralytics YOLO11 fine-tune, MIT License). [Online]. Available: https://huggingface.co/SkyGuardAI/drone-detection-yolov11 (accessed Dec. 4, 2026). *(Yalnızca Şekil 6.2'deki yöntem gösteriminde kullanılmıştır; ekibin modeli değildir.)*
