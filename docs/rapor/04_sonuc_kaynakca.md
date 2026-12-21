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
- [K3-10] SkyGuardAI, "drone-detection-yolov11," Hugging Face model repository (Ultralytics YOLO11 fine-tune, MIT License). [Online]. Available: https://huggingface.co/SkyGuardAI/drone-detection-yolov11 (accessed Dec. 4, 2026). *(Şekil 6.2'deki yöntem gösteriminde ve §8.2'deki model karşılaştırmasında kullanılmıştır; ekibin modeli değildir.)*
- [K3-11] "Two drones flying together: MJX X101 and DJI Phantom 3," YouTube. [Online]. Available: https://www.youtube.com/watch?v=oZjSGuwNfj8 (accessed Dec. 7, 2026). *(Test videosu `ek_iki_drone_bulutlu`, 0:10–0:40.)*
- [K3-12] "TWO BIRDS FLYING IN THE SKY 4K," YouTube. [Online]. Available: https://www.youtube.com/watch?v=wZVbPe5HVvg (accessed Dec. 7, 2026). *(Test videosu `ek_kus_ikili_negatif`, 0:00–0:30.)*
- [K3-13] "Small UAP Insectoid Recons Drone Pilots During Pre-Flight (4K)," YouTube. [Online]. Available: https://www.youtube.com/watch?v=2gGMJJTsRO0 (accessed Dec. 7, 2026). *(Test videosu `ek_kucuk_drone_uzak`, 0:05–0:35.)*
- [K3-14] "Multiple drones flights 4K," YouTube. [Online]. Available: https://www.youtube.com/watch?v=W0Zvscn5cY4 (accessed Dec. 21, 2026). *(Test videosu `yeni_tek_drone_4k_uzak_yakin`, 0:36–1:06.)*
- [K3-15] "DJI Spark and DJI Mavic Flying Together filmed by a Phantom 4 Pro," YouTube. [Online]. Available: https://www.youtube.com/watch?v=Eu5Fh1Xgpd0 (accessed Dec. 21, 2026). *(Test videosu `yeni_iki_drone_cimen_onunde`, 0:16–0:46.)*
- [K3-16] AMOVLAB, "Formation Flying Test of Drones," YouTube. [Online]. Available: https://www.youtube.com/watch?v=1Y-3kiM6S_w (accessed Dec. 21, 2026). *(Test videosu `yeni_suru_kucuk_dronelar`, 0:33–1:03.)*
- [K3-17] "Drones formation (at daytime)," YouTube. [Online]. Available: https://www.youtube.com/watch?v=UWI7QV980tU (accessed Dec. 21, 2026). *(Test videosu `yeni_cok_kucuk_drone_cimen`, 1:00–1:30.)*
- [K3-18] "Kopie van Two Drones Filming Each Other," YouTube. [Online]. Available: https://www.youtube.com/watch?v=5RPgChF6CVg (accessed Dec. 21, 2026). *(Test videosu `yeni_tarla_ev_yanlis_pozitif`, 0:40–1:10.)*

### Kişi 2 (Model) kaynakları — IEEE
> `02_yontem_deneyler.md` içinde [K2-n] etiketiyle atıf yapılmıştır; nihai numaralandırma birleştirmede yapılacaktır. YOLO11 yazılımı (Jocher ve Qiu), Khanam ve Hussain, YOLO, YOLOv4, COCO, FPN, Faster R-CNN, R-CNN ve SAHI künyeleri Kişi 1'in listesinde bulunduğundan metinde [K1-n] etiketiyle atıf yapılmış, burada tekrarlanmamıştır. Künyeler yayıncı/arXiv/DBLP kayıtlarıyla doğrulanmıştır (21 Ara 2026).

- [K2-1] Ultralytics, "Ultralytics YOLO11," *Ultralytics Docs*. [Online]. Available: https://docs.ultralytics.com/models/yolo11/ (accessed Dec. 21, 2026).
- [K2-2] Ultralytics, "Performance metrics deep dive," *Ultralytics Docs*. [Online]. Available: https://docs.ultralytics.com/guides/yolo-performance-metrics/ (accessed Dec. 21, 2026).
- [K2-3] C.-Y. Wang, H.-Y. M. Liao, Y.-H. Wu, P.-Y. Chen, J.-W. Hsieh, and I.-H. Yeh, "CSPNet: A new backbone that can enhance learning capability of CNN," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW)*, 2020, pp. 1571–1580, doi: 10.1109/CVPRW50498.2020.00203.
- [K2-4] S. Liu, L. Qi, H. Qin, J. Shi, and J. Jia, "Path aggregation network for instance segmentation," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2018, pp. 8759–8768, doi: 10.1109/CVPR.2018.00913.
- [K2-5] Z. Zheng, P. Wang, W. Liu, J. Li, R. Ye, and D. Ren, "Distance-IoU loss: Faster and better learning for bounding box regression," in *Proc. AAAI Conf. Artif. Intell.*, vol. 34, no. 07, 2020, pp. 12993–13000, doi: 10.1609/aaai.v34i07.6999.
- [K2-6] X. Li, W. Wang, L. Wu, S. Chen, X. Hu, J. Li, J. Tang, and J. Yang, "Generalized focal loss: Learning qualified and distributed bounding boxes for dense object detection," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 33, 2020. [Online]. Available: https://arxiv.org/abs/2006.04388
- [K2-7] C. Feng, Y. Zhong, Y. Gao, M. R. Scott, and W. Huang, "TOOD: Task-aligned one-stage object detection," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2021. [Online]. Available: https://arxiv.org/abs/2108.07755
- [K2-8] J. Yosinski, J. Clune, Y. Bengio, and H. Lipson, "How transferable are features in deep neural networks?," in *Advances in Neural Information Processing Systems (NIPS)*, vol. 27, 2014, pp. 3320–3328.
- [K2-9] A. Neubeck and L. Van Gool, "Efficient non-maximum suppression," in *Proc. 18th Int. Conf. Pattern Recognit. (ICPR)*, vol. 3, 2006, pp. 850–855, doi: 10.1109/ICPR.2006.479.
- [K2-10] Ultralytics, "Model training with Ultralytics YOLO," *Ultralytics Docs*. [Online]. Available: https://docs.ultralytics.com/modes/train/ (accessed Dec. 21, 2026).
- [K2-11] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2019. [Online]. Available: https://arxiv.org/abs/1711.05101
