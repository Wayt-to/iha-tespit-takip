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

### Kişi 1 (Veri) kaynakları — IEEE
> `01_giris_veri.md` içinde [K1-n] etiketiyle atıf yapılmıştır; nihai numaralandırma birleştirmede yapılacaktır. Künyeler Crossref/arXiv/resmî sayfalar üzerinden doğrulanmıştır (5 Ara 2026). [K1-20]–[K1-23] künyeleri Kişi 3'ün [K3-6], [K3-7], [K3-1], [K3-2] girdileriyle aynıdır (birleştirmede tekilleştirilecek).

- [K1-1] B. Taha and A. Shoufan, "Machine learning-based drone detection and classification: State-of-the-art in research," *IEEE Access*, vol. 7, pp. 138669–138682, 2019, doi: 10.1109/ACCESS.2019.2942944.
- [K1-2] R. Girshick, J. Donahue, T. Darrell, and J. Malik, "Rich feature hierarchies for accurate object detection and semantic segmentation," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2014, pp. 580–587, doi: 10.1109/CVPR.2014.81.
- [K1-3] S. Ren, K. He, R. Girshick, and J. Sun, "Faster R-CNN: Towards real-time object detection with region proposal networks," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 39, no. 6, pp. 1137–1149, Jun. 2017, doi: 10.1109/TPAMI.2016.2577031.
- [K1-4] J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, "You only look once: Unified, real-time object detection," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 779–788, doi: 10.1109/CVPR.2016.91.
- [K1-5] W. Liu, D. Anguelov, D. Erhan, C. Szegedy, S. Reed, C.-Y. Fu, and A. C. Berg, "SSD: Single shot multibox detector," in *Computer Vision – ECCV 2016*, Lecture Notes in Computer Science, vol. 9905. Cham, Switzerland: Springer, 2016, pp. 21–37, doi: 10.1007/978-3-319-46448-0_2.
- [K1-6] J. Redmon and A. Farhadi, "YOLOv3: An incremental improvement," 2018, *arXiv:1804.02767*.
- [K1-7] A. Bochkovskiy, C.-Y. Wang, and H.-Y. M. Liao, "YOLOv4: Optimal speed and accuracy of object detection," 2020, *arXiv:2004.10934*.
- [K1-8] G. Jocher and J. Qiu, *Ultralytics YOLO11*, ver. 11.0.0, 2024. [Online]. Available: https://github.com/ultralytics/ultralytics (AGPL-3.0).
- [K1-9] R. Khanam and M. Hussain, "YOLOv11: An overview of the key architectural enhancements," 2024, *arXiv:2410.17725*.
- [K1-10] N. Carion, F. Massa, G. Synnaeve, N. Usunier, A. Kirillov, and S. Zagoruyko, "End-to-end object detection with transformers," in *Computer Vision – ECCV 2020*, Lecture Notes in Computer Science, vol. 12346. Cham, Switzerland: Springer, 2020, pp. 213–229, doi: 10.1007/978-3-030-58452-8_13.
- [K1-11] Y. Zhao, W. Lv, S. Xu, J. Wei, G. Wang, Q. Dang, Y. Liu, and J. Chen, "DETRs beat YOLOs on real-time object detection," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2024, pp. 16965–16974, doi: 10.1109/CVPR52733.2024.01605.
- [K1-12] T.-Y. Lin, M. Maire, S. Belongie, J. Hays, P. Perona, D. Ramanan, P. Dollár, and C. L. Zitnick, "Microsoft COCO: Common objects in context," in *Computer Vision – ECCV 2014*, Lecture Notes in Computer Science, vol. 8693. Cham, Switzerland: Springer, 2014, pp. 740–755, doi: 10.1007/978-3-319-10602-1_48.
- [K1-13] COCO Consortium, "COCO API — pycocotools/cocoeval.py" (nesne alanı aralıkları: küçük < 32², orta 32²–96², büyük > 96²). [Online]. Available: https://github.com/cocodataset/cocoapi (accessed Dec. 5, 2026).
- [K1-14] T.-Y. Lin, P. Dollár, R. Girshick, K. He, B. Hariharan, and S. Belongie, "Feature pyramid networks for object detection," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2017, pp. 936–944, doi: 10.1109/CVPR.2017.106.
- [K1-15] F. C. Akyon, S. O. Altinuc, and A. Temizel, "Slicing aided hyper inference and fine-tuning for small object detection," in *Proc. IEEE Int. Conf. Image Process. (ICIP)*, 2022, pp. 966–970, doi: 10.1109/ICIP46576.2022.9897990.
- [K1-16] A. Coluccia *et al.*, "Drone-vs-Bird detection challenge at IEEE AVSS2017," in *Proc. 14th IEEE Int. Conf. Adv. Video Signal Based Surveill. (AVSS)*, 2017, pp. 1–6, doi: 10.1109/AVSS.2017.8078464.
- [K1-17] A. Coluccia *et al.*, "Drone vs. Bird detection: Deep learning algorithms and results from a grand challenge," *Sensors*, vol. 21, no. 8, Art. no. 2824, 2021, doi: 10.3390/s21082824.
- [K1-18] F. Svanström, C. Englund, and F. Alonso-Fernandez, "Real-time drone detection and tracking with visible, thermal and acoustic sensors," in *Proc. 25th Int. Conf. Pattern Recognit. (ICPR)*, 2021, pp. 7265–7272, doi: 10.1109/ICPR48806.2021.9413241.
- [K1-19] N. Jiang *et al.*, "Anti-UAV: A large-scale benchmark for vision-based UAV tracking," *IEEE Trans. Multimedia*, vol. 25, pp. 486–500, 2023, doi: 10.1109/TMM.2021.3128047.
- [K1-20] A. Bewley, Z. Ge, L. Ott, F. Ramos, and B. Upcroft, "Simple online and realtime tracking," in *Proc. IEEE Int. Conf. Image Process. (ICIP)*, 2016, pp. 3464–3468, doi: 10.1109/ICIP.2016.7533003.
- [K1-21] N. Wojke, A. Bewley, and D. Paulus, "Simple online and realtime tracking with a deep association metric," in *Proc. IEEE Int. Conf. Image Process. (ICIP)*, 2017, pp. 3645–3649, doi: 10.1109/ICIP.2017.8296962.
- [K1-22] Y. Zhang, P. Sun, Y. Jiang, D. Yu, F. Weng, Z. Yuan, P. Luo, W. Liu, and X. Wang, "ByteTrack: Multi-object tracking by associating every detection box," in *Computer Vision – ECCV 2022*, Lecture Notes in Computer Science, vol. 13682. Cham, Switzerland: Springer, 2022, pp. 1–21, doi: 10.1007/978-3-031-20047-2_1.
- [K1-23] N. Aharon, R. Orfaig, and B.-Z. Bobrovsky, "BoT-SORT: Robust associations multi-pedestrian tracking," 2022, *arXiv:2206.14651*.
- [K1-24] Drone Detection Project, "Drone vs Bird Detection Dataset," Roboflow Universe, Roboflow, ver. 3, 2024. [Online]. Available: https://universe.roboflow.com/drone-detection-project/drone-vs-bird-detection (accessed Dec. 5, 2026).
- [K1-25] S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, vol. 4, no. 9, Art. no. 100804, Sep. 2023, doi: 10.1016/j.patter.2023.100804.
- [K1-26] antiuav-hab1g, "uav_tv Dataset," Roboflow Universe, Roboflow, ver. 10, 2025. [Online]. Available: https://universe.roboflow.com/antiuav-hab1g/uav_tv (accessed Dec. 5, 2026).
- [K1-27] Royalty Free Content, "Drone Flying Against Clear Blue Sky," YouTube, Apr. 20, 2026. [Online Video]. Available: https://www.youtube.com/watch?v=-iASFN-Xj6c (accessed Dec. 5, 2026). Lisans: Creative Commons Atıf (CC BY), YouTube; açıklamada belirtilen özgün kaynak: Pexels, video 32368171.
- [K1-28] StoreWorldwide, "White Quadcopter Flyover: Drone Passes Right Over the Rooftop," YouTube, Nov. 27, 2024. [Online Video]. Available: https://www.youtube.com/watch?v=urAZW6IM77c (accessed Dec. 5, 2026). Standart YouTube lisansı; yalnızca eğitim amaçlı kullanılmıştır.
- [K1-29] Free Stock Footage 4K, "Flying Birds 4K Video - Free HD Stock Footage - No Copyright - Bird Animals Sky," YouTube, May 24, 2018. [Online Video]. Available: https://www.youtube.com/watch?v=KLezgwLA_94 (accessed Dec. 5, 2026). Lisans: Creative Commons Atıf (CC BY), YouTube.
- [K1-30] R. Geirhos, J.-H. Jacobsen, C. Michaelis, R. Zemel, W. Brendel, M. Bethge, and F. A. Wichmann, "Shortcut learning in deep neural networks," *Nature Machine Intelligence*, vol. 2, no. 11, pp. 665–673, Nov. 2020, doi: 10.1038/s42256-020-00257-z.
- [K1-31] M. Bertalmio, A. L. Bertozzi, and G. Sapiro, "Navier-Stokes, fluid dynamics, and image and video inpainting," in *Proc. IEEE Comput. Soc. Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Kauai, HI, USA, 2001, vol. 1, pp. I-355–I-362, doi: 10.1109/CVPR.2001.990497.
- [K1-32] A. Telea, "An image inpainting technique based on the fast marching method," *Journal of Graphics Tools*, vol. 9, no. 1, pp. 23–34, 2004, doi: 10.1080/10867651.2004.10487596.
- [K1-33] G. Buchsbaum, "A spatial processor model for object colour perception," *Journal of the Franklin Institute*, vol. 310, no. 1, pp. 1–26, Jul. 1980, doi: 10.1016/0016-0032(80)90058-7.
