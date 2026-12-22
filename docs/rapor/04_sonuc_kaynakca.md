# Bölüm 9–10: Sonuç ve Kaynakça

## 9. Sonuç ve Gelecek Çalışmalar

Bu çalışmada hazır araçlar (Ultralytics YOLO11, ByteTrack, Streamlit) birleştirilerek videoda İHA tespit eden ve takip eden, sıradan bir dizüstünde gerçek zamanlı çalışan bir sistem kurulmuştur. İki açık veri setinden oluşturulan, video bazında sızıntısız bölünmüş tek sınıflı veri setiyle ince ayarlanan YOLO11n, ayrı tutulan test kümesinde 0,814 mAP50 (0,507 mAP50-95) değerine ulaşmış ve Apple M4 üzerinde saniyede yaklaşık 109 kare işlemiştir. YOLO11s yalnızca küçük bir doğruluk artışı (0,820 mAP50) sağlarken yaklaşık 1,7 kat yavaş kaldığından sistemde YOLO11n tercih edilmiştir. Takipte ByteTrack, BoT-SORT'a göre daha hızlı (63,8'e karşı 57,0 FPS) çalışmış ve kuş videolarında daha az sahte iz açmıştır.

**Ana bulgular.** (i) Başarımı nesne boyutundan çok görüntü kaynağı belirlemektedir (Drone vs Bird alt kümesinde 0,739, UAV_tv'de 0,895 mAP50). (ii) Kaçırmaların çoğu, modelin doğru yerde düşük güvenle bulduğu İHA'lardır; ByteTrack'in düşük skorlu kutuları ikinci eşleştirmede kullanması bu nedenle takipte yararlıdır. (iii) Ekran yazılarının kısayol olarak öğrenildiğine dair bir bulgu yoktur. (iv) Hazır bir YOLO11n drone modeli YouTube videolarında daha çok İHA bulurken etiketli test kümesinde belirgin şekilde geride kalmıştır (0,600 mAP50); yani kendi test kümesinde iyi olan bir model farklı sahnelere aynı ölçüde genellenmeyebilmektedir.

**Sınırlılıklar.** Veri seti çeşitliliği sınırlıdır ve yerden çekilmiş geniş açılı sahneler azdır; kuşlar tüm modellerde en sık yanlış alarm kaynağıdır; takip değerlendirmesi etiketsiz videolarda vekil metriklerle (benzersiz ID sayısı, tespit oranı) yapılmıştır.

**Gelecek çalışmalar.**
- Daha yüksek giriş çözünürlüğü (imgsz = 960) ve dilimleyerek çıkarım (SAHI) ile küçük nesne tespiti
- Kuşlar ve uçaklar için zor negatif örnekler ya da ayrı negatif sınıflar
- Yer seviyesinden çekilmiş İHA görüntüleri ve daha uzun eğitim
- Termal kamera verisiyle gece tespiti
- Jetson gibi gömülü cihazlarda gerçek zamanlı çalıştırma
- Etiketli takip videolarıyla MOTA/IDF1 gibi standart takip metrikleri

## 10. Kaynakça
> Kaynaklar IEEE biçimindedir ve her bölümde [K1-n], [K2-n], [K3-n] etiketleriyle atıf yapılmıştır. Bölümler arasında yinelenen künyeler ilgili notlarda belirtilmiştir.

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
