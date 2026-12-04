"""SAHİBİ: Kişi 2 (Model)

Eğitilmiş modeli test setinde değerlendirir, results/metrics/metrics.csv'ye yazar.
Kolonlar: model,mAP50,mAP50-95,precision,recall,fps
Çalıştırma: python scripts/evaluate.py --weights models/weights/best.pt

TODO (Kişi 2): ultralytics YOLO(...).val(data="data/data.yaml", split="test") kullan.
"""
