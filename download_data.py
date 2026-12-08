from ultralytics.data.utils import check_det_dataset

# VisDrone.yaml: Ultralytics'in içindeki hazır veri seti tanımı.
# Veri seti yoksa indirir ve etiketleri YOLO formatına çevirir.
info = check_det_dataset("VisDrone.yaml", autodownload=True)

print("Sınıflar:", info["names"])
print("Eğitim görüntüleri:", info["train"])
print("Doğrulama görüntüleri:", info["val"])