from ultralytics.data.utils import check_det_dataset

info = check_det_dataset("VisDrone.yaml", autodownload=True)

print("Sınıflar:", info["names"])
print("Eğitim görüntüleri:", info["train"])
print("Doğrulama görüntüleri:", info["val"])