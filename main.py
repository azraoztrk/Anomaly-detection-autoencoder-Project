import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from src.preprocessing import create_dataset, scale_data
from src.autoencoder import Autoencoder
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

df = create_dataset()   #preprocessing içinde oluşturduğumuz create_dataset fonksiyonunu çağırıyoruz.

print("original dataset:")
print(df.head())
print("\nDataset shape:", df.shape)    #data frame'in boyutunu verir.

#data setimizi training ve validation olmak üzere ikiye ayırmak için scikit learn kütüphanesinin train_test_split() fonk.'nu kullanıyoruz.
train_df, validation_df = train_test_split(
    df,
    test_size=0.2,        #Verinin %20'sinin ikinci gruba (validation) ayrılmasını sağlar.
    random_state=42          #Bölme işleminin tekrarlanabilir olmasını sağlar.
)


X_train_scaled, scaler = scale_data(train_df)           #Training verisinin ortalaması ve standart sapması öğrenilir, Training verisi standartlaştırılır, Scaler nesnesi saklanır.
X_validation_scaled = scaler.transform(validation_df)             #validation verisi, aynı scaler ile dönüştürülür.

#Tensor, PyTorch'un sayısal verileri temsil etmek ve hesaplamak için kullandığı veri yapısıdır.
X_train = torch.tensor(         #NumPy dizisini PyTorch tensorüne dönüştürür.
    X_train_scaled,
    dtype=torch.float32         #Verilerin 32-bit floating point formatında tutulmasını sağlar.
)

X_validation = torch.tensor(
    X_validation_scaled,
    dtype=torch.float32
)


#Burada modelimizin hangi işlemci üzerinde çalışacağını belirliyoruz.
if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("\nSelected device:", device)

#Tensorlerimizi seçtiğimiz cihaza taşıyoruz. Model ve veriler aynı cihazda olmalı.
X_train = X_train.to(device)
X_validation = X_validation.to(device)

model = Autoencoder().to(device)      #Burada autoencoder.py dosyasında tanımladığımız sınıftan bir model nesnesi oluşturuyoruz.


#Burası eğitim sürecimizin temel bölümü.
criterion = nn.MSELoss()      #MSE = Mean Squared Error. Modelin ürettiği reconstruction ile orijinal veri arasındaki ortalama karesel farkı hesaplar.

optimizer = torch.optim.Adam(      #Bizim Autoencoder projemizde amaç, reconstruction error değerini azaltmak.
    model.parameters(),
    lr=0.01                #Learning rate, yani öğrenme oranı. Optimizer'ın ağırlıkları ne büyüklükte adımlarla güncelleyeceğini etkiler.
)


#Şimdi modelin gerçekten öğrendiği bölüme geldik.
epochs = 500            #Yani modelimiz 400 training örneğinin tamamını 500 kez işliyor.

loss_history = []

for epoch in range(epochs):
    reconstructed = model(X_train)       #Eğitim verimizi Autoencoder'a gönderir. Model yeniden oluşturulmuş bir çıktı üretir.
    loss = criterion(reconstructed, X_train)      #Orijinal veri ile yeniden oluşturulan veri arasındaki MSE hata hesaplanır.
    loss_history.append(loss.item())         #Her epoch'ta hesaplanan Loss değerini listeye kaydediyor. Daha sonra bu listeyi Training Loss grafiğini çizmek için kullanıyoruz.
    optimizer.zero_grad()        #Önceki iterasyondan kalan gradient değerlerini temizler.
    loss.backward()         #Hatanın model ağırlıklarına göre gradientlerini hesaplar.
    optimizer.step()        #Optimizer, hesaplanan gradientleri kullanarak modelin ağırlıklarını günceller.

    if (epoch + 1) % 100 == 0:           #Her epoch'ta ekrana çıktı yazdırmak yerine 100 epoch'ta bir yazdırıyoruz.
        print(
            f"Epoch [{epoch+1}/{epochs}], "
            f"Loss: {loss.item():.6f}"
        )


#Eğitim tamamlandıktan sonra modelin değerlendirme aşamasına geçiyoruz.
model.eval()   #modeli değerlendirme moduna alır.

with torch.no_grad():        #gradient hesaplamasını kapatır. Bu bölümde modelin ağırlıklarını güncellemiyoruz.
    validation_reconstructed = model(X_validation)         #Validation verisini modelden geçiriyoruz.

    validation_errors = torch.mean(                #Her validation satırı için reconstruction error hesaplıyoruz.
        (X_validation - validation_reconstructed) ** 2,
        dim=1             #dim=1 burada satır başına, özellikler üzerinden ortalama almamızı sağlar.
    )


#threshold belirleme
threshold = torch.quantile(validation_errors, 0.95).item()       #Validation hatalarının yaklaşık %95'inin altında kalacağı bir eşik belirliyoruz.

print("Threshold:", threshold)


#Test verilerimizi hazırlama kısmı. Burada modelimizin eğitim sırasında görmediği beş yeni örnek oluşturuyoruz.
test_data = pd.DataFrame(
    [
        [22.5, 10.5, 3.1],
        [23.0, 10.8, 3.0],
        [90.0, 50.0, 40.0],
        [21.5, 10.2, 2.9],
        [85.0, 45.0, 35.0]
    ],
    columns=["Temperature", "Pressure", "Vibration"]
)

test_scaled = scaler.transform(test_data)       #Test verilerini daha önce training verisiyle öğrenilmiş scaler üzerinden dönüştürüyoruz.

X_test = torch.tensor(              #Test verisini tensor yapıp MPS cihazına taşıyoruz.
    test_scaled,
    dtype=torch.float32
).to(device)


#Burada test verilerimizi Autoencoder'a gönderiyoruz. Model her veri için üç özellikli reconstruction oluşturuyor, Ardından her satır için MSE hesaplıyoruz, Böylece elimizde beş reconstruction error değeri oluyor.
with torch.no_grad():
    test_reconstructed = model(X_test)

    test_errors = torch.mean(
        (X_test - test_reconstructed)**2,
        dim=1
    )


#Son bölümümüzde modelin tahminlerini değerlendiriyoruz.
y_true = [0,0,1,0,1]        #Burada gerçek etiketlerimizi tanımlıyoruz:

y_pred = []

for error in test_errors:             #Modelin tahminlerini oluşturuyoruz, Yani her test verisinin error değerini threshold ile karşılaştırıyoruz.
    if error.item() > threshold:
        y_pred.append(1)
    else:
        y_pred.append(0)

precision = precision_score(y_true,y_pred)         #Precision, Recall ve F1-Score hesaplanıyor.
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true,y_pred)

print("\nEvaluation Metrics:")

print("Precision:", precision)
print("Recall:", recall)
print("F1-Score:", f1)

cm = confusion_matrix(y_true,y_pred)     #Confusion Matrix oluşturuluyor.

print("\nConfusion Matrix:")
print(cm)


#Grafiklerin oluşturulduğu kısım
plt.figure(figsize=(8,5))       #Training Loss grafiğini çiziyoruz.
plt.plot(loss_history, label="Training Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Autoencoder Training Loss")

plt.legend()
plt.grid(True)

plt.savefig("results/training_loss.png")

plt.show()


test_errors_np = test_errors.cpu().numpy()
plt.figure(figsize=(8,5))
plt.bar(                                 #Reconstruction Error sütunlarını ve Threshold çizgisini gösteriyoruz.
    range(len(test_errors_np)),
    test_errors_np,
    label="Reconstructed Error"
)

plt.axhline(                             #Reconstruction Error sütunlarını ve Threshold çizgisini gösteriyoruz.
    y=threshold,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Threshold ({threshold:.4f})"
)

plt.yscale("log")

plt.xlabel("Test data")
plt.ylabel("Reconstructed Error")
plt.title("Anomaly Detection Results")

plt.legend()
plt.grid(axis="y")

plt.savefig("results/reconstruction_errors.png")

plt.show()