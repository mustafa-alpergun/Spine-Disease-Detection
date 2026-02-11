# 1. KÜTÜPHANELERİ ÇAĞIRMA (Alet Çantasını Açıyoruz)
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras import layers, models, optimizers

# 2. VERİ YOLLARI VE AYARLAR (Şantiyeyi Kuruyoruz)
train_dir = r"C:\Users\muham\Downloads\archive (5)\LumbarSpinalStenosis\LumbarSpinalStenosis\train"
test_dir = r"C:\Users\muham\Downloads\archive (5)\LumbarSpinalStenosis\LumbarSpinalStenosis\test"

# Görüntüleri makinenin anlayacağı boyuta (224x224 piksel) getiriyoruz.
img_height, img_width = 224, 224
batch_size = 32 # Makineye fotoğrafları 32'şerli paketler halinde vereceğiz.

# 3. VERİ İŞLEME VE ARTIRMA (Ham Maddeyi İşliyoruz)
# Rescale=1./255: Piksel renk değerlerini 0-255 arasından 0-1 arasına sıkıştırır (Matematiksel işlem kolaylığı).
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,      # Fotoğrafı rastgele 20 derece döndür (Farklı açılardan öğrensin).
    zoom_range=0.2,         # Rastgele yakınlaştır.
    horizontal_flip=True    # Rastgele yatay çevir.
)

test_datagen = ImageDataGenerator(rescale=1./255) # Test verisiyle oynamıyoruz, sadece 0-1 yapıyoruz.

# Veriyi klasörlerden çekip akış haline getiriyoruz.
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical' # 3 sınıfımız olduğu için (Hernia, No, Thecal) 'categorical' seçtik.
)

validation_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical'
)

# 4. MODEL MİMARİSİ (Binayı İnşa Ediyoruz)
# ResNet50: Google'ın eğittiği devasa bir yapay zeka beyni.
# include_top=False: "Kendi karar katmanını at, sadece görme yeteneğini al" diyoruz.
# weights='imagenet': "Daha önce öğrendiğin ağırlıkları (bilgileri) kullan."
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(img_height, img_width, 3))

# Temel modelin bilgilerini donduruyoruz ki bizim az verimizle bozulmasın.
base_model.trainable = False 

# Şimdi kendi özel katmanlarımızı ekliyoruz:
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(), # Görüntüden gelen binlerce özelliği özetle (Ortalamasını al).
    layers.Dense(1024, activation='relu'), # 1024 nöronlu bir düşünme katmanı ekle.
    layers.Dropout(0.5), # Ezberlemeyi önlemek için nöronların %50'sini rastgele kapat.
    layers.Dense(3, activation='softmax') # SONUÇ KATMANI: 3 hastalık türü için olasılık ver (Toplamı 1 olsun).
])

# 5. DERLEME (Motoru Çalıştırma Ayarları)
# Optimizer (Adam): Hatanı nasıl düzelteceğini belirleyen algoritma. Learning rate çok düşük (0.0001) ki hassas öğrensin.
# Loss (Categorical Crossentropy): Tahmin ile gerçek arasındaki hatayı ölçen cetvel.
# Metrics (Recall): HASSASİYET istediğin için 'Recall' ekledik. Hastalığı kaçırmamak (False Negative yapmamak) için en önemli metrik budur.
model.compile(optimizer=optimizers.Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy', tf.keras.metrics.Recall()])

# 6. EĞİTİM (Makine Öğreniyor)
# Epochs=10: Veri setinin üzerinden 10 kere geç.
history = model.fit(
    train_generator,
    epochs=10,
    validation_data=validation_generator
)

print("Mühendis Bey, model eğitimi tamamlandı.")