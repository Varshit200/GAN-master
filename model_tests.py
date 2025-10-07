from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Reshape, Activation, LeakyReLU, BatchNormalization, UpSampling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K
import numpy as np
import pytest
import glob
import os
import train
import cv2
import model

# ----------- TESTS -------------

def test_generator_model():
    input_data = np.random.rand(1, 100)
    generator = model.generator_model()
    adam = Adam(learning_rate=0.0002, beta_1=0.5, beta_2=0.999, epsilon=1e-08)
    generator.compile(loss='binary_crossentropy', optimizer=adam)
    pred = generator.predict(input_data)
    return pred.shape

def test_discriminator_model():
    input_data = np.random.rand(1, 3, 64, 64)
    discriminator = model.discriminator_model()
    adam = Adam(learning_rate=0.0002, beta_1=0.5, beta_2=0.999, epsilon=1e-08)
    discriminator.compile(loss='binary_crossentropy', optimizer=adam)
    pred = discriminator.predict(input_data)
    print(pred)

def test_encoder_model():
    input_data = np.random.rand(5, 5)
    enc, vae = model.vaencoder_model()
    adam = Adam(learning_rate=0.0002, beta_1=0.5, beta_2=0.999, epsilon=1e-08)
    enc.compile(loss='binary_crossentropy', optimizer=adam)
    pred = enc.predict(input_data)
    print(pred)

def test_vae_model():
    input_data = np.random.rand(5, 5)
    enc, vae = model.vaencoder_model()
    adam = Adam(learning_rate=0.0002, beta_1=0.5, beta_2=0.999, epsilon=1e-08)
    vae.compile(loss='binary_crossentropy', optimizer=adam)
    pred = vae.predict(input_data)
    print(pred)

def test_train_discriminator():
    path = r'../fauxtograph/images/'
    paths = glob.glob(os.path.join(path, "*.jpg"))
    if not paths:
        print("⚠️ No training images found in ../fauxtograph/images/. Skipping test_train_discriminator.")
        return

    real_images = np.array([train.load_image(p) for p in paths])
    np.random.shuffle(real_images)
    total_samples, c_dim, x_dim, y_dim = real_images.shape

    train_real_images = real_images[:total_samples // 2]
    test_real_images = real_images[total_samples // 2:]

    fake_images = np.array([np.random.uniform(-1, 1, (3, 64, 64)) for _ in range(len(real_images))])
    train_fake_images = fake_images[:total_samples // 2]
    test_fake_images = fake_images[total_samples // 2:]

    assert len(train_fake_images) == len(train_real_images)
    assert len(test_fake_images) == len(test_real_images)

    X_train = np.concatenate((train_real_images, train_fake_images))
    y_train = [1] * len(train_real_images) + [0] * len(train_fake_images)

    X_test = np.concatenate((test_real_images, test_fake_images))
    y_test = [1] * len(test_real_images) + [0] * len(test_fake_images)

    discriminator = model.discriminator_model()
    adam = Adam(learning_rate=0.0002, beta_1=0.5, beta_2=0.999, epsilon=1e-08)
    discriminator.compile(loss='binary_crossentropy', optimizer=adam, metrics=['accuracy'])

    discriminator.fit(X_train, y_train, batch_size=128, epochs=2, verbose=1, validation_data=(X_test, y_test))

def test_random_image():
    R = np.random.uniform(-1, 1, (64, 64))
    G = np.random.uniform(-1, 1, (64, 64))
    B = np.random.uniform(-1, 1, (64, 64))
    img = np.array([R, G, B])
    rolled = np.rollaxis(img, 0, 3)
    os.makedirs('results', exist_ok=True)
    cv2.imwrite('results/TEST.jpg', np.uint8(255 * 0.5 * (rolled + 1.0)))

def test_check_gen_model():
    generator = model.generator_model()
    adam_gen = Adam(learning_rate=0.00002, beta_1=0.0005, beta_2=0.999, epsilon=1e-08)
    generator.compile(loss='binary_crossentropy', optimizer=adam_gen)
    fake = np.array([train.noise_image() for _ in range(1)])
    fake_predict = generator.predict(fake)
    rolled = np.rollaxis(fake_predict[0], 0, 3)
    print(rolled)

def test_vis_img():
    # Look for any JPG in current project folder
    images = glob.glob(os.path.join("C:\\Users\\varsh\\Downloads\\gan master\\GAN-master", "*.jpg"))
    
    if not images:
        print("⚠️ No JPG found in GAN-master folder. Please put a sample.jpg there.")
        return

    path = images[0]  # take the first available image
    img = cv2.imread(path, 1)

    if img is None:
        print(f"⚠️ Could not read image at {path}")
        return

    img = np.float32(cv2.resize(img, (64, 64))) / 127.5 - 1
    img = np.rollaxis(img, 2, 0)
    rolled = np.rollaxis(img, 0, 3)
    os.makedirs('results', exist_ok=True)
    cv2.imwrite('results/real_compressed_face.jpg', np.uint8(255 * 0.5 * (rolled + 1.0)))
    print(f" Saved resized image to results/real_compressed_face.jpg")

if __name__ == "__main__":
    test_vis_img()
    pass
