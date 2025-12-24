import numpy as np


def compute_histogram(image):
    hist = np.zeros(256, dtype=int)
    flat = image.flatten()
    for pixel in flat:
        hist[pixel] += 1
    return hist


def linear_stretch(image):
    img_min = np.min(image)
    img_max = np.max(image)
    if img_max - img_min == 0:
        return image

    lut = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        val = 255 * (i - img_min) / (img_max - img_min)
        lut[i] = np.clip(val, 0, 255)

    return lut[image]


def histogram_equalization(image):
    hist = compute_histogram(image)
    cdf = hist.cumsum()
    cdf_normalized = cdf * 255 / cdf[-1]
    equalized = np.interp(image.flatten(), range(256), cdf_normalized)
    return equalized.reshape(image.shape).astype(np.uint8)


def invert_image(image):
    return 255 - image


def adjust_brightness(image, value):
    return np.clip(image.astype(int) + value, 0, 255).astype(np.uint8)


def add_images(img1, img2):
    if img1.shape != img2.shape:
        img2 = np.resize(img2, img1.shape)
    return np.clip(img1.astype(int) + img2.astype(int), 0, 255).astype(np.uint8)


def subtract_images(img1, img2):
    if img1.shape != img2.shape:
        img2 = np.resize(img2, img1.shape)
    return np.clip(img1.astype(int) - img2.astype(int), 0, 255).astype(np.uint8)


def multiply_images(img1, factor):
    return np.clip(img1.astype(float) * factor, 0, 255).astype(np.uint8)