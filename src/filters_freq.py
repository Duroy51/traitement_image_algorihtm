import numpy as np


def apply_fft(image):
    f = np.fft.fft2(image)
    fshift = np.fft.fftshift(f)
    return fshift


def get_magnitude_spectrum(fshift):
    magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)
    return magnitude_spectrum


def apply_ifft(fshift):
    f_ishift = np.fft.ifftshift(fshift)
    img_back = np.fft.ifft2(f_ishift)
    img_back = np.abs(img_back)
    return np.clip(img_back, 0, 255).astype(np.uint8)


def create_mask(shape, radius, mode='lowpass'):
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    mask = np.zeros((rows, cols, 2), np.uint8) if len(shape) == 3 else np.zeros((rows, cols), np.uint8)

    y, x = np.ogrid[:rows, :cols]
    mask_area = (x - ccol) ** 2 + (y - crow) ** 2 <= radius ** 2

    if mode == 'lowpass':
        mask[mask_area] = 1
    elif mode == 'highpass':
        mask = np.ones((rows, cols), np.uint8)
        mask[mask_area] = 0

    return mask


def frequency_filter(image, radius, mode='lowpass'):
    fshift = apply_fft(image)
    mask = create_mask(image.shape, radius, mode)
    fshift_filtered = fshift * mask
    img_back = apply_ifft(fshift_filtered)
    return img_back