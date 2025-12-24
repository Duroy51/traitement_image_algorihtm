import numpy as np

def pad_image(image, pad_h, pad_w):
    h, w = image.shape
    padded = np.zeros((h + 2 * pad_h, w + 2 * pad_w), dtype=image.dtype)
    padded[pad_h:-pad_h, pad_w:-pad_w] = image
    return padded

def convolve2d(image, kernel):
    k_h, k_w = kernel.shape
    pad_h, pad_w = k_h // 2, k_w // 2
    padded_img = pad_image(image, pad_h, pad_w).astype(float)
    kernel = np.flipud(np.fliplr(kernel))
    output = np.zeros_like(image, dtype=float)
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            region = padded_img[i:i+k_h, j:j+k_w]
            output[i, j] = np.sum(region * kernel)
    return np.clip(output, 0, 255).astype(np.uint8)

def mean_filter(image, kernel_size=3):
    kernel = np.ones((kernel_size, kernel_size)) / (kernel_size ** 2)
    return convolve2d(image, kernel)

def gaussian_kernel(size, sigma=1.0):
    ax = np.linspace(-(size - 1) / 2., (size - 1) / 2., size)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-0.5 * (np.square(xx) + np.square(yy)) / np.square(sigma))
    return kernel / np.sum(kernel)

def gaussian_filter(image, kernel_size=5, sigma=1.0):
    kernel = gaussian_kernel(kernel_size, sigma)
    return convolve2d(image, kernel)

def median_filter(image, kernel_size=3):
    pad = kernel_size // 2
    padded_img = pad_image(image, pad, pad)
    output = np.zeros_like(image)
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            region = padded_img[i:i+kernel_size, j:j+kernel_size]
            output[i, j] = np.median(region)
    return output

def laplacian_filter(image):
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
    k_h, k_w = kernel.shape
    pad_h, pad_w = k_h // 2, k_w // 2
    padded_img = pad_image(image, pad_h, pad_w).astype(float)
    output = np.zeros_like(image, dtype=float)
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            region = padded_img[i:i+k_h, j:j+k_w]
            output[i, j] = np.sum(region * kernel)
    output = np.abs(output)
    output = output * 255 / (np.max(output) + 1e-5)
    return output.astype(np.uint8)