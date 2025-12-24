import numpy as np


def create_structuring_element(size):
    return np.ones((size, size), dtype=np.uint8)


def erode(image, struct_elem):
    h, w = image.shape
    sh, sw = struct_elem.shape
    pad_h, pad_w = sh // 2, sw // 2

    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant', constant_values=0)
    eroded = np.zeros_like(image)

    for i in range(h):
        for j in range(w):
            region = padded[i:i + sh, j:j + sw]
            if np.all(region[struct_elem == 1] == 255):
                eroded[i, j] = 255
            else:
                eroded[i, j] = 0
    return eroded


def dilate(image, struct_elem):
    h, w = image.shape
    sh, sw = struct_elem.shape
    pad_h, pad_w = sh // 2, sw // 2

    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant', constant_values=0)
    dilated = np.zeros_like(image)

    for i in range(h):
        for j in range(w):
            region = padded[i:i + sh, j:j + sw]
            if np.any(region[struct_elem == 1] == 255):
                dilated[i, j] = 255
            else:
                dilated[i, j] = 0
    return dilated


def opening(image, struct_elem):
    return dilate(erode(image, struct_elem), struct_elem)


def closing(image, struct_elem):
    return erode(dilate(image, struct_elem), struct_elem)


def morphological_gradient(image, struct_elem):
    dilated = dilate(image, struct_elem)
    eroded = erode(image, struct_elem)
    return dilated - eroded