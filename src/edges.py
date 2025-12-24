import numpy as np
from src import filters_spatial


def sobel_filter(image):
    Kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    Ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])

    Ix = filters_spatial.convolve2d(image, Kx).astype(float)
    Iy = filters_spatial.convolve2d(image, Ky).astype(float)

    magnitude = np.hypot(Ix, Iy)
    magnitude = magnitude / np.max(magnitude) * 255
    theta = np.arctan2(Iy, Ix)
    return magnitude.astype(np.uint8), theta


def prewitt_filter(image):
    Kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
    Ky = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])
    Ix = filters_spatial.convolve2d(image, Kx).astype(float)
    Iy = filters_spatial.convolve2d(image, Ky).astype(float)
    magnitude = np.hypot(Ix, Iy)
    return (magnitude / np.max(magnitude) * 255).astype(np.uint8)


def roberts_filter(image):
    Kx = np.array([[1, 0], [0, -1]])
    Ky = np.array([[0, 1], [-1, 0]])
    Ix = filters_spatial.convolve2d(image, Kx).astype(float)
    Iy = filters_spatial.convolve2d(image, Ky).astype(float)
    magnitude = np.hypot(Ix, Iy)
    return (magnitude / np.max(magnitude) * 255).astype(np.uint8)


def non_max_suppression(magnitude, theta):
    H, W = magnitude.shape
    Z = np.zeros((H, W), dtype=np.int32)
    angle = theta * 180. / np.pi
    angle[angle < 0] += 180

    for i in range(1, H - 1):
        for j in range(1, W - 1):
            q = 255
            r = 255
            if (0 <= angle[i, j] < 22.5) or (157.5 <= angle[i, j] <= 180):
                q = magnitude[i, j + 1]
                r = magnitude[i, j - 1]
            elif (22.5 <= angle[i, j] < 67.5):
                q = magnitude[i + 1, j - 1]
                r = magnitude[i - 1, j + 1]
            elif (67.5 <= angle[i, j] < 112.5):
                q = magnitude[i + 1, j]
                r = magnitude[i - 1, j]
            elif (112.5 <= angle[i, j] < 157.5):
                q = magnitude[i - 1, j - 1]
                r = magnitude[i + 1, j + 1]

            if (magnitude[i, j] >= q) and (magnitude[i, j] >= r):
                Z[i, j] = magnitude[i, j]
            else:
                Z[i, j] = 0
    return Z


def threshold_hysteresis(img, lowThresholdRatio=0.05, highThresholdRatio=0.09):
    highThreshold = img.max() * highThresholdRatio
    lowThreshold = highThreshold * lowThresholdRatio

    M, N = img.shape
    res = np.zeros((M, N), dtype=np.int32)

    weak = np.int32(25)
    strong = np.int32(255)

    strong_i, strong_j = np.where(img >= highThreshold)
    zeros_i, zeros_j = np.where(img < lowThreshold)
    weak_i, weak_j = np.where((img <= highThreshold) & (img >= lowThreshold))

    res[strong_i, strong_j] = strong
    res[weak_i, weak_j] = weak

    for i in range(1, M - 1):
        for j in range(1, N - 1):
            if (res[i, j] == weak):
                if ((res[i + 1, j - 1] == strong) or (res[i + 1, j] == strong) or (res[i + 1, j + 1] == strong)
                        or (res[i, j - 1] == strong) or (res[i, j + 1] == strong)
                        or (res[i - 1, j - 1] == strong) or (res[i - 1, j] == strong) or (res[i - 1, j + 1] == strong)):
                    res[i, j] = strong
                else:
                    res[i, j] = 0
    return res.astype(np.uint8)


def canny_edge_detection(image):
    smoothed = filters_spatial.gaussian_filter(image, kernel_size=5, sigma=1.4)
    magnitude, theta = sobel_filter(smoothed)
    thin_edges = non_max_suppression(magnitude, theta)
    final_edges = threshold_hysteresis(thin_edges, 0.05, 0.15)
    return final_edges


def hough_line_transform(edge_image, threshold=100):
    H, W = edge_image.shape
    diag_len = int(np.sqrt(H ** 2 + W ** 2))
    rhos = np.linspace(-diag_len, diag_len, diag_len * 2)
    thetas = np.deg2rad(np.arange(-90, 90))
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    num_thetas = len(thetas)

    accumulator = np.zeros((2 * diag_len, num_thetas), dtype=np.uint64)
    y_idxs, x_idxs = np.nonzero(edge_image)

    for i in range(len(x_idxs)):
        x = x_idxs[i]
        y = y_idxs[i]
        for t_idx in range(num_thetas):
            rho = int(round(x * cos_t[t_idx] + y * sin_t[t_idx])) + diag_len
            accumulator[rho, t_idx] += 1

    lines = []
    for r in range(accumulator.shape[0]):
        for t in range(accumulator.shape[1]):
            if accumulator[r, t] >= threshold:
                rho = rhos[r]
                theta = thetas[t]
                lines.append((rho, theta))

    return accumulator, lines