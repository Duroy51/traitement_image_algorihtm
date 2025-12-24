import numpy as np


def otsu_threshold(image):
    hist = np.histogram(image, bins=256, range=(0, 256))[0]
    total = image.size
    current_max, threshold = 0, 0
    sum_total, sum_b, weight_b = 0, 0, 0

    for i in range(256):
        sum_total += i * hist[i]

    for i in range(256):
        weight_b += hist[i]
        if weight_b == 0:
            continue
        weight_f = total - weight_b
        if weight_f == 0:
            break

        sum_b += i * hist[i]
        mean_b = sum_b / weight_b
        mean_f = (sum_total - sum_b) / weight_f

        var_between = weight_b * weight_f * (mean_b - mean_f) ** 2

        if var_between > current_max:
            current_max = var_between
            threshold = i

    return threshold, (image > threshold).astype(np.uint8) * 255


def kmeans_segmentation(image, k=3, max_iter=10):
    pixel_values = image.reshape((-1, 1))
    pixel_values = np.float32(pixel_values)

    criteria = (str('EPSILON'), 10, 1.0)
    centers = pixel_values[np.random.choice(pixel_values.shape[0], k, replace=False)]

    for _ in range(max_iter):
        distances = np.abs(pixel_values - centers.T)
        labels = np.argmin(distances, axis=1)

        new_centers = np.array([pixel_values[labels == i].mean() for i in range(k)])
        if np.all(centers == new_centers):
            break
        centers = new_centers

    centers = np.uint8(centers)
    segmented_data = centers[labels.flatten()]
    return segmented_data.reshape(image.shape)


def region_growing(image, seed, threshold=10):
    height, width = image.shape
    visited = np.zeros_like(image, dtype=np.uint8)
    output = np.zeros_like(image, dtype=np.uint8)

    stack = [seed]
    seed_value = float(image[seed])

    while stack:
        x, y = stack.pop()
        if visited[x, y]:
            continue

        visited[x, y] = 1
        current_val = float(image[x, y])

        if abs(current_val - seed_value) <= threshold:
            output[x, y] = 255

            if x > 0: stack.append((x - 1, y))
            if x < height - 1: stack.append((x + 1, y))
            if y > 0: stack.append((x, y - 1))
            if y < width - 1: stack.append((x, y + 1))

    return output


def split_and_merge(image, std_dev_threshold=20, min_size=4):
    h, w = image.shape
    output = np.zeros_like(image)

    def split(x, y, w, h):
        region = image[y:y + h, x:x + w]
        mean = np.mean(region)
        std = np.std(region)

        if std <= std_dev_threshold or w <= min_size:
            output[y:y + h, x:x + w] = mean
        else:
            split(x, y, w // 2, h // 2)
            split(x + w // 2, y, w - w // 2, h // 2)
            split(x, y + h // 2, w // 2, h - h // 2)
            split(x + w // 2, y + h // 2, w - w // 2, h - h // 2)

    split(0, 0, w, h)
    return output.astype(np.uint8)