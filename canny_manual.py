import numpy as np
from collections import deque
from PIL import Image


def load_image(path):
    """Load an image as an RGB NumPy array (Pillow, not OpenCV)."""
    return np.asarray(Image.open(path).convert("RGB"))


def grayscale_manual(img):
    """Convert an RGB image to grayscale using the notebook's formula."""
    height, width, _ = img.shape
    gray = np.zeros((height, width), dtype=np.uint8)

    for y in range(height):
        for x in range(width):
            r, g, b = img[y, x]
            gray_value = (
                0.2126 * float(r)
                + 0.7152 * float(g)
                + 0.0722 * float(b)
            )
            gray[y, x] = int(np.around(gray_value))

    return gray


def gaussian_kernel_3x3(sigma=1.0):
    """Build and normalize the 3x3 Gaussian kernel."""
    coords_3x3 = [
        (-1,  1), (0,  1), (1,  1),
        (-1,  0), (0,  0), (1,  0),
        (-1, -1), (0, -1), (1, -1)
    ]

    raw_weights = [
        np.exp(-(dx**2 + dy**2) / (2 * sigma**2))
        for dx, dy in coords_3x3
    ]

    kernel = np.array(raw_weights, dtype=np.float32).reshape((3, 3))
    kernel /= np.sum(kernel)
    return kernel


def gaussian_filter_manual(gray, kernel):
    """Apply the 3x3 Gaussian kernel; the one-pixel border remains zero."""
    height, width = gray.shape
    filtered = np.zeros((height, width), dtype=np.uint8)

    for y in range(1, height - 1):
        for x in range(1, width - 1):
            region = gray[y - 1:y + 2, x - 1:x + 2]
            new_value = np.sum(region * kernel)
            filtered[y, x] = int(np.around(new_value))

    return filtered


def sobel_gradients(image):
    """Calculate Sobel X/Y gradients, magnitude, and direction."""
    height, width = image.shape

    sobelx = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float32)

    sobely = np.array([
        [-1, -2, -1],
        [ 0,  0,  0],
        [ 1,  2,  1]
    ], dtype=np.float32)

    gx = np.zeros((height, width), dtype=np.float32)
    gy = np.zeros((height, width), dtype=np.float32)

    for y in range(1, height - 1):
        for x in range(1, width - 1):
            region = image[y - 1:y + 2, x - 1:x + 2].astype(np.float32)
            gx[y, x] = np.sum(region * sobelx)
            gy[y, x] = np.sum(region * sobely)

    magnitude = np.sqrt(gx**2 + gy**2)

    direction = np.arctan2(gy, gx)
    direction = np.rad2deg(direction)
    direction = (direction + 180) % 180

    return gx, gy, magnitude, direction


def non_maximum_suppression(magnitude, direction):
    """Thin edges by retaining local maxima along the gradient direction."""
    height, width = magnitude.shape
    nms = np.zeros((height, width), dtype=np.float32)
    angle_map = direction % 180

    for y in range(1, height - 1):
        for x in range(1, width - 1):
            angle = angle_map[y, x]
            current = magnitude[y, x]

            if angle < 22.5 or angle >= 157.5:
                neighbor1 = magnitude[y, x - 1]
                neighbor2 = magnitude[y, x + 1]

            elif angle < 67.5:
                neighbor1 = magnitude[y - 1, x - 1]
                neighbor2 = magnitude[y + 1, x + 1]

            elif angle < 112.5:
                neighbor1 = magnitude[y - 1, x]
                neighbor2 = magnitude[y + 1, x]

            else:
                neighbor1 = magnitude[y - 1, x + 1]
                neighbor2 = magnitude[y + 1, x - 1]

            if current >= neighbor1 and current >= neighbor2:
                nms[y, x] = current

    return nms


def double_threshold(nms, low_ratio=0.1, high_ratio=0.3):
    """Classify pixels as strong (255), weak (128), or non-edge (0)."""
    height, width = nms.shape
    low_threshold = low_ratio * np.max(nms)
    high_threshold = high_ratio * np.max(nms)

    thresholded = np.zeros((height, width), dtype=np.uint8)

    for y in range(height):
        for x in range(width):
            if nms[y, x] >= high_threshold:
                thresholded[y, x] = 255
            elif nms[y, x] >= low_threshold:
                thresholded[y, x] = 128
            else:
                thresholded[y, x] = 0

    return thresholded, low_threshold, high_threshold


def hysteresis(thresholded):
    """Keep weak pixels connected (8-connectivity) to strong edge pixels."""
    height, width = thresholded.shape
    threshold_copy = thresholded.copy()
    final_edges = np.zeros((height, width), dtype=np.uint8)
    queue = deque()

    strong_y, strong_x = np.where(threshold_copy == 255)

    for y, x in zip(strong_y, strong_x):
        queue.append((y, x))
        final_edges[y, x] = 255

    neighbors = [
        (-1, -1), (-1, 0), (-1, 1),
        ( 0, -1),          ( 0, 1),
        ( 1, -1), ( 1, 0), ( 1, 1)
    ]

    while queue:
        y, x = queue.popleft()

        for dy, dx in neighbors:
            ny = y + dy
            nx = x + dx

            if 0 <= ny < height and 0 <= nx < width:
                if threshold_copy[ny, nx] == 128:
                    final_edges[ny, nx] = 255
                    queue.append((ny, nx))
                    threshold_copy[ny, nx] = 0

    return final_edges


def canny_manual(img, sigma=1.0, low_ratio=0.1, high_ratio=0.3):
    """Run the complete manual Canny pipeline on an RGB NumPy image."""
    gray = grayscale_manual(img)

    kernel = gaussian_kernel_3x3(sigma)
    smoothed = gaussian_filter_manual(gray, kernel)

    gx, gy, magnitude, direction = sobel_gradients(smoothed)

    nms = non_maximum_suppression(magnitude, direction)

    thresholded, low_threshold, high_threshold = double_threshold(
        nms, low_ratio, high_ratio
    )

    edges = hysteresis(thresholded)

    # Intermediate results are returned for debugging or later hardware comparison.
    return {
        "grayscale": gray,
        "gaussian_kernel": kernel,
        "smoothed": smoothed,
        "gx": gx,
        "gy": gy,
        "magnitude": magnitude,
        "direction": direction,
        "nms": nms,
        "thresholded": thresholded,
        "low_threshold": low_threshold,
        "high_threshold": high_threshold,
        "edges": edges,
    }


if __name__ == "__main__":
    image = load_image("saad.jpg")
    results = canny_manual(image)

    # Final binary edge image: 0 = background, 255 = edge.
    edges = results["edges"]

    # Save the result without displaying or visualizing it.
    Image.fromarray(edges).save("canny_edges.png")
