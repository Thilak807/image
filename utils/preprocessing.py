import cv2


def resize_if_needed(image, max_size=900):
    """Resize large images while preserving aspect ratio."""
    h, w = image.shape[:2]
    largest = max(h, w)

    if largest <= max_size:
        return image

    scale = max_size / float(largest)
    return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def to_grayscale(image):
    """Convert a BGR image to grayscale."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
