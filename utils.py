import cv2
import numpy as np


def detect_license_plate(image):
    """
    Detect a likely license plate contour using edge detection + contour approximation.
    Returns:
        plate_contour: contour of detected plate
        plate_crop: cropped plate image
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)

    edges = cv2.Canny(gray, 30, 200)

    contours, _ = cv2.findContours(edges.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]

    plate_contour = None
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.018 * perimeter, True)

        if len(approx) == 4:
            plate_contour = approx
            break

    if plate_contour is None:
        return None, None

    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.drawContours(mask, [plate_contour], 0, 255, -1)

    x, y, w, h = cv2.boundingRect(plate_contour)
    plate_crop = image[y:y + h, x:x + w]

    return plate_contour, plate_crop


def preprocess_for_ocr(plate_image):
    """
    Preprocess cropped license plate for better OCR.
    """
    gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def draw_text(image, text, position=(20, 40)):
    """
    Draw text on image.
    """
    cv2.putText(
        image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
        cv2.LINE_AA
    )
    return image