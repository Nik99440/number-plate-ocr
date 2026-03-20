import cv2
import numpy as np


def order_points(pts):
    pts = np.array(pts, dtype="float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    top_left = pts[np.argmin(s)]
    bottom_right = pts[np.argmax(s)]
    top_right = pts[np.argmin(diff)]
    bottom_left = pts[np.argmax(diff)]

    return np.array([top_left, top_right, bottom_right, bottom_left], dtype="float32")


def four_point_transform(image, pts):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_width = max(int(width_a), int(width_b))

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_height = max(int(height_a), int(height_b))

    dst = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1]
    ], dtype="float32")

    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, matrix, (max_width, max_height))

    return warped


def detect_license_plate(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    roi = gray[int(h * 0.45):int(h * 0.9), int(w * 0.2):int(w * 0.8)]
    roi_color = image[int(h * 0.45):int(h * 0.9), int(w * 0.2):int(w * 0.8)]

    filtered = cv2.bilateralFilter(roi, 11, 17, 17)
    edges = cv2.Canny(filtered, 30, 200)

    contours, _ = cv2.findContours(edges.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    best_contour = None

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 500:
            continue

        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)

        if len(approx) != 4:
            continue

        x, y, cw, ch = cv2.boundingRect(approx)
        aspect_ratio = cw / float(ch)

        if 2.0 < aspect_ratio < 6.5:
            best_contour = approx
            break

    if best_contour is None:
        return None, None

    pts = best_contour.reshape(4, 2)
    plate_crop = four_point_transform(roi_color, pts)

    x_offset = int(w * 0.2)
    y_offset = int(h * 0.45)
    best_contour_full = best_contour + np.array([[[x_offset, y_offset]]])

    return best_contour_full, plate_crop


def preprocess_for_ocr(plate_image):
    h, w = plate_image.shape[:2]

    # remove the blue strip on the left
    plate_no_strip = plate_image[:, int(w * 0.12):]

    gray = cv2.cvtColor(plate_no_strip, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    thresh = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        10
    )

    return thresh


def draw_text(image, text, position=(20, 40)):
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