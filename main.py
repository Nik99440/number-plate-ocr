import argparse
import os
import cv2
import pytesseract
from utils import detect_license_plate, preprocess_for_ocr, draw_text


def extract_text_from_plate(plate_image):
    """
    Run OCR on the cropped license plate image.
    """
    processed = preprocess_for_ocr(plate_image)
    config = r'--oem 3 --psm 7'
    text = pytesseract.image_to_string(processed, config=config)
    return "".join(ch for ch in text if ch.isalnum())


def main(image_path: str, save_output: bool = True):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Could not load image. Check file format/path.")

    plate_contour, plate_crop = detect_license_plate(image)

    if plate_crop is None:
        print("No license plate detected.")
        return

    plate_text = extract_text_from_plate(plate_crop)
    print(f"Detected Plate Text: {plate_text if plate_text else 'No text found'}")

    output = image.copy()

    if plate_contour is not None:
        cv2.drawContours(output, [plate_contour], -1, (0, 255, 0), 2)

    output = draw_text(output, f"Plate: {plate_text}", position=(20, 40))

    cv2.imshow("Detected Plate", output)
    cv2.imshow("Plate Crop", plate_crop)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    if save_output:
        os.makedirs("outputs", exist_ok=True)
        out_path = os.path.join("outputs", "result.jpg")
        cv2.imwrite(out_path, output)
        print(f"Saved result to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="License Plate Detection with OCR")
    parser.add_argument("--image", required=True, help="Path to input image")
    args = parser.parse_args()

    main(args.image)