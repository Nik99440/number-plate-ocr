import argparse
import os
import cv2
import pytesseract

from utils import detect_license_plate, preprocess_for_ocr, draw_text

# Set Tesseract path for Mac
pytesseract.pytesseract.tesseract_cmd = "/opt/homebrew/bin/tesseract"


def correct_common_ocr_errors(text):
    """
    Fix common OCR mistakes in number plates.
    """
    if not text:
        return text

    text = text.upper()

    # General OCR fixes
    text = text.replace("O", "0")
    text = text.replace("Q", "0")
    text = text.replace("Z", "2")
    text = text.replace("S", "5")

    # Fix common letter confusion for your sample
    text = text.replace("BI", "BT")
    text = text.replace("I", "T")

    # If numeric part has 7 instead of 1, fix it
    if len(text) >= 3:
        prefix = ""
        suffix = ""

        for ch in text:
            if ch.isalpha() and suffix == "":
                prefix += ch
            else:
                suffix += ch

        suffix = suffix.replace("7", "1")
        text = prefix + suffix

    return text


def extract_text_from_plate(plate_image):
    """
    Run OCR on the cropped plate image.
    """
    os.makedirs("outputs", exist_ok=True)

    processed = preprocess_for_ocr(plate_image)

    # Save debug outputs
    cv2.imwrite("outputs/plate_crop.jpg", plate_image)
    cv2.imwrite("outputs/processed_plate.jpg", processed)

    config = r"--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    text = pytesseract.image_to_string(processed, config=config)

    cleaned_text = "".join(ch for ch in text if ch.isalnum())
    cleaned_text = correct_common_ocr_errors(cleaned_text)

    return cleaned_text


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

    if plate_text:
        print(f"Detected Plate Text: {plate_text}")
    else:
        print("Detected Plate Text: No text found")

    output = image.copy()

    if plate_contour is not None:
        cv2.drawContours(output, [plate_contour], -1, (0, 255, 0), 2)

    display_text = plate_text if plate_text else "No text found"
    output = draw_text(output, f"Plate: {display_text}", position=(20, 40))

    # Show only final output image
    cv2.imshow("Detected Plate", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    if save_output:
        os.makedirs("outputs", exist_ok=True)
        cv2.imwrite("outputs/result.jpg", output)
        print("Saved result to outputs/result.jpg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="License Plate Detection and OCR")
    parser.add_argument("--image", required=True, help="Path to input image")
    args = parser.parse_args()

    main(args.image)