"""
Footprint Contour Feature Extraction Utility.

Extracts footprint contour region area using OpenCV adaptive thresholding and morphological filtering.
"""

import cv2
import numpy as np


def extract_footprint_area(image_path: str, target_size: tuple[int, int] = (224, 224)) -> float:
    """
    Extract approximate footprint area using contour detection on a normalized image scale.

    Args:
        image_path (str): File path to input image.
        target_size (tuple): Width and height resolution for processing (default 224x224).

    Returns:
        float: Calculated footprint contour area in square pixels.
    """
    image = cv2.imread(image_path)
    if image is None:
        return 0.0

    image = cv2.resize(image, target_size)
    h, w, _ = image.shape
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)
    edges = cv2.Canny(filtered, 30, 100)
    thresh = cv2.adaptiveThreshold(
        filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )
    combined = cv2.bitwise_or(thresh, edges)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=3)
    
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    valid_contours = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        x, y, cw, ch = cv2.boundingRect(cnt)
        if x <= 2 or y <= 2 or (x + cw) >= (w - 2) or (y + ch) >= (h - 2):
            continue
        if area > 80:
            valid_contours.append(cnt)
            
    if not valid_contours:
        return 0.0

    all_pts = np.vstack(valid_contours)
    hull = cv2.convexHull(all_pts)
    return float(cv2.contourArea(hull))
