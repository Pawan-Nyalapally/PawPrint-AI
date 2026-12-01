"""
Visual Contour Debug Overlay Utility.

Generates a Base64-encoded JPEG image overlay highlighting detected footprint boundaries and contour metrics.
"""

import cv2
import numpy as np
import base64


def generate_debug_overlay(image_path: str, target_size: tuple[int, int] = (224, 224)) -> str:
    """
    Generate Base64 encoded JPEG string with visual contour overlays.

    Args:
        image_path (str): File path to input image.
        target_size (tuple): Target image dimensions (width, height).

    Returns:
        str: Base64 data URL string (data:image/jpeg;base64,...) or empty string on failure.
    """
    image = cv2.imread(image_path)
    if image is None:
        return ""

    image = cv2.resize(image, target_size)
    h, w, _ = image.shape
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Bilateral filtering to preserve footprint pad edges while smoothing soil/mud grain
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # Adaptive thresholding & Canny edge detection (edges will be overlaid in red for clearer analysis)
    edges = cv2.Canny(filtered, 30, 100)
    thresh = cv2.adaptiveThreshold(
        filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )
    combined = cv2.bitwise_or(thresh, edges)
    
    # Morphological closing to bridge toe pads and main heel impression
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=3)
    
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    valid_contours = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        x, y, cw, ch = cv2.boundingRect(cnt)
        
        # Exclude border artifacts touching outer image edges
        if x <= 2 or y <= 2 or (x + cw) >= (w - 2) or (y + ch) >= (h - 2):
            continue
            
        # Ignore tiny isolated noise specks (< 80 square pixels)
        # Lowered area threshold to capture smaller pads while still ignoring noise
        if area > 20:
            valid_contours.append(cnt)
            
    visual_img = image.copy()
    
    # Overlay detected edges in bright red for visual debugging
    edge_overlay = np.zeros_like(visual_img)
    edge_overlay[edges != 0] = (0, 0, 255)  # BGR red
    visual_img = cv2.addWeighted(visual_img, 0.8, edge_overlay, 0.2, 0)
    
    if valid_contours:
        # Draw individual pad contours in cyan
        cv2.drawContours(visual_img, valid_contours, -1, (255, 200, 0), 1)
        
        # Combine all central pad contours into a unified Convex Hull around the full footprint
        all_pts = np.vstack(valid_contours)
        hull = cv2.convexHull(all_pts)
        cv2.drawContours(visual_img, [hull], -1, (0, 255, 0), 2)
        
        hull_area = cv2.contourArea(hull)
        cv2.putText(
            visual_img,
            f"Area: {int(hull_area)}px",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )
    else:
        # Fallback if no clean contours isolated
        cv2.putText(
            visual_img,
            "Area: N/A",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    # Encode image buffer to JPEG base64 string
    _, buffer = cv2.imencode('.jpg', visual_img)
    b64_str = base64.b64encode(buffer).decode('utf-8')
    
    return f"data:image/jpeg;base64,{b64_str}"
