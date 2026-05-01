from flask import Flask, request, jsonify
import cv2
import numpy as np
from PIL import Image

app = Flask(__name__)

FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def load_image_from_request():
    file = request.files.get('image')
    if not file:
        return None
    image = Image.open(file.stream).convert('RGB')
    image_np = np.array(image)
    return cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)


def load_named_image(field_name):
    file = request.files.get(field_name)
    if not file:
        return None
    image = Image.open(file.stream).convert('RGB')
    image_np = np.array(image)
    return cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)


def detect_faces(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    return gray, faces


def is_full_face_visible(face_box, width, height):
    x, y, w, h = face_box
    margin_x = int(width * 0.05)
    margin_y = int(height * 0.05)
    center_x = x + (w / 2)
    center_y = y + (h / 2)
    image_center_x = width / 2
    image_center_y = height / 2
    return (
        x > margin_x and
        y > margin_y and
        (x + w) < width - margin_x and
        (y + h) < height - margin_y and
        w > width * 0.18 and
        h > height * 0.24 and
        abs(center_x - image_center_x) < width * 0.24 and
        abs(center_y - image_center_y) < height * 0.24
    )


def image_quality_checks(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    edges = cv2.Canny(gray, 80, 180)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    document_shape_ok = False
    largest_area = 0
    aspect_ratio = 0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < largest_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        x, y, w, h = cv2.boundingRect(contour)
        ratio = (w / h) if h else 0
        if len(approx) >= 4 and area > image_bgr.shape[0] * image_bgr.shape[1] * 0.18:
            largest_area = area
            aspect_ratio = ratio
            document_shape_ok = (0.55 <= ratio <= 1.9)

    return {
        'brightness_ok': 70 <= brightness <= 220,
        'sharpness_ok': sharpness >= 60,
        'document_shape_ok': document_shape_ok,
        'brightness': round(brightness, 2),
        'sharpness': round(sharpness, 2),
        'aspect_ratio': round(aspect_ratio, 2)
    }


def extract_primary_face(image_bgr):
    gray, faces = detect_faces(image_bgr)
    if len(faces) == 0:
        return None, 0

    face_box = max(faces, key=lambda face: face[2] * face[3])
    x, y, w, h = face_box
    crop = gray[y:y + h, x:x + w]
    if crop.size == 0:
        return None, len(faces)

    crop = cv2.resize(crop, (128, 128))
    crop = cv2.equalizeHist(crop)
    return crop, len(faces)


def compare_face_crops(face_a, face_b):
    if face_a is None or face_b is None:
        return None

    hist_a = cv2.calcHist([face_a], [0], None, [64], [0, 256])
    hist_b = cv2.calcHist([face_b], [0], None, [64], [0, 256])
    cv2.normalize(hist_a, hist_a)
    cv2.normalize(hist_b, hist_b)

    hist_score = cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL)
    hist_score = max(0.0, min(1.0, (hist_score + 1.0) / 2.0))

    pixel_delta = np.mean(np.abs(face_a.astype(np.float32) - face_b.astype(np.float32))) / 255.0
    pixel_score = max(0.0, min(1.0, 1.0 - (pixel_delta * 1.8)))

    combined = (hist_score * 0.7) + (pixel_score * 0.3)
    return round(float(combined), 3)


@app.route('/verify-face', methods=['POST'])
def verify_face():
    image_bgr = load_image_from_request()
    if image_bgr is None:
        return jsonify({'error': 'No image uploaded'}), 400

    _, faces = detect_faces(image_bgr)
    face_count = len(faces)
    height, width = image_bgr.shape[:2]
    full_face_visible = face_count == 1 and is_full_face_visible(faces[0], width, height)
    verified = face_count == 1 and full_face_visible

    if face_count == 0:
        message = 'No face detected. Show your full face in good lighting.'
    elif face_count > 1:
        message = 'Multiple faces detected. Only one face is allowed.'
    elif not full_face_visible:
        message = 'Full face is not visible. Keep forehead, chin, and cheeks inside the frame.'
    else:
        message = 'Face verification passed.'

    return jsonify({
        'verified': verified,
        'face_detected': face_count > 0,
        'num_faces': face_count,
        'full_face_visible': full_face_visible,
        'message': message
    })


@app.route('/verify-id', methods=['POST'])
def verify_id():
    image_bgr = load_image_from_request()
    if image_bgr is None:
        return jsonify({'error': 'No image uploaded'}), 400

    candidate_bgr = load_named_image('candidate_face')
    checks = image_quality_checks(image_bgr)
    id_face_crop, id_face_count = extract_primary_face(image_bgr)
    candidate_face_crop, candidate_face_count = extract_primary_face(candidate_bgr) if candidate_bgr is not None else (None, 0)
    face_match_score = compare_face_crops(candidate_face_crop, id_face_crop)
    face_photo_match_ok = face_match_score is not None and face_match_score >= 0.55

    checks['id_face_detected'] = id_face_count == 1
    checks['id_face_count'] = id_face_count
    checks['candidate_face_detected'] = candidate_face_count == 1 if candidate_bgr is not None else None
    checks['candidate_face_count'] = candidate_face_count if candidate_bgr is not None else None
    checks['face_photo_match_ok'] = face_photo_match_ok if candidate_bgr is not None else None
    checks['face_match_score'] = face_match_score

    id_valid = (
        checks['brightness_ok'] and
        checks['sharpness_ok'] and
        checks['document_shape_ok'] and
        checks['id_face_detected'] and
        (candidate_bgr is None or face_photo_match_ok)
    )

    if id_valid:
        message = 'ID image looks valid, readable, and the face photo matches the live capture.'
    elif id_face_count != 1:
        message = 'The uploaded ID must show exactly one visible face photo.'
    elif candidate_bgr is not None and not face_photo_match_ok:
        message = 'The ID face photo does not match the live face clearly enough. Re-upload a clearer ID image.'
    else:
        message = 'ID image is unclear or incomplete. Re-upload a sharper, well-lit document photo.'

    return jsonify({
        'id_valid': id_valid,
        'message': message,
        'checks': checks
    })


@app.route('/scan-environment', methods=['POST'])
def scan_environment():
    image_bgr = load_image_from_request()
    if image_bgr is None:
        return jsonify({'error': 'No image uploaded'}), 400

    _, faces = detect_faces(image_bgr)
    face_count = len(faces)
    environment_ok = face_count == 1
    if face_count == 0:
        message = 'No face visible in environment scan.'
    elif face_count > 1:
        message = 'More than one face detected in environment scan.'
    else:
        message = 'Environment face check passed.'

    return jsonify({
        'num_faces': face_count,
        'environment_ok': environment_ok,
        'message': message
    })


import os

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8000))
    app.run(host='0.0.0.0', port=port)
