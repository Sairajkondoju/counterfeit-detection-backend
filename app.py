import base64
import os
from io import BytesIO as Buffer

import cv2
import imagehash
import matplotlib.pyplot as plt
import numpy as np
from flask import Flask, flash, redirect, render_template, request, url_for
from PIL import Image, ImageDraw
from ultralytics import YOLO
from werkzeug.utils import secure_filename


current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)

app = Flask(
    __name__,
    template_folder=os.path.join(project_root, "frontend", "templates"),
    static_folder=os.path.join(project_root, "frontend", "static"),
)
app.config["SECRET_KEY"] = "your-secret-key"
app.config["UPLOAD_FOLDER"] = os.path.join(current_dir, "uploads")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

REFERENCE_IMAGE_PATH = os.path.join(app.config["UPLOAD_FOLDER"], "reference.jpg")
YOLO_MODEL_PATH = os.path.join(current_dir, "yolov8n.pt")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif"}


if not os.path.exists(REFERENCE_IMAGE_PATH):
    placeholder = Image.new("RGB", (512, 512), color="white")
    drawer = ImageDraw.Draw(placeholder)
    drawer.text((20, 240), "REFERENCE", fill="black")
    placeholder.save(REFERENCE_IMAGE_PATH)


try:
    model = YOLO(YOLO_MODEL_PATH)
except Exception as exc:
    print(f"Warning: Could not load YOLO model: {exc}")
    model = None


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def save_uploaded_file(file_storage, target_name=None):
    filename = secure_filename(target_name or file_storage.filename)
    path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file_storage.save(path)
    return path


def is_placeholder_reference(image):
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    brightness = float(arr.mean())
    stddev = float(arr.std())
    return brightness > 235 and stddev < 25


def normalize_rgb(image, size=(256, 256)):
    return np.asarray(image.convert("RGB").resize(size), dtype=np.uint8)


def compute_blur_score(rgb_image):
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_color_similarity(rgb_a, rgb_b):
    hsv_a = cv2.cvtColor(rgb_a, cv2.COLOR_RGB2HSV)
    hsv_b = cv2.cvtColor(rgb_b, cv2.COLOR_RGB2HSV)
    hist_a = cv2.calcHist([hsv_a], [0, 1], None, [50, 60], [0, 180, 0, 256])
    hist_b = cv2.calcHist([hsv_b], [0, 1], None, [50, 60], [0, 180, 0, 256])
    cv2.normalize(hist_a, hist_a)
    cv2.normalize(hist_b, hist_b)
    score = float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))
    return max(0.0, min(1.0, (score + 1.0) / 2.0))


def compute_edge_similarity(rgb_a, rgb_b):
    gray_a = cv2.cvtColor(rgb_a, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(rgb_b, cv2.COLOR_RGB2GRAY)
    edges_a = cv2.Canny(gray_a, 100, 200)
    edges_b = cv2.Canny(gray_b, 100, 200)
    diff = np.mean(np.abs(edges_a.astype(np.float32) - edges_b.astype(np.float32))) / 255.0
    return max(0.0, min(1.0, 1.0 - float(diff)))


def compute_orb_similarity(rgb_a, rgb_b):
    gray_a = cv2.cvtColor(rgb_a, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(rgb_b, cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(nfeatures=800)
    keypoints_a, descriptors_a = orb.detectAndCompute(gray_a, None)
    keypoints_b, descriptors_b = orb.detectAndCompute(gray_b, None)
    if descriptors_a is None or descriptors_b is None or not keypoints_a or not keypoints_b:
        return 0.0, 0, len(keypoints_a or []), len(keypoints_b or [])

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    # Use knnMatch and apply Lowe's ratio test
    try:
        matches = matcher.knnMatch(descriptors_a, descriptors_b, k=2)
    except Exception:
        return 0.0, 0, len(keypoints_a or []), len(keypoints_b or [])

    good_matches = []
    for pair in matches:
        if not pair or len(pair) < 2:
            continue
        first, second = pair[0], pair[1]
        if first.distance < 0.75 * second.distance:
            good_matches.append(first)

    normalizer = max(len(keypoints_a or []), len(keypoints_b or []), 1)
    score = len(good_matches) / normalizer
    return max(0.0, min(1.0, float(score))), len(good_matches), len(keypoints_a or []), len(keypoints_b or [])


def compute_hash_similarity(image_a, image_b):
    phash_a = imagehash.phash(image_a)
    phash_b = imagehash.phash(image_b)
    distance = int(phash_a - phash_b)
    similarity = max(0.0, min(1.0, 1.0 - (distance / 64.0)))
    return similarity, distance


def analyze_image(image_path):
    try:
        image = Image.open(image_path).convert("RGB")
        rgb_image = normalize_rgb(image)
        blur_score = compute_blur_score(rgb_image)
        placeholder_reference = is_placeholder_reference(image)

        detected_objects = []
        if model is not None:
            results = model(rgb_image, verbose=False)
            for detection in results[0].boxes:
                detected_objects.append(
                    {
                        "class": model.names[int(detection.cls[0])],
                        "confidence": float(detection.conf[0]),
                    }
                )
        else:
            detected_objects = [{"class": "Object detection unavailable", "confidence": 0.0}]

        return {
            "image": image,
            "rgb_image": rgb_image,
            "blur_score": blur_score,
            "detected_objects": detected_objects,
            "placeholder_reference": placeholder_reference,
        }
    except Exception as exc:
        return {"error": str(exc)}


def compare_images(original_path, suspect_path):
    original_analysis = analyze_image(original_path)
    suspect_analysis = analyze_image(suspect_path)

    if "error" in original_analysis or "error" in suspect_analysis:
        return {"error": "Failed to analyze images"}

    if original_analysis["placeholder_reference"]:
        return {
            "original_analysis": original_analysis,
            "suspect_analysis": suspect_analysis,
            "verdict": "reference_required",
            "summary_class": "review",
            "risk_score": 0,
            "difference_percent": 0.0,
            "hash_similarity": 0,
            "hash_similarity_score": 0.0,
            "object_similarity": 0.0,
            "color_similarity": 0.0,
            "edge_similarity": 0.0,
            "orb_similarity": 0.0,
            "orb_good_matches": 0,
            "similarity_score": 0.0,
            "flags": ["The saved reference image is still the placeholder sample."],
            "characteristic_findings": [
                "Upload a genuine reference image of the product to get a meaningful comparison."
            ],
            "visual_findings": [],
            "decision_reason": (
                "No counterfeit decision was made because the system is still using a placeholder "
                "reference instead of a genuine product image."
            ),
        }

    hash_similarity, hash_distance = compute_hash_similarity(
        original_analysis["image"], suspect_analysis["image"]
    )
    color_similarity = compute_color_similarity(
        original_analysis["rgb_image"], suspect_analysis["rgb_image"]
    )
    edge_similarity = compute_edge_similarity(
        original_analysis["rgb_image"], suspect_analysis["rgb_image"]
    )
    orb_similarity, orb_good_matches, original_keypoints, suspect_keypoints = compute_orb_similarity(
        original_analysis["rgb_image"], suspect_analysis["rgb_image"]
    )

    original_objects = [
        obj["class"]
        for obj in original_analysis["detected_objects"]
        if obj["class"] != "Object detection unavailable"
    ]
    suspect_objects = [
        obj["class"]
        for obj in suspect_analysis["detected_objects"]
        if obj["class"] != "Object detection unavailable"
    ]

    if original_objects or suspect_objects:
        overlap = set(original_objects) & set(suspect_objects)
        union = set(original_objects) | set(suspect_objects)
        object_similarity = len(overlap) / len(union) if union else 0.0
    else:
        object_similarity = 0.5

    common_objects = sorted(set(original_objects) & set(suspect_objects))
    missing_objects = set(original_objects) - set(suspect_objects)
    extra_objects = set(suspect_objects) - set(original_objects)

    characteristic_findings = []
    if common_objects:
        characteristic_findings.append(
            f"Matching product characteristics found: {', '.join(common_objects)}."
        )
    if missing_objects:
        characteristic_findings.append(
            f"Missing expected product characteristics: {', '.join(sorted(missing_objects))}."
        )
    if extra_objects:
        characteristic_findings.append(
            f"Unexpected product characteristics present: {', '.join(sorted(extra_objects))}."
        )
    if not characteristic_findings:
        characteristic_findings.append(
            "Object detection did not provide strong product-characteristic evidence, so the "
            "decision relies mostly on image similarity signals."
        )

    visual_findings = []
    if suspect_analysis["blur_score"] < 40:
        visual_findings.append("Uploaded image is blurry, which lowers confidence in the comparison.")
    if original_analysis["blur_score"] < 40:
        visual_findings.append("Reference image is blurry, which lowers comparison quality.")
    if edge_similarity < 0.45:
        visual_findings.append("The image structure and edge layout differ significantly from the reference.")
    if color_similarity < 0.50:
        visual_findings.append("The overall color distribution differs noticeably from the reference.")
    if orb_similarity < 0.18:
        visual_findings.append("Very few stable local feature matches were found between the two images.")

    similarity_score = (
        0.30 * orb_similarity
        + 0.25 * edge_similarity
        + 0.20 * color_similarity
        + 0.15 * hash_similarity
        + 0.10 * object_similarity
    )

    risk_score = int(round((1.0 - similarity_score) * 100))
    flags = []

    if missing_objects:
        risk_score += 10
        flags.append("Expected product characteristics are missing")
    if extra_objects:
        risk_score += 10
        flags.append("Unexpected product characteristics are present")
    if suspect_analysis["blur_score"] < 40:
        risk_score += 8
        flags.append("Suspect image quality is poor")
    if orb_similarity < 0.18 and edge_similarity < 0.45:
        risk_score += 12
        flags.append("Shape and local feature mismatch are both strong")

    risk_score = max(0, min(100, risk_score))
    difference_percent = round((1.0 - hash_similarity) * 100.0, 2)

    if similarity_score >= 0.62 and not missing_objects and not extra_objects:
        verdict = "genuine"
        summary_class = "genuine"
        decision_reason = (
            "The uploaded image is strongly aligned with the genuine reference across structure, "
            "local features, color distribution, and overall appearance."
        )
    elif similarity_score <= 0.38 or (
        orb_similarity < 0.12 and edge_similarity < 0.40 and hash_similarity < 0.50
    ):
        verdict = "counterfeit"
        summary_class = "counterfeit"
        decision_reason = (
            "Multiple independent similarity checks disagree with the genuine reference, so the "
            "image is more likely to be counterfeit."
        )
    else:
        verdict = "review"
        summary_class = "review"
        decision_reason = (
            "The evidence is mixed. The image is not similar enough to be confidently marked genuine, "
            "but not inconsistent enough to be confidently marked counterfeit."
        )

    return {
        "original_analysis": original_analysis,
        "suspect_analysis": suspect_analysis,
        "verdict": verdict,
        "summary_class": summary_class,
        "risk_score": risk_score,
        "hash_similarity": hash_distance,
        "hash_similarity_score": hash_similarity,
        "difference_percent": difference_percent,
        "object_similarity": object_similarity,
        "color_similarity": color_similarity,
        "edge_similarity": edge_similarity,
        "orb_similarity": orb_similarity,
        "orb_good_matches": orb_good_matches,
        "original_keypoints": original_keypoints,
        "suspect_keypoints": suspect_keypoints,
        "similarity_score": similarity_score,
        "flags": flags,
        "characteristic_findings": characteristic_findings,
        "visual_findings": visual_findings,
        "decision_reason": decision_reason,
        "is_counterfeit": verdict == "counterfeit",
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload_files():
    if "suspect" not in request.files:
        flash("Please upload an image to analyze.")
        return redirect(url_for("index"))

    suspect_file = request.files["suspect"]
    reference_file = request.files.get("reference")

    if suspect_file.filename == "":
        flash("Please select a product image to upload.")
        return redirect(url_for("index"))

    if not allowed_file(suspect_file.filename):
        flash("Invalid file type. Only PNG, JPG, JPEG, and GIF are allowed.")
        return redirect(url_for("index"))

    suspect_path = save_uploaded_file(suspect_file)
    reference_path = REFERENCE_IMAGE_PATH

    if reference_file and reference_file.filename:
        if not allowed_file(reference_file.filename):
            flash("Reference image must be PNG, JPG, JPEG, or GIF.")
            return redirect(url_for("index"))

        reference_ext = os.path.splitext(secure_filename(reference_file.filename))[1].lower() or ".jpg"
        reference_path = save_uploaded_file(reference_file, f"reference_upload{reference_ext}")

    results = compare_images(reference_path, suspect_path)
    visualizations = generate_visualizations(results, reference_path, suspect_path)

    return render_template("results.html", results=results, visualizations=visualizations)


def generate_visualizations(results, original_path, suspect_path):
    visualizations = {}

    fig, ax = plt.subplots()
    factors = ["ORB Match", "Edge Match", "Color Match", "Hash Match", "Objects"]
    scores = [
        round(results.get("orb_similarity", 0.0) * 100, 1),
        round(results.get("edge_similarity", 0.0) * 100, 1),
        round(results.get("color_similarity", 0.0) * 100, 1),
        round(results.get("hash_similarity_score", 0.0) * 100, 1),
        round(results.get("object_similarity", 0.0) * 100, 1),
    ]
    ax.bar(factors, scores, color=["#3b82f6", "#14b8a6", "#f59e0b", "#8b5cf6", "#ef4444"])
    ax.set_ylabel("Similarity (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Similarity Signals")
    plt.xticks(rotation=30)

    buf = Buffer()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    visualizations["risk_chart"] = base64.b64encode(buf.getvalue()).decode("utf-8")
    plt.close(fig)

    fig, ax = plt.subplots()
    original_img = plt.imread(original_path)
    ax.imshow(original_img)
    ax.set_title("Reference Image Analysis")
    ax.axis("off")
    for index, obj in enumerate(results["original_analysis"]["detected_objects"]):
        ax.text(10, 25 + index * 22, f"{obj['class']}: {obj['confidence']:.2f}", color="red", fontsize=8)

    buf = Buffer()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    visualizations["original_objects"] = base64.b64encode(buf.getvalue()).decode("utf-8")
    plt.close(fig)

    fig, ax = plt.subplots()
    suspect_img = plt.imread(suspect_path)
    ax.imshow(suspect_img)
    ax.set_title("Uploaded Image Analysis")
    ax.axis("off")
    for index, obj in enumerate(results["suspect_analysis"]["detected_objects"]):
        ax.text(10, 25 + index * 22, f"{obj['class']}: {obj['confidence']:.2f}", color="red", fontsize=8)

    buf = Buffer()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    visualizations["suspect_objects"] = base64.b64encode(buf.getvalue()).decode("utf-8")
    plt.close(fig)

    return visualizations


if __name__ == "__main__":
    app.run(debug=True)
