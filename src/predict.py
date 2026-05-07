"""
Plant Disease Detection - Prediction Utility
Matches exact folder names from abdallahalidev/plantvillage-dataset
"""

import json
import numpy as np
from pathlib import Path
from PIL import Image
import tensorflow as tf


# ─────────────────────────────────────────────────────────────
# DISEASE INFO  — covers all 38 classes
# Key  = exact folder name (double-underscore format)
# ─────────────────────────────────────────────────────────────
DISEASE_INFO = {
    # ── Apple ──────────────────────────────────────────────
    "Apple__Apple_scab": {
        "common_name": "Apple Scab",
        "plant": "Apple",
        "status": "Diseased 🟠",
        "severity": "moderate",
        "description": "Fungal disease (Venturia inaequalis). Dark olive-green to brown scab-like lesions on leaves and fruit.",
        "treatment": "Apply fungicide (captan or myclobutanil) at bud break. Remove fallen leaves. Plant resistant varieties.",
    },
    "Apple__Black_rot": {
        "common_name": "Black Rot",
        "plant": "Apple",
        "status": "Diseased 🔴",
        "severity": "severe",
        "description": "Caused by Botryosphaeria obtusa. Brown lesions with purple borders; fruit mummies on tree.",
        "treatment": "Prune infected branches. Apply fungicide. Remove mummified fruit. Improve air circulation.",
    },
    "Apple__Cedar_apple_rust": {
        "common_name": "Cedar Apple Rust",
        "plant": "Apple",
        "status": "Diseased 🟡",
        "severity": "moderate",
        "description": "Fungal disease requiring cedar trees as alternate host. Orange spots on upper leaf surface.",
        "treatment": "Apply myclobutanil or mancozeb. Remove nearby cedar trees if possible. Plant resistant varieties.",
    },
    "Apple__healthy": {
        "common_name": "Healthy",
        "plant": "Apple",
        "status": "Healthy 🌿",
        "severity": "none",
        "description": "Your apple plant is healthy. No signs of disease detected.",
        "treatment": "Continue regular care: proper watering, fertilization, and annual pruning.",
    },

    # ── Blueberry ──────────────────────────────────────────
    "Blueberry__healthy": {
        "common_name": "Healthy",
        "plant": "Blueberry",
        "status": "Healthy 🌿",
        "severity": "none",
        "description": "Blueberry plant appears healthy.",
        "treatment": "Maintain acidic soil pH (4.5–5.5). Regular pruning and watering.",
    },

    # ── Cherry ─────────────────────────────────────────────
    "Cherry_(including_sour)__Powdery_mildew": {
        "common_name": "Powdery Mildew",
        "plant": "Cherry",
        "status": "Diseased 🟡",
        "severity": "moderate",
        "description": "White powdery fungal growth on leaf surfaces. Caused by Podosphaera clandestina.",
        "treatment": "Apply sulfur-based or neem oil fungicide. Improve air circulation. Avoid overhead watering.",
    },
    "Cherry_(including_sour)__healthy": {
        "common_name": "Healthy",
        "plant": "Cherry",
        "status": "Healthy 🌿",
        "severity": "none",
        "description": "Cherry plant is healthy.",
        "treatment": "Regular pruning and pest monitoring recommended.",
    },

    # ── Corn (Maize) ───────────────────────────────────────
    "Corn_(maize)__Cercospora_leaf_spot Gray_leaf_spot": {
        "common_name": "Gray Leaf Spot",
        "plant": "Corn",
        "status": "Diseased 🟠",
        "severity": "moderate",
        "description": "Rectangular gray-tan lesions parallel to leaf veins. Caused by Cercospora zeae-maydis.",
        "treatment": "Apply strobilurin or triazole fungicide. Rotate crops. Use resistant hybrids.",
    },
    "Corn_(maize)__Common_rust_": {
        "common_name": "Common Rust",
        "plant": "Corn",
        "status": "Diseased 🟠",
        "severity": "moderate",
        "description": "Orange-brown powdery pustules on both leaf surfaces. Caused by Puccinia sorghi.",
        "treatment": "Apply fungicide at early stage. Plant resistant hybrids. Early planting helps avoid infection.",
    },
    "Corn_(maize)__Northern_Leaf_Blight": {
        "common_name": "Northern Leaf Blight",
        "plant": "Corn",
        "status": "Diseased 🔴",
        "severity": "severe",
        "description": "Large cigar-shaped grayish-green lesions. Caused by Setosphaeria turcica.",
        "treatment": "Apply fungicide at tasseling. Use resistant varieties. Rotate with non-host crops.",
    },
    "Corn_(maize)__healthy": {
        "common_name": "Healthy",
        "plant": "Corn",
        "status": "Healthy 🌿",
        "severity": "none",
        "description": "Corn plant is healthy.",
        "treatment": "Maintain soil fertility and proper irrigation.",
    },

    # ── Grape ──────────────────────────────────────────────
    "Grape__Black_rot": {
        "common_name": "Black Rot",
        "plant": "Grape",
        "status": "Diseased 🔴",
        "severity": "severe",
        "description": "Caused by Guignardia bidwellii. Brown lesions with black borders; fruit shrivels to black mummies.",
        "treatment": "Apply mancozeb or myclobutanil fungicide. Remove infected mummies. Prune for air circulation.",
    },
    "Grape__Esca_(Black_Measles)": {
        "common_name": "Esca / Black Measles",
        "plant": "Grape",
        "status": "Diseased 🔴",
        "severity": "severe",
        "description": "Complex fungal disease causing tiger-stripe pattern on leaves and internal wood rot.",
        "treatment": "No cure available. Prune infected wood. Apply wound protectant. Remove severely infected vines.",
    },
    "Grape__Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "common_name": "Leaf Blight",
        "plant": "Grape",
        "status": "Diseased 🟠",
        "severity": "moderate",
        "description": "Dark brown irregular spots on older leaves. Caused by Pseudocercospora vitis.",
        "treatment": "Apply copper-based fungicide. Remove infected leaves. Improve canopy management.",
    },
    "Grape__healthy": {
        "common_name": "Healthy",
        "plant": "Grape",
        "status": "Healthy 🌿",
        "severity": "none",
        "description": "Grapevine is healthy.",
        "treatment": "Regular pruning, canopy management, and soil care.",
    },

    # ── Orange ─────────────────────────────────────────────
    "Orange__Haunglongbing_(Citrus_greening)": {
        "common_name": "Citrus Greening (HLB)",
        "plant": "Orange",
        "status": "Diseased 🔴",
        "severity": "severe",
        "description": "Most destructive citrus disease. Causes yellow mottling, lopsided bitter fruit. No cure.",
        "treatment": "No cure exists. Remove infected trees immediately. Control Asian citrus psyllid vector. Plant certified disease-free trees.",
    },

    # ── Peach ──────────────────────────────────────────────
    "Peach__Bacterial_spot": {
        "common_name": "Bacterial Spot",
        "plant": "Peach",
        "status": "Diseased 🟠",
        "severity": "moderate",
        "description": "Water-soaked spots on leaves that turn brown. Caused by Xanthomonas arboricola.",
        "treatment": "Apply copper-based bactericide. Avoid overhead irrigation. Plant resistant varieties.",
    },
    "Peach__healthy": {
        "common_name": "Healthy",
        "plant": "Peach",
        "status": "Healthy 🌿",
        "severity": "none",
        "description": "Peach tree is healthy.",
        "treatment": "Regular dormant pruning and balanced fertilization.",
    },

    # ── Pepper ─────────────────────────────────────────────
    "Pepper,_bell__Bacterial_spot": {
        "common_name": "Bacterial Spot",
        "plant": "Bell Pepper",
        "status": "Diseased 🟠",
        "severity": "moderate",
        "description": "Water-soaked lesions that turn brown/black with yellow halo. Caused by Xanthomonas campestris.",
        "treatment": "Apply copper hydroxide spray. Avoid overhead watering. Use certified disease-free seeds.",
    },
    "Pepper,_bell__healthy": {
        "common_name": "Healthy",
        "plant": "Bell Pepper",
        "status": "Healthy 🌿",
        "severity": "none",
        "description": "Bell pepper plant is healthy.",
        "treatment": "Consistent watering and fertilization. Monitor for pests.",
    },

    # ── Potato ─────────────────────────────────────────────
    "Potato__Early_blight": {
        "common_name": "Early Blight",
        "plant": "Potato",
        "status": "Diseased 🟠",
        "severity": "moderate",
        "description": "Dark brown concentric ring spots on older leaves. Caused by Alternaria solani.",
        "treatment": "Apply chlorothalonil or azoxystrobin fungicide every 7–14 days. Remove infected lower leaves.",
    },
    "Potato__Late_blight": {
        "common_name": "Late Blight",
        "plant": "Potato",
        "status": "Diseased 🔴",
        "severity": "severe",
        "description": "Water-soaked dark lesions spreading rapidly. Caused by Phytophthora infestans. Can destroy entire crop.",
        "treatment": "Apply metalaxyl or mancozeb immediately. Destroy infected plants. Do not compost infected material.",
    },
    "Potato__healthy": {
        "common_name": "Healthy",
        "plant": "Potato",
        "status": "Healthy 🌿",
        "severity": "none",
        "description": "Potato plant is healthy.",
        "treatment": "Ensure good drainage and hilling. Use certified seed potatoes.",
    },

    # ── Raspberry ──────────────────────────────────────────
    "Raspberry__healthy": {
        "common_name": "Healthy",
        "plant": "Raspberry",
        "status": "Healthy 🌿",
        "severity": "none",
        "description": "Raspberry plant is healthy.",
        "treatment": "Annual cane pruning and mulching recommended.",
    },

    # ── Soybean ────────────────────────────────────────────
    "Soybean__healthy": {
        "common_name": "Healthy",
        "plant": "Soybean",
        "status": "Healthy 🌿",
        "severity": "none",
        "description": "Soybean plant is healthy.",
        "treatment": "Monitor for soybean rust and aphids. Maintain soil fertility.",
    },

    # ── Squash ─────────────────────────────────────────────
    "Squash__Powdery_mildew": {
        "common_name": "Powdery Mildew",
        "plant": "Squash",
        "status": "Diseased 🟡",
        "severity": "moderate",
        "description": "White powdery coating on leaves. Caused by Podosphaera xanthii.",
        "treatment": "Apply neem oil or potassium bicarbonate spray. Improve air circulation. Avoid high humidity.",
    },

    # ── Strawberry ─────────────────────────────────────────
    "Strawberry__Leaf_scorch": {
        "common_name": "Leaf Scorch",
        "plant": "Strawberry",
        "status": "Diseased 🟠",
        "severity": "moderate",
        "description": "Small purple/red spots that enlarge and cause leaf margins to look scorched. Caused by Diplocarpon earlianum.",
        "treatment": "Apply captan fungicide. Remove old leaves after harvest. Avoid wetting foliage.",
    },
    "Strawberry__healthy": {
        "common_name": "Healthy",
        "plant": "Strawberry",
        "status": "Healthy 🌿",
        "severity": "none",
        "description": "Strawberry plant is healthy.",
        "treatment": "Regular runner management and soil pH maintenance (5.5–6.5).",
    },

    # ── Tomato ─────────────────────────────────────────────
    "Tomato__Bacterial_spot": {
        "common_name": "Bacterial Spot",
        "plant": "Tomato",
        "status": "Diseased 🟠",
        "severity": "moderate",
        "description": "Small water-soaked spots turning brown/black on leaves and fruit. Caused by Xanthomonas vesicatoria.",
        "treatment": "Apply copper bactericide. Avoid overhead irrigation. Use resistant varieties.",
    },
    "Tomato__Early_blight": {
        "common_name": "Early Blight",
        "plant": "Tomato",
        "status": "Diseased 🟠",
        "severity": "moderate",
        "description": "Dark brown concentric ring spots (target pattern) on older leaves. Caused by Alternaria solani.",
        "treatment": "Apply copper fungicide or chlorothalonil. Remove infected lower leaves. Mulch around base.",
    },
    "Tomato__Late_blight": {
        "common_name": "Late Blight",
        "plant": "Tomato",
        "status": "Diseased 🔴",
        "severity": "severe",
        "description": "Water-soaked gray-green lesions turning brown. Caused by Phytophthora infestans.",
        "treatment": "Apply metalaxyl or copper fungicide immediately. Destroy infected plants. Do not save seeds.",
    },
    "Tomato__Leaf_Mold": {
        "common_name": "Leaf Mold",
        "plant": "Tomato",
        "status": "Diseased 🟡",
        "severity": "moderate",
        "description": "Yellow patches on upper leaves; olive-gray mold on underside. Caused by Passalora fulva.",
        "treatment": "Improve greenhouse ventilation. Apply mancozeb or copper fungicide. Reduce humidity.",
    },
    "Tomato__Septoria_leaf_spot": {
        "common_name": "Septoria Leaf Spot",
        "plant": "Tomato",
        "status": "Diseased 🟠",
        "severity": "moderate",
        "description": "Small circular spots with dark borders and light centers. Caused by Septoria lycopersici.",
        "treatment": "Apply chlorothalonil or copper fungicide. Remove infected leaves. Avoid working with wet plants.",
    },
    "Tomato__Spider_mites Two-spotted_spider_mite": {
        "common_name": "Spider Mite Damage",
        "plant": "Tomato",
        "status": "Diseased 🟡",
        "severity": "moderate",
        "description": "Fine webbing and stippled/bronzed leaves. Caused by Tetranychus urticae (pest, not fungal).",
        "treatment": "Apply neem oil or insecticidal soap. Increase humidity. Release predatory mites (Phytoseiulus persimilis).",
    },
    "Tomato__Target_Spot": {
        "common_name": "Target Spot",
        "plant": "Tomato",
        "status": "Diseased 🟠",
        "severity": "moderate",
        "description": "Concentric ring lesions resembling a target on leaves. Caused by Corynespora cassiicola.",
        "treatment": "Apply azoxystrobin or chlorothalonil. Remove infected debris. Improve air circulation.",
    },
    "Tomato__Tomato_Yellow_Leaf_Curl_Virus": {
        "common_name": "Yellow Leaf Curl Virus",
        "plant": "Tomato",
        "status": "Diseased 🔴",
        "severity": "severe",
        "description": "Leaves curl upward and turn yellow. Transmitted by whiteflies. Stunts plant growth severely.",
        "treatment": "No cure. Remove and destroy infected plants. Control whitefly with imidacloprid. Use reflective mulch.",
    },
    "Tomato__Tomato_mosaic_virus": {
        "common_name": "Tomato Mosaic Virus",
        "plant": "Tomato",
        "status": "Diseased 🔴",
        "severity": "severe",
        "description": "Mosaic pattern of light and dark green on leaves. Spread by contact and contaminated tools.",
        "treatment": "No cure. Remove infected plants. Sanitize tools with bleach solution. Do not smoke near plants.",
    },
    "Tomato__healthy": {
        "common_name": "Healthy",
        "plant": "Tomato",
        "status": "Healthy 🌿",
        "severity": "none",
        "description": "Tomato plant is healthy. No signs of disease.",
        "treatment": "Continue regular watering at base, fertilization, and staking support.",
    },
}

SEVERITY_COLOR = {
    "none":     "#2ecc71",
    "moderate": "#e67e22",
    "severe":   "#e74c3c",
    "unknown":  "#95a5a6",
}


# ─────────────────────────────────────────────────────────────
# PREDICTOR CLASS
# ─────────────────────────────────────────────────────────────
class PlantDiseasePredictor:
    def __init__(self, model_path: str, class_indices_path: str):
        self.model = tf.keras.models.load_model(model_path)
        with open(class_indices_path) as f:
            self.idx_to_class = {v: k for k, v in json.load(f).items()}
        self.img_size = (224, 224)
        print(f"✅ Model loaded   → {model_path}")
        print(f"   Total classes  : {len(self.idx_to_class)}")

    def preprocess(self, image_path: str) -> np.ndarray:
        img = Image.open(image_path).convert("RGB").resize(self.img_size)
        return np.expand_dims(np.array(img) / 255.0, axis=0)

    def predict(self, image_path: str, top_k: int = 5) -> dict:
        probs = self.model.predict(self.preprocess(image_path), verbose=0)[0]
        top_idx = np.argsort(probs)[::-1][:top_k]

        top_results = [
            {"class": self.idx_to_class[i], "confidence": float(probs[i])}
            for i in top_idx
        ]

        best = top_results[0]["class"]

        # Debug — shows exact key returned by model (remove after confirming)
        print(f"🔑 Predicted class key: '{best}'")

        # Try exact match first, then case-insensitive fallback
        info = DISEASE_INFO.get(best)
        if info is None:
            for key in DISEASE_INFO:
                if key.lower() == best.lower():
                    info = DISEASE_INFO[key]
                    break
        if info is None:
            info = {
                "common_name": best.replace("_", " "),
                "plant":       best.split("__")[0] if "__" in best else "Unknown",
                "status":      best.replace("_", " "),
                "severity":    "unknown",
                "description": "Detailed information not available.",
                "treatment":   "Consult an agricultural expert.",
            }

        return {
            "top_prediction" : top_results[0],
            "top_k"          : top_results,
            "disease_info"   : info,
            "severity_color" : SEVERITY_COLOR.get(info["severity"], "#95a5a6"),
        }


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)

    predictor = PlantDiseasePredictor(
        model_path         = "models/plant_disease_model.h5",
        class_indices_path = "models/class_indices.json",
    )
    result = predictor.predict(sys.argv[1])
    info   = result["disease_info"]

    print("\n" + "="*50)
    print("  🌿  Plant Disease Detection Result")
    print("="*50)
    print(f"  Plant       : {info['plant']}")
    print(f"  Disease     : {info['common_name']}")
    print(f"  Status      : {info['status']}")
    print(f"  Severity    : {info['severity'].upper()}")
    print(f"  Confidence  : {result['top_prediction']['confidence']*100:.1f}%")
    print(f"\n  Description : {info['description']}")
    print(f"\n  Treatment   : {info['treatment']}")
    print("\n  Top-5 Predictions:")
    for i, r in enumerate(result["top_k"], 1):
        bar = "█" * int(r["confidence"] * 30)
        print(f"    {i}. {r['class']:50s} {r['confidence']*100:5.1f}%  {bar}")
    print("="*50)