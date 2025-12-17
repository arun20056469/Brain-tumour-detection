from flask import Flask, render_template, request, jsonify, send_file
import tensorflow as tf
from tensorflow import keras
import numpy as np
import cv2
import json
import os
from pathlib import Path
import base64
from io import BytesIO
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global variables for models
classifier = None
segmentor = None
label_encoder = None

# ============================================
# CUSTOM LOSS AND METRIC FUNCTIONS
# ============================================

def dice_loss(y_true, y_pred):
    """Dice loss for segmentation"""
    smooth = 1.
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return 1 - (2. * intersection + smooth) / (
        tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth
    )

def bce_dice_loss(y_true, y_pred):
    """Combined BCE and Dice loss"""
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    dice = dice_loss(y_true, y_pred)
    return bce + dice

def iou_score(y_true, y_pred, threshold=0.5):
    """IoU metric for segmentation"""
    y_pred = tf.cast(y_pred > threshold, tf.float32)
    intersection = tf.keras.backend.sum(y_true * y_pred)
    union = tf.keras.backend.sum(y_true) + tf.keras.backend.sum(y_pred) - intersection
    return (intersection + 1e-7) / (union + 1e-7)

# ============================================
# MODEL LOADING
# ============================================

def load_models():
    """Load trained models on startup"""
    global classifier, segmentor, label_encoder
    
    print("="*70)
    print("Loading models...")
    print("="*70)
    
    # Load classifier
    try:
        classifier = keras.models.load_model('brain_tumor_classifier.h5')
        print("✓ Classifier loaded successfully")
    except Exception as e:
        print(f"✗ Error loading classifier: {e}")
        raise
    
    # Load segmentor WITHOUT segmentation_models dependency
    try:
        segmentor = keras.models.load_model(
            'brain_tumor_segmentor.h5',
            custom_objects={
                'dice_loss': dice_loss,
                'bce_dice_loss': bce_dice_loss,
                'iou_score': iou_score
            },
            compile=False
        )
        
        # Recompile with custom metrics
        segmentor.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0001),
            loss=bce_dice_loss,
            metrics=[iou_score, 'accuracy']
        )
        print("✓ Segmentor loaded successfully")
    except Exception as e:
        print(f"✗ Error loading segmentor: {e}")
        raise
    
    # Load label encoder
    try:
        with open('label_encoder.json', 'r') as f:
            label_encoder = json.load(f)
        print("✓ Label encoder loaded successfully")
    except Exception as e:
        print(f"✗ Error loading label encoder: {e}")
        raise
    
    print("="*70)
    print("✅ All models loaded successfully!")
    print("="*70)

# ============================================
# IMAGE PROCESSING FUNCTIONS
# ============================================

def preprocess_image(image_path, target_size=(224, 224)):
    """Preprocess image for model prediction"""
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, target_size)
    img_normalized = img_resized.astype(np.float32) / 255.0
    img_batch = np.expand_dims(img_normalized, axis=0)
    return img_batch, img_resized

def create_overlay(original_img, mask, alpha=0.5):
    """Create overlay of segmentation mask on original image"""
    # Create colored mask (red for tumor)
    colored_mask = np.zeros_like(original_img)
    colored_mask[mask > 0.5] = [255, 0, 0]  # Red color for tumor
    
    # Blend original image with mask
    overlay = cv2.addWeighted(original_img, 1-alpha, colored_mask, alpha, 0)
    return overlay

def array_to_base64(img_array):
    """Convert numpy array to base64 string"""
    img = Image.fromarray(img_array.astype('uint8'))
    buffer = BytesIO()
    img.save(buffer, format='PNG')
    img_str = base64.b64encode(buffer.getvalue()).decode()
    return f"data:image/png;base64,{img_str}"

# ============================================
# FLASK ROUTES
# ============================================

@app.route('/')
def index():
    """Render main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and prediction"""
    try:
        # Check if file is present
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Validate file extension
        allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        file_ext = os.path.splitext(file.filename)[1].lower()
        if file_ext not in allowed_extensions:
            return jsonify({'error': 'Invalid file type. Please upload JPG, PNG, or BMP'}), 400
        
        # Save uploaded file
        filename = 'uploaded_image.jpg'
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        print("\n" + "="*70)
        print("🔍 Processing new image...")
        print("="*70)
        
        # Preprocess image
        img_batch, img_original = preprocess_image(filepath)
        print("✓ Image preprocessed")
        
        # ============================================
        # CLASSIFICATION
        # ============================================
        print("\n📊 Running classification...")
        class_predictions = classifier.predict(img_batch, verbose=0)
        class_idx = np.argmax(class_predictions[0])
        class_name = label_encoder[str(class_idx)]
        confidence = float(class_predictions[0][class_idx]) * 100
        
        print(f"✓ Predicted: {class_name} ({confidence:.2f}%)")
        
        # Get all class probabilities
        class_probabilities = {
            label_encoder[str(i)]: float(class_predictions[0][i]) * 100
            for i in range(len(class_predictions[0]))
        }
        
        # ============================================
        # SEGMENTATION
        # ============================================
        print("\n🎯 Running segmentation...")
        seg_prediction = segmentor.predict(img_batch, verbose=0)
        mask = seg_prediction[0, :, :, 0]
        
        # Create visualizations
        mask_binary = (mask > 0.5).astype(np.uint8) * 255
        overlay = create_overlay(img_original, mask)
        
        print("✓ Segmentation complete")
        
        # Convert to base64 for sending to frontend
        original_b64 = array_to_base64(img_original)
        mask_b64 = array_to_base64(cv2.cvtColor(mask_binary, cv2.COLOR_GRAY2RGB))
        overlay_b64 = array_to_base64(overlay)
        
        # Calculate tumor area percentage
        tumor_pixels = np.sum(mask > 0.5)
        total_pixels = mask.shape[0] * mask.shape[1]
        tumor_percentage = (tumor_pixels / total_pixels) * 100
        
        print(f"✓ Tumor area: {tumor_percentage:.2f}%")
        print("="*70)
        
        # Prepare response
        response = {
            'success': True,
            'classification': {
                'predicted_class': class_name.replace('_', ' ').title(),
                'confidence': round(confidence, 2),
                'all_probabilities': {
                    k.replace('_', ' ').title(): round(v, 2)
                    for k, v in sorted(class_probabilities.items(), 
                                      key=lambda x: x[1], reverse=True)
                }
            },
            'segmentation': {
                'tumor_detected': bool(tumor_pixels > 100),
                'tumor_area_percentage': round(tumor_percentage, 2),
                'tumor_pixels': int(tumor_pixels),
                'total_pixels': int(total_pixels)
            },
            'images': {
                'original': original_b64,
                'mask': mask_b64,
                'overlay': overlay_b64
            }
        }
        
        return jsonify(response)
    
    except Exception as e:
        print(f"\n✗ Error during prediction: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/metrics')
def get_metrics():
    """Get model performance metrics"""
    try:
        with open('model_metrics.json', 'r') as f:
            metrics = json.load(f)
        return jsonify(metrics)
    except FileNotFoundError:
        return jsonify({'error': 'Metrics file not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'classifier_loaded': classifier is not None,
        'segmentor_loaded': segmentor is not None,
        'label_encoder_loaded': label_encoder is not None
    })

# ============================================
# ERROR HANDLERS
# ============================================

@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File is too large. Maximum size is 16MB'}), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({'error': 'Internal server error'}), 500

# ============================================
# MAIN
# ============================================

if __name__ == '__main__':
    print("\n" + "="*70)
    print("🧠 BRAIN TUMOR DETECTION WEB APPLICATION")
    print("="*70)
    
    try:
        load_models()
        
        print("\n" + "="*70)
        print("🚀 Starting Flask server...")
        print("="*70)
        print("\n📡 Server running at:")
        print("   • Local:   http://localhost:5000")
        print("   • Network: http://0.0.0.0:5000")
        print("\n🌐 Open browser and navigate to http://localhost:5000")
        print("="*70 + "\n")
        
        app.run(debug=True, host='0.0.0.0', port=5000)
        
    except Exception as e:
        print(f"\n✗ Failed to start application: {e}")
        print("="*70)
