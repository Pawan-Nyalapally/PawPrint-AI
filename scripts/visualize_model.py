import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import json
import sys
import logging

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger('PawPrintAI-Vis')

def load_config(config_path=os.path.join(ROOT, "config.json")):
    with open(config_path, 'r') as f:
        return json.load(f)

def plot_confusion_matrix_heatmap(cm, class_names, save_dir):
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'confusion_matrix.png')
    plt.savefig(save_path)
    plt.close()
    logger.info(f"✅ Saved confusion matrix heatmap to {save_path}")

def visualize_embeddings(model, data_gen, class_names, save_dir, max_samples=1000):
    logger.info("📊 Generating t-SNE visualization...")
    
    # Extract features from GAP layer
    # Try to find GlobalAveragePooling2D layer
    gap_layer = None
    for layer in model.layers:
        if isinstance(layer, GlobalAveragePooling2D):
            gap_layer = layer
            break
            
    if gap_layer is None:
        # Fallback to second to last layer if GAP not found by type (common in some saved models)
        # But we know our structure.
        logger.warning("⚠️ GlobalAveragePooling2D layer not found by type. Using layer -4.")
        feature_extractor = Model(inputs=model.input, outputs=model.layers[-4].output)
    else:
        feature_extractor = Model(inputs=model.input, outputs=gap_layer.output)

    features = []
    labels = []
    
    data_gen.reset()
    processed = 0
    total = len(data_gen.classes)
    
    # We must iterate exactly enough times or just use the whole generator logic
    # flow_from_directory is infinite loop, so use len(data_gen)
    steps = len(data_gen)
    
    for i in range(steps):
        batch_x, batch_y = next(data_gen)
        batch_feats = feature_extractor.predict(batch_x, verbose=0)
        
        features.append(batch_feats)
        labels.append(np.argmax(batch_y, axis=1))
        
        processed += len(batch_x)
        if processed >= max_samples:
            break
            
    features = np.concatenate(features)
    labels = np.concatenate(labels)
    
    # Subsample if too many
    if len(features) > max_samples:
        indices = np.random.choice(len(features), max_samples, replace=False)
        features = features[indices]
        labels = labels[indices]
        
    tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
    tsne_results = tsne.fit_transform(features)
    
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(tsne_results[:, 0], tsne_results[:, 1], c=labels, cmap='tab10', alpha=0.6)
    plt.legend(handles=scatter.legend_elements()[0], labels=class_names, title="Classes")
    plt.title('t-SNE Projection of Image Features')
    
    save_path = os.path.join(save_dir, 'feature_embeddings_tsne.png')
    plt.savefig(save_path)
    plt.close()
    logger.info(f"✅ Saved t-SNE visualization to {save_path}")

def main():
    config_path = os.path.join(ROOT, "config.json")
    if not os.path.exists(config_path):
        logger.error(f"❌ {config_path} not found.")
        return

    config = load_config(config_path)
    model_path = os.path.join(ROOT, config['data']['model_dir'], "footprint_cnn_final.keras")
    
    if not os.path.exists(model_path):
        logger.error(f"❌ Model not found at {model_path}. Run training first.")
        return

    logger.info(f"🔹 Loading model from {model_path}...")
    model = load_model(model_path)
    
    test_dir = os.path.join(ROOT, config['data']['test_dir'])
    image_size = tuple(config['training']['image_size'])
    batch_size = config['training']['batch_size']
    
    test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    test_data = test_datagen.flow_from_directory(
        test_dir,
        target_size=image_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False
    )
    
    num_classes = test_data.num_classes
    idx2class = {v: k for k, v in test_data.class_indices.items()}
    target_names = [idx2class[i] for i in range(num_classes)]
    
    logger.info("📊 Predicting on test set...")
    preds = model.predict(test_data, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_true = test_data.classes
    
    # 1. Classification Report
    print("\n" + classification_report(y_true, y_pred, target_names=target_names))
    
    # 2. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix_heatmap(cm, target_names, os.path.join(ROOT, config['data']['model_dir']))
    
    # 3. t-SNE
    visualize_embeddings(model, test_data, target_names, os.path.join(ROOT, config['data']['model_dir']))
    
    logger.info("✅ Visualization complete.")

if __name__ == "__main__":
    main()
