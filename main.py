import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from PIL import Image
import joblib

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
tf.random.set_seed(42)
np.random.seed(42)

base_dir = r"C:\Alex The Great\Project\medai-env\datasets\skin cancer\melanoma_cancer_dataset"
train_dir = os.path.join(base_dir, "train")
test_dir = os.path.join(base_dir, "test")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 100
NUM_CLASSES = 2
CLASS_NAMES = ['benign', 'malignant']

def load_and_preprocess_data(data_dir, img_size=IMG_SIZE):
    images = []
    labels = []
    
    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(data_dir, class_name)
        for img_name in os.listdir(class_dir):
            img_path = os.path.join(class_dir, img_name)
            try:
                img = Image.open(img_path).convert('RGB')
                img = img.resize(img_size)
                img_array = np.array(img) / 255.0
                images.append(img_array)
                labels.append(class_idx)
            except Exception as e:
                print(f"Error loading image {img_path}: {e}")
    
    return np.array(images), np.array(labels)

print("Loading training data...")
X_train_full, y_train_full = load_and_preprocess_data(train_dir)
print("Loading test data...")
X_test, y_test = load_and_preprocess_data(test_dir)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, 
    stratify=y_train_full, random_state=42
)

y_train_cat = tf.keras.utils.to_categorical(y_train, NUM_CLASSES)
y_val_cat = tf.keras.utils.to_categorical(y_val, NUM_CLASSES)
y_test_cat = tf.keras.utils.to_categorical(y_test, NUM_CLASSES)

print(f"Training data shape: {X_train.shape}")
print(f"Validation data shape: {X_val.shape}")
print(f"Test data shape: {X_test.shape}")

def augment_image(batch):
    batch = batch.numpy() if hasattr(batch, 'numpy') else batch
    augmented_batch = np.zeros_like(batch)
    
    for i in range(len(batch)):
        img = batch[i]
        
        if np.random.random() > 0.5:
            img = np.fliplr(img)
        
        brightness = np.random.uniform(0.8, 1.2)
        img = img * brightness
        img = np.clip(img, 0, 1)
        
        contrast = np.random.uniform(0.8, 1.2)
        mean = np.mean(img, axis=(0, 1), keepdims=True)
        img = (img - mean) * contrast + mean
        img = np.clip(img, 0, 1)
        
        augmented_batch[i] = img
    
    return augmented_batch

def data_generator(X, y, batch_size=32, augment=True):
    num_samples = len(X)
    indices = np.arange(num_samples)
    
    while True:
        np.random.shuffle(indices)
        
        for start_idx in range(0, num_samples, batch_size):
            end_idx = min(start_idx + batch_size, num_samples)
            batch_indices = indices[start_idx:end_idx]
            
            X_batch = X[batch_indices]
            y_batch = y[batch_indices]
            
            if augment:
                X_batch = augment_image(X_batch)
            
            yield X_batch, y_batch

def create_cnn_lstm(input_shape=(224, 224, 3)):
    inputs = layers.Input(shape=input_shape)
    
    x = layers.Conv2D(64, (7, 7), activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(128, (5, 5), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Reshape((28 * 28, 256))(x)
    
    x = layers.LSTM(128, return_sequences=False)(x)
    
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    model = models.Model(inputs, outputs)
    return model

def create_densenet(input_shape=(224, 224, 3)):
    inputs = layers.Input(shape=input_shape)
    
    x = layers.Conv2D(64, (7, 7), activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    for filters in [64, 128, 256]:
        shortcut = x
        
        x = layers.Conv2D(filters, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        
        x = layers.Conv2D(filters, (3, 3), activation=None, padding='same')(x)
        x = layers.BatchNormalization()(x)
        
        if shortcut.shape[-1] != filters:
            shortcut = layers.Conv2D(filters, (1, 1), padding='same')(shortcut)
        
        x = layers.add([shortcut, x])
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    
    model = models.Model(inputs, outputs)
    return model

cnn_lstm_model = create_cnn_lstm()
cnn_lstm_model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

densenet_model = create_densenet()
densenet_model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

cb = [
    callbacks.EarlyStopping(patience=15, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(factor=0.5, patience=5)
]

batch_size = 32
steps_per_epoch = len(X_train) // batch_size
validation_steps = len(X_val) // batch_size

print("Training CNN+LSTM Model...")
history1 = cnn_lstm_model.fit(
    data_generator(X_train, y_train_cat, batch_size=batch_size, augment=True),
    steps_per_epoch=steps_per_epoch,
    validation_data=(X_val, y_val_cat),
    epochs=EPOCHS,
    callbacks=cb,
    verbose=2
)

print("Training DenseNet Model...")
history2 = densenet_model.fit(
    data_generator(X_train, y_train_cat, batch_size=batch_size, augment=True),
    steps_per_epoch=steps_per_epoch,
    validation_data=(X_val, y_val_cat),
    epochs=EPOCHS,
    callbacks=cb,
    verbose=2
)

print("Extracting features for meta-learner...")
feat_cnn_train = cnn_lstm_model.predict(X_train, verbose=0)
feat_dn_train = densenet_model.predict(X_train, verbose=0)
X_meta_train = np.concatenate([feat_cnn_train, feat_dn_train], axis=1)

feat_cnn_test = cnn_lstm_model.predict(X_test, verbose=0)
feat_dn_test = densenet_model.predict(X_test, verbose=0)
X_meta_test = np.concatenate([feat_cnn_test, feat_dn_test], axis=1)

print("Training meta-learner...")
meta_learner = GradientBoostingClassifier(
    n_estimators=200, 
    learning_rate=0.05, 
    max_depth=3,
    random_state=42
)
meta_learner.fit(X_meta_train, y_train)

y_pred_meta_prob = meta_learner.predict_proba(X_meta_test)
y_pred_meta = np.argmax(y_pred_meta_prob, axis=1)

def evaluate_model(y_true, y_pred, y_pred_prob, model_name):
    accuracy = np.mean(y_true == y_pred)
    cm = confusion_matrix(y_true, y_pred)
    roc_auc = roc_auc_score(y_test_cat, y_pred_prob, multi_class='ovr')
    
    print(f"\n{model_name} Results:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
    
    return accuracy, cm, roc_auc, y_pred_prob

print("\n" + "="*50)
print("INDIVIDUAL MODEL RESULTS")
print("="*50)

y_pred_cnn = np.argmax(feat_cnn_test, axis=1)
acc_cnn, cm_cnn, auc_cnn, _ = evaluate_model(y_test, y_pred_cnn, feat_cnn_test, "CNN+LSTM")

y_pred_dn = np.argmax(feat_dn_test, axis=1)
acc_dn, cm_dn, auc_dn, _ = evaluate_model(y_test, y_pred_dn, feat_dn_test, "DenseNet")

acc_meta, cm_meta, auc_meta, _ = evaluate_model(y_test, y_pred_meta, y_pred_meta_prob, "Meta-Learner")

def plot_confusion_matrix(cm, classes, model_name, normalize=False):
    plt.figure(figsize=(8, 6))
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        title = f'Normalized Confusion Matrix - {model_name}'
    else:
        title = f'Confusion Matrix - {model_name}'
    
    sns.heatmap(cm, annot=True, fmt='.2f' if normalize else 'd', 
                cmap=plt.cm.Blues, xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.show()

def plot_roc_curve(y_true, y_pred_prob, model_name):
    plt.figure(figsize=(10, 8))
    
    for i in range(NUM_CLASSES):
        fpr, tpr, _ = roc_curve(y_true[:, i], y_pred_prob[:, i])
        auc_score = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{CLASS_NAMES[i]} (AUC={auc_score:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curves - {model_name}')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()

print("\nShowing confusion matrices and ROC curves...")

plot_confusion_matrix(cm_cnn, CLASS_NAMES, "CNN_LSTM")
plot_confusion_matrix(cm_cnn, CLASS_NAMES, "CNN_LSTM_Normalized", normalize=True)
plot_roc_curve(y_test_cat, feat_cnn_test, "CNN_LSTM")

plot_confusion_matrix(cm_dn, CLASS_NAMES, "DenseNet")
plot_confusion_matrix(cm_dn, CLASS_NAMES, "DenseNet_Normalized", normalize=True)
plot_roc_curve(y_test_cat, feat_dn_test, "DenseNet")

plot_confusion_matrix(cm_meta, CLASS_NAMES, "Meta_Learner")
plot_confusion_matrix(cm_meta, CLASS_NAMES, "Meta_Learner_Normalized", normalize=True)
plot_roc_curve(y_test_cat, y_pred_meta_prob, "Meta_Learner")

results_data = [
    {'Model': 'CNN+LSTM', 'Accuracy': f"{acc_cnn:.4f}", 'ROC-AUC': f"{auc_cnn:.4f}"},
    {'Model': 'DenseNet', 'Accuracy': f"{acc_dn:.4f}", 'ROC-AUC': f"{auc_dn:.4f}"},
    {'Model': 'Meta-Learner', 'Accuracy': f"{acc_meta:.4f}", 'ROC-AUC': f"{auc_meta:.4f}"}
]

results_df = pd.DataFrame(results_data)
print("\n" + "="*50)
print("FINAL RESULTS COMPARISON")
print("="*50)
print(results_df.to_string(index=False))

results_df.to_csv('skin_cancer_results.csv', index=False)
print("\nResults saved to 'skin_cancer_results.csv'")

best_accuracy = max(acc_cnn, acc_dn, acc_meta)
if best_accuracy == acc_meta:
    best_model = meta_learner
    best_model_name = "Meta-Learner"
    joblib.dump(meta_learner, "best_skin_cancer_model.pkl")
    print("Best model (Meta-Learner) saved as 'best_skin_cancer_model.pkl'")
elif best_accuracy == acc_cnn:
    best_model = cnn_lstm_model
    best_model_name = "CNN+LSTM"
    cnn_lstm_model.save("best_skin_cancer_model.keras")
    print("Best model (CNN+LSTM) saved as 'best_skin_cancer_model.keras'")
else:
    best_model = densenet_model
    best_model_name = "DenseNet"
    densenet_model.save("best_skin_cancer_model.keras")
    print("Best model (DenseNet) saved as 'best_skin_cancer_model.keras'")

print(f"\nBest Model: {best_model_name} with Accuracy: {best_accuracy:.4f}")

