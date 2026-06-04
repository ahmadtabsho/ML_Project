# Traffic Sign Recognition - Machine Learning Project

A comprehensive machine learning project from Verona University that compares multiple classification algorithms for traffic sign recognition, with and without feature extraction using Prewitt edge detection.

## 📋 Project Overview

This project implements and evaluates 6 different machine learning models on the German Traffic Sign Recognition Benchmark (GTSRB) dataset:
- **K-Nearest Neighbors (KNN)**
- **Random Forest**
- **Decision Tree (CART)**
- **Neural Networks (MLP)**
- **CatBoost**
- **LightGBM**

Each model is trained in two pipelines:
1. **With Feature Extraction** - Using Prewitt edge detection filters
2. **Without Feature Extraction** - Using raw pixel values

## 🎯 Key Features

✅ **Two ML Pipelines:**
- Edge detection using Prewitt filters (horizontal & vertical)
- Raw RGB image features
- Comparison of accuracy across both approaches

✅ **Model Training & Evaluation:**
- 6 classification algorithms
- Hyperparameter tuning using GridSearchCV
- Cross-validation for robust evaluation
- Confusion matrix visualization

✅ **Data Persistence:**
- Save and load trained models (`.pkl` format)
- Persist training/test data (`.npy` format)
- Easy reproducibility

✅ **Visualization:**
- Display random test samples with true/predicted labels
- Color-coded results (green = correct, red = incorrect)
- Support for both grayscale and RGB images

## 📊 Dataset

**German Traffic Sign Recognition Benchmark (GTSRB)**
- **Classes:** 43 traffic sign types
- **Training Images:** 39,209
- **Test Images:** 12,630
- **Image Size:** 30×30 pixels

## 🚀 Getting Started

### Prerequisites
```bash
Python 3.7+
pip install -r requirements.txt
```

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/ML_project_VU.git
cd ML_project_VU
```

2. Install dependencies:
```bash
pip install numpy pandas scikit-learn catboost lightgbm matplotlib seaborn pillow scikit-image jupyter
```

3. Run the notebook:
```bash
jupyter notebook ML_Project.ipynb
```

## 📈 Results

### Model Performance Summary

**Without Feature Extraction (Raw RGB):**
| Model | Accuracy |
|-------|----------|
| Random Forest | ~98.07% |
| CatBoost | ~96.58% |
| LightGBM | ~96.88% |
| MLP | ~95.98% |
| KNN | ~87.20% |
| Decision Tree | ~77.58% |

**With Feature Extraction (Prewitt Edges):**
| Model | Accuracy |
|-------|----------|
| CatBoost | ~98.44% |
| Random Forest | ~97.69% |
| LightGBM | ~97.42% |
| MLP | ~86.96% |
| KNN | ~81.84% |
| Decision Tree | ~82.28% |

## 🔧 Technical Details

### Feature Extraction Pipeline
- **Input:** 30×30 RGB images
- **Process:** Convert to grayscale → Apply Prewitt filters → Normalize
- **Output:** 900-dimensional feature vectors

### Model Training
- **Test Size:** 20%
- **Random State:** 42 (for reproducibility)
- **Validation:** 10-fold cross-validation

### Hyperparameter Tuning
- **KNN:** n_neighbors = 1 (best)
- **CatBoost:** depth=8, iterations=200, learning_rate=0.1 (best)

## 📝 Usage

### Load Pre-trained Models
```python
import joblib

# Load WITHOUT feature extraction
model = joblib.load('saved_models_without_extracting_features/rf_model.pkl')

# Make predictions
predictions = model.predict(X_test)
```

### Visualization
```python
# Display predictions with true labels
show_images_with_predicted_values(images, labels, predictions, num_images=25)
```

## 📚 Key Technologies

- **Scikit-learn** - Machine learning algorithms
- **CatBoost** - Gradient boosting framework
- **LightGBM** - Light gradient boosting machine
- **NumPy & Pandas** - Data manipulation
- **Matplotlib & Seaborn** - Visualization
- **Scikit-image** - Image processing (Prewitt filters)

## 🎓 Learning Outcomes

This project demonstrates:
- ✓ End-to-end ML pipeline development
- ✓ Feature engineering & extraction techniques
- ✓ Comparison of multiple algorithms
- ✓ Hyperparameter tuning with GridSearchCV
- ✓ Model evaluation and visualization
- ✓ Best practices for code organization and reproducibility

## 📊 Presentation

View the project presentation: [Traffic Sign Recognition ML Project Presentation](https://canva.link/44b3yi9fwpqf15x)

## 📄 License

This project is open source and available under the MIT License.
