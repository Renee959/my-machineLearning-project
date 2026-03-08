
# 🎵 Humming & Whistling Song Recognition

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13.0-orange.svg)](https://www.tensorflow.org/)
[![Librosa](https://img.shields.io/badge/librosa-0.10.0-green.svg)](https://librosa.org/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A deep learning system that identifies songs from 10-second humming or whistling recordings. This project implements a complete machine learning pipeline from audio preprocessing to model ensemble, achieving **18.75% Top-1 accuracy** and **70% Top-5 accuracy** on an 8-class balanced dataset.

---

## 📖 Overview

This project addresses the challenging problem of **melody-based music retrieval**. Unlike traditional music recognition systems that rely on lyrics or original recordings, this system works with **imperfect human performances**—humming and whistling lack words, precise pitch, and consistent tempo.

### Key Challenges
- **Limited data**: Only 3-7 samples per song on average
- **High variability**: Different people hum the same song differently
- **Information loss**: No lyrics, altered rhythm, pitch inaccuracies
- **Real-world constraints**: Must work with noisy, imperfect inputs

---

## 🏗️ Project Pipeline

### 1. Data Preprocessing
- **Audio normalization**: Resample to 22,050 Hz, pad/truncate to exactly 10 seconds
- **Amplitude scaling**: Normalize to [-1, 1] range to eliminate volume differences
- **Balanced dataset**: 400 samples across 8 classes (50 samples per class)

### 2. Feature Extraction
Two complementary audio representations are extracted using `librosa`:

| Feature | Description | Shape |
|---------|-------------|-------|
| **MFCC** | Mel-frequency cepstral coefficients - captures "timbre fingerprint" | (431, 13) |
| **Mel-spectrogram** | Visual representation of frequency over time - captures "melody pattern" | (431, 128) |

### 3. Model Architecture
- **3-block CNN** with Conv2D, BatchNormalization, MaxPooling2D, and Dropout
- **Global Average Pooling** to reduce parameters and prevent overfitting
- **Dense layers** (256 → 128 → 8) with ReLU activation
- **Softmax output** for multi-class classification

### 4. Training Strategy
- **Stratified split**: 80/20 train-validation split preserving class distribution
- **Early stopping**: Prevents overfitting (patience = 10 epochs)
- **Learning rate reduction**: Automatically halved when validation loss plateaus
- **Model checkpointing**: Saves the best model based on validation accuracy

### 5. Ensemble Learning
Two independent models are trained (MFCC-based and Mel-spectrogram-based), then combined via **weighted averaging** based on individual validation accuracies.

---

## 📊 Results

### Individual Model Performance

| Model | Top-1 | Top-3 | Top-5 |
|-------|-------|-------|-------|
| **MFCC** | 15.00% | 46.25% | **72.50%** |
| **Mel-spectrogram** | 15.00% | **48.75%** | 68.75% |
| **Ensemble** | **18.75%** | ~47.50% | ~70.00% |

### Key Insights
- **Complementary features**: MFCC excels at Top-5 retrieval; Mel-spectrogram better at Top-3 precision
- **Ensemble synergy**: +3.75% improvement over individual models (18.75% vs 15.00%)
- **Practical utility**: 70% Top-5 accuracy means users find their song in recommendations 7/10 times

### Sample Classification Report (MFCC Model)
```
               precision    recall  f1-score
      Friend       0.24      0.70      0.36
       Happy       0.14      0.10      0.12
   RememberMe       0.11      0.10      0.11
```

---

## 🛠️ Technologies Used

| Category | Tools |
|----------|-------|
| **Core** | Python 3.8+, TensorFlow 2.13.0, Keras |
| **Audio Processing** | Librosa 0.10.0, NumPy |
| **Machine Learning** | scikit-learn (train_test_split, LabelEncoder, metrics) |
| **Visualization** | Matplotlib, Seaborn |
| **Development** | Jupyter Notebook, Git |

---

## 🚀 Getting Started

### Prerequisites
```bash
pip install tensorflow==2.13.0 librosa scikit-learn numpy matplotlib seaborn
```

### Quick Start
```python
# 1. Load and preprocess audio
audio, sr = load_audio("your_hum.wav")
mfcc = extract_mfcc(audio, sr)

# 2. Load pre-trained model
model = load_model("best_model_mfcc.h5")

# 3. Make prediction
pred = model.predict(mfcc.reshape(1, 431, 13, 1))
song_id = np.argmax(pred)
```

---

## 📁 Repository Structure

```
├── README.md
├── requirements.txt
├── CBU5201_miniproject_2526.ipynb    # Main project notebook
├── best_model_mfcc.h5                 # Trained MFCC model (1.94 MB)
├── best_model_mel.h5                  # Trained Mel-spectrogram model (1.94 MB)
└── data/                              # Dataset directory
    └── MLEndHWII_sample_400/
```

---

## 🔍 Key Technical Decisions

| Decision | Rationale |
|----------|-----------|
| **MFCC + Mel-spectrogram** | Complementary features: timbre + melody patterns |
| **CNN architecture** | Optimal for 2D audio features (time × frequency) |
| **Dropout + Early stopping** | Critical for small dataset (400 samples) |
| **Weighted ensemble** | Combines strengths of both feature types |
| **Top-k metrics** | More realistic for user-facing applications |

---

## 📈 Future Improvements

- [ ] **Data augmentation**: Time stretching, pitch shifting, noise injection
- [ ] **Transfer learning**: Fine-tune pre-trained audio models (VGGish, YAMNet)
- [ ] **Larger dataset**: Scale to 800 samples with 120+ classes
- [ ] **Attention mechanisms**: Focus on most discriminative melody segments
- [ ] **Cross-validation**: More robust performance estimation


## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- MLEnd Hums and Whistles II Dataset
- Librosa developers for the amazing audio processing library
- TensorFlow/Keras team for the deep learning framework

---

## 📧 Contact

For questions or collaborations, please reach out via [GitHub Issues](https://github.com/yourusername/your-repo/issues).

---

**If you find this project useful, please consider giving it a ⭐!**

