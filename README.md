Hybrid Deep Learning Ensemble for Accurate Skin Cancer Classification
This repository contains the implementation of our research on skin cancer classification using a hybrid deep learning ensemble model on a large-scale dermoscopic image dataset, as presented in our publication.



## 📄 Publication

**Title**: A Hybrid Deep Learning Ensemble for Accurate Skin Cancer Classification  
**Journal**: medRxiv  
**DOI**: [https://doi.org/10.1101/2025.09.03.25335044](https://doi.org/10.1101/2025.09.03.25335044)  
**Publication Date**: September 9, 2025  
**URL**: [https://www.medrxiv.org/content/10.1101/2025.09.03.25335044v1](https://www.medrxiv.org/content/10.1101/2025.09.03.25335044v1)


## 📄  Abstract

Skin cancer is one of the most common types of cancer worldwide, and early detection is crucial for improving patient survival rates. In this study, we propose a hybrid deep learning ensemble model for the automatic classification of dermoscopic images into benign and malignant categories. The framework integrates multiple deep learning architectures and combines their predictive strengths through a meta-learning approach. Experimental evaluations on a benchmark dataset demonstrated that the proposed ensemble achieved a classification accuracy of 91.7% and a ROC-AUC score of 0.974, outperforming individual models. These results highlight the potential of hybrid ensemble methods as reliable computer-aided diagnostic tools for dermatology, contributing to early and accurate skin cancer detection.

## Key Results
Model	Accuracy	ROC-AUC
CNN+LSTM (Single)	91.10%	0.9688
DenseNet (Single)	91.50%	0.9746
Meta-Learner (Proposed Ensemble)	91.70%	0.9743


## Model Architectures
1. Custom CNN+LSTM Model
A convolutional neural network (CNN) is used for spatial feature extraction from images, followed by a Long Short-Term Memory (LSTM) network to model potential sequential dependencies in the feature maps.

2. DenseNet-like Architecture
A densely connected convolutional network (similar to DenseNet) was utilized to maximize gradient flow and encourage feature reuse, improving learning efficiency.

3. Meta-Learner Ensemble
The predictions (probabilities) from the CNN+LSTM and DenseNet models are used as input features to a meta-learner (a simpler, high-performing classifier) which learns the optimal way to combine them for the final prediction.

##  Dataset
The model was trained and evaluated on the following dataset:

Name: Melanoma Skin Cancer Dataset of 10000 Images

## Source: Kaggle

Author: Hasnain Javed (2023)

Content: 10,000 dermoscopic images labeled as Benign or Malignant (Melanoma).

Availability: http://kaggle.com/datasets/hasnainjaved/melanoma-skin-cancer-dataset-of-10000-images

## Installation & Requirements
To install the required dependencies, run:


pip install -r requirements.txt
Key libraries include tensorflow, keras, scikit-learn, matplotlib, seaborn, numpy, and pandas.

## Usage
The main training and evaluation pipeline can be run with the provided scripts in the src/ directory. The typical workflow is:

Preprocess the data (data_preprocessing.py).

Train the base models (model_training.py).

Generate predictions from base models and train the meta-learner (ensemble_training.py).

Evaluate the final ensemble model (evaluation.py).

## Model Availability
Due to the large size of the trained model files and intellectual property considerations, the actual .keras files are not publicly hosted in this repository.

The complete source code for data preprocessing, model architecture definition, training, and evaluation is provided, enabling full reproducibility of our results.

For academic collaboration or research verification requests requiring access to the pre-trained models, please contact me directly.

## Citation

If you use this work in your research, please cite the paper:

> **Rahi, A.** (2025). *A Hybrid Deep Learning Ensemble for Accurate Skin Cancer Classification*. medRxiv. https://doi.org/10.1101/2025.09.03.25335044 :contentReference[oaicite:0]{index=0}

If you use the code implementation (software, scripts, etc.), please also cite:

> **Rahi, A.** (2025). *A Hybrid Deep Learning Ensemble for Accurate Skin Cancer Classification* [Computer software]. GitHub repository, *AlirezaRahi/A-Hybrid-Deep-Learning-Ensemble-for-Accurate-Skin-Cancer-Classification*. Retrieved from https://github.com/AlirezaRahi/A-Hybrid-Deep-Learning-Ensemble-for-Accurate-Skin-Cancer-Classification



## 👨 Author
Alireza Rahi

📧 Email: alireza.rahi@outlook.com
💼 LinkedIn: https://www.linkedin.com/in/alireza-rahi-6938b4154/
🔗 GitHub: https://github.com/AlirezaRahi

## 📄 License
All Rights Reserved.

Copyright (c) 2025 Alireza Rahi

Unauthorized access, use, modification, or distribution of this software is strictly prohibited without explicit written permission from the copyright holder.
