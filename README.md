# Transfer Learning Beverage Classifier
This project implements a plug-and-play image classification system using Transfer Learning to distinguish between three beverage categories: cola soda, orange juice, and natural water. The model is built using MobileNetV2 pretrained on ImageNet and fine-tuned with a small custom dataset created by the student. The goal of this project is to provide a clean, lightweight, and easily reproducible deep learning pipeline that works on any computer and allows beginners to understand the complete process of building and using an image classifier.
The model is built using **MobileNetV2** and trained with a custom dataset collected by the student.

---

## Project Description
 The repository contains a full Python-based implementation of a beverage classifier using Convolutional Neural Networks with transfer learning. MobileNetV2 is used as a feature extractor, freezing its convolutional base to reduce computational cost while keeping the accuracy benefits of a pretrained network. On top of it, a custom classification head is trained to recognize the three beverage categories. Images are resized to 224×224 and normalized using MobileNetV2 preprocessing rules. The project follows clean coding practices, uses English-based documentation, Conventional Commits, and maintains a modular folder structure to ensure clarity and maintainability.
The model uses **MobileNetV2 pretrained on ImageNet** to extract features and then trains a new classifier on top.

The project follows:
- A clean and professional folder structure  
- Conventional Commits  
- No Sonar issues  
- English documentation  
- Plug-and-play execution on any computer 
