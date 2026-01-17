# BERT NLP Fine-Tuning Pipeline

This repository contains an end-to-end pipeline for fine-tuning a BERT-based
transformer model for text classification tasks. The project follows good
software engineering and reproducibility practices, separating experimentation
from training code.

The goal of this project is to demonstrate practical experience in applying
state-of-the-art NLP models using PyTorch and the Hugging Face ecosystem.

---

## Project Overview

- Transformer-based NLP model fine-tuning
- Reproducible training pipeline
- Clear separation between experimentation (notebooks) and execution scripts
- Focus on clean, modular, and readable code

---

## Model

- **Architecture:** BERT (Bidirectional Encoder Representations from Transformers)
- **Pretrained model:** `bert-base-uncased`
- **Task:** Binary text classification
- **Frameworks:** PyTorch + Hugging Face Transformers

---

## Dataset

- **IMDB Sentiment Analysis Dataset**
- Binary labels: positive / negative
- Automatically downloaded using the Hugging Face `datasets` library

---

## Training Details

- Loss function: Cross-Entropy
- Optimizer: AdamW
- Batch size: 8
- Epochs: 2
- Maximum sequence length: 128 tokens
- Evaluation performed at the end of each epoch

---

## Repository Structure

