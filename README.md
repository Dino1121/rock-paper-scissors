# Rock-Paper-Scissors Classification

2026학년도 2학기 머신러닝 미니 프로젝트

- 학번: 202544030
- 이름: 이현서

## Project Overview

Keras 기반 CNN을 활용한 가위바위보 이미지 분류 프로젝트이다.
총 4회의 하이퍼파라미터 변경 실험을 수행하였다.

## Dataset

- Source: https://www.kaggle.com/datasets/frtgnn/rock-paper-scissor
- Classes: Paper, Rock, Scissors
- Total: 2,892 images
- Train: 2,016
- Validation: 504
- Test: 372

## Experiments

| Experiment | Dense | Dropout | Pooling |
|---|---:|---:|---|
| EXP01 | 128 | 0.0 | Flatten |
| EXP02 | 32 | 0.0 | Flatten |
| EXP03 | 32 | 0.5 | Flatten |
| EXP04 | 32 | 0.5 | Global Average Pooling |

## Final Results

- Final Model: EXP04
- Parameters: 21,571
- Best Epoch: 23
- Validation Accuracy: 75.20%
- Test Accuracy: 72.04%
- Test Loss: 0.6422

![Confusion Matrix](results/exp04/confusion_matrix.png)

## Usage

Download the dataset from Kaggle and extract it into data/raw.

Preprocessing:

    python preprocess.py

Training:

    python train.py --exp exp01
    python train.py --exp exp02 --dense 32
    python train.py --exp exp03 --dense 32 --dropout 0.5
    python train.py --exp exp04 --dense 32 --dropout 0.5 --pooling gap

Evaluation:

    python evaluate.py --exp exp04

## Environment

- Python 3.10
- TensorFlow 2.10.1
- Keras 2.10
- CUDA 11.2
- cuDNN 8.1
- NVIDIA GeForce RTX 3070

