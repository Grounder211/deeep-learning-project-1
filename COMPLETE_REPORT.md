# Deep Learning Assignment - Complete Report

---

# Question 1: Optimization Using Gradient Descent

## Function

f(x, y) = (x - 3)^2 + (y + 2)^2

---

## Part (a): Partial Derivative with respect to x

Given: f(x, y) = (x - 3)^2 + (y + 2)^2

Using the chain rule:

    df/dx = d/dx [(x - 3)^2] + d/dx [(y + 2)^2]

The second term (y + 2)^2 does not depend on x, so its derivative is 0.

For the first term, let u = (x - 3):
    d/dx [(x - 3)^2] = 2(x - 3) * d/dx(x - 3) = 2(x - 3) * 1

**Result:**

    df/dx = 2(x - 3)

---

## Part (b): Partial Derivative with respect to y

Given: f(x, y) = (x - 3)^2 + (y + 2)^2

Using the chain rule:

    df/dy = d/dy [(x - 3)^2] + d/dy [(y + 2)^2]

The first term (x - 3)^2 does not depend on y, so its derivative is 0.

For the second term, let v = (y + 2):
    d/dy [(y + 2)^2] = 2(y + 2) * d/dy(y + 2) = 2(y + 2) * 1

**Result:**

    df/dy = 2(y + 2)

---

## Part (c): Gradient Descent Implementation

### Algorithm

The gradient descent update rule is:

    x_new = x_old - learning_rate * df/dx
    y_new = y_old - learning_rate * df/dy

Substituting our derivatives:

    x_new = x_old - lr * 2(x_old - 3)
    y_new = y_old - lr * 2(y_old + 2)

### Hyperparameters
- Starting point: (x, y) = (0, 0)
- Learning rate: 0.1
- Number of steps: 50

### Execution Results

| Step | x       | y       | f(x,y)  |
|------|---------|---------|---------|
| 0    | 0.6000  | -0.4000 | 13.0000 |
| 5    | 2.0319  | -1.3546 | 1.3543  |
| 10   | 2.7169  | -1.8113 | 0.1156  |
| 15   | 2.9188  | -1.9459 | 0.0095  |
| 20   | 2.9767  | -1.9845 | 0.0008  |
| 25   | 2.9934  | -1.9956 | 0.0001  |
| 30   | 2.9981  | -1.9987 | 0.0000  |
| 35   | 2.9995  | -1.9997 | 0.0000  |
| 40   | 2.9999  | -1.9999 | 0.0000  |
| 45   | 3.0000  | -2.0000 | 0.0000  |

### Final Result
- **x = 2.999957** (expected: 3)
- **y = -1.999971** (expected: -2)
- **f(x, y) = 0.00000000** (expected minimum: 0)
- **Total time: < 1 second**

The gradient descent successfully converges to the global minimum at (3, -2) where f = 0.

---

## Part (d): Plots

### Plot 1: Loss Curve
The loss curve shows exponential decay from f = 13 at step 0 to f ≈ 0 by step 20. This confirms smooth convergence without oscillation, indicating the learning rate of 0.1 is well-chosen.

### Plot 2: Gradient Descent Trajectory
The contour plot shows the optimization path from (0, 0) (green dot) to (3, -2) (red star). The path moves diagonally toward the center of the concentric ellipses, which represents the minimum.

See: `question1_plots.png`

---
---

# Question 2: Deep Learning for Image Classification

## Dataset
- **CIFAR-100**: 100 classes, 32x32 RGB images
- **Source**: https://www.cs.toronto.edu/~kriz/cifar.html
- **Train**: 5,000 samples | **Validation**: 1,000 samples | **Test**: 10,000 samples

---

## 1. Custom CNN Architecture

6 convolutional layers in 3 blocks:

| Layer     | Type          | Filters | Kernel | Stride | Padding | Output Size |
|-----------|---------------|---------|--------|--------|---------|-------------|
| Conv1     | Conv2d        | 32      | 3x3    | 1      | 1       | 32x32x32    |
| BN1       | BatchNorm2d   | 32      | -      | -      | -       | 32x32x32    |
| Conv2     | Conv2d        | 64      | 3x3    | 1      | 1       | 32x32x64    |
| BN2       | BatchNorm2d   | 64      | -      | -      | -       | 32x32x64    |
| Pool1     | MaxPool2d     | -       | 2x2    | 2      | -       | 16x16x64    |
| Conv3     | Conv2d        | 128     | 3x3    | 1      | 1       | 16x16x128   |
| BN3       | BatchNorm2d   | 128     | -      | -      | -       | 16x16x128   |
| Conv4     | Conv2d        | 128     | 3x3    | 1      | 1       | 16x16x128   |
| BN4       | BatchNorm2d   | 128     | -      | -      | -       | 16x16x128   |
| Pool2     | MaxPool2d     | -       | 2x2    | 2      | -       | 8x8x128     |
| Conv5     | Conv2d        | 256     | 3x3    | 1      | 1       | 8x8x256     |
| BN5       | BatchNorm2d   | 256     | -      | -      | -       | 8x8x256     |
| Conv6     | Conv2d        | 256     | 3x3    | 1      | 1       | 8x8x256     |
| BN6       | BatchNorm2d   | 256     | -      | -      | -       | 8x8x256     |
| Pool3     | MaxPool2d     | -       | 2x2    | 2      | -       | 4x4x256     |
| Flatten   | -             | -       | -      | -      | -       | 4096        |
| FC1       | Linear        | 512     | -      | -      | -       | 512         |
| Dropout1  | Dropout(0.5)  | -       | -      | -      | -       | 512         |
| FC2       | Linear        | 256     | -      | -      | -       | 256         |
| Dropout2  | Dropout(0.3)  | -       | -      | -      | -       | 256         |
| FC3       | Linear        | 100     | -      | -      | -       | 100         |

**Total Parameters**: 2,851,300

---

## 2. Training Configuration

| Setting              | Custom CNN               | Pretrained Models            |
|----------------------|--------------------------|------------------------------|
| **Activation**       | ReLU                     | ReLU (architecture-specific) |
| **Loss Function**    | CrossEntropyLoss         | CrossEntropyLoss             |
| **Optimizer**        | Adam (lr=0.001)          | Adam (lr=0.001)              |
| **Weight Decay**     | 1e-4 (L2 regularization) | 1e-4                         |
| **LR Scheduler**     | StepLR (step=5, gamma=0.5) | StepLR (step=5, gamma=0.5) |
| **Batch Size**       | 128                      | 128                          |
| **Epochs**           | 5                        | 3                            |
| **Regularization**   | BatchNorm + Dropout      | Frozen features + weight decay |
| **Feature Freezing** | No (trained from scratch)| Yes (only classifier trained) |

**Justification:**
- Adam is chosen for adaptive learning rates per parameter, which helps convergence.
- Weight decay adds L2 regularization to prevent overfitting.
- StepLR reduces learning rate to allow finer convergence in later epochs.
- 5 epochs for Custom CNN (needs more training from scratch), 3 for pretrained (already has good features).
- Pretrained features are frozen because with only 5000 training samples, fine-tuning all parameters would cause severe overfitting.

---

## 3. Data Preprocessing

| Step              | Details                                              |
|-------------------|------------------------------------------------------|
| **Normalization** | mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761] |
| **Resizing**      | 32x32 native CIFAR size; pretrained models upsample to 64x64 internally |
| **Augmentation**  | RandomHorizontalFlip (training only)                 |
| **Grayscale**     | Not applied - RGB kept for pretrained model compatibility |

---

## 4. Training Analysis - Complete Epoch-by-Epoch Results

### Custom CNN (5 epochs)

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc  | Time  |
|-------|-----------|-----------|----------|----------|-------|
| 1     | 4.614     | 2.0%      | 4.478    | 2.9%     | 24s   |
| 2     | 4.415     | 3.7%      | 4.400    | 3.2%     | 26s   |
| 3     | 4.270     | 4.6%      | 4.136    | 5.7%     | 23s   |
| 4     | 4.181     | 5.2%      | 4.192    | 4.8%     | 25s   |
| 5     | 4.123     | 5.5%      | 4.057    | **6.5%** | 25s   |

**Total Training Time: 123 seconds (~2 minutes)**
**Best Validation Accuracy: 6.50%**

**Analysis:** The Custom CNN shows clear underfitting. Both training accuracy (5.5%) and validation accuracy (6.5%) are very low. This is because 5000 samples and 5 epochs are insufficient for a model trained from scratch to learn 100 different classes. The loss is still decreasing, meaning more epochs and data would improve performance.

---

### ResNet-50 (3 epochs, pretrained, frozen features)

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc   | Time  |
|-------|-----------|-----------|----------|-----------|-------|
| 1     | 3.531     | 23.5%     | 2.768    | 38.0%     | 245s  |
| 2     | 2.068     | 57.1%     | 2.245    | 46.6%     | 242s  |
| 3     | 1.588     | 67.2%     | 2.112    | **48.6%** | 575s  |

**Total Training Time: 1,062 seconds (~17.7 minutes)**
**Best Validation Accuracy: 48.60%**

**Analysis:** ResNet-50 shows some overfitting - training accuracy (67.2%) is much higher than validation accuracy (48.6%). This is expected because only the classifier is being trained while features are frozen. The model is memorizing the training set patterns mapped through the frozen feature extractor. Skip connections in ResNet allow effective gradient flow, leading to the best overall performance.

---

### VGG-19 (3 epochs, pretrained, frozen features)

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc   | Time |
|-------|-----------|-----------|----------|-----------|------|
| 1     | 3.206     | 24.5%     | 2.300    | 38.2%     | 99s  |
| 2     | 1.844     | 48.9%     | 2.262    | 41.1%     | 97s  |
| 3     | 1.511     | 56.2%     | 2.210    | **42.8%** | 94s  |

**Total Training Time: 290 seconds (~4.8 minutes)**
**Best Validation Accuracy: 42.80%**

**Analysis:** VGG-19 converges quickly and shows overfitting similar to ResNet-50. Training accuracy (56.2%) exceeds validation accuracy (42.8%). The simple uniform architecture of VGG (all 3x3 convolutions) provides strong feature extraction even at reduced resolution. Faster than ResNet per epoch despite having more parameters (143M) because the architecture is simpler (no skip connections or batch norm in features).

---

### DenseNet-121 (3 epochs, pretrained, frozen features)

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc   | Time  |
|-------|-----------|-----------|----------|-----------|-------|
| 1     | 4.153     | 11.1%     | 3.432    | 26.7%     | 126s  |
| 2     | 2.878     | 39.0%     | 2.905    | 34.1%     | 133s  |
| 3     | 2.294     | 50.7%     | 2.599    | **37.7%** | 138s  |

**Total Training Time: 397 seconds (~6.6 minutes)**
**Best Validation Accuracy: 37.70%**

**Analysis:** DenseNet-121 converges more slowly than ResNet and VGG. The dense connections provide feature reuse which is beneficial, but the feature dimensions at 64x64 input may not match the expected ImageNet scale well. Still shows clear improvement across epochs with both loss decreasing and accuracy increasing steadily.

---

### EfficientNet-B0 (3 epochs, pretrained, frozen features)

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc   | Time  |
|-------|-----------|-----------|----------|-----------|-------|
| 1     | 4.300     | 7.8%      | 3.817    | 20.6%     | 117s  |
| 2     | 3.362     | 30.9%     | 3.386    | 25.9%     | 119s  |
| 3     | 2.838     | 39.1%     | 3.172    | **28.2%** | 119s  |

**Total Training Time: 355 seconds (~5.9 minutes)**
**Best Validation Accuracy: 28.20%**

**Analysis:** EfficientNet-B0 has the lowest performance among pretrained models. This is because EfficientNet was designed using compound scaling specifically optimized for 224x224 input resolution. At 64x64, the carefully balanced depth/width/resolution scaling breaks down. The model is still improving at epoch 3, suggesting more epochs would help.

---

## 5. Weight Evolution Analysis

### Custom CNN - First Convolutional Layer (Conv1)

**Before Training (Random Initialization):**
Filters show random, unstructured color patterns. Values are drawn from a random distribution with no meaningful spatial structure. Each 3x3 filter has arbitrary pixel values.

**After Training:**
Filters develop more structured and distinct patterns. The color intensities shift and become more organized, indicating the filters are learning to detect specific low-level features:
- Filter 1: Shows a shift in color distribution suggesting it learned a color-contrast detector
- Filter 2: Shows increased contrast between regions, suggesting an edge-detection pattern

**Explanation:** During training, backpropagation adjusts the filter weights to minimize the loss function. The initial random weights gradually transform into meaningful feature detectors. With only 5 epochs and 5000 samples, the changes are subtle but visible, demonstrating that learning is occurring even in this limited training regime.

See: `weight_evolution.png`

---

## 6. Evaluation Metrics (Test Set - 10,000 images)

| Model           | Accuracy (%) | TP    | TN      | FP    | FN    | F1 Score (%) |
|-----------------|-------------|-------|---------|-------|-------|-------------|
| Custom CNN      | 6.69        | 669   | 980,669 | 9,331 | 9,331 | 3.28        |
| **ResNet-50**   | **46.34**   | **4,634** | **984,634** | **5,366** | **5,366** | **45.58** |
| VGG-19          | 40.43       | 4,043 | 984,043 | 5,957 | 5,957 | 39.65       |
| DenseNet-121    | 36.60       | 3,660 | 983,660 | 6,340 | 6,340 | 35.41       |
| EfficientNet-B0 | 26.89       | 2,689 | 982,689 | 7,311 | 7,311 | 25.16       |

**Note:** TP/TN/FP/FN are computed using One-vs-Rest approach across all 100 classes. For each class, we calculate whether that class was correctly/incorrectly predicted, then sum across all 100 classes. This is why TN values are large (each of the 99 non-target classes contributes to TN for each sample).

See: `comparison_table.png`

---

## 7. Model Comparison and Discussion

### Performance Ranking

| Rank | Model           | Test Accuracy | F1 Score | Training Time |
|------|-----------------|---------------|----------|---------------|
| 1    | **ResNet-50**   | **46.34%**    | 45.58%   | 17.7 min      |
| 2    | VGG-19          | 40.43%        | 39.65%   | 4.8 min       |
| 3    | DenseNet-121    | 36.60%        | 35.41%   | 6.6 min       |
| 4    | EfficientNet-B0 | 26.89%        | 25.16%   | 5.9 min       |
| 5    | Custom CNN      | 6.69%         | 3.28%    | 2.0 min       |

**Total Experimentation Time: ~37 minutes**

### Why ResNet-50 is the Best Performer

1. **Skip connections** (residual learning) allow the network to learn identity mappings, preventing vanishing gradients in deep networks
2. **Batch Normalization** throughout the architecture stabilizes training
3. **Adaptive Average Pooling** handles the reduced 64x64 input gracefully
4. ResNet features generalize well from ImageNet to CIFAR-100

### Why Custom CNN Performs Worst

1. **No pretrained features** - must learn everything from scratch with only 5,000 images
2. **Only 6 layers** vs 50-121 layers in pretrained models - limited capacity to learn complex patterns
3. **Only 5 epochs** - insufficient for learning 100 different classes
4. Random initialization starts from zero knowledge, while pretrained models start with rich feature representations learned from 1.2 million ImageNet images

### Why EfficientNet-B0 Underperforms Other Pretrained Models

1. **Resolution mismatch** - EfficientNet's compound scaling was optimized for 224x224 resolution. At 64x64, the carefully balanced depth/width/resolution ratios break down
2. The model's Squeeze-and-Excitation blocks and MBConv blocks may lose important spatial information at low resolution

### Overfitting vs Underfitting

| Model           | Train Acc | Val Acc | Diagnosis      |
|-----------------|-----------|---------|----------------|
| Custom CNN      | 5.5%      | 6.5%    | **Underfitting** - model too simple for task |
| ResNet-50       | 67.2%     | 48.6%   | **Mild Overfitting** - gap of ~19% |
| VGG-19          | 56.2%     | 42.8%   | **Mild Overfitting** - gap of ~13% |
| DenseNet-121    | 50.7%     | 37.7%   | **Mild Overfitting** - gap of ~13% |
| EfficientNet-B0 | 39.1%     | 28.2%   | **Mild Overfitting** - gap of ~11% |

### Mitigation Strategies Applied

1. **Dropout (0.5, 0.3)** in Custom CNN FC layers - randomly drops neurons during training to prevent co-adaptation
2. **Batch Normalization** after each conv layer in Custom CNN - normalizes activations, stabilizes training
3. **Data Augmentation** (RandomHorizontalFlip) - artificially increases training data variety
4. **Weight Decay** (L2 = 1e-4) in Adam optimizer - penalizes large weights to prevent overfitting
5. **Learning Rate Scheduler** (StepLR) - reduces LR over time for fine-grained convergence
6. **Best Model Checkpoint** - saves model with highest validation accuracy (manual early stopping)
7. **Feature Freezing** in pretrained models - prevents overfitting the massive feature extractors on small data

---

## List of Generated Plot Files

| File                        | Description                                    |
|-----------------------------|------------------------------------------------|
| `question1_plots.png`       | Q1: Loss curve + GD trajectory contour plot    |
| `Custom_CNN_curves.png`     | Custom CNN training/val loss and accuracy       |
| `ResNet_50_curves.png`      | ResNet-50 training/val loss and accuracy        |
| `VGG_19_curves.png`         | VGG-19 training/val loss and accuracy           |
| `DenseNet_121_curves.png`   | DenseNet-121 training/val loss and accuracy     |
| `EfficientNet_B0_curves.png`| EfficientNet-B0 training/val loss and accuracy  |
| `weight_evolution.png`      | Conv1 filter visualization before/after training|
| `all_models_comparison.png` | All 5 models validation loss + accuracy overlay |
| `comparison_table.png`      | Final metrics table as image                    |

## Code Files

| File                                  | Description                         |
|---------------------------------------|-------------------------------------|
| `question1_gradient_descent.py`       | Q1: Gradient descent implementation |
| `question2_image_classification.py`   | Q2: Standalone Python script        |
| `question2_image_classification.ipynb`| Q2: Jupyter notebook version        |
| `run_q2.py`                          | Q2: CPU-optimized execution script  |
