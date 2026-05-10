# Question 2: Image Classification on CIFAR-100
# Comparing a custom CNN against pretrained models: ResNet-50, VGG-19, DenseNet-121, EfficientNet-B0

import sys
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import copy
import time
from sklearn.metrics import accuracy_score, f1_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
sys.stdout.flush()

# ------ Data Loading ------
# CIFAR-100 mean and std values
mean = [0.5071, 0.4867, 0.4408]
std  = [0.2675, 0.2565, 0.2761]

train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

print("Loading CIFAR-100 dataset...")
sys.stdout.flush()
full_trainset = torchvision.datasets.CIFAR100(root='./data', train=True,  download=True, transform=train_transform)
testset       = torchvision.datasets.CIFAR100(root='./data', train=False, download=True, transform=test_transform)

# using 5000 train and 1000 val - rest discarded
rng = torch.Generator().manual_seed(42)
trainset, valset, _ = torch.utils.data.random_split(full_trainset, [5000, 1000, 44000], generator=rng)

train_loader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True,  num_workers=0)
val_loader   = torch.utils.data.DataLoader(valset,   batch_size=128, shuffle=False, num_workers=0)
test_loader  = torch.utils.data.DataLoader(testset,  batch_size=256, shuffle=False, num_workers=0)

print(f"Train: {len(trainset)}  Val: {len(valset)}  Test: {len(testset)}")
sys.stdout.flush()


# ------ Custom CNN ------
# 6 conv layers in 3 blocks, each block followed by MaxPool
# FC layers at the end with dropout
class CNN(nn.Module):
    def __init__(self, num_classes=100):
        super(CNN, self).__init__()

        # block 1: 32x32 -> 16x16
        self.conv1 = nn.Conv2d(3,  32,  kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64,  kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2, 2)

        # block 2: 16x16 -> 8x8
        self.conv3 = nn.Conv2d(64,  128, kernel_size=3, padding=1)
        self.bn3   = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn4   = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2, 2)

        # block 3: 8x8 -> 4x4
        self.conv5 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn5   = nn.BatchNorm2d(256)
        self.conv6 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn6   = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(2, 2)

        # fully connected
        self.fc1      = nn.Linear(256 * 4 * 4, 512)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2      = nn.Linear(512, 256)
        self.dropout2 = nn.Dropout(0.3)
        self.fc3      = nn.Linear(256, num_classes)

        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)

        x = self.relu(self.bn3(self.conv3(x)))
        x = self.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)

        x = self.relu(self.bn5(self.conv5(x)))
        x = self.relu(self.bn6(self.conv6(x)))
        x = self.pool3(x)

        x = x.view(x.size(0), -1)
        x = self.dropout1(self.relu(self.fc1(x)))
        x = self.dropout2(self.relu(self.fc2(x)))
        return self.fc3(x)


# ------ Transfer Learning Wrapper ------
# CIFAR-100 images are 32x32 but pretrained models expect larger input.
# Upsampling to 64x64 internally. Backbone weights are frozen, only the
# classification head is trainable.
class TransferModel(nn.Module):
    def __init__(self, backbone, head_params):
        super(TransferModel, self).__init__()
        self.upsample = nn.Upsample(size=(64, 64), mode='bilinear', align_corners=False)
        self.backbone = backbone

        for param in self.backbone.parameters():
            param.requires_grad = False

        for param in head_params:
            param.requires_grad = True

    def forward(self, x):
        x = self.upsample(x)
        return self.backbone(x)


def load_resnet50():
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 100)
    return TransferModel(model, model.fc.parameters())

def load_vgg19():
    model = models.vgg19(weights=models.VGG19_Weights.DEFAULT)
    model.avgpool = nn.AdaptiveAvgPool2d((7, 7))
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, 100)
    return TransferModel(model, model.classifier[6].parameters())

def load_densenet121():
    model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    model.classifier = nn.Linear(model.classifier.in_features, 100)
    return TransferModel(model, model.classifier.parameters())

def load_efficientnet_b0():
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 100)
    return TransferModel(model, model.classifier[1].parameters())


# ------ Training ------
def train(model, model_name, num_epochs=3, lr=0.001):
    print(f"\nTraining {model_name} ({num_epochs} epochs, lr={lr})")
    print("-" * 55)
    sys.stdout.flush()

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.Adam(trainable_params, lr=lr, weight_decay=1e-4)

    train_loss_history = []
    val_loss_history   = []
    train_acc_history  = []
    val_acc_history    = []

    best_val_acc      = 0.0
    best_model_weights = None

    for epoch in range(num_epochs):
        t_start = time.time()

        # training loop
        model.train()
        running_loss = 0.0
        num_correct  = 0
        num_samples  = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss   = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            predictions   = logits.argmax(dim=1)
            num_correct  += (predictions == labels).sum().item()
            num_samples  += labels.size(0)

        train_loss = running_loss / len(train_loader)
        train_acc  = 100.0 * num_correct / num_samples
        train_loss_history.append(train_loss)
        train_acc_history.append(train_acc)

        # validation loop
        model.eval()
        val_running_loss = 0.0
        val_correct      = 0
        val_total        = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images  = images.to(device)
                labels  = labels.to(device)
                logits  = model(images)
                val_running_loss += criterion(logits, labels).item()
                preds    = logits.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total   += labels.size(0)

        val_loss = val_running_loss / len(val_loader)
        val_acc  = 100.0 * val_correct / val_total
        val_loss_history.append(val_loss)
        val_acc_history.append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc       = val_acc
            best_model_weights = copy.deepcopy(model.state_dict())

        elapsed = time.time() - t_start
        print(f"  Epoch [{epoch+1}/{num_epochs}]  "
              f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.2f}%  "
              f"Val Loss: {val_loss:.4f}  Val Acc: {val_acc:.2f}%  "
              f"({elapsed:.1f}s)")
        sys.stdout.flush()

    if best_model_weights is not None:
        model.load_state_dict(best_model_weights)

    print(f"  Best val accuracy: {best_val_acc:.2f}%")
    sys.stdout.flush()

    history = {
        'train_loss': train_loss_history,
        'val_loss':   val_loss_history,
        'train_acc':  train_acc_history,
        'val_acc':    val_acc_history,
    }
    return model, history


# ------ Evaluation on Test Set ------
def evaluate(model, model_name):
    model.eval()
    all_preds  = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            preds  = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    accuracy = accuracy_score(all_labels, all_preds) * 100
    f1       = f1_score(all_labels, all_preds, average='weighted') * 100

    # one-vs-rest TP/TN/FP/FN summed across all 100 classes
    total_tp = total_tn = total_fp = total_fn = 0
    for cls in range(100):
        total_tp += int(np.sum((all_preds == cls) & (all_labels == cls)))
        total_tn += int(np.sum((all_preds != cls) & (all_labels != cls)))
        total_fp += int(np.sum((all_preds == cls) & (all_labels != cls)))
        total_fn += int(np.sum((all_preds != cls) & (all_labels == cls)))

    print(f"  {model_name}:  Acc={accuracy:.2f}%  F1={f1:.2f}%  "
          f"TP={total_tp}  TN={total_tn}  FP={total_fp}  FN={total_fn}")
    sys.stdout.flush()

    return {
        'model':    model_name,
        'accuracy': accuracy,
        'f1':       f1,
        'tp':       total_tp,
        'tn':       total_tn,
        'fp':       total_fp,
        'fn':       total_fn,
    }


# ------ Save Training Curve Plot ------
def save_training_plot(history, model_name):
    epochs = range(1, len(history['train_loss']) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history['train_loss'], 'b-o', label='Train Loss')
    axes[0].plot(epochs, history['val_loss'],   'r-o', label='Val Loss')
    axes[0].set_title(f'{model_name} - Loss per Epoch')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, history['train_acc'], 'b-o', label='Train Acc')
    axes[1].plot(epochs, history['val_acc'],   'r-o', label='Val Acc')
    axes[1].set_title(f'{model_name} - Accuracy per Epoch')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    filename = model_name.replace(' ', '_').replace('-', '_') + '_curves.png'
    plt.savefig(filename, dpi=100)
    plt.close()
    print(f"  Saved: {filename}")
    sys.stdout.flush()


# ============================
# MAIN EXECUTION
# ============================

results = {}  # training history per model
metrics = []  # test evaluation per model

# --- Custom CNN ---
print("=" * 60)
print("Step 1: Custom CNN (trained from scratch, 5 epochs)")
print("=" * 60)
sys.stdout.flush()

cnn_model = CNN()
w_before = cnn_model.conv1.weight.data.clone().cpu().numpy()

cnn_model, cnn_history = train(cnn_model, "Custom CNN", num_epochs=5)

w_after = cnn_model.conv1.weight.data.clone().cpu().numpy()
results["Custom CNN"] = cnn_history
save_training_plot(cnn_history, "Custom CNN")

# --- ResNet-50 ---
print("=" * 60)
print("Step 2: ResNet-50 (frozen backbone, 3 epochs)")
print("=" * 60)
sys.stdout.flush()

resnet_model = load_resnet50()
resnet_model, resnet_history = train(resnet_model, "ResNet-50", num_epochs=3)
results["ResNet-50"] = resnet_history
save_training_plot(resnet_history, "ResNet-50")

# --- VGG-19 ---
print("=" * 60)
print("Step 3: VGG-19 (frozen backbone, 3 epochs)")
print("=" * 60)
sys.stdout.flush()

vgg_model = load_vgg19()
vgg_model, vgg_history = train(vgg_model, "VGG-19", num_epochs=3)
results["VGG-19"] = vgg_history
save_training_plot(vgg_history, "VGG-19")

# --- DenseNet-121 ---
print("=" * 60)
print("Step 4: DenseNet-121 (frozen backbone, 3 epochs)")
print("=" * 60)
sys.stdout.flush()

densenet_model = load_densenet121()
densenet_model, densenet_history = train(densenet_model, "DenseNet-121", num_epochs=3)
results["DenseNet-121"] = densenet_history
save_training_plot(densenet_history, "DenseNet-121")

# --- EfficientNet-B0 ---
print("=" * 60)
print("Step 5: EfficientNet-B0 (frozen backbone, 3 epochs)")
print("=" * 60)
sys.stdout.flush()

effnet_model = load_efficientnet_b0()
effnet_model, effnet_history = train(effnet_model, "EfficientNet-B0", num_epochs=3)
results["EfficientNet-B0"] = effnet_history
save_training_plot(effnet_history, "EfficientNet-B0")

# --- Evaluate all on test set ---
print("\n" + "=" * 60)
print("Evaluating all models on test set (10,000 images)")
print("=" * 60)
sys.stdout.flush()

metrics.append(evaluate(cnn_model,     "Custom CNN"))
metrics.append(evaluate(resnet_model,  "ResNet-50"))
metrics.append(evaluate(vgg_model,     "VGG-19"))
metrics.append(evaluate(densenet_model,"DenseNet-121"))
metrics.append(evaluate(effnet_model,  "EfficientNet-B0"))

# --- Weight evolution plot ---
fig, axes = plt.subplots(2, 2, figsize=(8, 8))
for i in range(2):
    axes[i][0].imshow(np.mean(w_before[i], axis=0), cmap='viridis')
    axes[i][0].set_title(f'Filter {i+1} - Before Training')
    axes[i][0].axis('off')
    axes[i][1].imshow(np.mean(w_after[i], axis=0), cmap='viridis')
    axes[i][1].set_title(f'Filter {i+1} - After Training')
    axes[i][1].axis('off')
plt.suptitle('Conv1 Weight Evolution - Custom CNN', fontsize=13)
plt.tight_layout()
plt.savefig('weight_evolution.png', dpi=100)
plt.close()
print("Saved: weight_evolution.png")
sys.stdout.flush()

# --- All-models validation comparison ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
for model_name, hist in results.items():
    ep = range(1, len(hist['val_loss']) + 1)
    ax1.plot(ep, hist['val_loss'], '-o', label=model_name, markersize=5)
    ax2.plot(ep, hist['val_acc'],  '-o', label=model_name, markersize=5)

ax1.set_xlabel('Epoch')
ax1.set_ylabel('Validation Loss')
ax1.set_title('Validation Loss - All Models')
ax1.legend()
ax1.grid(True)

ax2.set_xlabel('Epoch')
ax2.set_ylabel('Validation Accuracy (%)')
ax2.set_title('Validation Accuracy - All Models')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('all_models_comparison.png', dpi=100)
plt.close()
print("Saved: all_models_comparison.png")
sys.stdout.flush()

# --- Comparison table image ---
fig, ax = plt.subplots(figsize=(14, 3.5))
ax.axis('off')
col_headers = ['Model', 'Accuracy (%)', 'TP', 'TN', 'FP', 'FN', 'F1 Score (%)']
table_rows = []
for m in metrics:
    row = [m['model'], f"{m['accuracy']:.2f}", str(m['tp']), str(m['tn']),
           str(m['fp']), str(m['fn']), f"{m['f1']:.2f}"]
    table_rows.append(row)

tbl = ax.table(cellText=table_rows, colLabels=col_headers, loc='center', cellLoc='center')
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.scale(1.2, 1.8)
for j in range(len(col_headers)):
    tbl[0, j].set_facecolor('#4472C4')
    tbl[0, j].set_text_props(color='white', fontweight='bold')

plt.title('Model Comparison Table', fontsize=14, pad=20)
plt.tight_layout()
plt.savefig('comparison_table.png', dpi=100, bbox_inches='tight')
plt.close()
print("Saved: comparison_table.png")
sys.stdout.flush()

# --- Final summary ---
print("\n" + "=" * 90)
print("FINAL RESULTS")
print("=" * 90)
print(f"{'Model':<22}{'Accuracy':<12}{'TP':<10}{'TN':<12}{'FP':<10}{'FN':<10}{'F1 Score':<10}")
print("-" * 90)
for m in metrics:
    print(f"{m['model']:<22}{m['accuracy']:<12.2f}{m['tp']:<10}{m['tn']:<12}{m['fp']:<10}{m['fn']:<10}{m['f1']:<10.2f}")
print("=" * 90)
print("\nDone.")
sys.stdout.flush()
