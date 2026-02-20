import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import glob
import random
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score, roc_curve, auc
from scipy.ndimage import gaussian_filter

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = models.resnet50(weights='IMAGENET1K_V1').to(device).eval()
pool = nn.AvgPool2d(3, 1, 1)

features = {}
def get_hook(name):
    def hook(m, i, o): features[name] = o.detach()
    return hook

model.layer2.register_forward_hook(get_hook('layer2'))
model.layer3.register_forward_hook(get_hook('layer3'))

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def extract_features(img_path):
    img = Image.open(img_path).convert('RGB')
    img_t = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad(): _ = model(img_t)
    l2, l3 = pool(features['layer2']), pool(features['layer3'])
    l3 = F.interpolate(l3, size=l2.shape[2:], mode='bilinear', align_corners=False)
    feat = torch.cat([l2, l3], dim=1).squeeze(0).view(1536, -1).t()
    feat = F.normalize(feat, p=2, dim=1)
    return feat.cpu().numpy(), img_t

#TRAINING
train_files = glob.glob("bottle/train/good/*.png")
bank_list = [extract_features(p)[0] for p in train_files]
full_bank = np.vstack(bank_list)

dim_proj = 128
proj_matrix = np.random.normal(size=(1536, dim_proj))
bank_proj = np.dot(full_bank, proj_matrix)

idx = random.sample(range(bank_proj.shape[0]), int(bank_proj.shape[0] * 0.25))
knn = NearestNeighbors(n_neighbors=3, metric='euclidean').fit(bank_proj[idx])

#TEST E VALUTAZIONE
test_paths = glob.glob("bottle/test/**/*.png", recursive=True)

categorie = ['good', 'broken_large', 'broken_small', 'contamination']
esempi_mirati = {cat: None for cat in categorie}
y_true, y_score = [], []

for p in test_paths:
    cat_found = next((c for c in categorie if c in p), None)
    label = 0 if "good" in p else 1
    y_true.append(label)
    
    feat, _ = extract_features(p)
    feat_proj = np.dot(feat, proj_matrix)
    dist, _ = knn.kneighbors(feat_proj)
    
    score = np.max(dist[:, 0])
    y_score.append(score)
    
    if cat_found and esempi_mirati[cat_found] is None:
        esempi_mirati[cat_found] = p

auroc_val = roc_auc_score(y_true, y_score)
print(f"\n>>> RISULTATO AUROC BOTTLE: {auroc_val:.4f} <<<")

#HEATMAP
print("Salvataggio Heatmap")
fig_h, axes = plt.subplots(2, 4, figsize=(20, 10))
lista_esempi = [esempi_mirati[c] for c in categorie if esempi_mirati[c] is not None]

for i, p in enumerate(lista_esempi):
    feat, img_t = extract_features(p)
    feat_proj = np.dot(feat, proj_matrix)
    d, _ = knn.kneighbors(feat_proj)
    
    amap = d[:, 0].reshape(28, 28)
    amap = Image.fromarray(amap).resize((224, 224), Image.BILINEAR)
    amap = gaussian_filter(np.array(amap), sigma=4)
    amap = (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)
    
    img_res = np.clip(img_t.squeeze().permute(1, 2, 0).cpu().numpy() * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406], 0, 1)
    titolo = "Sano (Good)" if "good" in p else f"Difetto: {p.split('/')[-2]}"
    
    axes[0, i].imshow(img_res); axes[0, i].set_title(titolo); axes[0, i].axis('off')
    axes[1, i].imshow(img_res); axes[1, i].imshow(amap, cmap='jet', alpha=0.5); axes[1, i].axis('off')

plt.savefig("report_esempi_vari.png")

#CURVA ROC
fpr, tpr, _ = roc_curve(y_true, y_score)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {auroc_val:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Bottle Dataset')
plt.legend(loc="lower right"); plt.grid(alpha=0.3)
plt.savefig("risultato_auroc.png")
