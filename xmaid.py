# -*- coding: utf-8 -*-
"""XMAID.ipynb

# Explainable Multimodal Misinformation Detection — Fakeddit
### Pipeline: EDA → Cleaning → Split → BERT (text) → CLIP/ResNet50 (image) → Fusion → Classifier → Evaluation → Explainability → Deployment

**Data used:**
- `multimodal_train.tsv`, `multimodal_validate.tsv`, `multimodal_test_public.tsv` — Fakeddit, the primary text+image dataset (this notebook's main pipeline)
- `politifact_real/fake.csv`, `gossipcop_real/fake.csv` (FakeNewsNet) — **text + URL only, no image column** → used later as an optional text-only cross-domain generalization check, not part of the main multimodal pipeline

**Label taxonomy (Fakeddit):**
- `2_way_label`: 1 = real, 0 = fake
- `6_way_label`: 0 = true, 1 = satire/parody, 2 = false connection, 3 = manipulated content, 4 = misleading content, 5 = imposter content

Upload the 7 files to your Colab session (or mount Drive) before running, and set `DATA_DIR` below.
Runtime: GPU recommended (`Runtime → Change runtime type → T4 GPU`).

## 0. Setup
"""

!pip -q install transformers torch torchvision timm gradio lime shap grad-cam scikit-learn pandas matplotlib seaborn tqdm aiohttp nest_asyncio --upgrade

import os, re, json, random, time, io, asyncio
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm.auto import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

DATA_DIR = "/content/drive/MyDrive/Research /Datasets"   # <- change if you mounted Drive, e.g. "/content/drive/MyDrive/misinfo_data"
IMAGE_CACHE_DIR = f"{DATA_DIR}/image_cache"
os.makedirs(IMAGE_CACHE_DIR, exist_ok=True)

TRAIN_TSV = f"{DATA_DIR}/multimodal_train.tsv"
VAL_TSV   = f"{DATA_DIR}/multimodal_validate.tsv"
TEST_TSV  = f"{DATA_DIR}/multimodal_test_public.tsv"

from google.colab import drive
drive.mount('/content/drive')

"""## 1. Exploratory Data Analysis

Fakeddit's full train split is 564K rows. For a 1-week timeline we work with a **stratified subsample** (configurable below) rather than the full set — the EDA below runs on the full official files so your report reflects the true dataset, then subsampling happens explicitly in section 2.

"""

train_full = pd.read_csv(TRAIN_TSV, sep="\t")
val_full   = pd.read_csv(VAL_TSV, sep="\t")
test_full  = pd.read_csv(TEST_TSV, sep="\t")

print("Shapes:", train_full.shape, val_full.shape, test_full.shape)
train_full.head(3)

fig, axes = plt.subplots(1, 3, figsize=(15,4))

train_full["2_way_label"].value_counts().sort_index().plot(kind="bar", ax=axes[0], color=["#d9534f","#5cb85c"])
axes[0].set_xticklabels(["Fake (0)","Real (1)"], rotation=0); axes[0].set_title("2-way label distribution")

six_way_names = {0:"true",1:"satire",2:"false_connection",3:"manipulated",4:"misleading",5:"imposter"}
train_full["6_way_label"].map(six_way_names).value_counts().plot(kind="bar", ax=axes[1], color="#5bc0de")
axes[1].set_title("6-way label distribution"); axes[1].tick_params(axis='x', rotation=45)

train_full["clean_title"].astype(str).str.len().clip(upper=200).hist(bins=40, ax=axes[2])
axes[2].set_title("Title length (chars, clipped at 200)")

plt.tight_layout(); plt.show()

print("\nMissing image_url:", train_full["image_url"].isna().sum(), "/", len(train_full))
print("\nTop domains:\n", train_full["domain"].value_counts().head(10))

"""**Key EDA takeaways to note in your report:**
- Class imbalance exists (real ≈ 61%, fake ≈ 39% in train) — use stratified sampling and report F1/precision/recall, not just accuracy.
- `image_url` points to Reddit/Imgur preview links generated at scrape time — a meaningful fraction will be dead/expired by now, so the download step must tolerate failures gracefully (handled in section 2).
- 6-way label is a strict refinement of 2-way (`6_way_label==0` ⇔ `2_way_label==1`), so both heads can share one dataset without contradiction.

## 2. Cleaning & Preprocessing

Steps:
1. Drop rows with null `image_url` or null/empty `clean_title`.
2. Basic text cleaning (lowercase already applied by Fakeddit's `clean_title`; strip URLs/extra whitespace/non-printable chars).
3. **Stratified subsample** per split (full 564K is unnecessary and slow for a 1-week prototype — subsampling is a documented, defensible choice, not a shortcut you need to hide in your report).
4. **Download & cache images** with retries; drop rows whose image fails to download (dead links, deleted posts) rather than silently corrupting the dataset with blank images.
"""

N_TRAIN, N_VAL, N_TEST = 6000, 1200, 1200   # increase if you have more Colab GPU time budget

def clean_text(t):
    t = str(t)
    t = re.sub(r"http\S+", "", t)
    t = re.sub(r"[^a-zA-Z0-9\s.,!?'\-]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def basic_clean(df):
    df = df.dropna(subset=["image_url", "clean_title"]).copy()
    df = df[df["clean_title"].astype(str).str.strip() != ""]
    df["clean_title"] = df["clean_title"].apply(clean_text)
    df = df.drop_duplicates(subset=["clean_title", "image_url"])
    return df

def stratified_subsample(df, n, label_col="2_way_label"):
    # Ensure the label column exists in the input DataFrame
    if label_col not in df.columns:
        raise KeyError(f"The specified label column '{label_col}' is missing from the input DataFrame for stratified_subsample.")

    num_unique_labels = df[label_col].nunique()

    # Handle cases where there are no unique labels (e.g., empty df or all NaN labels)
    if num_unique_labels == 0:
        return pd.DataFrame(columns=df.columns) # Return an empty DataFrame with original columns

    n_per_class = n // num_unique_labels

    # Ensure at least one sample per class if n_per_class becomes 0 for small n
    if n_per_class == 0 and n > 0:
        n_per_class = 1

    sampled_dfs = []
    for label_value in df[label_col].unique():
        group_df = df[df[label_col] == label_value]
        if not group_df.empty:
            sampled_group = group_df.sample(min(len(group_df), n_per_class), random_state=SEED)
            sampled_dfs.append(sampled_group)

    if not sampled_dfs:
        # If all groups ended up empty or no groups were found, return an empty DataFrame with original columns
        sampled_df = pd.DataFrame(columns=df.columns)
    else:
        sampled_df = pd.concat(sampled_dfs, ignore_index=True)
        # Shuffle the combined DataFrame
        sampled_df = sampled_df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    # Final check to ensure the label column was not lost during operations
    if label_col not in sampled_df.columns:
        raise RuntimeError(f"Internal error: '{label_col}' column lost during stratified subsampling.")

    return sampled_df

train_df = stratified_subsample(basic_clean(train_full), N_TRAIN)
val_df   = stratified_subsample(basic_clean(val_full),   N_VAL)
test_df  = stratified_subsample(basic_clean(test_full),  N_TEST)

print("After cleaning + subsampling:", train_df.shape, val_df.shape, test_df.shape)
print(train_df["2_way_label"].value_counts())

import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

def image_path_for(row_id):
    return f"{IMAGE_CACHE_DIR}/{row_id}.jpg"

def download_one(row):
    row_id, url = row["id"], row["image_url"]
    path = image_path_for(row_id)
    if os.path.exists(path):
        return row_id, True
    try:
        resp = requests.get(url, timeout=6, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code == 200 and len(resp.content) > 500:
            img = Image.open(io.BytesIO(resp.content)).convert("RGB")
            img.save(path, "JPEG", quality=90)
            return row_id, True
    except Exception:
        pass
    return row_id, False

def download_images(df, max_workers=32, desc="downloading"):
    results = {}
    rows = df[["id","image_url"]].to_dict("records")
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(download_one, r) for r in rows]
        for f in tqdm(as_completed(futures), total=len(futures), desc=desc):
            row_id, ok = f.result()
            results[row_id] = ok
    return results

train_status = download_images(train_df, desc="train images")
val_status   = download_images(val_df,   desc="val images")
test_status  = download_images(test_df,  desc="test images")

def keep_downloaded(df, status):
    df = df.copy()
    df["image_path"] = df["id"].map(lambda i: image_path_for(i))
    df["image_ok"] = df["id"].map(status)
    kept = df[df["image_ok"]].reset_index(drop=True)
    print(f"Kept {len(kept)}/{len(df)} rows with successfully downloaded images "
          f"({len(df)-len(kept)} dead/expired links dropped)")
    return kept

train_df = keep_downloaded(train_df, train_status)
val_df   = keep_downloaded(val_df, val_status)
test_df  = keep_downloaded(test_df, test_status)

"""## 3. Train / Validation / Test Split

Fakeddit already ships with official train/validation/test_public splits (used above) — we keep them as-is rather than re-splitting, since preserving the original split is standard practice for reproducibility and lets your results be compared against published Fakeddit baselines.

"""

LABEL_COL = "2_way_label"   # switch to "6_way_label" for the fine-grained classifier variant
NUM_CLASSES = train_df[LABEL_COL].nunique()

print(f"Final split sizes  -> train: {len(train_df)}  val: {len(val_df)}  test: {len(test_df)}")
print(f"Classifying on: {LABEL_COL}  ({NUM_CLASSES} classes)")

class FakedditDataset(Dataset):
    def __init__(self, df, label_col=LABEL_COL):
        self.df = df.reset_index(drop=True)
        self.label_col = label_col

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        return {"text": row["clean_title"], "image": image, "label": int(row[self.label_col])}

"""## 4. Text Model (BERT)

`bert-base-uncased`, mostly frozen with the last 2 encoder layers unfrozen — fast to adapt on Colab, keeps the whole model within a 1-week compute budget.

"""

from transformers import BertTokenizer, BertModel

BERT_NAME = "bert-base-uncased"
bert_tokenizer = BertTokenizer.from_pretrained(BERT_NAME)

class TextEncoder(nn.Module):
    def __init__(self, out_dim=256, unfreeze_last_n=2):
        super().__init__()
        self.bert = BertModel.from_pretrained(BERT_NAME)
        for p in self.bert.parameters():
            p.requires_grad = False
        for layer in self.bert.encoder.layer[-unfreeze_last_n:]:
            for p in layer.parameters():
                p.requires_grad = True
        self.proj = nn.Linear(self.bert.config.hidden_size, out_dim)

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]        # [CLS] token
        return F.relu(self.proj(cls)), out.attentions

"""## 5. Image Model (CLIP vision tower, with a ResNet50 switch)

Default: CLIP's ViT-B/32 vision tower (`openai/clip-vit-base-patch32`) — strong pretrained visual features, and it doubles as the encoder we use later for the cross-modal consistency explanation. Set `IMAGE_BACKBONE = "resnet50"` to switch to a CNN backbone instead (useful if you want classic Grad-CAM without the ViT reshape complexity, or want to compare backbones in your report).

"""

IMAGE_BACKBONE = "clip"   # "clip" or "resnet50"

from transformers import CLIPVisionModel, CLIPImageProcessor
import torchvision.models as tvm
import torchvision.transforms as T

if IMAGE_BACKBONE == "clip":
    CLIP_NAME = "openai/clip-vit-base-patch32"
    clip_image_processor = CLIPImageProcessor.from_pretrained(CLIP_NAME)

    class ImageEncoder(nn.Module):
        def __init__(self, out_dim=256, unfreeze_last_n=2):
            super().__init__()
            self.vision = CLIPVisionModel.from_pretrained(CLIP_NAME)
            for p in self.vision.parameters():
                p.requires_grad = False
            # Corrected: Access encoder directly from self.vision
            for layer in self.vision.encoder.layers[-unfreeze_last_n:]:
                for p in layer.parameters():
                    p.requires_grad = True
            self.proj = nn.Linear(self.vision.config.hidden_size, out_dim)

        def forward(self, pixel_values, output_attentions=False):
            out = self.vision(pixel_values=pixel_values, output_attentions=output_attentions)
            pooled = out.pooler_output
            return F.relu(self.proj(pooled)), out.attentions

    def image_transform(images):
        return clip_image_processor(images=images, return_tensors="pt")["pixel_values"]

else:  # resnet50
    resnet_tf = T.Compose([
        T.Resize((224,224)), T.ToTensor(),
        T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

    class ImageEncoder(nn.Module):
        def __init__(self, out_dim=256, unfreeze_last_n_blocks=1):
            super().__init__()
            base = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
            self.backbone = nn.Sequential(*list(base.children())[:-1])  # drop fc
            for p in self.backbone.parameters():
                p.requires_grad = False
            for p in list(self.backbone.children())[-unfreeze_last_n_blocks:].parameters():
                p.requires_grad = True
            self.proj = nn.Linear(2048, out_dim)

        def forward(self, pixel_values, output_attentions=False):
            feat = self.backbone(pixel_values).flatten(1)
            return F.relu(self.proj(feat)), None

    def image_transform(images):
        return torch.stack([resnet_tf(im) for im in images])

print("Image backbone:", IMAGE_BACKBONE)

"""## 6. Feature Fusion + 7. Classifier

Text and image embeddings (256-d each) go through a cross-attention fusion block, concatenated with the raw embeddings, then an MLP classifier. This keeps the "which modality contributed what" question answerable later for explainability.

"""

class FusionClassifier(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, embed_dim=256):
        super().__init__()
        self.text_encoder = TextEncoder(out_dim=embed_dim)
        self.image_encoder = ImageEncoder(out_dim=embed_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=8, batch_first=True)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(embed_dim*3, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 64), nn.ReLU(),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, input_ids, attention_mask, pixel_values, output_attentions=False):
        text_emb, text_attn = self.text_encoder(input_ids, attention_mask)
        image_emb, image_attn = self.image_encoder(pixel_values, output_attentions=output_attentions)

        fused, _ = self.cross_attn(query=text_emb.unsqueeze(1), key=image_emb.unsqueeze(1), value=image_emb.unsqueeze(1))
        fused = fused.squeeze(1)

        combined = torch.cat([text_emb, image_emb, fused], dim=-1)
        h = self.fusion_mlp(combined)
        logits = self.classifier(h)
        return {"logits": logits, "text_emb": text_emb, "image_emb": image_emb, "image_attn": image_attn}

def collate_fn(batch):
    texts = [b["text"] for b in batch]
    images = [b["image"] for b in batch]
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    text_inputs = bert_tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=64)
    pixel_values = image_transform(images)
    return {"input_ids": text_inputs["input_ids"], "attention_mask": text_inputs["attention_mask"],
            "pixel_values": pixel_values, "labels": labels}

train_loader = DataLoader(FakedditDataset(train_df), batch_size=16, shuffle=True, collate_fn=collate_fn)
val_loader   = DataLoader(FakedditDataset(val_df),   batch_size=16, shuffle=False, collate_fn=collate_fn)
test_loader  = DataLoader(FakedditDataset(test_df),  batch_size=16, shuffle=False, collate_fn=collate_fn)

model = FusionClassifier().to(device)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Trainable params: {trainable:,} / {total:,}")

from torch.optim import AdamW

optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-5)
criterion = nn.CrossEntropyLoss()
EPOCHS = 5

def move_batch(b): return {k: v.to(device) for k, v in b.items()}

def run_epoch(loader, train=True):
    model.train() if train else model.eval()
    total_loss, correct, n = 0, 0, 0
    all_preds, all_labels = [], []
    with torch.set_grad_enabled(train):
        for batch in loader:
            batch = move_batch(batch)
            labels = batch.pop("labels")
            out = model(**batch)
            loss = criterion(out["logits"], labels)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item() * len(labels)
            preds = out["logits"].argmax(-1)
            correct += (preds == labels).sum().item()
            n += len(labels)
            all_preds.extend(preds.cpu().tolist()); all_labels.extend(labels.cpu().tolist())
    return total_loss/n, correct/n, all_preds, all_labels

os.makedirs(f"{DATA_DIR}/checkpoints", exist_ok=True)
best_val_acc = 0
for epoch in range(EPOCHS):
    tr_loss, tr_acc, _, _ = run_epoch(train_loader, train=True)
    val_loss, val_acc, _, _ = run_epoch(val_loader, train=False)
    print(f"Epoch {epoch+1}/{EPOCHS} | train loss {tr_loss:.4f} acc {tr_acc:.3f} | val loss {val_loss:.4f} acc {val_acc:.3f}")
    if val_acc >= best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), f"{DATA_DIR}/checkpoints/best_model.pt")
print("Best val acc:", best_val_acc)

"""## 8. Evaluation"""

from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

model.load_state_dict(torch.load(f"{DATA_DIR}/checkpoints/best_model.pt", map_location=device))
test_loss, test_acc, test_preds, test_labels = run_epoch(test_loader, train=False)

print(f"Test accuracy: {test_acc:.3f}\n")
target_names = ["fake","real"] if NUM_CLASSES==2 else [str(i) for i in range(NUM_CLASSES)]
print(classification_report(test_labels, test_preds, target_names=target_names))

cm = confusion_matrix(test_labels, test_preds)
plt.figure(figsize=(4,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names,yticklabels=target_names)
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Confusion matrix (test)")
plt.show()

"""## 9. Explainability

- **Grad-CAM** on the image encoder (works for both CLIP-ViT via attention-based reshape and ResNet50 via standard conv Grad-CAM)
- **LIME** on the text branch
- **Cross-modal consistency score** — a separate lightweight CLIP text+image similarity, used purely as a diagnostic (not part of the trained classifier), to flag likely image/caption mismatches

"""

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
import cv2

def predict_single(text, image_path):
    image = Image.open(image_path).convert("RGB")
    text_inputs = bert_tokenizer([text], return_tensors="pt", padding=True, truncation=True, max_length=64)
    pixel_values = image_transform([image])
    batch = {"input_ids": text_inputs["input_ids"].to(device),
              "attention_mask": text_inputs["attention_mask"].to(device),
              "pixel_values": pixel_values.to(device)}
    with torch.no_grad():
        out = model(**batch)
    probs = F.softmax(out["logits"], dim=-1)[0]
    pred = probs.argmax().item()
    label_name = target_names[pred]
    return {"prediction": label_name, "confidence": probs[pred].item(), "image": image}

def reshape_transform_vit(tensor, height=7, width=7):
    # CLIP ViT-B/32 with 224px input -> 7x7=49 patch tokens + 1 CLS token
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    result = result.transpose(2, 3).transpose(1, 2)
    return result

def image_gradcam(text, image_path):
    result = predict_single(text, image_path)
    text_inputs = bert_tokenizer([text], return_tensors="pt", padding=True, truncation=True, max_length=64)
    pixel_values = image_transform([result["image"]])
    input_batch = {"input_ids": text_inputs["input_ids"].to(device),
                    "attention_mask": text_inputs["attention_mask"].to(device),
                    "pixel_values": pixel_values.to(device)}

    class WrappedForCAM(nn.Module):
        # Grad-CAM needs a model(pixel_values)->logits signature; wrap fixed text in a closure
        def __init__(self, model, fixed_text_inputs):
            super().__init__()
            self.model = model
            self.fixed = fixed_text_inputs
        def forward(self, pixel_values):
            out = self.model(input_ids=self.fixed["input_ids"], attention_mask=self.fixed["attention_mask"],
                              pixel_values=pixel_values)
            return out["logits"]

    wrapped = WrappedForCAM(model, input_batch).to(device)

    if IMAGE_BACKBONE == "clip":
        target_layer = model.image_encoder.vision.vision_model.encoder.layers[-1].layer_norm1
        cam = GradCAM(model=wrapped, target_layers=[target_layer], reshape_transform=reshape_transform_vit)
    else:
        target_layer = model.image_encoder.backbone[-2][-1]  # last resnet block
        cam = GradCAM(model=wrapped, target_layers=[target_layer])

    grayscale_cam = cam(input_tensor=input_batch["pixel_values"])[0]
    img_np = np.array(result["image"].resize((224,224))) / 255.0
    overlay = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)

    fig, ax = plt.subplots(1,2, figsize=(8,4))
    ax[0].imshow(img_np); ax[0].set_title("Original"); ax[0].axis("off")
    ax[1].imshow(overlay); ax[1].set_title(f"Grad-CAM ({result['prediction']}, {result['confidence']:.1%})"); ax[1].axis("off")
    plt.show()
    return result

from lime.lime_text import LimeTextExplainer
explainer = LimeTextExplainer(class_names=target_names)

def text_predict_proba(texts, fixed_image_path):
    image = Image.open(fixed_image_path).convert("RGB")
    pixel_values = image_transform([image]*len(texts)).to(device)
    text_inputs = bert_tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=64)
    with torch.no_grad():
        out = model(input_ids=text_inputs["input_ids"].to(device),
                     attention_mask=text_inputs["attention_mask"].to(device),
                     pixel_values=pixel_values)
    return F.softmax(out["logits"], dim=-1).cpu().numpy()

def text_explanation(text, image_path, num_features=8, num_samples=200):
    explanation = explainer.explain_instance(text, lambda ts: text_predict_proba(ts, image_path),
                                              num_features=num_features, num_samples=num_samples)
    print("Words driving the prediction:")
    for word, weight in explanation.as_list():
        print(f"  {word:>20s} : {weight:+.3f}")
    return explanation

# Lightweight, separate CLIP text+image model used ONLY for the cross-modal consistency diagnostic
from transformers import CLIPModel, CLIPProcessor
_consistency_clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
_consistency_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

@torch.no_grad()
def cross_modal_consistency(text, image_path):
    image = Image.open(image_path).convert("RGB")
    inputs = _consistency_proc(text=[text], images=image, return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    out = _consistency_clip(**inputs)
    t = F.normalize(out.text_embeds, dim=-1); i = F.normalize(out.image_embeds, dim=-1)
    return (t * i).sum().item()

def explain(text, image_path):
    print("="*70)
    print("TEXT:", text)
    result = image_gradcam(text, image_path)
    sim = cross_modal_consistency(text, image_path)
    print(f"Cross-modal agreement score: {sim:.3f} "
          f"({'consistent' if sim>0.25 else 'LOW -- possible image/caption mismatch'})")
    text_explanation(text, image_path)
    print("="*70)
    return result

# Example (uncomment once trained):
# explain(test_df.iloc[0]['clean_title'], test_df.iloc[0]['image_path'])

"""## 9b. (Optional) Cross-domain generalization check — FakeNewsNet

FakeNewsNet has no images, so we can't run the full fusion model on it. What we *can* do meaningfully: test whether the **text branch alone** generalizes to a different misinformation domain (political news headlines vs. Reddit posts). This is genuinely useful evidence for your report's "limitations & generalization" section — a model that only works on Reddit-style captions is a much weaker claim than one that also transfers, even partially, to news headlines.

"""

politifact_real = pd.read_csv(f"{DATA_DIR}/politifact_real.csv")
politifact_fake = pd.read_csv(f"{DATA_DIR}/politifact_fake.csv")
gossipcop_real  = pd.read_csv(f"{DATA_DIR}/gossipcop_real.csv")
gossipcop_fake  = pd.read_csv(f"{DATA_DIR}/gossipcop_fake.csv")

def tag(df, label): df = df.copy(); df["label"] = label; return df
fnn_df = pd.concat([
    tag(politifact_real, 1), tag(politifact_fake, 0),
    tag(gossipcop_real, 1),  tag(gossipcop_fake, 0),
], ignore_index=True).dropna(subset=["title"])
fnn_df["title"] = fnn_df["title"].apply(clean_text)
fnn_sample = fnn_df.sample(min(1000, len(fnn_df)), random_state=SEED)

@torch.no_grad()
def text_only_predict(texts, batch_size=32):
    preds = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i+batch_size]
        text_inputs = bert_tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=64)
        text_emb, _ = model.text_encoder(text_inputs["input_ids"].to(device), text_inputs["attention_mask"].to(device))
        # use text embedding alone through the classifier's text-only path approximation:
        # zero out image contribution by feeding a neutral gray image embedding
        blank = torch.zeros_like(text_emb)
        fused, _ = model.cross_attn(query=text_emb.unsqueeze(1), key=blank.unsqueeze(1), value=blank.unsqueeze(1))
        combined = torch.cat([text_emb, blank, fused.squeeze(1)], dim=-1)
        logits = model.classifier(model.fusion_mlp(combined))
        preds.extend(logits.argmax(-1).cpu().tolist())
    return preds

fnn_preds = text_only_predict(fnn_sample["title"].tolist())
print(classification_report(fnn_sample["label"].tolist(), fnn_preds, target_names=["fake","real"]))
print("\nNote: this is a text-only, zero-image-signal approximation -- expect a real accuracy drop vs. Fakeddit.")
print("Report this drop explicitly; it is expected and honest evidence of the domain gap, not a bug.")

"""## 10. Deployment (Gradio)

"""

import gradio as gr

FEEDBACK_LOG = f"{DATA_DIR}/feedback_log.csv"
if not os.path.exists(FEEDBACK_LOG):
    pd.DataFrame(columns=["text","image_path","predicted","confidence","true_label"]).to_csv(FEEDBACK_LOG, index=False)

def log_feedback(text, image_path, predicted, confidence, true_label=None):
    row = {"text": text, "image_path": image_path, "predicted": predicted, "confidence": confidence, "true_label": true_label}
    log = pd.read_csv(FEEDBACK_LOG)
    log = pd.concat([log, pd.DataFrame([row])], ignore_index=True)
    log.to_csv(FEEDBACK_LOG, index=False)

def incremental_finetune(min_new_samples=20, epochs=1):
    log = pd.read_csv(FEEDBACK_LOG).dropna(subset=["true_label"])
    if len(log) < min_new_samples:
        print(f"Only {len(log)} labeled feedback rows -- waiting for {min_new_samples} before retraining.")
        return
    extra = log.rename(columns={"true_label": LABEL_COL})[["text","image_path",LABEL_COL]].rename(columns={"text":"clean_title"})
    combo_df = pd.concat([train_df, extra], ignore_index=True)
    combo_loader = DataLoader(FakedditDataset(combo_df), batch_size=16, shuffle=True, collate_fn=collate_fn)
    for e in range(epochs):
        loss, acc, _, _ = run_epoch(combo_loader, train=True)
        print(f"Incremental fine-tune epoch {e+1}: loss {loss:.4f} acc {acc:.3f}")
    torch.save(model.state_dict(), f"{DATA_DIR}/checkpoints/best_model.pt")
    print("Model updated with feedback and re-saved.")

def gradio_predict(text, image):
    tmp_path = f"{DATA_DIR}/_tmp_upload.jpg"
    image.save(tmp_path)
    result = predict_single(text, tmp_path)
    sim = cross_modal_consistency(text, tmp_path)
    verdict = f"### {result['prediction'].upper()}  ({result['confidence']:.1%} confidence)"
    consistency = (f"Image-text agreement: **{sim:.3f}** -- "
                   f"{'consistent pairing' if sim>0.25 else 'LOW agreement, possible mismatched image/caption'}")
    exp = explainer.explain_instance(text, lambda ts: text_predict_proba(ts, tmp_path), num_features=8, num_samples=150)
    word_table = "\n".join(f"- **{w}**: {wt:+.3f}" for w, wt in exp.as_list())
    log_feedback(text, tmp_path, result["prediction"], result["confidence"])
    return verdict, consistency, word_table

demo = gr.Interface(
    fn=gradio_predict,
    inputs=[gr.Textbox(label="Post text / caption"), gr.Image(type="pil", label="Post image")],
    outputs=[gr.Markdown(label="Verdict"), gr.Markdown(label="Cross-modal consistency"), gr.Markdown(label="Influential words (LIME)")],
    title="Explainable Multimodal Misinformation Detector (Fakeddit-trained)",
    description="Upload a social media post's image + text to get a Real/Fake verdict with a full explanation.",
)

demo.launch(share=True, debug=False)

"""## Report checklist

1. **EDA** — class balance, label taxonomy, dead-link rate you observed after downloading (report the actual %, it's a real and interesting number)
2. **Preprocessing** — cleaning steps, subsample size and why (compute budget), official split retained
3. **Architecture** — BERT + CLIP-vision/ResNet50 + cross-attention fusion diagram
4. **Results** — accuracy/F1/confusion matrix on the official `test_public` split
5. **Explainability** — Grad-CAM + LIME examples, both correct and incorrect predictions, plus the cross-modal consistency score's role in catching "false connection" cases specifically
6. **Generalization** — the FakeNewsNet text-only transfer result, reported honestly including the expected accuracy drop
7. **Adaptability** — feedback-loop + incremental fine-tuning design
8. **Deployment** — Gradio demo
9. **Limitations** — image link rot as a structural dataset issue, single-language (English) scope, subsample size vs. full 564K train set

---
# Extension: Integrating FakeNewsNet as a Domain-Credibility Feature

**Nothing above this line is modified.** Everything below is additive: a new small feature branch bolted onto the already-trained `model` from section 6/7, reusing its weights as a frozen backbone. Run this after the main pipeline (sections 0-10) has already executed at least once, since it reuses `model`, `train_df`, `val_df`, `test_df`, `bert_tokenizer`, `image_transform`, `LABEL_COL`, `NUM_CLASSES`, `target_names`, `DATA_DIR` from memory.

**Why domain credibility, not raw FakeNewsNet rows:** FakeNewsNet has no images, so it can't be merged row-wise into a text+image training set without breaking the multimodal design. What it *does* have is a strong, reusable signal: which publisher domains have historically run real vs. fake stories. Fakeddit posts already carry a `domain` column (`reuters.com`, `theonion.com`, `i.imgur.com`, ...), so a credibility score learned from FakeNewsNet's ~450K labeled (domain → real/fake) pairs can be looked up for Fakeddit posts too — a genuine cross-dataset feature, not a data leak, since it's a property of the publisher, not the specific story.

## 11.1 Build the domain-credibility table from FakeNewsNet
"""

from urllib.parse import urlparse

def extract_domain(url):
    url = str(url)
    if not url.startswith("http"):
        url = "http://" + url
    try:
        netloc = urlparse(url).netloc.lower()
        return netloc[4:] if netloc.startswith("www.") else netloc
    except Exception:
        return None

politifact_real = pd.read_csv(f"{DATA_DIR}/politifact_real.csv")
politifact_fake = pd.read_csv(f"{DATA_DIR}/politifact_fake.csv")
gossipcop_real  = pd.read_csv(f"{DATA_DIR}/gossipcop_real.csv")
gossipcop_fake  = pd.read_csv(f"{DATA_DIR}/gossipcop_fake.csv")

def tag(df, label):
    df = df.copy()
    df["label"] = label
    df["domain"] = df["news_url"].apply(extract_domain)
    return df

fnn_all = pd.concat([
    tag(politifact_real, 1), tag(politifact_fake, 0),
    tag(gossipcop_real, 1),  tag(gossipcop_fake, 0),
], ignore_index=True).dropna(subset=["domain"])

domain_counts = fnn_all.groupby("domain")["label"].agg(["mean", "count"]).rename(columns={"mean": "real_rate", "count": "n"})

# credibility score in [-1, 1]: -1 = domain only ever published fake stories, +1 = only real
domain_counts["credibility"] = domain_counts["real_rate"] * 2 - 1

# keep only domains with a minimum sample count so the score isn't noisy from a single article
MIN_DOMAIN_SAMPLES = 3
domain_credibility = domain_counts[domain_counts["n"] >= MIN_DOMAIN_SAMPLES]["credibility"].to_dict()

print(f"Domain credibility table built from {len(fnn_all)} FakeNewsNet rows -> {len(domain_credibility)} reliable domains "
      f"(min {MIN_DOMAIN_SAMPLES} samples each)")

# sanity check: any overlap with domains actually seen in Fakeddit?
fakeddit_domains = set(train_df["domain"].unique()) | set(val_df["domain"].unique()) | set(test_df["domain"].unique())
overlap = fakeddit_domains & set(domain_credibility.keys())
print(f"Domains shared between Fakeddit and FakeNewsNet: {len(overlap)}")
print(sorted(overlap)[:15])

"""## 11.2 Turn domain-credibility + Fakeddit's own engagement columns into a metadata feature vector

Two feature sources, both additive and free (already sitting unused in the data you have):
1. **`domain_credibility`** — looked up per row from the table above; `0.0` + an explicit "unknown" flag when the domain has no reliable FakeNewsNet history (most Fakeddit domains, e.g. `i.redd.it`, won't match — that's expected and fine, the flag tells the model to ignore the score for those rows).
2. **Fakeddit's own `score`, `num_comments`, `upvote_ratio`** — engagement signals that were already in every split's dataframe but weren't used by the classifier. Free enhancement, no new dataset needed.

"""

import numpy as np

def build_meta_features(df, stats=None):
    df = df.copy()
    df["domain_credibility"] = df["domain"].map(domain_credibility).fillna(0.0)
    df["domain_known"] = df["domain"].isin(domain_credibility).astype(float)
    df["log_score"] = np.log1p(df["score"].clip(lower=0))
    df["log_comments"] = np.log1p(df["num_comments"].clip(lower=0))
    df["upvote_ratio_filled"] = df["upvote_ratio"].fillna(df["upvote_ratio"].median())

    cols = ["domain_credibility", "domain_known", "log_score", "log_comments", "upvote_ratio_filled"]

    if stats is None:
        # compute standardization stats on train only, reuse on val/test (no leakage)
        stats = {c: (df[c].mean(), df[c].std() + 1e-6) for c in cols}

    for c in cols:
        mean, std = stats[c]
        df[c + "_z"] = (df[c] - mean) / std

    meta_cols = [c + "_z" for c in cols]
    return df, meta_cols, stats

train_df, META_COLS, META_STATS = build_meta_features(train_df)
val_df, _, _   = build_meta_features(val_df, stats=META_STATS)
test_df, _, _  = build_meta_features(test_df, stats=META_STATS)

META_DIM = len(META_COLS)
print("Metadata feature columns:", META_COLS)
train_df[META_COLS].describe()

"""## 11.3 Metadata-augmented model (composes the existing trained `model`, doesn't modify it)

`model` from section 6/7 is reused as a **frozen backbone** — its weights and checkpoint file are untouched. Only a small new branch (`meta_mlp`) and a new classifier head are trained on top.

"""

class FakedditDatasetWithMeta(FakedditDataset):
    def __init__(self, df, meta_cols, label_col=LABEL_COL):
        super().__init__(df, label_col=label_col)
        self.meta_cols = meta_cols

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        row = self.df.iloc[idx]
        item["meta"] = row[self.meta_cols].values.astype("float32")
        return item

def collate_fn_meta(batch):
    base = collate_fn(batch)  # reuse the existing collate exactly as-is
    base["meta_features"] = torch.tensor(np.stack([b["meta"] for b in batch]), dtype=torch.float32)
    return base

train_loader_meta = DataLoader(FakedditDatasetWithMeta(train_df, META_COLS), batch_size=16, shuffle=True, collate_fn=collate_fn_meta)
val_loader_meta   = DataLoader(FakedditDatasetWithMeta(val_df, META_COLS),   batch_size=16, shuffle=False, collate_fn=collate_fn_meta)
test_loader_meta  = DataLoader(FakedditDatasetWithMeta(test_df, META_COLS),  batch_size=16, shuffle=False, collate_fn=collate_fn_meta)

class MetadataAugmentedClassifier(nn.Module):
    """Wraps the already-trained FusionClassifier (`model`) as a frozen backbone and adds
    a small trainable branch for domain-credibility + engagement features. The base model's
    class, weights, and checkpoint file are never modified."""
    def __init__(self, base_model, meta_dim=META_DIM, num_classes=NUM_CLASSES, fusion_hidden=64):
        super().__init__()
        self.base = base_model
        for p in self.base.parameters():
            p.requires_grad = False

        self.meta_mlp = nn.Sequential(
            nn.Linear(meta_dim, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
        )
        self.classifier2 = nn.Linear(fusion_hidden + 32, num_classes)

    def forward(self, input_ids, attention_mask, pixel_values, meta_features):
        text_emb, _ = self.base.text_encoder(input_ids, attention_mask)
        image_emb, _ = self.base.image_encoder(pixel_values)
        fused, _ = self.base.cross_attn(query=text_emb.unsqueeze(1), key=image_emb.unsqueeze(1), value=image_emb.unsqueeze(1))
        combined = torch.cat([text_emb, image_emb, fused.squeeze(1)], dim=-1)
        h = self.base.fusion_mlp(combined)          # reuse the trained fusion representation as-is
        meta_h = self.meta_mlp(meta_features)         # new: domain credibility + engagement
        logits = self.classifier2(torch.cat([h, meta_h], dim=-1))
        return {"logits": logits}

meta_model = MetadataAugmentedClassifier(model).to(device)
trainable = sum(p.numel() for p in meta_model.parameters() if p.requires_grad)
print(f"New trainable params (metadata branch only): {trainable:,}")

"""## 11.4 Train only the new branch (few epochs — the backbone is already trained and frozen)"""

meta_optimizer = AdamW([p for p in meta_model.parameters() if p.requires_grad], lr=1e-3)
META_EPOCHS = 4

def run_epoch_meta(loader, train=True):
    meta_model.train() if train else meta_model.eval()
    total_loss, correct, n = 0, 0, 0
    with torch.set_grad_enabled(train):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            out = meta_model(**batch)
            loss = criterion(out["logits"], labels)
            if train:
                meta_optimizer.zero_grad(); loss.backward(); meta_optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += (out["logits"].argmax(-1) == labels).sum().item()
            n += len(labels)
    return total_loss / n, correct / n

best_meta_val_acc = 0
for epoch in range(META_EPOCHS):
    tr_loss, tr_acc = run_epoch_meta(train_loader_meta, train=True)
    val_loss, val_acc = run_epoch_meta(val_loader_meta, train=False)
    print(f"[meta] Epoch {epoch+1}/{META_EPOCHS} | train loss {tr_loss:.4f} acc {tr_acc:.3f} | val loss {val_loss:.4f} acc {val_acc:.3f}")
    if val_acc >= best_meta_val_acc:
        best_meta_val_acc = val_acc
        torch.save(meta_model.state_dict(), f"{DATA_DIR}/checkpoints/best_meta_model.pt")  # separate checkpoint file
print("Best metadata-augmented val acc:", best_meta_val_acc)

"""## 11.5 Compare against the original model (side by side, same test set)"""

meta_model.load_state_dict(torch.load(f"{DATA_DIR}/checkpoints/best_meta_model.pt", map_location=device))

def eval_meta(loader):
    _, acc, all_preds, all_labels = None, None, [], []
    meta_model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            out = meta_model(**batch)
            all_preds.extend(out["logits"].argmax(-1).cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
    return all_preds, all_labels

meta_preds, meta_labels = eval_meta(test_loader_meta)

print("BASELINE (no metadata):")
print(classification_report(test_labels, test_preds, target_names=target_names))
print("\nWITH domain-credibility + engagement metadata:")
print(classification_report(meta_labels, meta_preds, target_names=target_names))

print("\nNote: the gain (if any) will concentrate on rows whose domain matched the FakeNewsNet "
      "credibility table -- check accuracy specifically on `test_df[test_df.domain_known_z != test_df.domain_known_z.min()]` "
      "for the subset where the feature actually had signal, since most Fakeddit domains (i.redd.it, imgur.com) "
      "won't have a FakeNewsNet match and the feature is a no-op for them by design.")

"""## 11.6 Explainability update: surface domain credibility as an explanation factor

Additive helper — the original `explain()` from section 9 is untouched; this is a new function that adds one more explanation line when relevant.

"""

def explain_with_domain(text, image_path, domain=None):
    result = explain(text, image_path)  # reuses the original, unmodified explanation
    if domain is not None:
        if domain in domain_credibility:
            score = domain_credibility[domain]
            verdict = "leans REAL" if score > 0.2 else ("leans FAKE" if score < -0.2 else "mixed track record")
            print(f"Publisher domain '{domain}': historical credibility score {score:+.2f} ({verdict}, "
                  f"based on FakeNewsNet's labeled articles from this domain)")
        else:
            print(f"Publisher domain '{domain}': no reliable history in FakeNewsNet -- credibility feature not used for this row")
    return result

# Example (uncomment once section 11.3-11.4 have run):
# row = test_df.iloc[0]
# explain_with_domain(row['clean_title'], row['image_path'], domain=row['domain'])

"""## 11.7 Deployment update: second Gradio app with the metadata-augmented model

A separate demo, so your original section 10 app still works exactly as before if you want to demo the baseline.

"""

def gradio_predict_meta(text, image, domain_hint=""):
    tmp_path = f"{DATA_DIR}/_tmp_upload_meta.jpg"
    image.save(tmp_path)

    text_inputs = bert_tokenizer([text], return_tensors="pt", padding=True, truncation=True, max_length=64)
    pixel_values = image_transform([image])

    domain_hint = extract_domain(domain_hint) if domain_hint else None
    cred = domain_credibility.get(domain_hint, 0.0)
    known = 1.0 if domain_hint in domain_credibility else 0.0
    # standardize using the same train-set stats as section 11.2 (log_score/log_comments/upvote_ratio
    # are unknown for a fresh upload, so we impute with train-set means -> z-score of 0)
    cred_z = (cred - META_STATS["domain_credibility"][0]) / META_STATS["domain_credibility"][1]
    known_z = (known - META_STATS["domain_known"][0]) / META_STATS["domain_known"][1]
    meta_vec = torch.tensor([[cred_z, known_z, 0.0, 0.0, 0.0]], dtype=torch.float32)

    batch = {"input_ids": text_inputs["input_ids"].to(device),
              "attention_mask": text_inputs["attention_mask"].to(device),
              "pixel_values": pixel_values.to(device),
              "meta_features": meta_vec.to(device)}
    with torch.no_grad():
        out = meta_model(**batch)
    probs = F.softmax(out["logits"], dim=-1)[0]
    pred = probs.argmax().item()

    verdict = f"### {target_names[pred].upper()}  ({probs[pred].item():.1%} confidence)"
    domain_note = (f"Domain '{domain_hint}' credibility: {cred:+.2f} (from FakeNewsNet history)"
                   if known else "Domain not found in FakeNewsNet history -- credibility feature unused for this input")
    return verdict, domain_note

demo_meta = gr.Interface(
    fn=gradio_predict_meta,
    inputs=[gr.Textbox(label="Post text / caption"), gr.Image(type="pil", label="Post image"),
            gr.Textbox(label="Source URL or domain (optional)", placeholder="e.g. reuters.com")],
    outputs=[gr.Markdown(label="Verdict"), gr.Markdown(label="Domain credibility note")],
    title="Misinformation Detector + Domain Credibility"
)

demo_meta.launch(share=True, debug=False)

