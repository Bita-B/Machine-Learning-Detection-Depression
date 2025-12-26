import os
import pandas as pd
import shutil
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import torch.nn as nn
import torch.optim as optim
from transformers import BertTokenizer, BertModel
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# st: paths
dataset_path = "/Users/bitabolouki/twitter-depression-dataset/twitter_depression_dataset"
metadata_path = os.path.join(dataset_path, "metadata")
images_path = os.path.join(dataset_path, "images")

full_dataset_csv = os.path.join(metadata_path, "full_dataset.csv")
image_labels_csv = os.path.join(metadata_path, "image_labels.csv")

# st: load CSVs
full_df = pd.read_csv(full_dataset_csv)
image_df = pd.read_csv(image_labels_csv)

# st: sample 250 dep , 250 non-dep entries
depression_df = image_df[image_df['label'] == 1]
nondepression_df = image_df[image_df['label'] == 0]

sample_dep = depression_df.sample(n=250, random_state=42)
sample_nondep = nondepression_df.sample(n=250, random_state=42)

small_dataset = pd.concat([sample_dep, sample_nondep]).reset_index(drop=True)
print("Sampled dataset first rows:")
print(small_dataset.head())
print("Number of entries:", len(small_dataset))

# st: copy images to a new folder
output_folder = os.path.join(dataset_path, "sample_images")
os.makedirs(output_folder, exist_ok=True)

for img_path in small_dataset['image_path']:
    src = os.path.join(dataset_path, img_path)
    dst = os.path.join(output_folder, os.path.basename(img_path))
    shutil.copy(src, dst)

print(f"Images copied to {output_folder}")

# st: merge text with sampled images

text_df = full_df[['kaggle_output_path', 'full_text']]
merged_df = pd.merge(small_dataset, text_df, left_on='image_path', right_on='kaggle_output_path', how='left')


merged_df = merged_df[['image_path', 'full_text', 'label']]


print("Final multimodal dataset:")
print(merged_df.head())
print("Number of entries:", len(merged_df))


merged_df.to_csv(os.path.join(dataset_path, "small_multimodal_dataset.csv"), index=False)
print("Small multimodal dataset saved as 'small_multimodal_dataset.csv'")

# st: PyTorch dataset for multimodal model
class MultiModalDataset(Dataset):
    def __init__(self, dataframe, image_folder, tokenizer, max_length=128, transform=None):
        self.data = dataframe
        self.image_folder = image_folder
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # text
        text = str(self.data.iloc[idx]['full_text'])
        text_enc = self.tokenizer(text, padding='max_length', truncation=True, max_length=self.max_length, return_tensors='pt')
        
        # image
        img_path = os.path.join(self.image_folder, os.path.basename(self.data.iloc[idx]['image_path']))
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        
        # label
        label = torch.tensor(self.data.iloc[idx]['label'], dtype=torch.long)
        
        return {
            'input_ids': text_enc['input_ids'].squeeze(0),
            'attention_mask': text_enc['attention_mask'].squeeze(0),
            'image': image,
            'label': label
        }

# st: transformations & tokenizer
image_transforms = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# st: dataset & dataLoader

dataset = MultiModalDataset(merged_df, image_folder=output_folder, tokenizer=tokenizer, transform=image_transforms)
dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

# st: multimodal model
class MultiModalModel(nn.Module):
    def __init__(self, text_model_name='bert-base-uncased', num_classes=2):
        super(MultiModalModel, self).__init__()
        self.text_model = BertModel.from_pretrained(text_model_name)
        self.image_model = models.resnet18(pretrained=True)
        self.image_model.fc = nn.Linear(self.image_model.fc.in_features, 256)
        self.text_fc = nn.Linear(self.text_model.config.hidden_size, 256)
        self.classifier = nn.Linear(256+256, num_classes)
    
    def forward(self, input_ids, attention_mask, image):
        # text
        text_output = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
        text_feat = self.text_fc(text_output.pooler_output)
        
        # image
        img_feat = self.image_model(image)
        
        # concatenate
        combined = torch.cat((text_feat, img_feat), dim=1)
        out = self.classifier(combined)
        return out


# st: initialize model, loss, optimizer
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = MultiModalModel().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)
num_epochs = 3  
print("Ya! Dataset and multimodal model ready for training!")


# setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)  # your MultiModalModel
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)
num_epochs = 3  # small dataset, fast training


# training loop
for epoch in range(num_epochs):
    model.train()
    running_loss = 0
    correct = 0
    total = 0

    for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}"):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        images = batch['image'].to(device)
        labels = batch['label'].to(device)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, image=images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = correct / total
    print(f"Epoch {epoch+1} — Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.4f}")
print("Done! Training complete!")

# put model in evaluation mode

model.eval()
all_labels = []
all_preds = []

with torch.no_grad():
    for batch in dataloader:  # using the same dataloader
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        images = batch['image'].to(device)
        labels = batch['label'].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, image=images)
        _, predicted = torch.max(outputs, 1)

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(predicted.cpu().numpy())


# compute metrics

accuracy = accuracy_score(all_labels, all_preds)
precision = precision_score(all_labels, all_preds)
recall = recall_score(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds)

print("Evaluation Metrics:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-score: {f1:.4f}")


# example new text + image
sample_text = "I feel really sad and anxious today."
sample_image_path = os.path.join(output_folder, "depresi_2035.jpg")

# text
enc = tokenizer(sample_text, padding='max_length', truncation=True, max_length=128, return_tensors='pt')
input_ids = enc['input_ids'].to(device)
attention_mask = enc['attention_mask'].to(device)

# image
image = Image.open(sample_image_path).convert('RGB')
image = image_transforms(image).unsqueeze(0).to(device)

# prediction
with torch.no_grad():
    output = model(input_ids=input_ids, attention_mask=attention_mask, image=image)
    pred_label = torch.argmax(output, dim=1).item()

print(f"Predicted label for the sample: {pred_label} (0=non-depression, 1=depression)")


torch.save(model.state_dict(), "multimodal_model.pth")
print("Model saved as 'multimodal_model.pth'")


# load trained model
model = MultiModalModel().to(device)
model.load_state_dict(torch.load("multimodal_model.pth"))
model.eval()
print("Ya! Model loaded successfully and ready for prediction!")

# example prediction
new_text = "Feeling so lost and empty these days."
new_image_path = os.path.join(output_folder, "depresi_2176.jpg")

text_inputs = tokenizer(new_text, return_tensors='pt', truncation=True, padding=True)
image = Image.open(new_image_path).convert("RGB")
image_inputs = image_transforms(image).unsqueeze(0).to(device)

with torch.no_grad():
    outputs = model(text_inputs["input_ids"].to(device),
    text_inputs["attention_mask"].to(device),
    image_inputs)
    predicted_label = torch.argmax(outputs, dim=1).item()

print(f"Predicted label for new sample: {predicted_label} (0=non-depression, 1=depression)")

import matplotlib.pyplot as plt 
import numpy as np 
import random
import cv2
from PIL import Image
import torch
import torch.nn.functional as F

def generate_heatmap(model, image_tensor):
    model.eval()
    image_tensor = image_tensor.unsqueeze(0).to(device)  

    features = None
    def hook_fn(module, input, output):
        nonlocal features
        features = output

    handle = model.image_model.layer4.register_forward_hook(hook_fn)

    output = model(input_ids=torch.zeros(1,1, dtype=torch.long).to(device),
                   attention_mask=torch.zeros(1,1, dtype=torch.long).to(device),
                   image=image_tensor)
    
    pred_class = output.argmax(dim=1).item()

    model.zero_grad()
    class_loss = output[0, pred_class]
    class_loss.backward()

    gradients = model.image_model.layer4[1].conv2.weight.grad
    pooled_grads = torch.mean(gradients, dim=[0, 2, 3]).detach()

    features = features.detach()[0]
    for i in range(features.shape[0]):
        features[i, :, :] *= pooled_grads[i]

    heatmap = features.mean(dim=0).cpu().numpy()
    heatmap = np.maximum(heatmap, 0)
    heatmap = cv2.resize(heatmap, (224, 224))
    heatmap = heatmap / (heatmap.max() + 1e-8)
    
    handle.remove()
    return heatmap, pred_class


dep_samples = merged_df[merged_df['label']==1]['image_path'].sample(2).tolist()
nondep_samples = merged_df[merged_df['label']==0]['image_path'].sample(2).tolist()
sample_images = dep_samples + nondep_samples
random.shuffle(sample_images)

fig, axes = plt.subplots(1, 4, figsize=(20,5))

for idx, img_path in enumerate(sample_images):
    img_full_path = os.path.join(output_folder, os.path.basename(img_path))
    image = Image.open(img_full_path).convert('RGB')
    image_tensor = image_transforms(image)

    true_label = merged_df.loc[merged_df['image_path']==img_path, 'label'].values[0]

    if true_label == 1:  # depression → show heatmap
        heatmap, pred_label = generate_heatmap(model, image_tensor)
        img_np = np.array(image.resize((224,224)))
        heatmap_color = cv2.applyColorMap(np.uint8(255*heatmap), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(img_np, 0.6, heatmap_color, 0.4, 0)
        axes[idx].imshow(overlay)
        axes[idx].set_title(f"Pred: {'Depression' if pred_label==1 else 'Non-Depression'}\nTrue: Depression", fontsize=12)
    else:  # non-depression → show original image only
        axes[idx].imshow(image.resize((224,224)))
        axes[idx].set_title("Non-Depression", fontsize=12)

    axes[idx].axis('off')

plt.tight_layout()
plt.show()
