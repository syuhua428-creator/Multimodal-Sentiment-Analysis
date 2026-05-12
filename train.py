import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import CLIPProcessor
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import pandas as pd

from dataset import MultimodalSentimentDataset
from model import MultimodalSentimentModel


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    csv_path = "data/data.csv"

    data = pd.read_csv(csv_path)

    train_data, val_data = train_test_split(
        data,
        test_size=0.2,
        random_state=42,
        stratify=data["label"]
    )

    train_data.to_csv("data/train.csv", index=False)
    val_data.to_csv("data/val.csv", index=False)

    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    train_dataset = MultimodalSentimentDataset("data/train.csv", processor)
    val_dataset = MultimodalSentimentDataset("data/val.csv", processor)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

    model = MultimodalSentimentModel(num_classes=3).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

    epochs = 5

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()

            logits = model(input_ids, attention_mask, pixel_values)
            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch + 1}, Loss: {total_loss / len(train_loader):.4f}")

    torch.save(model.state_dict(), "multimodal_sentiment_model.pth")
    print("模型已保存：multimodal_sentiment_model.pth")


if __name__ == "__main__":
    train()