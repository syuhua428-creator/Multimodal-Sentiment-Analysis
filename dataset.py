import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class MultimodalSentimentDataset(Dataset):
    def __init__(self, csv_path, processor):
        self.data = pd.read_csv(csv_path)
        self.processor = processor

        self.label_map = {
            "negative": 0,
            "neutral": 1,
            "positive": 2
        }

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        image_path = row["image_path"]
        text = row["text"]
        label = self.label_map[row["label"]]

        image = Image.open(image_path).convert("RGB")

        inputs = self.processor(
    text=[text],
    images=image,
    return_tensors="pt",
    padding="max_length",
    truncation=True,
    max_length=77
)

        item = {
            "input_ids": inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "pixel_values": inputs["pixel_values"].squeeze(0),
            "label": label
        }

        return item