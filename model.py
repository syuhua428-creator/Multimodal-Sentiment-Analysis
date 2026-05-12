import torch
import torch.nn as nn
from transformers import CLIPModel


class MultimodalSentimentModel(nn.Module):
    def __init__(self, num_classes=3):
        super(MultimodalSentimentModel, self).__init__()

        self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")

        hidden_size = self.clip.config.projection_dim

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, input_ids, attention_mask, pixel_values):
        outputs = self.clip(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values
        )

        text_features = outputs.text_embeds
        image_features = outputs.image_embeds

        fusion_features = torch.cat([text_features, image_features], dim=1)

        logits = self.classifier(fusion_features)

        return logits