import torch
import gradio as gr
from PIL import Image
from transformers import CLIPProcessor

from model import MultimodalSentimentModel


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

label_map = {
    0: "negative",
    1: "neutral",
    2: "positive"
}

processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

model = MultimodalSentimentModel(num_classes=3).to(device)

try:
    model.load_state_dict(torch.load("multimodal_sentiment_model.pth", map_location=device))
    model.eval()
except FileNotFoundError:
    print("未找到模型文件，请先运行 train.py 训练模型。")


def predict(image, text):
    if image is None or text.strip() == "":
        return "请上传图片并输入文本"

    image = image.convert("RGB")

    inputs = processor(
        text=[text],
        images=image,
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    pixel_values = inputs["pixel_values"].to(device)

    with torch.no_grad():
        logits = model(input_ids, attention_mask, pixel_values)
        pred = torch.argmax(logits, dim=1).item()

    return label_map[pred]


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Image(type="pil", label="上传图片"),
        gr.Textbox(label="输入文本")
    ],
    outputs=gr.Textbox(label="情感预测结果"),
    title="多模态图文情感分析系统",
    description="输入图片和文本，系统将预测其情感类别：positive / neutral / negative"
)

if __name__ == "__main__":
    demo.launch()