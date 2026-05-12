# 多模态图文情感分析系统

## 项目简介

本项目基于 PyTorch、CLIP 和 Gradio 实现一个多模态图文情感分析系统。系统支持输入图片和文本内容，通过 CLIP 提取图像特征与文本特征，并进行特征融合，最终完成情感分类预测。

本项目适用于图文评论、社交媒体内容、商品评价等场景下的情感倾向分析。

## 技术栈

- Python
- PyTorch
- CLIP
- Pandas
- NumPy
- Scikit-learn
- Gradio

## 项目功能

- 支持图像和文本的多模态输入
- 使用 CLIP 提取图像特征和文本特征
- 支持情感分类任务
- 支持模型训练、测试和单条样本预测
- 使用 Gradio 搭建在线推理界面

## 项目结构

```text
Multimodal-Sentiment-Analysis
├── README.md
├── requirements.txt
├── dataset.py
├── model.py
├── train.py
├── predict.py
└── app.py