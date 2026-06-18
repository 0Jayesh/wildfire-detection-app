---
title: Wildfire Detection
emoji: 📊
colorFrom: red
colorTo: blue
sdk: gradio
sdk_version: 6.14.0
python_version: 3.13
app_file: app.py
pinned: false
short_description: WildfireDetectionApp
---

# Wildfire Detection App

A Gradio-based inference app for real-time wildfire detection from images, serving an enhanced MHCNNFD deep learning model trained as part of an M.Tech dissertation research project.

**Live Demo:** [huggingface.co/spaces/jayeshkumeriya/wildfire-detection](https://huggingface.co/spaces/jayeshkumeriya/wildfire-detection)

## What it does

Upload an image and the app classifies it as containing fire or not, using a trained CNN model. This app serves the production-ready model from the broader wildfire detection research project - see [wildfire-robustness-mhcnnfd](https://github.com/0Jayesh/wildfire-robustness-mhcnnfd) for the full research, training pipeline, and robustness evaluation behind this model.

## Model

The deployed model is an enhanced MHCNNFD (Multi-Head CNN for Fire Detection) architecture, trained and validated to achieve high accuracy on wildfire detection benchmarks, including robustness against real-world image degradations (noise, blur, fog) through degradation-inclusive training.

## Tech Stack

- **TensorFlow / Keras** - model training and inference
- **Gradio** - interactive web interface
- **Python 3.13**

## Run Locally

```bash
git clone https://github.com/0Jayesh/wildfire-detection-app
cd wildfire-detection-app
pip install -r requirements.txt
python app.py
```

## Related

- **Research & Training Pipeline:** [wildfire-robustness-mhcnnfd](https://github.com/0Jayesh/wildfire-robustness-mhcnnfd) - M.Tech dissertation, accepted at FICTA 2026 (Springer SIST, Scopus indexed)

## Author

**Jayesh Kumeriya** — [LinkedIn](https://linkedin.com/in/jk999) | jayeshkumeriya999@gmail.com
