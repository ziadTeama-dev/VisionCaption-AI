# 🖼️ Image Captioning using CNN + LSTM

A Deep Learning project that generates natural language descriptions for images using a **CNN Encoder + LSTM Decoder** architecture.

The model extracts visual features from images using **ResNet50** and generates captions word by word using an **LSTM language decoder**.

---

## 🚀 Demo

The project includes a simple **Streamlit web application** where users can upload an image and get an automatically generated caption.

Example:

![Example](results/5.png)
--
![Example](results/6.png)
--
![Example](results/9.png)



---

# 🧠 Model Architecture

The model consists of two main components:

## 1. Image Encoder (CNN)

- Backbone: **ResNet50 pretrained on ImageNet**
- Removes the original classification head
- Extracts a 2048-dimensional image feature vector
- Projects features into the embedding space

Architecture:

```
Image
  |
  v
ResNet50
  |
  v
Feature Vector
  |
  v
Linear Projection
  |
  v
Image Embedding
```

---

## 2. Caption Decoder (LSTM)

The decoder receives:

- Image embedding from the CNN encoder
- Previous generated words

and predicts the next word in the sequence.

Architecture:

```
Image Feature + Caption Tokens
              |
              v
          Embedding Layer
              |
              v
             LSTM
              |
              v
        Fully Connected Layer
              |
              v
       Predicted Words
```

---

# 📂 Project Structure

```
IMAGE-CAPTIONING
│
├── Data/
│   ├── Images/
│   └── captions.csv
│
├── checkpoints/
│
├── Logs/
│
├── results/
│
├── saved_models/
│
├── test_images/
│
├── app.py                 # Streamlit application
├── model.py               # Model architecture and utilities
├── image_cap.ipynb        # Training notebook
├── requirement.txt
└── README.md
```

---

# 📊 Dataset

The model was trained using image-caption pairs.

Each image contains multiple textual descriptions.

The preprocessing pipeline includes:

- Tokenization using **spaCy**
- Vocabulary building
- Special tokens:

```
<PAD>
<SOS>
<EOS>
<UNK>
```

- Caption padding for batch training

---

# 🔥 Training Details

## Image Augmentation

The training pipeline uses:

- Resize to 224×224
- RandAugment
- Random Erasing
- ImageNet normalization


## Optimizer

```
Adam Optimizer
Learning Rate: 3e-4
```

## Loss Function

```
Cross Entropy Loss

(ignore padding tokens)
```
## From tensorboard
### Loss curve
![](results/tensorboard/loss.png)

## Evaluation Metrics

The model was evaluated using:

- BLEU-1
- BLEU-4

---

# 🌐 Running the Application

## Install dependencies

```bash
pip install -r requirement.txt
```

Run Streamlit:

```bash
streamlit run app.py
```


Then open the local URL provided by Streamlit.
---
## 📑 TensorBoard

Run Tensorboard:

```bash
tensorboard --logdir Logs
```


---

# 📦 Model Weights

The trained models are **not included in this repository**.

The reason is that the `saved_models/` folder contains large PyTorch model checkpoints that exceed GitHub's recommended file size limits.

The folder contains files such as:

```
saved_models/
│
├── bft_caption_model_v2.5.pth
├── bft_caption_model_v3.pth
├── bft_caption_model_v3.1.pth
├── bft_caption_model_v3.3.pth
└── bft_caption_model_v4.pth
```

Each file contains:

- Trained model weights
- Vocabulary dictionary
- Model configuration

To run the application, place the downloaded model files inside:

```
saved_models/
```

you will find a link to Google cload here if i could upload it:
```
url
```

---

# 🛠️ Technologies Used

- Python
- PyTorch
- Torchvision
- ResNet50
- LSTM
- SpaCy
- NLTK BLEU Score
- Streamlit
- TensorBoard
- Pandas
- PIL

---

# 📌 Future Improvements

Possible improvements:

- Replace LSTM decoder with Transformer decoder
- Use Beam Search instead of Greedy Decoding
- Train with larger datasets
- Add attention mechanism
- Fine-tune the complete CNN encoder
- Improve BLEU score

---

# 👨‍💻 Author

**Ziad Abdelhaliem**

Deep Learning / Computer Vision Project