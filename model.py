import torch.nn as nn
import torch
from torchvision import models
import streamlit as st
import torch
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from PIL import Image
import imageio.v3 as iio

class feature_extractor(nn.Module):
    def __init__(self,em_size:int=256):
        super().__init__()
        self.resnet50=models.resnet50(weights='ResNet50_Weights.DEFAULT')

        self.resnet50.fc=nn.Identity()

        self.fc=nn.Sequential(nn.LazyLinear(em_size),
                              nn.LeakyReLU(.2),
                              nn.BatchNorm1d(em_size),
                              nn.Dropout(.2))

        for name , param in self.resnet50.named_parameters():
            if 'layer4' in name or 'fc' in name:
                param.requires_grad=True

            else:
                param.requires_grad=False

    def forward(self,x):

        out=self.resnet50(x) # (B,2048)
        out=self.fc(out) #(B,em_size)
        
        return out

class Lstm(nn.Module):
    def __init__(self,input_size:int,hidden_size:int=312,em_size:int=256,num_layers:int=3,vocab_size=None):
        super().__init__()
        self.input_size=input_size
        self.hidden_size=hidden_size
        self.num_layers=num_layers
        self.vocab_size=vocab_size

        self.em=nn.Embedding(vocab_size,em_size)

        self.lstm=nn.LSTM(self.input_size,
                          self.hidden_size,
                          num_layers,
                          batch_first=True,
                          bias=False,
                          dropout=.2)

        self.fc=nn.Sequential(
                              nn.Dropout(.2),
                              nn.Linear(hidden_size
                                        ,self.vocab_size))

    def forward(self,features,captions):
        features=features.unsqueeze(1)

        em_caption=self.em(captions)

        out=torch.cat([features,em_caption],dim=1) #concatenate the feature of the images with the caption

        out,_=self.lstm(out)
        out=self.fc(out)

        return out




class caption_model(nn.Module):
    def __init__(self,input_size,vocab_size,hidden_size=312,em_size=256,num_layer=3):
        super().__init__()
        self.encoder=feature_extractor(em_size)
        self.decoder=Lstm(input_size,
                          hidden_size,
                          em_size,
                          num_layer,
                          vocab_size)

    def forward(self,image,caption):
        features=self.encoder(image)
        out= self.decoder(features,caption)

        return out


def generate_caption(model, image_path, vocab, max_len=20, device="cuda",show_image=False):
    model.eval()


    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])


    img = iio.imread(image_path)
    img_pil = Image.fromarray(img)
    img_tensor = transform(img_pil).unsqueeze(0).to(device)  # (1,3,224,224)

    with torch.no_grad():
        features = model.encoder(img_tensor)

    # Greedy decoding
    start_token = vocab['<SOS>']
    end_token = vocab['<EOS>']
    caption_idx = [start_token]

    for _ in range(max_len):
        cap_tensor = torch.tensor([caption_idx], dtype=torch.long).to(device)

        with torch.no_grad():
            outputs = model.decoder(features, cap_tensor)

        next_word = outputs.argmax(2)[:, -1].item()
        caption_idx.append(next_word)

        if next_word == end_token:
            break

    inv_vocab = {idx: word for word, idx in vocab.items()}
    caption_words = [inv_vocab[idx] for idx in caption_idx if idx not in [start_token, end_token, 0]]
    caption_text = " ".join(caption_words)

    if show_image:

     plt.imshow(img)
     plt.axis('off')
     plt.title(caption_text, fontsize=12)
     plt.show()

    return caption_text