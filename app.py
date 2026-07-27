from model import *





#### stream lit page

st.set_page_config(page_title="Image Captioning", layout="centered")

st.title("🖼️ Image Captioning")
st.write("Upload your image here 😊")

device = "cuda" if torch.cuda.is_available() else "cpu"

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    model=st.selectbox('Choose from models',[
                                             'bft_caption_model_v2.5.pth'
                                             ,'bft_caption_model_v3.pth'
                                             ,'bft_caption_model_v3.1.pth'
                                             ,'bft_caption_model_v3.3.pth'
                                             ,'bft_caption_model_v4.pth'])
    
    
    model_vocab=torch.load(f'saved_models/{model}',weights_only=False)

    model=model_vocab['model']
    vocab=model_vocab['vocab']

    model.to(device)
    model.eval()

    
    if st.button("Generate Caption 🚀"):
        with st.spinner("Generating caption..."):

            caption = generate_caption(
                model,
                uploaded_file,
                vocab,
                device=device,
                show_image=False
            )

        st.success(f"### Caption:📝 {caption}")

