import streamlit as st
import requests
from PIL import Image
import io

# Configuration
API_URL = "http://localhost:8000/api/v1/predict"

st.set_page_config(
    page_title="Multimodal VQA System",
    page_icon="👁️",
    layout="wide"
)

st.title("👁️ Multimodal Visual Question Answering")
st.markdown("""
Ask questions about images using state-of-the-art AI models.
Choose from BLIP-2, LLaVA, or CLIP (for matching).
""")

# Sidebar for controls
with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox(
        "Select Model",
        ["blip2", "llava", "clip"],
        index=0,
        help="BLIP-2 and LLaVA are generative. CLIP is for similarity/matching."
    )
    
    st.info("""
    **Model Details:**
    - **BLIP-2**: Good balance of speed and accuracy.
    - **LLaVA**: More detailed reasoning (heavier).
    - **CLIP**: Image-Text similarity scoring.
    """)

# Main Content
col1, col2 = st.columns([1, 1])

uploaded_file = None
image_url = None

with col1:
    st.subheader("1. Provide an Image")
    tab1, tab2 = st.tabs(["Upload Image", "Image URL"])
    
    with tab1:
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
        if uploaded_file:
            st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)
            
    with tab2:
        image_url = st.text_input("Enter Image URL")
        if image_url:
            try:
                st.image(image_url, caption="Image from URL", use_column_width=True)
            except:
                st.error("Invalid Image URL")

with col2:
    st.subheader("2. Ask a Question")
    question = st.text_area("What do you want to know about the image?", height=100)
    
    submit_btn = st.button("Generate Answer", type="primary")
    
    if submit_btn:
        if not (uploaded_file or image_url):
            st.warning("Please provide an image first.")
        elif not question:
            st.warning("Please ask a question.")
        else:
            with st.spinner("Analyzing image..."):
                try:
                    files = {}
                    data = {
                        "question": question, 
                        "model_name": model_name
                    }
                    
                    if uploaded_file:
                        # Reset pointer to beginning
                        uploaded_file.seek(0)
                        files = {"file": ("image.jpg", uploaded_file, "image/jpeg")}
                    elif image_url:
                        data["image_url"] = image_url

                    response = requests.post(API_URL, data=data, files=files if files else None)
                    
                    if response.status_code == 200:
                        result = response.json()
                        
                        st.success("Analysis Complete!")
                        
                        st.markdown(f"### Answer: \n**{result['answer']}**")
                        
                        st.metric("Confidence Score", f"{result['confidence_score']*100:.1f}%")
                        
                        with st.expander("See Reasoning"):
                            st.write(result['reasoning'])
                            
                        st.caption(f"Model used: {result['model_used']} | Time: {result['execution_time']}s")
                        
                    else:
                        st.error(f"Error: {response.text}")
                        
                except Exception as e:
                    st.error(f"Connection Error: {e}")
                    st.info("Make sure the backend API is running on port 8000.")
