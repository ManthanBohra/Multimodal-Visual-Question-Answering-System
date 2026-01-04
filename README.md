# Multimodal VQA System

A production-ready Visual Question Answering (VQA) system using state-of-the-art Vision Transformers and LLMs (BLIP-2, LLaVA, CLIP).

## Features
- **Multi-Model Support**: Choose between BLIP-2 (fast), LLaVA (detailed), or CLIP (matching).
- **FastAPI Backend**: Robust API for integration.
- **Streamlit Frontend**: User-friendly interface for testing and demo.
- **Confidence Scoring**: Estimates confidence of the answers.

## Project Structure
```
vqa-genai/
├── app/                # Backend Application
├── frontend/           # Streamlit Frontend
├── docker/             # Docker configuration
└── requirements.txt    # Dependencies
```

## Setup & Installation

### Prerequisites
- Python 3.10+
- PyTorch (with CUDA support recommended for GPU acceleration)

### Local Setup

1. **Clone the repository** (if applicable) and navigate to `vqa-genai`.

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Backend API**:
   ```bash
   uvicorn app.main:app --reload
   ```
   The API will be available at `http://localhost:8000`. Documentation at `http://localhost:8000/docs`.

5. **Run the Frontend UI** (in a new terminal):
   ```bash
   streamlit run frontend/streamlit_app.py
   ```
   The UI will open at `http://localhost:8501`.

## Docker Usage

1. **Build the image**:
   ```bash
   docker build -t vqa-system -f docker/Dockerfile .
   ```

2. **Run the API**:
   ```bash
   docker run -p 8000:8000 vqa-system
   ```

3. **Run the Frontend** (override command):
   ```bash
   docker run -p 8501:8501 vqa-system streamlit run frontend/streamlit_app.py
   ```

## Notes on Models
- **BLIP-2**: Downloads ~10GB of weights on first run.
- **LLaVA**: Significantly larger and requires more RAM/VRAM.
- **CLIP**: Lightweight.

Ensure you have sufficient disk space and memory.
