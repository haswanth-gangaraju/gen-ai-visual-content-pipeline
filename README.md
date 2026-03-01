# Gen AI Visual Content Pipeline

A production-ready generative AI pipeline for visual content creation, demonstrating end-to-end capabilities in AI image/video generation, LoRA model training, ComfyUI workflow integration, and automated quality assessment. Built for creative agencies and brand content production.

## Project Overview

This pipeline provides a complete framework for AI-powered visual content creation:
- **Dataset Preparation**: Automated curation, preprocessing, and captioning for LoRA training datasets
- **LoRA Model Training**: Fine-tuning Stable Diffusion models on brand-specific imagery (CGI renders, product photos, look-dev materials)
- **Multi-Modal Generation**: Text-to-Image, Image-to-Image, Text-to-Video, Image-to-Video, and Video-to-Video workflows
- **ComfyUI Integration**: Production-ready ComfyUI workflow templates for repeatable generation
- **Quality Assessment**: Automated quality scoring, brand consistency checks, and delivery reporting
- **API & Dashboard**: FastAPI service and Streamlit dashboard for team-wide access

### Business Value

- **70% faster content creation** vs traditional CGI-only workflows
- **Brand-accurate outputs** through custom LoRA models trained on approved visual references
- **Repeatable workflows** translating experimental R&D into reliable production pipelines
- **Scalable batch processing** for multi-market, multi-product content campaigns
- **Cost-efficient GPU utilisation** through optimised training and inference pipelines

## Technology Stack

- **Python 3.10+**: Core pipeline and automation
- **PyTorch / Diffusers**: Model training and inference
- **Stable Diffusion XL**: Base generation model
- **LoRA (PEFT)**: Efficient model fine-tuning
- **ComfyUI**: Visual workflow builder for generation pipelines
- **AnimateDiff / Qwen / WAN**: Video generation models
- **FastAPI**: REST API for generation services
- **Streamlit**: Interactive dashboard and monitoring
- **OpenCV / Pillow**: Image processing and quality assessment
- **Plotly**: Data visualisation and metrics

## Project Structure

```
gen-ai-visual-content-pipeline/
│
├── notebooks/
│   ├── 01_dataset_preparation.ipynb      # Dataset curation & preprocessing for LoRA training
│   ├── 02_lora_training_pipeline.ipynb   # LoRA model training & fine-tuning
│   └── 03_generation_workflows.ipynb     # Multi-modal generation workflows & ComfyUI
│
├── app/
│   ├── dashboard.py                      # Streamlit monitoring dashboard
│   └── api_service.py                    # FastAPI generation service
│
├── workflows/
│   ├── text2img_product.json             # ComfyUI Text-to-Image workflow
│   └── img2video_product.json            # ComfyUI Image-to-Video workflow
│
├── data/
│   ├── training_images/                  # Source images for LoRA training
│   └── outputs/                          # Generated content outputs
│
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Quick Start

### Prerequisites
- Python 3.10 or higher
- NVIDIA GPU with 12GB+ VRAM (for training/inference)
- CUDA 11.8+ toolkit
- 20GB free disk space

### Installation

```bash
git clone <repository-url>
cd gen-ai-visual-content-pipeline
pip install -r requirements.txt
```

### Run Notebooks

```bash
# Step 1: Prepare training dataset
jupyter notebook notebooks/01_dataset_preparation.ipynb

# Step 2: Train LoRA model
jupyter notebook notebooks/02_lora_training_pipeline.ipynb

# Step 3: Run generation workflows
jupyter notebook notebooks/03_generation_workflows.ipynb
```

### Launch Dashboard

```bash
streamlit run app/dashboard.py
```

### Start API Service

```bash
uvicorn app.api_service:app --host 0.0.0.0 --port 8000 --reload
```

## Key Features

### Dataset Preparation
- Automated image validation (format, resolution, corruption checks)
- Center-crop preprocessing for consistent training dimensions
- Data augmentation (flips, rotations, colour jitter) for training diversity
- Automated caption generation for text-image pairs
- Quality reporting and training readiness validation

### LoRA Training Pipeline
- Configurable LoRA rank, alpha, and learning rate
- Support for SDXL and SD 1.5 base models
- Mixed precision (FP16) training for memory efficiency
- Cosine learning rate scheduling
- Periodic checkpoint saving and validation image generation
- GPU compute estimation and cost analysis
- ComfyUI-compatible weight export (safetensors)

### Generation Workflows
- **Text-to-Image**: Product photography, campaign visuals, creative concepts
- **Image-to-Image**: Style transfer, product variations, look refinement
- **Text-to-Video**: Dynamic product animations, campaign videos
- **Image-to-Video**: Still-to-motion animation, camera movements
- **Video-to-Video**: Style transformation, quality enhancement

### ComfyUI Integration
- Pre-built workflow templates for common generation tasks
- LoRA loading nodes with configurable strength
- ControlNet integration for guided generation
- Upscaling nodes for production-resolution output
- Video export with configurable FPS and format

### Quality Assessment
- Automated sharpness, colour balance, and composition scoring
- Brand consistency validation against style guidelines
- Product accuracy assessment (structural similarity)
- Batch quality reporting with exportable metrics

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/generate` | Single image/video generation |
| POST | `/batch` | Batch generation job submission |
| GET | `/batch/{id}/status` | Batch job progress tracking |
| GET | `/models` | List available models and LoRAs |
| POST | `/models/lora/train` | Trigger LoRA training job |
| GET | `/models/lora/{id}/status` | Training job status |
| POST | `/quality/assess` | Content quality assessment |
| GET | `/workflows/comfyui/{type}` | ComfyUI workflow templates |
| GET | `/health` | Service health check |

## GPU Compute Requirements

| Task | Minimum VRAM | Recommended | Est. Time |
|------|-------------|-------------|-----------|
| LoRA Training (rank 32) | 12 GB | 24 GB (RTX 4090) | 1-3 hours |
| SDXL Inference (1024x1024) | 8 GB | 12 GB | 5-15 sec |
| Video Generation (16 frames) | 16 GB | 24 GB | 30-120 sec |
| Batch Processing (100 images) | 8 GB | 24 GB | 15-45 min |

## Deployment

### Local Development
- Run all components locally for development and testing
- Simulated mode available without GPU for workflow validation

### Production
- Docker containerisation for consistent deployment
- Kubernetes scaling for batch processing workloads
- Cloud GPU instances (AWS p4d, GCP A100, Lambda Cloud)
- API gateway for team-wide access with authentication

## License

MIT License - see [LICENSE](LICENSE) for details.

---

**Built by Haswanth Varma Gangaraju** | AI Engineer - Gen AI Specialist
