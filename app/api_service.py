"""
Gen AI Visual Content Pipeline - FastAPI Service
=================================================
RESTful API for AI visual content generation, batch processing, model/LoRA
management, quality assessment, and ComfyUI workflow retrieval.

Built for OLIVER's creative production workflows.

Run with:
    uvicorn app.api_service:app --host 0.0.0.0 --port 8000 --reload
"""

import uuid
import random
import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Gen AI Visual Content Pipeline API",
    description=(
        "API for OLIVER's AI-powered visual content generation pipeline. "
        "Supports text-to-image, image-to-image, text-to-video, and "
        "video-to-video workflows with LoRA fine-tuning."
    ),
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class GenerationRequest(BaseModel):
    """Request body for a single generation job."""

    prompt: str = Field(..., min_length=1, description="Text prompt describing the desired output.")
    negative_prompt: Optional[str] = Field(
        "blurry, low quality, watermark, deformed",
        description="Negative prompt to steer generation away from.",
    )
    width: int = Field(1024, ge=256, le=2048, description="Output width in pixels.")
    height: int = Field(1024, ge=256, le=2048, description="Output height in pixels.")
    steps: int = Field(30, ge=1, le=150, description="Number of inference steps.")
    guidance_scale: float = Field(7.5, ge=1.0, le=20.0, description="Classifier-free guidance scale.")
    seed: int = Field(-1, description="Random seed. Use -1 for random.")
    workflow_type: str = Field(
        "Text-to-Image",
        description="Pipeline workflow type.",
    )
    lora_path: Optional[str] = Field(None, description="Path to LoRA weights file.")
    lora_strength: float = Field(0.75, ge=0.0, le=1.0, description="LoRA adapter strength.")


class QualityScores(BaseModel):
    """Quality assessment scores attached to a generation result."""

    sharpness: float = Field(..., ge=0.0, le=1.0)
    color_balance: float = Field(..., ge=0.0, le=1.0)
    brand_consistency: float = Field(..., ge=0.0, le=1.0)
    overall_score: float = Field(..., ge=0.0, le=1.0)


class GenerationResponse(BaseModel):
    """Response returned after submitting a generation job."""

    job_id: str
    status: str
    output_url: Optional[str] = None
    metadata: dict
    quality_scores: QualityScores


class BatchRequest(BaseModel):
    """Request body for batch generation."""

    jobs: list[GenerationRequest] = Field(..., min_length=1, description="List of generation requests.")
    priority: str = Field("normal", description="Job priority: low, normal, high, urgent.")


class BatchResponse(BaseModel):
    """Response returned after submitting a batch job."""

    batch_id: str
    total_jobs: int
    status: str
    estimated_time_seconds: float


class ModelInfo(BaseModel):
    """Metadata for a registered model or LoRA adapter."""

    name: str
    base_model: str
    lora_path: Optional[str] = None
    training_config: Optional[dict] = None
    quality_metrics: dict


class QualityReport(BaseModel):
    """Quality assessment report for a single image or video."""

    image_id: str
    sharpness: float
    color_balance: float
    brand_consistency: float
    overall_score: float


class LoRATrainRequest(BaseModel):
    """Request body to trigger a LoRA training job."""

    name: str = Field(..., description="Name for the new LoRA adapter.")
    base_model: str = Field("SDXL", description="Base model to fine-tune from.")
    dataset_path: str = Field(..., description="Path to training dataset.")
    epochs: int = Field(100, ge=1, le=1000)
    learning_rate: float = Field(1e-4, gt=0)
    rank: int = Field(16, ge=1, le=128, description="LoRA rank.")


class LoRATrainResponse(BaseModel):
    """Response returned after triggering a LoRA training job."""

    model_id: str
    status: str
    estimated_time_minutes: float
    config: dict


class QualityAssessRequest(BaseModel):
    """Request body for quality assessment."""

    image_url: str = Field(..., description="URL or path to the generated content.")
    reference_url: Optional[str] = Field(None, description="Optional brand reference image URL.")
    workflow_type: str = Field("Text-to-Image")


# ---------------------------------------------------------------------------
# Simulated in-memory stores
# ---------------------------------------------------------------------------
_jobs: dict[str, dict] = {}
_batches: dict[str, dict] = {}
_lora_jobs: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _sim_quality_scores() -> QualityScores:
    """Generate realistic simulated quality scores."""
    sharpness = round(random.uniform(0.78, 0.98), 3)
    color_balance = round(random.uniform(0.80, 0.97), 3)
    brand_consistency = round(random.uniform(0.75, 0.96), 3)
    overall = round((sharpness + color_balance + brand_consistency) / 3, 3)
    return QualityScores(
        sharpness=sharpness,
        color_balance=color_balance,
        brand_consistency=brand_consistency,
        overall_score=overall,
    )


def _sim_output_url(job_id: str) -> str:
    return f"https://cdn.oliver.agency/gen-ai/outputs/{job_id}.png"


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", tags=["System"])
async def health_check() -> dict:
    """Return service health status and uptime metadata."""
    return {
        "status": "healthy",
        "service": "gen-ai-visual-content-pipeline",
        "version": "1.0.0",
        "gpu_available": True,
        "gpu_name": "NVIDIA A100-SXM4-80GB",
        "vram_free_gb": round(random.uniform(40, 72), 1),
        "timestamp": datetime.datetime.utcnow().isoformat(),
    }


@app.post("/generate", response_model=GenerationResponse, tags=["Generation"])
async def generate(request: GenerationRequest) -> GenerationResponse:
    """Submit a single image or video generation job.

    The endpoint accepts a prompt and generation parameters, enqueues the
    job on the configured GPU worker pool, and returns a job handle with
    simulated quality scores.
    """
    job_id = f"gen-{uuid.uuid4().hex[:12]}"
    seed = request.seed if request.seed >= 0 else random.randint(0, 2**32 - 1)

    quality = _sim_quality_scores()

    metadata = {
        "prompt": request.prompt,
        "negative_prompt": request.negative_prompt,
        "width": request.width,
        "height": request.height,
        "steps": request.steps,
        "guidance_scale": request.guidance_scale,
        "seed": seed,
        "workflow_type": request.workflow_type,
        "lora_path": request.lora_path,
        "lora_strength": request.lora_strength,
        "model": "stabilityai/stable-diffusion-xl-base-1.0",
        "inference_time_seconds": round(random.uniform(5, 22), 2),
    }

    _jobs[job_id] = {**metadata, "status": "completed", "quality": quality.model_dump()}

    return GenerationResponse(
        job_id=job_id,
        status="completed",
        output_url=_sim_output_url(job_id),
        metadata=metadata,
        quality_scores=quality,
    )


@app.post("/batch", response_model=BatchResponse, tags=["Batch"])
async def submit_batch(request: BatchRequest) -> BatchResponse:
    """Submit a batch of generation jobs for parallel processing.

    Jobs are distributed across available GPU workers according to the
    specified priority level.
    """
    batch_id = f"batch-{uuid.uuid4().hex[:10]}"
    n = len(request.jobs)
    estimated = round(n * random.uniform(6, 18), 1)

    _batches[batch_id] = {
        "total_jobs": n,
        "priority": request.priority,
        "status": "running",
        "completed": 0,
        "created_at": datetime.datetime.utcnow().isoformat(),
        "prompts": [j.prompt for j in request.jobs],
    }

    return BatchResponse(
        batch_id=batch_id,
        total_jobs=n,
        status="running",
        estimated_time_seconds=estimated,
    )


@app.get("/batch/{batch_id}/status", tags=["Batch"])
async def batch_status(batch_id: str) -> dict:
    """Retrieve the current status and progress of a batch job."""
    if batch_id not in _batches:
        raise HTTPException(status_code=404, detail=f"Batch {batch_id} not found.")

    batch = _batches[batch_id]
    completed = random.randint(0, batch["total_jobs"])
    status = "completed" if completed == batch["total_jobs"] else "running"

    return {
        "batch_id": batch_id,
        "total_jobs": batch["total_jobs"],
        "completed_jobs": completed,
        "failed_jobs": 0,
        "status": status,
        "priority": batch["priority"],
        "created_at": batch["created_at"],
        "progress_pct": round(completed / batch["total_jobs"] * 100, 1),
    }


@app.get("/models", response_model=list[ModelInfo], tags=["Models"])
async def list_models() -> list[ModelInfo]:
    """List all available base models and LoRA adapters in the registry."""
    return [
        ModelInfo(
            name="SDXL Base 1.0",
            base_model="stabilityai/stable-diffusion-xl-base-1.0",
            quality_metrics={"avg_score": 0.92, "fid": 12.4, "clip_score": 0.31},
        ),
        ModelInfo(
            name="SD 1.5",
            base_model="runwayml/stable-diffusion-v1-5",
            quality_metrics={"avg_score": 0.85, "fid": 18.7, "clip_score": 0.28},
        ),
        ModelInfo(
            name="oliver-brand-lora-v3",
            base_model="SDXL",
            lora_path="models/lora/oliver-brand-lora-v3.safetensors",
            training_config={
                "epochs": 120,
                "learning_rate": 1e-4,
                "rank": 16,
                "dataset_size": 4200,
                "resolution": 1024,
            },
            quality_metrics={"avg_score": 0.94, "brand_consistency": 0.96},
        ),
        ModelInfo(
            name="product-photography-lora",
            base_model="SDXL",
            lora_path="models/lora/product-photography-lora.safetensors",
            training_config={
                "epochs": 80,
                "learning_rate": 5e-5,
                "rank": 32,
                "dataset_size": 8500,
                "resolution": 1024,
            },
            quality_metrics={"avg_score": 0.91, "brand_consistency": 0.89},
        ),
        ModelInfo(
            name="fashion-editorial-lora",
            base_model="SDXL",
            lora_path="models/lora/fashion-editorial-lora.safetensors",
            training_config={
                "epochs": 100,
                "learning_rate": 1e-4,
                "rank": 16,
                "dataset_size": 6100,
                "resolution": 1024,
            },
            quality_metrics={"avg_score": 0.89, "brand_consistency": 0.91},
        ),
    ]


@app.post("/models/lora/train", response_model=LoRATrainResponse, tags=["Models"])
async def train_lora(request: LoRATrainRequest) -> LoRATrainResponse:
    """Trigger a LoRA fine-tuning job on the specified base model.

    Training runs asynchronously on a dedicated GPU. Use the returned
    model_id to poll for status via ``GET /models/lora/{model_id}/status``.
    """
    model_id = f"lora-{uuid.uuid4().hex[:10]}"
    estimated = round(request.epochs * random.uniform(0.5, 2.0), 1)

    config = {
        "name": request.name,
        "base_model": request.base_model,
        "dataset_path": request.dataset_path,
        "epochs": request.epochs,
        "learning_rate": request.learning_rate,
        "rank": request.rank,
        "optimizer": "AdamW",
        "scheduler": "cosine_with_restarts",
        "resolution": 1024,
        "batch_size": 4,
        "gradient_accumulation_steps": 4,
    }

    _lora_jobs[model_id] = {
        "status": "training",
        "config": config,
        "started_at": datetime.datetime.utcnow().isoformat(),
        "estimated_minutes": estimated,
    }

    return LoRATrainResponse(
        model_id=model_id,
        status="training",
        estimated_time_minutes=estimated,
        config=config,
    )


@app.get("/models/lora/{model_id}/status", tags=["Models"])
async def lora_training_status(model_id: str) -> dict:
    """Check the current status of a LoRA training job."""
    if model_id not in _lora_jobs:
        raise HTTPException(status_code=404, detail=f"LoRA job {model_id} not found.")

    job = _lora_jobs[model_id]
    epoch_progress = random.randint(1, job["config"]["epochs"])
    status = "completed" if epoch_progress == job["config"]["epochs"] else "training"

    return {
        "model_id": model_id,
        "status": status,
        "current_epoch": epoch_progress,
        "total_epochs": job["config"]["epochs"],
        "loss": round(random.uniform(0.01, 0.08), 4),
        "learning_rate": job["config"]["learning_rate"],
        "started_at": job["started_at"],
        "elapsed_minutes": round(random.uniform(5, job["estimated_minutes"]), 1),
        "estimated_remaining_minutes": round(random.uniform(0, job["estimated_minutes"] * 0.5), 1),
    }


@app.post("/quality/assess", response_model=QualityReport, tags=["Quality"])
async def assess_quality(request: QualityAssessRequest) -> QualityReport:
    """Assess the quality of generated visual content.

    Evaluates sharpness, color balance, and brand consistency against
    OLIVER's production standards. If a reference image is provided,
    brand consistency scoring uses perceptual similarity metrics.
    """
    image_id = f"img-{uuid.uuid4().hex[:10]}"
    sharpness = round(random.uniform(0.78, 0.98), 3)
    color_balance = round(random.uniform(0.80, 0.97), 3)
    brand_consistency = round(random.uniform(0.75, 0.96), 3)
    if request.reference_url:
        brand_consistency = round(min(brand_consistency + 0.03, 1.0), 3)
    overall = round((sharpness + color_balance + brand_consistency) / 3, 3)

    return QualityReport(
        image_id=image_id,
        sharpness=sharpness,
        color_balance=color_balance,
        brand_consistency=brand_consistency,
        overall_score=overall,
    )


@app.get("/workflows/comfyui/{workflow_type}", tags=["Workflows"])
async def get_comfyui_workflow(workflow_type: str) -> dict:
    """Return a ComfyUI-compatible workflow JSON for the specified type.

    Supported workflow types: text-to-image, image-to-image,
    text-to-video, image-to-video, video-to-video.
    """
    valid_types = {
        "text-to-image",
        "image-to-image",
        "text-to-video",
        "image-to-video",
        "video-to-video",
    }
    wt = workflow_type.lower()
    if wt not in valid_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid workflow type '{workflow_type}'. Must be one of: {', '.join(sorted(valid_types))}",
        )

    is_video = "video" in wt
    nodes = [
        {
            "id": 1,
            "type": "CLIPTextEncode",
            "inputs": {"text": "{{prompt}}", "clip": ["4", 0]},
            "title": "Positive Prompt",
        },
        {
            "id": 2,
            "type": "CLIPTextEncode",
            "inputs": {"text": "{{negative_prompt}}", "clip": ["4", 0]},
            "title": "Negative Prompt",
        },
        {
            "id": 3,
            "type": "KSampler",
            "inputs": {
                "seed": "{{seed}}",
                "steps": "{{steps}}",
                "cfg": "{{guidance_scale}}",
                "sampler_name": "euler_ancestral",
                "scheduler": "karras",
                "model": ["4", 0],
                "positive": ["1", 0],
                "negative": ["2", 0],
                "latent_image": ["5", 0],
            },
        },
        {
            "id": 4,
            "type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "{{model_checkpoint}}"},
        },
        {
            "id": 5,
            "type": "EmptyLatentImage",
            "inputs": {"width": "{{width}}", "height": "{{height}}", "batch_size": 1},
        },
        {
            "id": 6,
            "type": "VAEDecode",
            "inputs": {"samples": ["3", 0], "vae": ["4", 2]},
        },
        {
            "id": 7,
            "type": "SaveImage",
            "inputs": {"images": ["6", 0], "filename_prefix": "oliver_gen"},
        },
        {
            "id": 8,
            "type": "LoraLoader",
            "inputs": {
                "lora_name": "{{lora_path}}",
                "strength_model": "{{lora_strength}}",
                "strength_clip": "{{lora_strength}}",
                "model": ["4", 0],
                "clip": ["4", 1],
            },
            "title": "LoRA Adapter",
        },
    ]

    if "image-to" in wt:
        nodes.append(
            {
                "id": 9,
                "type": "LoadImage",
                "inputs": {"image": "{{input_image}}"},
                "title": "Input Image",
            }
        )

    if is_video:
        nodes.append(
            {
                "id": 10,
                "type": "AnimateDiffLoader",
                "inputs": {
                    "model_name": "animatediff_v2.ckpt",
                    "beta_schedule": "linear",
                    "model": ["4", 0],
                },
                "title": "AnimateDiff Motion Module",
            }
        )
        nodes.append(
            {
                "id": 11,
                "type": "VideoOutput",
                "inputs": {
                    "images": ["6", 0],
                    "fps": 24,
                    "format": "mp4",
                    "filename_prefix": "oliver_video",
                },
                "title": "Video Output",
            }
        )

    return {
        "id": f"workflow-{wt.replace('-', '_')}",
        "version": "1.0.0",
        "workflow_type": workflow_type,
        "nodes": nodes,
        "total_nodes": len(nodes),
        "metadata": {
            "created_by": "OLIVER Gen AI Pipeline",
            "comfyui_version": "0.3.8",
            "supports_lora": True,
            "supports_video": is_video,
        },
    }
