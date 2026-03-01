"""
Gen AI Visual Content Pipeline - Streamlit Dashboard
=====================================================
Interactive dashboard for monitoring and managing AI visual content generation
pipelines, including text-to-image, image-to-image, text-to-video, and
video-to-video workflows with LoRA fine-tuning support.

Built for OLIVER's creative production workflows.
"""

import json
import time
import datetime
import random

import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Gen AI Visual Content Pipeline",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Deterministic seed for reproducible simulated data within a session
# ---------------------------------------------------------------------------
if "sim_seed" not in st.session_state:
    st.session_state.sim_seed = 42
np.random.seed(st.session_state.sim_seed)
random.seed(st.session_state.sim_seed)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
WORKFLOW_TYPES = [
    "Text-to-Image",
    "Image-to-Image",
    "Text-to-Video",
    "Image-to-Video",
    "Video-to-Video",
]

MODEL_OPTIONS = ["SDXL", "SD 1.5", "Custom LoRA"]

RESOLUTIONS = [
    "512x512",
    "768x768",
    "1024x1024",
    "1024x576",
    "576x1024",
    "1280x720",
    "1920x1080",
]


# ---------------------------------------------------------------------------
# Helper: generate simulated data
# ---------------------------------------------------------------------------
def _generate_batch_jobs(n: int = 12) -> pd.DataFrame:
    """Return a DataFrame of simulated batch generation jobs."""
    statuses = ["completed", "running", "queued"]
    weights = [0.5, 0.3, 0.2]
    prompts = [
        "Luxury watch on marble surface, cinematic lighting",
        "Sneaker product shot, studio backdrop, 8K",
        "Perfume bottle with water splash, dramatic shadows",
        "Cosmetics flat-lay, pastel tones, editorial style",
        "Car interior detail shot, leather texture, warm tones",
        "Fashion model in urban setting, golden hour",
        "Food photography, artisan bread, rustic table",
        "Tech gadget on gradient background, minimalist",
        "Jewelry close-up, bokeh background, warm light",
        "Architectural interior, Scandinavian design",
        "Athletic wear action shot, dynamic pose",
        "Beverage can floating with ice cubes, splash effect",
    ]
    rows = []
    for i in range(n):
        status = random.choices(statuses, weights=weights, k=1)[0]
        progress = (
            100
            if status == "completed"
            else random.randint(10, 90)
            if status == "running"
            else 0
        )
        rows.append(
            {
                "Job ID": f"job-{1000 + i}",
                "Prompt": prompts[i % len(prompts)],
                "Workflow": random.choice(WORKFLOW_TYPES),
                "Model": random.choice(MODEL_OPTIONS),
                "Status": status,
                "Progress (%)": progress,
                "Images": random.randint(1, 16),
                "Created": (
                    datetime.datetime.now()
                    - datetime.timedelta(minutes=random.randint(5, 600))
                ).strftime("%Y-%m-%d %H:%M"),
                "Duration (s)": round(random.uniform(8, 120), 1)
                if status == "completed"
                else "-",
            }
        )
    return pd.DataFrame(rows)


def _generate_model_registry() -> pd.DataFrame:
    """Return a DataFrame of available models and LoRA adapters."""
    records = [
        {
            "Name": "SDXL Base 1.0",
            "Type": "Base Model",
            "Base Model": "SDXL",
            "Training Date": "2024-11-01",
            "Dataset Size": "2.3B images",
            "Quality Score": 0.92,
            "Status": "active",
        },
        {
            "Name": "SD 1.5",
            "Type": "Base Model",
            "Base Model": "SD 1.5",
            "Training Date": "2024-06-15",
            "Dataset Size": "1.8B images",
            "Quality Score": 0.85,
            "Status": "active",
        },
        {
            "Name": "oliver-brand-lora-v3",
            "Type": "LoRA Adapter",
            "Base Model": "SDXL",
            "Training Date": "2025-03-10",
            "Dataset Size": "4,200 images",
            "Quality Score": 0.94,
            "Status": "active",
        },
        {
            "Name": "product-photography-lora",
            "Type": "LoRA Adapter",
            "Base Model": "SDXL",
            "Training Date": "2025-02-22",
            "Dataset Size": "8,500 images",
            "Quality Score": 0.91,
            "Status": "active",
        },
        {
            "Name": "fashion-editorial-lora",
            "Type": "LoRA Adapter",
            "Base Model": "SDXL",
            "Training Date": "2025-01-18",
            "Dataset Size": "6,100 images",
            "Quality Score": 0.89,
            "Status": "active",
        },
        {
            "Name": "automotive-lora-v2",
            "Type": "LoRA Adapter",
            "Base Model": "SD 1.5",
            "Training Date": "2024-12-05",
            "Dataset Size": "3,800 images",
            "Quality Score": 0.87,
            "Status": "deprecated",
        },
        {
            "Name": "food-styling-lora",
            "Type": "LoRA Adapter",
            "Base Model": "SDXL",
            "Training Date": "2025-04-01",
            "Dataset Size": "5,300 images",
            "Quality Score": 0.93,
            "Status": "training",
        },
    ]
    return pd.DataFrame(records)


def _generate_quality_history(days: int = 60) -> pd.DataFrame:
    """Return daily quality metrics over the given number of days."""
    dates = pd.date_range(end=datetime.date.today(), periods=days, freq="D")
    base = 0.82
    rows = []
    for i, d in enumerate(dates):
        trend = 0.10 * (i / days)
        noise = np.random.normal(0, 0.02)
        score = min(max(base + trend + noise, 0.60), 1.00)
        rows.append(
            {
                "Date": d,
                "Quality Score": round(score, 3),
                "Brand Consistency": round(min(max(score + np.random.normal(0, 0.015), 0.60), 1.00), 3),
                "Production Accuracy": round(min(max(score + np.random.normal(0.01, 0.02), 0.60), 1.00), 3),
                "Workflow": random.choice(WORKFLOW_TYPES),
            }
        )
    return pd.DataFrame(rows)


def _sample_comfyui_workflow(workflow_type: str) -> dict:
    """Return a representative ComfyUI workflow JSON for the given type."""
    base_workflow = {
        "id": f"workflow-{workflow_type.lower().replace('-', '_')}",
        "version": "1.0.0",
        "nodes": [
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
                "inputs": {
                    "width": "{{width}}",
                    "height": "{{height}}",
                    "batch_size": 1,
                },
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
        ],
        "metadata": {
            "workflow_type": workflow_type,
            "created_by": "OLIVER Gen AI Pipeline",
            "comfyui_version": "0.3.8",
        },
    }

    if "LoRA" in workflow_type or True:
        base_workflow["nodes"].append(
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
            }
        )

    if "Video" in workflow_type:
        base_workflow["nodes"].append(
            {
                "id": 9,
                "type": "AnimateDiffLoader",
                "inputs": {
                    "model_name": "animatediff_v2.ckpt",
                    "beta_schedule": "linear",
                    "model": ["4", 0],
                },
                "title": "AnimateDiff Motion Module",
            }
        )
        base_workflow["nodes"].append(
            {
                "id": 10,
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

    return base_workflow


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.image(
    "https://via.placeholder.com/280x60?text=OLIVER+Gen+AI",
    use_container_width=True,
)
st.sidebar.title("Pipeline Controls")

workflow_type = st.sidebar.selectbox("Workflow Type", WORKFLOW_TYPES)
model_choice = st.sidebar.selectbox("Model", MODEL_OPTIONS)

st.sidebar.subheader("Generation Parameters")
num_steps = st.sidebar.slider("Inference Steps", min_value=10, max_value=150, value=30)
guidance_scale = st.sidebar.slider(
    "Guidance Scale (CFG)", min_value=1.0, max_value=20.0, value=7.5, step=0.5
)
seed = st.sidebar.number_input("Seed (-1 for random)", value=-1, step=1)
resolution = st.sidebar.selectbox("Resolution", RESOLUTIONS, index=2)

st.sidebar.subheader("LoRA Settings")
lora_path = st.sidebar.text_input(
    "LoRA Weight Path", value="models/lora/oliver-brand-lora-v3.safetensors"
)
lora_strength = st.sidebar.slider(
    "LoRA Strength", min_value=0.0, max_value=1.0, value=0.75, step=0.05
)

# ---------------------------------------------------------------------------
# Main content area
# ---------------------------------------------------------------------------
st.title("Gen AI Visual Content Pipeline")
st.caption("OLIVER Creative Agency - AI-Powered Visual Production")

tab_generate, tab_batch, tab_registry, tab_quality, tab_comfyui = st.tabs(
    [
        "Generate",
        "Batch Jobs",
        "Model Registry",
        "Quality Dashboard",
        "ComfyUI Workflows",
    ]
)

# ---- Tab 1: Generate -----------------------------------------------------
with tab_generate:
    st.header("Single Generation")
    col_input, col_output = st.columns([1, 1])

    with col_input:
        prompt = st.text_area(
            "Prompt",
            value="A luxury perfume bottle on a reflective marble surface, dramatic studio lighting, 8K, product photography",
            height=100,
        )
        negative_prompt = st.text_area(
            "Negative Prompt",
            value="blurry, low quality, watermark, text, deformed, ugly",
            height=70,
        )

        st.markdown(
            f"**Workflow:** {workflow_type} &nbsp;|&nbsp; **Model:** {model_choice} "
            f"&nbsp;|&nbsp; **Resolution:** {resolution}"
        )

        generate_clicked = st.button("Generate", type="primary", use_container_width=True)

    with col_output:
        if generate_clicked:
            progress_bar = st.progress(0, text="Initializing pipeline...")
            for step in range(num_steps):
                pct = int((step + 1) / num_steps * 100)
                if step < num_steps * 0.1:
                    label = "Loading model checkpoint..."
                elif step < num_steps * 0.2:
                    label = "Encoding prompts with CLIP..."
                elif step < num_steps * 0.85:
                    label = f"Denoising step {step + 1}/{num_steps}..."
                else:
                    label = "VAE decode & post-processing..."
                progress_bar.progress(pct, text=label)
                time.sleep(0.04)
            progress_bar.progress(100, text="Complete!")

            # Display a placeholder result
            w, h = map(int, resolution.split("x"))
            placeholder = np.random.randint(80, 200, (h // 4, w // 4, 3), dtype=np.uint8)
            st.image(
                placeholder,
                caption=f"Generated | {workflow_type} | {model_choice} | seed={seed}",
                use_container_width=True,
            )
            st.success(
                f"Generation complete in {round(random.uniform(6, 25), 1)}s "
                f"| Quality score: {round(random.uniform(0.85, 0.97), 2)}"
            )
        else:
            st.info("Configure parameters in the sidebar and click **Generate** to start.")

# ---- Tab 2: Batch Jobs ---------------------------------------------------
with tab_batch:
    st.header("Batch Generation Jobs")

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Total Jobs", 47)
    col_m2.metric("Completed", 32)
    col_m3.metric("Running", 9)
    col_m4.metric("Queued", 6)

    batch_df = _generate_batch_jobs(12)

    for _, row in batch_df.iterrows():
        with st.container(border=True):
            c1, c2, c3, c4, c5 = st.columns([1.5, 3, 1.5, 1.5, 1.5])
            c1.markdown(f"**{row['Job ID']}**")
            c2.markdown(row["Prompt"][:60] + ("..." if len(row["Prompt"]) > 60 else ""))
            status_color = {
                "completed": "green",
                "running": "orange",
                "queued": "gray",
            }[row["Status"]]
            c3.markdown(
                f":{status_color}[{row['Status'].upper()}]"
            )
            c4.markdown(f"{row['Workflow']}")
            c5.markdown(f"{row['Model']}")
            if row["Status"] == "running":
                st.progress(row["Progress (%)"] / 100)

    with st.expander("Raw batch data table"):
        st.dataframe(batch_df, use_container_width=True, hide_index=True)

# ---- Tab 3: Model Registry -----------------------------------------------
with tab_registry:
    st.header("Model & LoRA Registry")
    registry_df = _generate_model_registry()

    col_r1, col_r2, col_r3 = st.columns(3)
    col_r1.metric("Total Models", len(registry_df))
    col_r2.metric(
        "Active LoRAs",
        len(registry_df[(registry_df["Type"] == "LoRA Adapter") & (registry_df["Status"] == "active")]),
    )
    col_r3.metric(
        "Avg Quality",
        round(registry_df["Quality Score"].mean(), 2),
    )

    st.subheader("Base Models")
    st.dataframe(
        registry_df[registry_df["Type"] == "Base Model"].reset_index(drop=True),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("LoRA Adapters")
    st.dataframe(
        registry_df[registry_df["Type"] == "LoRA Adapter"].reset_index(drop=True),
        use_container_width=True,
        hide_index=True,
    )

# ---- Tab 4: Quality Dashboard --------------------------------------------
with tab_quality:
    st.header("Quality Metrics Dashboard")

    quality_df = _generate_quality_history(60)

    # Top-level KPIs
    avg_quality = round(quality_df["Quality Score"].mean(), 3)
    avg_brand = round(quality_df["Brand Consistency"].mean(), 3)
    avg_prod = round(quality_df["Production Accuracy"].mean(), 3)

    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric("Avg Quality Score", avg_quality, delta="+0.04 vs last month")
    kpi2.metric("Brand Consistency", avg_brand, delta="+0.02 vs last month")
    kpi3.metric("Production Accuracy", avg_prod, delta="+0.03 vs last month")

    # Chart: quality over time
    st.subheader("Quality Scores Over Time")
    fig_time = px.line(
        quality_df,
        x="Date",
        y=["Quality Score", "Brand Consistency", "Production Accuracy"],
        labels={"value": "Score", "variable": "Metric"},
        template="plotly_white",
    )
    fig_time.update_layout(yaxis_range=[0.60, 1.00], height=380)
    st.plotly_chart(fig_time, use_container_width=True)

    col_chart1, col_chart2 = st.columns(2)

    # Chart: quality by workflow type
    with col_chart1:
        st.subheader("Quality by Workflow Type")
        workflow_avg = (
            quality_df.groupby("Workflow")["Quality Score"]
            .mean()
            .reset_index()
            .sort_values("Quality Score", ascending=True)
        )
        fig_bar = px.bar(
            workflow_avg,
            x="Quality Score",
            y="Workflow",
            orientation="h",
            template="plotly_white",
            color="Quality Score",
            color_continuous_scale="Tealgrn",
        )
        fig_bar.update_layout(height=350, xaxis_range=[0.70, 1.00])
        st.plotly_chart(fig_bar, use_container_width=True)

    # Chart: quality distribution histogram
    with col_chart2:
        st.subheader("Quality Score Distribution")
        fig_hist = px.histogram(
            quality_df,
            x="Quality Score",
            nbins=25,
            template="plotly_white",
            color_discrete_sequence=["#4C78A8"],
        )
        fig_hist.update_layout(height=350)
        st.plotly_chart(fig_hist, use_container_width=True)

# ---- Tab 5: ComfyUI Workflows --------------------------------------------
with tab_comfyui:
    st.header("ComfyUI Workflow Templates")
    st.markdown(
        "Export and inspect the ComfyUI-compatible workflow JSON for the "
        "currently selected workflow type."
    )

    wf_json = _sample_comfyui_workflow(workflow_type)
    wf_text = json.dumps(wf_json, indent=2)

    st.subheader(f"Workflow: {workflow_type}")
    st.json(wf_json, expanded=True)

    st.download_button(
        label="Export Workflow JSON",
        data=wf_text,
        file_name=f"comfyui_workflow_{workflow_type.lower().replace('-', '_')}.json",
        mime="application/json",
        type="primary",
    )

    st.subheader("Workflow Metadata")
    meta_cols = st.columns(3)
    meta_cols[0].metric("Total Nodes", len(wf_json["nodes"]))
    meta_cols[1].metric("ComfyUI Version", wf_json["metadata"]["comfyui_version"])
    meta_cols[2].metric("Has LoRA Node", "Yes" if any(n["type"] == "LoraLoader" for n in wf_json["nodes"]) else "No")
