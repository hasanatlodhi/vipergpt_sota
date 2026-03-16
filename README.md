# ViperGPT SOTA — Enhanced Visual Reasoning System

An extended version of [ViperGPT](https://github.com/cvlab-columbia/viper) that adds adaptive tool selection, multi-model verification, multi-image reasoning, chart understanding, counterfactual reasoning, video temporal reasoning, and motion-aware tracking with optical flow. The system uses an LLM (GPT-4o-mini) to generate Python programs that orchestrate vision models (GroundingDINO, SmolVLM, CLIP, YOLO12, UniChart, RAFT) to answer natural-language queries about images and videos.

---

## Demo

<p align="center">
  <a href="https://viper.cs.columbia.edu/static/videos/teaser_web.mp4">
    <img src="https://viper.cs.columbia.edu/static/videos/teaser_web.png" width="800">
  </a>
</p>

<p align="center">
  ▶️ <b>Click the image above to watch the demo video</b>
</p>



---

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Installation](#installation)
3. [Configuration](#configuration)
4. [Features & Usage](#features--usage)
   - [Single Image QA (Batch Mode)](#1-single-image-qa-batch-mode)
   - [Adaptive Tool Selection](#2-adaptive-tool-selection)
   - [Multi-Model Verification](#3-multi-model-verification)
   - [Multi-Image Reasoning](#4-multi-image-reasoning)
   - [Chart & Diagram QA](#5-chart--diagram-qa)
   - [Counterfactual Visual Reasoning](#6-counterfactual-visual-reasoning)
   - [Video / Temporal Reasoning](#7-video--temporal-reasoning)
   - [Motion-Aware Tracking with RAFT](#8-motion-aware-tracking-with-raft)
   - [NExT-QA Evaluation](#9-next-qa-evaluation)
5. [Project Structure](#project-structure)
6. [Troubleshooting](#troubleshooting)

---

## Prerequisites

| Requirement | Details |
|-------------|---------|
| **OS** | Linux (tested on Ubuntu) |
| **GPU** | NVIDIA GPU with ≥16 GB VRAM |
| **CUDA** | 11.6+ |
| **Conda** | Miniconda or Anaconda |
| **OpenAI API Key** | Required for code generation (GPT-4o-mini) and LLM reasoning |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/hasanatahmedmehmood/vipergpt_sota.git
cd vipergpt_sota
```

### 2. Create the conda environment

```bash
conda create -n vipergpt python=3.10 -y
conda activate vipergpt
```

### 3. Install PyTorch (CUDA 11.6)

```bash
conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 pytorch-cuda=11.6 -c pytorch -c nvidia
```

### 4. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 5. Download pretrained model weights

```bash
bash download_models.sh
```

This downloads X-VLM, TCL, and InSPyReNet weights into `pretrained_models/`.

**GroundingDINO weights** — download manually and place in the project root:

```bash
# SwinT (smaller, faster)
wget -q https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth

# SwinB (larger, more accurate)
wget -q https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha2/groundingdino_swinb_cogcoor.pth
```

**YOLO12 weights** (for video tracking):

```bash
# Will auto-download on first use, or download manually:
wget -q https://github.com/sunsmarterjie/yolov12/releases/download/v1.0/yolo12l.pt
```

### 6. Set your OpenAI API key

Create a file called `api.key` in the project root:

```bash
echo "sk-your-openai-api-key-here" > api.key
```

---

## Configuration

All settings live in `configs/base_config.yaml`. To override any setting without editing the base config, add your changes to `configs/my_config.yaml`:

```yaml
# configs/my_config.yaml
multiprocessing: False
path_pretrained_models: './pretrained_models'
dataset:
    data_path: 'data'
    input_type: 'image'       # 'image' or 'video'
smolvlm_half_precision: True  # Use fp16 for SmolVLM (saves VRAM)
```

Key settings:

| Setting | Default | Description |
|---------|---------|-------------|
| `dataset.input_type` | `image` | Set to `video` for video queries |
| `dataset.data_path` | `data` | Path to your data folder |
| `codex.model` | `gpt-4o-mini` | LLM used for code generation |
| `load_models.grounding_dino` | `True` | Enable GroundingDINO object detection |
| `load_models.smolvlm` | `True` | Enable SmolVLM visual QA |
| `load_models.yolo_tracker` | `True` | Enable YOLO12 video tracking |
| `load_models.unichart` | `True` | Enable UniChart for chart QA |
| `verify_ensemble.enabled` | `False` | Enable multi-model ensemble verification |
| `smolvlm_half_precision` | `True` | Use fp16 for SmolVLM |

Pass your config when running:

```bash
CONFIG_NAMES=my_config python main_batch.py
```

---

## Features & Usage

Below is a description of each feature we added on top of the original ViperGPT, the script(s) that implement it, and how to run it.

### 1. Single Image QA (Batch Mode)

**Script:** `main_batch.py`

This is the main entry point inherited from original ViperGPT. It reads queries from a CSV, generates a Python program per query using the LLM, executes it against the image using the loaded vision models, and saves results.

**Setup:**

Place images in `data/images/` and edit `data/queries.csv`:

```csv
index,sample_id,possible_answers,query_type,query,answer,image_name
0,0,,,how many cars are in the image?,,cars.png
1,1,,,what color is the dog?,,dog.jpeg
```

**Run:**

```bash
conda activate vipergpt
CONFIG_NAMES=my_config python main_batch.py
```

Results are saved to `results/results_0.csv`.

You can also use the interactive notebook `main_simple.ipynb` for single-image exploration:

```python
from main_simple_lib import *

im = load_image('data/images/towers.png')
code = get_code('how many buildings are in the image?', input_type='image')
result = execute_code(code, im)
print(result)
```

---

### 2. Adaptive Tool Selection

**Script:** `query_analyzer.py` (called automatically by `main_batch.py`)

Instead of loading all vision models at startup (which wastes GPU memory), the system analyzes each query using GPT-4o-mini to predict which models are actually needed, and loads only those.

**How it works:**

1. Before executing a batch, `main_batch.py` calls `analyze_required_models(query)` for each query in the batch.
2. The analyzer sends the query to GPT-4o-mini with a prompt listing all available models and their purposes.
3. GPT returns a JSON list of required model names (e.g., `["grounding_dino", "smolvlm"]`).
4. As a fallback, the generated code is also parsed (`analyze_code_for_models`) to catch any additional model calls.
5. Only the union of needed models is loaded via `load_required_models()`.

**This happens automatically** — no extra flags needed. When you run `main_batch.py`, tool selection is already active.

**Example log output:**

```
[QueryAnalyzer] Query: "How many dogs are in the image?"
[QueryAnalyzer] Required models: ['grounding_dino', 'smolvlm']
```

---

### 3. Multi-Model Verification

**Config flag:** `verify_ensemble.enabled: True` in `configs/my_config.yaml`

When enabled, object detection and property verification use multiple models and aggregate their results instead of relying on a single model.

**How it works:**

1. For object detection (`ImagePatch.find`), the system runs multiple detectors (e.g., GroundingDINO + YOLO) on the same image.
2. Detections are merged using IoU-based matching and filtered by the configured strategy.
3. For property verification (`ImagePatch.verify_property`), multiple models (e.g., CLIP + SmolVLM) vote on whether the property holds.

**Available strategies:** `majority`, `any`, `all`

**To enable**, add this to `configs/my_config.yaml`:

```yaml
verify_ensemble:
    enabled: True
    detection_models: [grounding_dino, yolo_tracker]
    property_models: [clip, smolvlm]
    strategy: majority
    ensemble_iou: 0.5
```

Then run `main_batch.py` as normal — ensembling is applied transparently.

---

### 4. Multi-Image Reasoning

**Script:** `multi_image_query.py`

Answers questions that require comparing or combining information from multiple images (e.g., "Which image has more cars?").

**How it works:**

1. Each image is processed independently using GroundingDINO (object detection) and SmolVLM (scene description).
2. Per-image summaries (object counts + scene description) are collected.
3. All summaries are sent to the LLM, which compares them and produces a final answer.

**Run from command line:**

```bash
python multi_image_query.py "Which image has more cars, and by how many?" \
    --images data/images/street1.jpg data/images/street2.jpg
```

**Optional flags:**

```bash
# Provide explicit object labels instead of auto-inference
python multi_image_query.py "Which photo has more people?" \
    --images data/images/a.jpg data/images/b.jpg \
    --objects person people

# Print full JSON output
python multi_image_query.py "Compare these scenes" \
    --images data/images/a.jpg data/images/b.jpg \
    --json
```

**Python API:**

```python
from multi_image_query import answer_cross_image_query

result = answer_cross_image_query(
    query="Which image contains more bicycles?",
    images=["data/images/img1.jpg", "data/images/img2.jpg"],
)
print(result["final_answer"])
```

---

### 5. Chart & Diagram QA

**Handled by:** `main_batch.py` + `query_analyzer.py` + UniChart model in `vision_models.py`

When the query mentions chart-related terms (e.g., "bar chart", "x-axis", "graph", "plot"), the system automatically loads the UniChart model and routes the query to it.

**How it works:**

1. `query_analyzer.py` detects chart-related keywords via regex and GPT analysis.
2. The UniChart model (`ahmed-masry/unichart-chartqa-960`) is loaded.
3. UniChart extracts values, labels, and relationships from the chart image.
4. The extracted information is passed to the LLM for final answer generation.

**To use**, simply put your chart/diagram image in `data/images/`, write a chart-related query in `data/queries.csv`, and run:

```bash
CONFIG_NAMES=my_config python main_batch.py
```

**Example query:**

```csv
0,0,,,What is the value of the tallest bar in the chart?,,sales_chart.png
```

---

### 6. Counterfactual Visual Reasoning

**Script:** `counterfactual_visual_reasoning.py` (also integrated into `main_batch.py`)

Answers hypothetical "what if" questions about images, such as "If one car was removed, would there still be more cars than buses?"

**How it works:**

1. Objects are detected and counted using GroundingDINO to build a structured scene representation.
2. The counterfactual change is extracted from the query (e.g., "remove 1 car").
3. The scene description is modified according to the hypothetical change.
4. The modified scene is sent to the LLM to reason about the counterfactual outcome.

**Automatic routing:** When `main_batch.py` detects a counterfactual query (keywords like "if ... removed", "what if ... without"), it automatically routes that sample through the counterfactual pipeline.

**Run standalone:**

```bash
python counterfactual_visual_reasoning.py \
    "If one car was removed, would there still be more cars than buses?" \
    --image data/images/street.jpg
```

**With explicit parameters:**

```bash
python counterfactual_visual_reasoning.py \
    "How many dogs would remain?" \
    --image data/images/park.jpg \
    --objects dog person bench \
    --remove-object dog \
    --remove-count 1
```

**Full JSON output:**

```bash
python counterfactual_visual_reasoning.py \
    "Would a bicycle still be visible if one bicycle was removed?" \
    --image data/images/road.jpg \
    --json
```

**Python API:**

```python
from counterfactual_visual_reasoning import answer_counterfactual_query

result = answer_counterfactual_query(
    query="If one person is removed, who is left near the table?",
    image="data/images/scene.jpg",
    counterfactual_change={"action": "remove", "object": "person", "count": 1},
)
print(result["final_answer"])
```

---

### 7. Video / Temporal Reasoning

**Script:** `video_query.py`

Answers questions about videos by combining YOLO12+ByteTrack object tracking with per-frame visual analysis and LLM aggregation.

**How it works:**

1. Frames are extracted from the video at a configurable FPS rate.
2. YOLO12 with ByteTrack runs on the full video for persistent object tracking (same object keeps the same ID across frames).
3. Each sampled frame is also analyzed by the ViperGPT code-generation pipeline (GroundingDINO + SmolVLM).
4. Tracking data and per-frame results are combined and sent to the LLM for a final aggregated answer.
5. For motion-related queries (e.g., "how many cars pass by"), the system classifies each tracked object as MOVING or STATIC and only counts moving objects.

**Run from command line:**

```bash
# Basic video question answering
python video_query.py path/to/video.mp4 "How many people cross the street?"

# Track a specific object
python video_query.py path/to/video.mp4 "What does the dog do?" --object dog

# Adjust frame sampling
python video_query.py path/to/video.mp4 "Describe what happens" --fps 2.0 --max-frames 30

# Disable YOLO tracking (frame-by-frame VQA only)
python video_query.py path/to/video.mp4 "What color is the car?" --no-tracking
```

**Available modes:**

| Mode | Command | Description |
|------|---------|-------------|
| `query` (default) | `python video_query.py video.mp4 "question"` | Full pipeline: tracking + per-frame VQA + LLM aggregation |
| `track` | `python video_query.py video.mp4 --mode track` | Only run YOLO12 + ByteTrack tracking |
| `count` | `python video_query.py video.mp4 --mode count -o person` | Count unique instances of an object |
| `moments` | `python video_query.py video.mp4 --mode moments -o car` | Find when an object appears/disappears |
| `save` | `python video_query.py video.mp4 --mode save` | Save tracking results to JSON |

**Flag reference:**

| Flag | Default | Description |
|------|---------|-------------|
| `--mode` | `query` | Operation mode (see above) |
| `--object`, `-o` | None | Target object to focus tracking on |
| `--fps` | `2.0` | Frames per second to sample |
| `--max-frames` | `30` | Maximum frames to process |
| `--no-tracking` | False | Disable YOLO tracking |
| `--output-dir` | `yolo_outputs` | Directory for saved results |
| `--quiet`, `-q` | False | Suppress verbose output |
| `--no-save` | False | Don't save results to CSV |

**Batch mode with videos:** Set `input_type: video` in your config and place videos in `data/videos/`:

```yaml
# configs/my_config.yaml
dataset:
    data_path: 'data'
    input_type: 'video'
```

```bash
CONFIG_NAMES=my_config python main_batch.py
```

---

### 8. Motion-Aware Tracking with RAFT

**Script:** `motion_aware_video_query.py`

A separate pipeline for fine-grained motion analysis. Instead of YOLO tracking, this uses GroundingDINO for open-vocabulary detection combined with RAFT optical flow for precise motion estimation and bounding-box propagation.

**How it works:**

1. The target object phrase is extracted from the query using the LLM (or specified manually with `--target`).
2. GroundingDINO detects the object in the first frame.
3. RAFT computes dense optical flow between consecutive frames.
4. Bounding boxes are propagated forward using the average flow vector inside each box.
5. GroundingDINO re-detects every N frames to correct drift and pick up new objects.
6. Per-frame tracking evidence (box positions, motion magnitudes) is collected.
7. All evidence is sent to the LLM for final answer generation.

**When to use this vs `video_query.py`:**

- Use `video_query.py` for general video QA — it is faster and covers most use cases.
- Use `motion_aware_video_query.py` when you need precise motion analysis, want open-vocabulary detection (detect any object by text description, not just COCO classes), or need optical-flow-based tracking.

**Run from command line:**

```bash
# Basic usage (target object auto-extracted from query)
python motion_aware_video_query.py video.mp4 "How many red cars pass through the intersection?"

# Specify target object manually
python motion_aware_video_query.py video.mp4 "How many people cross?" --target person

# Adjust parameters
python motion_aware_video_query.py video.mp4 "What happens?" \
    --fps 2.0 \
    --max-frames 60 \
    --redetect-interval 5 \
    --box-threshold 0.30

# Save detailed results to JSON
python motion_aware_video_query.py video.mp4 "Count the passing vehicles" \
    --save-json results/motion_result.json
```

**Flag reference:**

| Flag | Default | Description |
|------|---------|-------------|
| `--target`, `-t` | auto | Override auto-extracted target object phrase |
| `--fps` | `2.0` | Frame sampling rate |
| `--max-frames` | `60` | Max frames to extract |
| `--redetect-interval` | `5` | Re-run GroundingDINO every N frames |
| `--box-threshold` | `0.30` | GroundingDINO confidence threshold |
| `--device` | `cuda:0` | CUDA device |
| `--quiet`, `-q` | False | Suppress verbose output |
| `--save-json` | None | Save full results to JSON file |

---

### 9. NExT-QA Evaluation

**Script:** `evaluate_nextqa_yolo_tracking.py`

Evaluates the video pipeline on the [NExT-QA](https://doc-doc.github.io/docs/nextqa.html) benchmark. For each sample, it runs the video pipeline (`video_query.py`), then uses an LLM-based semantic judge to compare the predicted answer against the ground truth.

**How it works:**

1. Loads NExT-QA annotations (CSV, Parquet, or JSONL).
2. Maps video IDs to video files in the specified directory.
3. Runs `query_video_with_tracking()` on each sample.
4. An LLM judge compares the predicted answer to the ground truth and outputs a correctness score.
5. Results are saved as a per-row CSV and an aggregate summary JSON, broken down by question type (temporal, causal, descriptive).

**Run:**

```bash
python evaluate_nextqa_yolo_tracking.py \
    --annotations path/to/nextqa/val.csv \
    --videos-dir path/to/nextqa/videos/ \
    --sample-limit 50 \
    --fps 2.0 \
    --max-frames 30
```

**Key flags:**

| Flag | Default | Description |
|------|---------|-------------|
| `--annotations` | (required) | Path to NExT-QA annotation file or directory |
| `--videos-dir` | (required) | Directory containing NExT-QA videos |
| `--sample-limit` | None | Limit to first N samples (useful for testing) |
| `--start-index` | `0` | Start from this row in annotations |
| `--fps` | `2.0` | Frame sampling rate |
| `--max-frames` | `30` | Max frames per video |
| `--disable-tracking` | False | Run without YOLO tracking |
| `--infer-targets-from-question` | False | Auto-infer tracked objects from question text |
| `--output-csv` | `results/nextqa_video_pipeline_eval_rows.csv` | Per-row results |
| `--output-json` | `results/nextqa_video_pipeline_eval_summary.json` | Summary JSON |

**Output example** (`summary.json`):

```json
{
  "summary": {
    "rows_total": 50,
    "rows_pipeline_success": 47,
    "accuracy_llm_judge": 0.62,
    "by_question_type": {
      "TC": {"accuracy_llm_judge": 0.58},
      "DC": {"accuracy_llm_judge": 0.70}
    }
  }
}
```

---

## Quick Reference — Which Script to Use

| Task | Script | Example |
|------|--------|---------|
| Single image QA (batch) | `main_batch.py` | `CONFIG_NAMES=my_config python main_batch.py` |
| Single image QA (notebook) | `main_simple.ipynb` | Open in Jupyter |
| Multi-image comparison | `multi_image_query.py` | `python multi_image_query.py "query" --images a.jpg b.jpg` |
| Chart / diagram QA | `main_batch.py` | Put chart image in data, write chart query in CSV |
| Counterfactual reasoning | `counterfactual_visual_reasoning.py` | `python counterfactual_visual_reasoning.py "query" --image img.jpg` |
| Video QA (YOLO tracking) | `video_query.py` | `python video_query.py video.mp4 "query"` |
| Video QA (RAFT optical flow) | `motion_aware_video_query.py` | `python motion_aware_video_query.py video.mp4 "query"` |
| NExT-QA benchmark evaluation | `evaluate_nextqa_yolo_tracking.py` | `python evaluate_nextqa_yolo_tracking.py --annotations val.csv --videos-dir videos/` |

---

## Project Structure

```
├── main_batch.py                        # Main entry point for batch image/video QA
├── main_simple_lib.py                   # Helper functions for interactive notebook usage
├── main_simple.ipynb                    # Jupyter notebook for single-image exploration
│
├── video_query.py                       # Video QA with YOLO12 + ByteTrack tracking
├── motion_aware_video_query.py          # Video QA with GroundingDINO + RAFT optical flow
├── multi_image_query.py                 # Cross-image comparison and reasoning
├── counterfactual_visual_reasoning.py   # Counterfactual "what if" reasoning on images
│
├── query_analyzer.py                    # Adaptive tool selection (predicts required models)
├── image_patch.py                       # ImagePatch API (used by generated code)
├── video_segment.py                     # VideoSegment API (used by generated code)
├── vision_models.py                     # All model wrappers (GroundingDINO, SmolVLM, CLIP, UniChart, etc.)
├── vision_processes.py                  # Model loading, process management, and selective loading
├── utils.py                             # Utility functions
│
├── evaluate_nextqa_yolo_tracking.py     # NExT-QA benchmark evaluation script
│
├── configs/
│   ├── base_config.yaml                 # Master configuration (all defaults)
│   └── my_config.yaml                   # Your overrides (edit this)
│
├── data/
│   ├── queries.csv                      # Your queries (edit this)
│   ├── images/                          # Place your images here
│   └── videos/                          # Place your videos here
│
├── prompts/                             # LLM prompt templates for code generation
├── datasets/                            # Dataset loaders
├── base_models/                         # Vision model implementations
├── GroundingDINO/                       # GroundingDINO submodule
│
├── results/                             # Output directory for results CSVs and JSONs
├── yolo_outputs/                        # Output directory for YOLO tracking results
│
├── download_models.sh                   # Model weight downloader
├── requirements.txt                     # Python dependencies
└── api.key                              # Your OpenAI API key (not tracked by git)
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| **CUDA out of memory** | Enable `smolvlm_half_precision: True` in config; reduce `dataset.batch_size`; disable unused models in `load_models` |
| **OpenAI API errors** | Verify `api.key` contains a valid key; check your API quota |
| **GroundingDINO weights not found** | Download `.pth` files to the project root (see Installation step 5) |
| **Video decoding errors** | Install `decord`: `pip install decord==0.6.0`; ensure video is H.264 encoded |
| **Slow on first run** | SmolVLM and CLIP download from HuggingFace on first use — this is normal |
| **`query_analyzer` errors** | Ensure GPT API access works; the analyzer is optional — set all models to `True` in `load_models` to skip it |
| **RAFT not available** | `motion_aware_video_query.py` requires torchvision with RAFT support; if unavailable it falls back to OpenCV Farneback optical flow |
| **UniChart model download** | UniChart (`ahmed-masry/unichart-chartqa-960`) downloads from HuggingFace on first chart query |



## Acknowledgements

This project is **inspired by and built upon the original ViperGPT project**:

- **ViperGPT: Visual Inference via Python Execution for Reasoning**
- Repository: https://github.com/cvlab-columbia/viper
  
We thank the original authors for releasing their code and enabling further research and experimentation.
If you use this repository in academic work, please also cite the original ViperGPT paper.
