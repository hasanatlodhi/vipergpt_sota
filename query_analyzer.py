"""
Query Analyzer Module
Uses GPT API to determine which vision models are required for a given query,
so that only necessary models are loaded onto GPU — saving memory and startup time.
"""

import json
import re
from openai import OpenAI
from configs import config

my_api_key = None
with open('api.key') as f:
    my_api_key = f.read().strip()

_client = OpenAI(api_key=my_api_key)

# Mapping from ImagePatch API methods to the backend models they require
METHOD_TO_MODELS = {
    "find": ["grounding_dino"],                    # Object detection via GroundingDINO
    "exists": ["grounding_dino", "smolvlm"],       # find() + simple_query() confirmation
    "verify_property": ["clip"],         # Property verification via CLIP (default config)
    "best_text_match": ["clip"],         # Text matching via CLIP
    "simple_query": ["smolvlm"],         # Visual QA via SmolVLM
    "llm_query": ["smolvlm"],            # LLM-based QA (uses SmolVLM for image-aware QA)
    "compute_depth": ["depth"],          # Depth estimation via MiDaS
    "best_image_match": ["clip"],        # Image comparison via CLIP
    "_score": ["clip"],                  # Scoring via CLIP
    "distance": [],                      # Pure computation, no model needed
    "crop": [],                          # Pure computation
    "bool_to_yesno": [],                 # String conversion
    "coerce_to_numeric": [],             # String conversion
}


CHART_QUERY_REGEX = re.compile(
    r"\b(chart|charts|graph|graphs|plot|plots|bar\s*chart|line\s*chart|pie\s*chart|"
    r"histogram|scatter\s*plot|axis|axes|x-axis|y-axis|legend|data\s*point|figure|figures)\b",
    re.IGNORECASE,
)

COUNTERFACTUAL_QUERY_REGEX = re.compile(
    r"\b(if|suppose|imagine|hypothetical|counterfactual|what\s+if|would\s+it\s+still|would\s+there\s+still)\b"
    r"[\s\S]{0,120}?\b(remove|removed|without|disappear|disappeared|take\s+away|missing)\b",
    re.IGNORECASE,
)


def is_chart_or_figure_query(query: str) -> bool:
    if not query:
        return False
    return CHART_QUERY_REGEX.search(query) is not None


def is_counterfactual_query(query: str) -> bool:
    if not query:
        return False
    return COUNTERFACTUAL_QUERY_REGEX.search(query) is not None

# All available vision models that can be loaded
ALL_VISION_MODELS = [
    "clip", "grounding_dino", "depth", "smolvlm", "maskrcnn", "owlvit",
    "saliency", "yolo_tracker", "unichart",
    "gpt3_qa", "gpt3_general", "gpt3_guess",
]

ANALYSIS_PROMPT = """You are analyzing a visual question/query to determine which computer vision models are needed.

Available models and what they do:
- "grounding_dino": Object detection - finds and locates objects in images by name. Used when the query needs to FIND or LOCATE specific objects.
- "clip": Image-text similarity scoring, property verification (e.g. color, shape, material), and text matching among options. Used for comparing/classifying/verifying visual properties.
- "smolvlm": Visual question answering - answers questions about image content. Used for descriptive questions about what's in the image.
- "depth": Depth estimation - estimates how far away objects are. Used when the query involves depth, distance from camera, or 3D spatial reasoning.
- "gpt3_qa": Text-based QA for short factual answers. Used for knowledge questions that don't require seeing the image.
- "gpt3_general": General text generation. Used for longer text responses, reasoning, explanations, or video select_answer.
- "maskrcnn": Generic object detection (detects common COCO objects). Rarely needed unless finding all generic "objects".
- "yolo_tracker": YOLO-based detection and video tracking. Used for video analysis or real-time tracking.
- "unichart": Specialized chart/figure question answering. Used when the query asks about plots, bars, legends, axes, or values in charts/figures.

Rules:
1. "codex" is ALWAYS loaded (for code generation) — do NOT include it.
2. Only include models that are actually needed for the query.
3. Most queries need "grounding_dino" (to find objects) and/or "smolvlm" (to answer questions about images).
4. If the query asks about properties/attributes (color, size, shape, material), include "clip".
5. If the query asks about depth or distance from camera, include "depth".
6. If the query requires counting objects, include "grounding_dino" and "smolvlm".
7. If the query is a simple descriptive question (e.g. "what is this?", "what color is X?"), "smolvlm" alone may suffice.
8. If the query needs to find specific objects AND reason about them, include both "grounding_dino" and "smolvlm".
9. For video queries (mentioning temporal events, actions over time, or video-specific language), include "gpt3_general" for select_answer reasoning. Also include "grounding_dino" and "smolvlm" for per-frame analysis.
10. If the query is about a chart/graph/plot/figure (e.g., bars, lines, axes, legend, plotted values), include "unichart".
11. If the query is counterfactual/hypothetical about scene edits (e.g., removing an object and reasoning again), include "grounding_dino", "smolvlm", and "gpt3_general".

Return a JSON object with a single key "models" containing a list of required model names.

Examples:
Query: "How many dogs are in the image?"
{"models": ["grounding_dino", "smolvlm"]}

Query: "What color is the car?"
{"models": ["grounding_dino", "smolvlm", "clip"]}

Query: "Is there a cat in the image?"
{"models": ["grounding_dino", "smolvlm"]}

Query: "Which object is closer to the camera, the chair or the table?"
{"models": ["grounding_dino", "depth"]}

Query: "What is written on the sign?"
{"models": ["smolvlm"]}

Query: "How many muffins can each kid have for it to be fair?"
{"models": ["grounding_dino", "smolvlm"]}

Query: "What does the person do after standing up?"
{"models": ["grounding_dino", "smolvlm", "gpt3_general"]}

Query: "How many times does the ball bounce in the video?"
{"models": ["grounding_dino", "smolvlm", "gpt3_general"]}
"""


def analyze_required_models(query: str) -> list[str]:
    """
    Use GPT to analyze a query and return the list of vision models required.

    Parameters
    ----------
    query : str
        The natural language query about an image/video.

    Returns
    -------
    list[str]
        List of model names that should be loaded for this query.
    """
    try:
        response = _client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": ANALYSIS_PROMPT},
                {"role": "user", "content": f"Query: \"{query}\"\nWhich models are needed?"}
            ],
            temperature=0,
            max_tokens=200,
            response_format={"type": "json_object"},
        )

        result_text = response.choices[0].message.content.strip()
        result = json.loads(result_text)
        models = result.get("models", [])

        # Deterministic guardrail: chart/figure queries should always include UniChart.
        if is_chart_or_figure_query(query) and "unichart" not in models:
            models.append("unichart")

        # Deterministic guardrail: counterfactual visual reasoning needs detection + scene QA + LLM reasoning.
        if is_counterfactual_query(query):
            for needed in ["grounding_dino", "smolvlm", "gpt3_general"]:
                if needed not in models:
                    models.append(needed)

        # Validate: only keep models that actually exist
        valid_models = [m for m in models if m in ALL_VISION_MODELS]

        if not valid_models:
            # Fallback: at minimum load smolvlm for visual QA
            valid_models = ["smolvlm"]
            if is_chart_or_figure_query(query):
                valid_models.append("unichart")

        print(f"[QueryAnalyzer] Query: \"{query}\"")
        print(f"[QueryAnalyzer] Required models: {valid_models}")
        return valid_models

    except Exception as e:
        print(f"[QueryAnalyzer] Error analyzing query: {e}")
        fallback = ["smolvlm", "grounding_dino", "clip"]
        if is_chart_or_figure_query(query):
            fallback.append("unichart")
        if is_counterfactual_query(query) and "gpt3_general" not in fallback:
            fallback.append("gpt3_general")
        print(f"[QueryAnalyzer] Falling back to default models: {fallback}")
        return fallback


def analyze_code_for_models(code: str) -> list[str]:
    """
    Parse generated code to determine which models it will call.
    This is a fallback / supplementary method that inspects the actual
    generated code for method calls, rather than relying on GPT analysis.

    Parameters
    ----------
    code : str
        The generated Python code string.

    Returns
    -------
    list[str]
        List of additional model names detected from the code.
    """
    models_needed = set()

    # Map code patterns to required models
    code_lower = code.lower()

    if '.find(' in code or 'find_in_image' in code:
        models_needed.add('grounding_dino')

    if '.exists(' in code:
        models_needed.add('grounding_dino')
        models_needed.add('smolvlm')  # exists() calls simple_query()

    if '.verify_property(' in code:
        verify_model = getattr(config, 'verify_property', {})
        model_name = getattr(verify_model, 'model', 'clip')
        models_needed.add(model_name)

    if '.best_text_match(' in code:
        best_model = getattr(config, 'best_match_model', 'clip')
        models_needed.add(best_model)

    if '.simple_query(' in code:
        models_needed.add('smolvlm')

    if '.compute_depth(' in code:
        models_needed.add('depth')

    if 'best_image_match(' in code:
        best_model = getattr(config, 'best_match_model', 'clip')
        models_needed.add(best_model)

    if '.llm_query(' in code or 'llm_query(' in code:
        models_needed.add('smolvlm')

    if 'gpt3_qa' in code or 'gpt3_general' in code or 'gpt3_guess' in code:
        if 'gpt3_qa' in code:
            models_needed.add('gpt3_qa')
        if 'gpt3_general' in code:
            models_needed.add('gpt3_general')
        if 'gpt3_guess' in code:
            models_needed.add('gpt3_guess')

    if 'yolo' in code_lower:
        models_needed.add('yolo_tracker')

    if 'maskrcnn' in code_lower:
        models_needed.add('maskrcnn')

    if 'saliency' in code_lower:
        models_needed.add('saliency')

    if 'select_answer(' in code or 'VideoSegment' in code:
        models_needed.add('gpt3_general')

    if 'answer_counterfactual_query(' in code or 'counterfactual' in code_lower:
        models_needed.add('grounding_dino')
        models_needed.add('smolvlm')
        models_needed.add('gpt3_general')

    return list(models_needed)
