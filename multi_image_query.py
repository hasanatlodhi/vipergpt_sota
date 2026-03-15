import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

import requests
import torch
from PIL import Image
from torchvision import transforms

from image_patch import ImagePatch, llm_query
from vision_processes import load_required_models


def _load_image(image_input: Union[str, Path, torch.Tensor, Image.Image]) -> torch.Tensor:
    if isinstance(image_input, torch.Tensor):
        image = image_input
        if image.dtype == torch.uint8:
            image = image.float() / 255.0
        return image

    if isinstance(image_input, Image.Image):
        return transforms.ToTensor()(image_input.convert("RGB"))

    path_or_url = str(image_input)
    if path_or_url.startswith("http://") or path_or_url.startswith("https://"):
        pil_img = Image.open(requests.get(path_or_url, stream=True).raw).convert("RGB")
    else:
        pil_img = Image.open(path_or_url).convert("RGB")
    return transforms.ToTensor()(pil_img)


def _extract_json_array(text: str) -> Optional[List[str]]:
    if not text:
        return None
    candidate = None
    match = re.search(r"\[[\s\S]*\]", text)
    if match:
        candidate = match.group(0)
    else:
        candidate = text.strip()

    try:
        parsed = json.loads(candidate)
    except Exception:
        return None

    if not isinstance(parsed, list):
        return None

    cleaned = []
    seen = set()
    for item in parsed:
        if not isinstance(item, str):
            continue
        value = item.strip().lower()
        if not value or value in seen:
            continue
        seen.add(value)
        cleaned.append(value)
    return cleaned


def infer_target_objects(query: str, max_objects: int = 6) -> List[str]:
    prompt = (
        "Extract concrete visual object categories needed to answer the query across multiple images. "
        "Return ONLY a JSON array of lowercase object nouns (no explanation). "
        f"Limit to at most {max_objects} objects. Query: {query}"
    )
    raw = llm_query(prompt, long_answer=True)
    labels = _extract_json_array(raw if isinstance(raw, str) else str(raw))
    if labels is None:
        return []
    return labels[:max_objects]


def analyze_single_image(
    image_input: Union[str, Path, torch.Tensor, Image.Image],
    query: str,
    target_objects: Iterable[str],
    image_id: str,
) -> Dict[str, Any]:
    image_tensor = _load_image(image_input)
    image_patch = ImagePatch(image_tensor)

    # Keep scene summaries short so comparison prompts stay compact.
    scene_summary = image_patch.simple_query(
        "Describe this image in one concise sentence, including key objects and approximate counts."
    )

    counts: Dict[str, Optional[int]] = {}
    for label in target_objects:
        try:
            detections = image_patch.find(label)
            counts[label] = len(detections)
        except Exception:
            counts[label] = None

    return {
        "image_id": image_id,
        "scene_summary": scene_summary,
        "object_counts": counts,
    }


def _build_comparison_prompt(query: str, per_image_analysis: List[Dict[str, Any]]) -> str:
    lines = [
        "You are given independently extracted information for multiple images.",
        "Use the provided per-image data to compare images and answer the cross-image query.",
        "If uncertainty exists, mention it briefly and use the best-supported answer.",
        "",
        f"Cross-image query: {query}",
        "",
        "Per-image extracted data:",
    ]

    for item in per_image_analysis:
        lines.append(f"- {item['image_id']}")
        lines.append(f"  Scene summary: {item['scene_summary']}")
        lines.append(f"  Object counts: {json.dumps(item['object_counts'], ensure_ascii=True)}")

    lines.append("")
    lines.append("Return only the final answer to the query in plain text.")
    return "\n".join(lines)


def answer_cross_image_query(
    query: str,
    images: List[Union[str, Path, torch.Tensor, Image.Image]],
    target_objects: Optional[List[str]] = None,
) -> Dict[str, Any]:
    if not images:
        raise ValueError("At least one image is required.")

    # Ensure all models needed for extraction + final comparison are available.
    load_required_models(["grounding_dino", "smolvlm", "gpt3_general"])

    if target_objects is None:
        target_objects = infer_target_objects(query)

    per_image_analysis: List[Dict[str, Any]] = []
    for idx, image in enumerate(images):
        image_id = f"image_{idx + 1}"
        per_image_analysis.append(
            analyze_single_image(
                image_input=image,
                query=query,
                target_objects=target_objects,
                image_id=image_id,
            )
        )

    comparison_prompt = _build_comparison_prompt(query, per_image_analysis)
    final_answer = llm_query(comparison_prompt, long_answer=True)

    return {
        "query": query,
        "target_objects": target_objects,
        "per_image_analysis": per_image_analysis,
        "final_answer": final_answer,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cross-image query with independent per-image analysis")
    parser.add_argument("query", help="Cross-image question to answer")
    parser.add_argument(
        "--images",
        nargs="+",
        required=True,
        help="List of image paths or URLs",
    )
    parser.add_argument(
        "--objects",
        nargs="*",
        default=None,
        help="Optional list of object labels to count (if omitted, inferred with GPT-4o-mini)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON output",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    result = answer_cross_image_query(
        query=args.query,
        images=args.images,
        target_objects=args.objects,
    )

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=True))
        return

    print("Target objects:", result["target_objects"])
    print()
    for item in result["per_image_analysis"]:
        print(f"{item['image_id']}:")
        print(f"  Scene summary: {item['scene_summary']}")
        print(f"  Object counts: {item['object_counts']}")
        print()

    print("Final cross-image answer:")
    print(result["final_answer"])


if __name__ == "__main__":
    main()
