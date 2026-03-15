import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import requests
import torch
from PIL import Image
from torchvision import transforms

from image_patch import ImagePatch, llm_query
from vision_processes import load_required_models


ImageInput = Union[str, Path, torch.Tensor, Image.Image]


def _load_image(image_input: ImageInput) -> torch.Tensor:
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

    match = re.search(r"\[[\s\S]*\]", text)
    candidate = match.group(0) if match else text.strip()

    try:
        parsed = json.loads(candidate)
    except Exception:
        return None

    if not isinstance(parsed, list):
        return None

    cleaned: List[str] = []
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


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None

    match = re.search(r"\{[\s\S]*\}", text)
    candidate = match.group(0) if match else text.strip()

    try:
        parsed = json.loads(candidate)
    except Exception:
        return None

    if not isinstance(parsed, dict):
        return None
    return parsed


def infer_target_objects(query: str, max_objects: int = 8) -> List[str]:
    prompt = (
        "Extract concrete visual object categories needed to reason about this query. "
        "Return ONLY a JSON array of lowercase object nouns with no explanation. "
        f"Limit to at most {max_objects} objects. Query: {query}"
    )
    raw = llm_query(prompt, long_answer=True)
    labels = _extract_json_array(raw if isinstance(raw, str) else str(raw))
    if labels is None:
        return []
    return labels[:max_objects]


def infer_scene_objects(image_patch: ImagePatch, max_objects: int = 8) -> List[str]:
    raw = image_patch.simple_query(
        "List the most important visible object categories in this image. "
        f"Return ONLY a JSON array of lowercase nouns with up to {max_objects} items."
    )
    labels = _extract_json_array(raw if isinstance(raw, str) else str(raw))
    if labels is None:
        return []
    return labels[:max_objects]


def build_scene_representation(
    image_patch: ImagePatch,
    query: str,
    target_objects: Optional[List[str]] = None,
    max_objects: int = 8,
) -> Dict[str, Any]:
    if target_objects is None:
        from_query = infer_target_objects(query, max_objects=max_objects)
        from_scene = infer_scene_objects(image_patch, max_objects=max_objects)
        merged = []
        seen = set()
        for label in from_query + from_scene:
            if label in seen:
                continue
            seen.add(label)
            merged.append(label)
            if len(merged) >= max_objects:
                break
        target_objects = merged

    scene_summary = image_patch.simple_query(
        "Describe this scene in one concise sentence with key objects and approximate counts."
    )

    object_counts: Dict[str, Optional[int]] = {}
    for label in target_objects:
        try:
            detections = image_patch.find(label)
            object_counts[label] = len(detections)
        except Exception:
            object_counts[label] = None

    detected_objects = [name for name, count in object_counts.items() if isinstance(count, int) and count > 0]

    return {
        "scene_summary": scene_summary,
        "object_counts": object_counts,
        "detected_objects": detected_objects,
        "target_objects": target_objects,
    }


def infer_counterfactual_change(query: str, scene_representation: Dict[str, Any]) -> Dict[str, Any]:
    prompt = (
        "Extract a counterfactual visual change from the query if one is present. "
        "The change must be in this JSON format: "
        "{\"action\":\"remove\",\"object\":\"object_name\",\"count\":1}. "
        "Only support action=remove for now. Return ONLY the JSON object.\n\n"
        f"Query: {query}\n"
        f"Available objects and counts: {json.dumps(scene_representation.get('object_counts', {}), ensure_ascii=True)}"
    )
    raw = llm_query(prompt, long_answer=True)
    parsed = _extract_json_object(raw if isinstance(raw, str) else str(raw))

    if parsed is None:
        parsed = {}

    action = str(parsed.get("action", "remove")).strip().lower()
    if action != "remove":
        action = "remove"

    obj = str(parsed.get("object", "")).strip().lower()
    count = parsed.get("count", 1)
    try:
        count = int(count)
    except Exception:
        count = 1
    if count < 1:
        count = 1

    counts = scene_representation.get("object_counts", {})
    if not obj or obj not in counts:
        fallback_obj = None
        fallback_count = -1
        for name, value in counts.items():
            if isinstance(value, int) and value > fallback_count:
                fallback_obj = name
                fallback_count = value
        obj = fallback_obj if fallback_obj else "object"

    return {"action": action, "object": obj, "count": count}


def apply_counterfactual_change(
    scene_representation: Dict[str, Any],
    change: Dict[str, Any],
) -> Dict[str, Any]:
    action = str(change.get("action", "remove")).strip().lower()
    obj = str(change.get("object", "")).strip().lower()
    remove_count = change.get("count", 1)

    try:
        remove_count = int(remove_count)
    except Exception:
        remove_count = 1
    if remove_count < 1:
        remove_count = 1

    original_counts = dict(scene_representation.get("object_counts", {}))
    counterfactual_counts = dict(original_counts)

    if action == "remove" and obj in counterfactual_counts and isinstance(counterfactual_counts[obj], int):
        counterfactual_counts[obj] = max(0, counterfactual_counts[obj] - remove_count)

    resulting_state = (
        f"Original scene summary: {scene_representation.get('scene_summary', '')}. "
        f"Counterfactual change: remove {remove_count} {obj}(s)."
    )

    return {
        "original_scene": scene_representation,
        "change": {"action": action, "object": obj, "count": remove_count},
        "counterfactual_counts": counterfactual_counts,
        "resulting_state": resulting_state,
    }


def build_counterfactual_prompt(
    query: str,
    scene_representation: Dict[str, Any],
    counterfactual_state: Dict[str, Any],
) -> str:
    change = counterfactual_state["change"]

    lines = [
        "You are doing counterfactual visual reasoning from extracted scene data.",
        "Use only the structured scene representation and counterfactual state below.",
        "If uncertainty exists, state the most likely answer briefly.",
        "",
        f"Original query: {query}",
        "",
        "Original scene representation:",
        f"- Scene summary: {scene_representation.get('scene_summary', '')}",
        f"- Object counts: {json.dumps(scene_representation.get('object_counts', {}), ensure_ascii=True)}",
        "",
        "Counterfactual modification:",
        f"- Action: {change.get('action', 'remove')}",
        f"- Object: {change.get('object', 'object')}",
        f"- Count: {change.get('count', 1)}",
        "",
        "Counterfactual resulting state:",
        f"- Object counts: {json.dumps(counterfactual_state.get('counterfactual_counts', {}), ensure_ascii=True)}",
        f"- State text: {counterfactual_state.get('resulting_state', '')}",
        "",
        "Answer the original query under the counterfactual state.",
        "Return only the final answer in plain text.",
    ]
    return "\n".join(lines)


def answer_counterfactual_query(
    query: str,
    image: ImageInput,
    counterfactual_change: Optional[Dict[str, Any]] = None,
    target_objects: Optional[List[str]] = None,
    max_objects: int = 8,
) -> Dict[str, Any]:
    load_required_models(["grounding_dino", "smolvlm", "gpt3_general"])

    image_tensor = _load_image(image)
    image_patch = ImagePatch(image_tensor)

    scene = build_scene_representation(
        image_patch=image_patch,
        query=query,
        target_objects=target_objects,
        max_objects=max_objects,
    )

    if counterfactual_change is None:
        counterfactual_change = infer_counterfactual_change(query, scene)

    counterfactual_state = apply_counterfactual_change(scene, counterfactual_change)
    counterfactual_prompt = build_counterfactual_prompt(query, scene, counterfactual_state)
    final_answer = llm_query(counterfactual_prompt, long_answer=True)

    return {
        "query": query,
        "scene_representation": scene,
        "counterfactual_change": counterfactual_state["change"],
        "counterfactual_state": counterfactual_state,
        "counterfactual_prompt": counterfactual_prompt,
        "final_answer": final_answer,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Counterfactual visual reasoning for a single image")
    parser.add_argument("query", help="Question to answer under a counterfactual change")
    parser.add_argument("--image", required=True, help="Image path or URL")
    parser.add_argument(
        "--objects",
        nargs="*",
        default=None,
        help="Optional object labels to detect and count",
    )
    parser.add_argument("--remove-object", default=None, help="Object category to remove in the counterfactual")
    parser.add_argument("--remove-count", type=int, default=1, help="How many objects to remove")
    parser.add_argument("--max-objects", type=int, default=8, help="Maximum number of auto-inferred object labels")
    parser.add_argument("--json", action="store_true", help="Print full JSON output")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    user_change = None
    if args.remove_object:
        user_change = {
            "action": "remove",
            "object": args.remove_object.strip().lower(),
            "count": max(1, int(args.remove_count)),
        }

    result = answer_counterfactual_query(
        query=args.query,
        image=args.image,
        counterfactual_change=user_change,
        target_objects=args.objects,
        max_objects=args.max_objects,
    )

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=True))
        return

    print("Scene representation:")
    print(f"  Summary: {result['scene_representation']['scene_summary']}")
    print(f"  Counts: {result['scene_representation']['object_counts']}")
    print()
    print("Counterfactual change:")
    print(f"  {result['counterfactual_change']}")
    print()
    print("Final answer:")
    print(result["final_answer"])


if __name__ == "__main__":
    main()
