
import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from tqdm import tqdm

from image_patch import llm_query
from video_query import get_video_tracker, query_video_with_tracking


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate NEXTQA by running video pipeline + LLM semantic judge."
    )
    parser.add_argument("--annotations", type=str, required=True,
                        help="Path to annotation file/folder (.csv/.parquet/.jsonl/.json or dir with train/val/test csv).")
    parser.add_argument("--videos-dir", type=str, required=True,
                        help="Directory containing unzipped NEXTQA videos.")
    parser.add_argument("--video-col", type=str, default="video",
                        help="Column name for video id.")
    parser.add_argument("--question-col", type=str, default="question",
                        help="Column name for question text.")
    parser.add_argument("--answer-col", type=str, default="answer",
                        help="Column name for ground-truth answer text.")
    parser.add_argument("--type-col", type=str, default="type",
                        help="Column name for question type.")
    parser.add_argument("--qid-col", type=str, default="qid",
                        help="Optional qid column for reporting.")

    parser.add_argument("--model", type=str, default="yolo12l.pt",
                        help="YOLO checkpoint used by tracking pipeline.")
    parser.add_argument("--fps", type=float, default=2.0,
                        help="FPS for frame sampling in video QA pipeline.")
    parser.add_argument("--max-frames", type=int, default=30,
                        help="Maximum number of sampled frames per row.")

    parser.add_argument("--infer-targets-from-question", action="store_true",
                        help="Infer likely tracked object classes from question text.")
    parser.add_argument("--disable-tracking", action="store_true",
                        help="Run pipeline without YOLO tracking context.")

    parser.add_argument("--start-index", type=int, default=0,
                        help="Start row index in annotations.")
    parser.add_argument("--sample-limit", type=int, default=None,
                        help="Limit to first N rows after start-index.")

    parser.add_argument("--judge-max-retries", type=int, default=1,
                        help="Extra judge retries when output is not parseable.")
    parser.add_argument("--quiet", action="store_true",
                        help="Reduce per-sample logging.")

    parser.add_argument("--output-csv", type=str, default="results/nextqa_video_pipeline_eval_rows.csv",
                        help="Per-row results CSV path.")
    parser.add_argument("--output-json", type=str, default="results/nextqa_video_pipeline_eval_summary.json",
                        help="Aggregate summary JSON path.")

    return parser.parse_args()


def load_annotations(path: Path) -> pd.DataFrame:
    if path.is_dir():
        frames = []
        for name in ["train.csv", "val.csv", "test.csv"]:
            split_file = path / name
            if split_file.exists():
                split_df = pd.read_csv(split_file)
                split_df["split"] = name.replace(".csv", "")
                frames.append(split_df)
        if not frames:
            raise FileNotFoundError(
                f"No train.csv/val.csv/test.csv found in annotation directory: {path}"
            )
        return pd.concat(frames, ignore_index=True)

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        obj = json.loads(path.read_text())
        if isinstance(obj, list):
            return pd.DataFrame(obj)
        if isinstance(obj, dict) and "data" in obj and isinstance(obj["data"], list):
            return pd.DataFrame(obj["data"])
        raise ValueError("Unsupported JSON annotation format.")

    raise ValueError(f"Unsupported annotations format: {path}")


def ensure_columns(df: pd.DataFrame, required: List[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required annotation columns: {missing}")


def normalize_video_id(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        try:
            text = str(int(float(text)))
        except ValueError:
            pass
    return text


def index_videos(videos_dir: Path) -> Dict[str, Path]:
    mapping: Dict[str, Path] = {}
    for p in videos_dir.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        stem = p.stem.strip()
        keys = {stem, normalize_video_id(stem)}
        for key in keys:
            if key and key not in mapping:
                mapping[key] = p
    return mapping


def resolve_video_path(raw_video_id, mapping: Dict[str, Path]) -> Optional[Path]:
    raw = str(raw_video_id).strip()
    norm = normalize_video_id(raw_video_id)

    keys = [raw, norm]
    if "." in raw:
        keys.append(raw.split(".")[0])
    if "." in norm:
        keys.append(norm.split(".")[0])

    for k in keys:
        if k in mapping:
            return mapping[k]
    return None


def build_alias_map() -> Dict[str, str]:
    return {
        "man": "person",
        "woman": "person",
        "boy": "person",
        "girl": "person",
        "kid": "person",
        "child": "person",
        "children": "person",
        "baby": "person",
        "people": "person",
        "men": "person",
        "women": "person",
        "bike": "bicycle",
        "motorbike": "motorcycle",
        "specs": "person",
    }


def infer_targets_from_question(question: str, class_names: List[str]) -> List[str]:
    q = str(question).lower().strip()
    if not q:
        return []

    aliases = build_alias_map()
    found: List[str] = []
    class_name_set = set(class_names)

    for cname in class_names:
        pattern = r"\\b" + re.escape(cname.lower()) + r"s?\\b"
        if re.search(pattern, q):
            found.append(cname)

    tokens = re.findall(r"[a-zA-Z0-9']+", q)
    for token in tokens:
        if token in aliases and aliases[token] in class_name_set:
            found.append(aliases[token])

    # Stable deduplication
    dedup: List[str] = []
    seen = set()
    for x in found:
        if x not in seen:
            dedup.append(x)
            seen.add(x)
    return dedup


def _try_parse_json_object(text: str) -> Optional[dict]:
    if not text:
        return None

    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def judge_prediction_with_llm(
    question: str,
    predicted_answer: str,
    ground_truth_answer: str,
    question_type: str,
    max_retries: int = 1,
) -> Dict:
    base_prompt = f"""
You are an evaluator for video question answering.
Decide whether the predicted answer should be counted as correct for the question.

Question: {question}
Question type: {question_type}
Ground truth answer: {ground_truth_answer}
Predicted answer: {predicted_answer}

Rules:
- Accept paraphrases and equivalent wording.
- Accept minor grammar/tense/article differences.
- Reject contradictions or different entities/actions/numbers.
- Be strict for yes/no polarity and counting.

Return JSON only in this exact schema:
{{"correct": 0 or 1, "score": number_between_0_and_1, "reason": "short reason"}}
""".strip()

    raw = ""
    parsed = None

    for _ in range(max_retries + 1):
        raw = str(llm_query(base_prompt, long_answer=True)).strip()
        parsed = _try_parse_json_object(raw)
        if parsed is not None:
            break

        fallback_prompt = f"""
Answer with a single digit only.
Question: {question}
Ground truth: {ground_truth_answer}
Prediction: {predicted_answer}
If prediction is semantically correct, output 1. Else output 0.
""".strip()
        fallback_raw = str(llm_query(fallback_prompt, long_answer=True)).strip()
        raw = raw + "\n[FALLBACK]\n" + fallback_raw
        if re.search(r"\b1\b", fallback_raw):
            return {
                "correct": 1,
                "score": 1.0,
                "reason": "Parsed from fallback judge output",
                "raw": raw,
                "parse_mode": "fallback_digit",
            }
        if re.search(r"\b0\b", fallback_raw):
            return {
                "correct": 0,
                "score": 0.0,
                "reason": "Parsed from fallback judge output",
                "raw": raw,
                "parse_mode": "fallback_digit",
            }

    if parsed is None:
        return {
            "correct": 0,
            "score": 0.0,
            "reason": "Judge output not parseable",
            "raw": raw,
            "parse_mode": "failed",
        }

    correct_raw = parsed.get("correct", 0)
    if isinstance(correct_raw, str):
        correct_raw = 1 if correct_raw.strip().lower() in {"1", "true", "yes", "correct"} else 0

    score_raw = parsed.get("score", float(correct_raw))
    try:
        score = float(score_raw)
    except Exception:
        score = float(correct_raw)

    return {
        "correct": 1 if int(correct_raw) == 1 else 0,
        "score": max(0.0, min(1.0, score)),
        "reason": str(parsed.get("reason", ""))[:500],
        "raw": raw,
        "parse_mode": "json",
    }


def summarize_rows(rows_df: pd.DataFrame) -> Dict:
    out = {
        "rows_total": int(len(rows_df)),
        "rows_video_found": int(rows_df["video_found"].sum()) if len(rows_df) else 0,
        "rows_pipeline_success": int(rows_df["pipeline_success"].sum()) if len(rows_df) else 0,
        "rows_judged": int((rows_df["judge_parse_mode"] != "").sum()) if len(rows_df) else 0,
        "accuracy_llm_judge": float(rows_df["judge_correct"].mean()) if len(rows_df) else 0.0,
        "mean_judge_score": float(rows_df["judge_score"].mean()) if len(rows_df) else 0.0,
    }

    ok = rows_df[rows_df["pipeline_success"] == 1]
    out["accuracy_llm_judge_on_success"] = float(ok["judge_correct"].mean()) if len(ok) else 0.0

    if "question_type" in rows_df.columns:
        by_type = {}
        for qtype, g in rows_df.groupby("question_type"):
            by_type[str(qtype)] = {
                "rows": int(len(g)),
                "pipeline_success_rate": float(g["pipeline_success"].mean()),
                "accuracy_llm_judge": float(g["judge_correct"].mean()),
                "mean_judge_score": float(g["judge_score"].mean()),
            }
        out["by_question_type"] = by_type

    return out


def main() -> None:
    args = parse_args()

    ann_path = Path(args.annotations)
    videos_dir = Path(args.videos_dir)

    if not ann_path.exists():
        raise FileNotFoundError(f"Annotations path does not exist: {ann_path}")
    if not videos_dir.exists():
        raise FileNotFoundError(f"Videos directory does not exist: {videos_dir}")

    df = load_annotations(ann_path)
    ensure_columns(df, [args.video_col, args.question_col, args.answer_col, args.type_col])

    if args.start_index < 0:
        raise ValueError("--start-index must be >= 0")

    df = df.iloc[args.start_index:]
    if args.sample_limit is not None:
        df = df.iloc[:args.sample_limit]
    df = df.reset_index(drop=True)

    print(f"Loaded {len(df)} annotation rows")
    print(f"Indexing videos under: {videos_dir}")
    video_map = index_videos(videos_dir)
    print(f"Indexed {len(video_map)} video ids")

    # Make sure tracker is initialized once with requested model.
    tracker = get_video_tracker(model_path=args.model)
    class_names = [str(tracker.class_names[i]).lower() for i in sorted(tracker.class_names.keys())]

    rows: List[Dict] = []

    for i, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating NEXTQA rows"):
        raw_video_id = row[args.video_col]
        video_id_norm = normalize_video_id(raw_video_id)
        question = str(row[args.question_col])
        answer = str(row[args.answer_col])
        qtype = str(row[args.type_col]) if args.type_col in row else ""
        qid = str(row[args.qid_col]) if args.qid_col in row else ""

        video_path = resolve_video_path(raw_video_id, video_map)
        if video_path is None:
            rows.append(
                {
                    "row_index": int(i),
                    "qid": qid,
                    "video_id": str(raw_video_id),
                    "video_id_norm": video_id_norm,
                    "video_found": 0,
                    "video_path": "",
                    "question_type": qtype,
                    "question": question,
                    "ground_truth_answer": answer,
                    "predicted_answer": "",
                    "pipeline_success": 0,
                    "pipeline_error": "video_not_found",
                    "judge_correct": 0,
                    "judge_score": 0.0,
                    "judge_reason": "",
                    "judge_parse_mode": "",
                    "judge_raw": "",
                    "num_frames": 0,
                    "num_frame_results": 0,
                    "used_tracking": int(not args.disable_tracking),
                    "inferred_targets": "",
                }
            )
            continue

        inferred_targets: List[str] = []
        if args.infer_targets_from_question:
            inferred_targets = infer_targets_from_question(question, class_names)

        predicted_answer = ""
        pipeline_success = 1
        pipeline_error = ""
        num_frames = 0
        num_frame_results = 0

        try:
            result = query_video_with_tracking(
                video_path=str(video_path),
                query=question,
                target_objects=inferred_targets if inferred_targets else None,
                fps=args.fps,
                max_frames=args.max_frames,
                use_tracking=not args.disable_tracking,
                verbose=not args.quiet,
            )
            predicted_answer = str(result.get("answer", "")).strip()
            num_frames = int(result.get("num_frames", 0))
            num_frame_results = int(len(result.get("frame_results", [])))
        except Exception as e:
            pipeline_success = 0
            pipeline_error = str(e)

        judge_correct = 0
        judge_score = 0.0
        judge_reason = ""
        judge_parse_mode = ""
        judge_raw = ""

        if pipeline_success == 1:
            judge = judge_prediction_with_llm(
                question=question,
                predicted_answer=predicted_answer,
                ground_truth_answer=answer,
                question_type=qtype,
                max_retries=args.judge_max_retries,
            )
            judge_correct = int(judge["correct"])
            judge_score = float(judge["score"])
            judge_reason = str(judge["reason"])
            judge_parse_mode = str(judge["parse_mode"])
            judge_raw = str(judge["raw"])

        rows.append(
            {
                "row_index": int(i),
                "qid": qid,
                "video_id": str(raw_video_id),
                "video_id_norm": video_id_norm,
                "video_found": 1,
                "video_path": str(video_path),
                "question_type": qtype,
                "question": question,
                "ground_truth_answer": answer,
                "predicted_answer": predicted_answer,
                "pipeline_success": pipeline_success,
                "pipeline_error": pipeline_error,
                "judge_correct": judge_correct,
                "judge_score": judge_score,
                "judge_reason": judge_reason,
                "judge_parse_mode": judge_parse_mode,
                "judge_raw": judge_raw,
                "num_frames": num_frames,
                "num_frame_results": num_frame_results,
                "used_tracking": int(not args.disable_tracking),
                "inferred_targets": ";".join(inferred_targets),
            }
        )

    rows_df = pd.DataFrame(rows)
    summary = summarize_rows(rows_df)
    summary.update(
        {
            "annotations": str(ann_path),
            "videos_dir": str(videos_dir),
            "model": args.model,
            "fps": args.fps,
            "max_frames": args.max_frames,
            "use_tracking": bool(not args.disable_tracking),
            "infer_targets_from_question": bool(args.infer_targets_from_question),
            "judge_max_retries": int(args.judge_max_retries),
        }
    )

    out_csv = Path(args.output_csv)
    out_json = Path(args.output_json)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    rows_df.to_csv(out_csv, index=False)
    out_json.write_text(json.dumps({"summary": summary}, indent=2))

    print("\nEvaluation complete")
    print(json.dumps(summary, indent=2))
    print(f"Per-row results CSV: {out_csv}")
    print(f"Summary JSON: {out_json}")


if __name__ == "__main__":
    main()
