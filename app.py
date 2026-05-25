from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
import sys
import uuid
from urllib.parse import quote

import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_ROOT.parent.parent
SRC = PROJECT_ROOT / "src"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from common.html_ui import (  # noqa: E402
    article_card,
    asset_url,
    bar_summary,
    button_link,
    hero,
    key_value_list,
    media_cards,
    message,
    metric_grid,
    panel,
    preview_table,
    raw_html,
    score_band,
    section,
    select_input,
    serve_app,
    submit_button,
    tab_links,
)
from object_detection import config  # noqa: E402
from object_detection.modeling import detect_image, detector_capabilities  # noqa: E402


def _load_manifest() -> dict:
    if not config.BENCHMARK_MANIFEST_PATH.exists():
        return {}
    return json.loads(config.BENCHMARK_MANIFEST_PATH.read_text(encoding="utf-8"))


def _open_case_image(case_id: str, manifest: dict) -> tuple[Image.Image | None, dict]:
    for case in manifest.get("cases", []):
        if case.get("case_id") == case_id:
            path = config.IMAGE_RAW_DIR / case["source_filename"]
            if path.exists():
                return Image.open(path).convert("RGB"), case
            return None, case
    return None, {}


def _proposal_table(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    keep = [
        "proposal_rank",
        "label",
        "confidence",
        "proposal_area_ratio",
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
        "inference_time_ms",
    ]
    return frame[[column for column in keep if column in frame.columns]]


def _ui_asset_dir() -> Path:
    path = config.TMP_DIR / "ui_assets"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save_image_asset(image: Image.Image, stem: str) -> str:
    target = _ui_asset_dir() / f"{stem}-{uuid.uuid4().hex[:8]}.png"
    image.save(target, format="PNG")
    return asset_url(target)


def _analysis_media(annotated: Image.Image, meta: dict[str, object]) -> list[tuple[str, str, str]]:
    items = [("Ranked region proposals", _save_image_asset(annotated, "annotated"), "Annotated attention output")]
    if meta.get("attention_heatmap") is not None:
        items.append(("Attention heatmap", _save_image_asset(meta["attention_heatmap"], "heatmap"), "Saliency overlay"))
    for index, crop in enumerate(meta.get("crop_gallery") or [], start=1):
        items.append((f"Proposal {index}", _save_image_asset(crop, f"crop-{index}"), "Crop gallery"))
    return items


def render_request(context) -> str:
    capabilities = detector_capabilities()
    benchmark_manifest = _load_manifest()
    detector_comparison = json.loads(config.DETECTOR_COMPARISON_PATH.read_text(encoding="utf-8")) if config.DETECTOR_COMPARISON_PATH.exists() else {}
    saved_yolo_ready = bool(detector_comparison.get("yolo_ready"))
    saved_yolo_promotable = bool(detector_comparison.get("yolo_promotable"))
    source = context.value("source", "Bundled benchmark")
    selected_case_id = context.value(
        "benchmark_case",
        (benchmark_manifest.get("cases", [{}])[0].get("case_id") if benchmark_manifest.get("cases") else "bus-full"),
    )
    confidence_threshold = float(context.value("confidence_threshold", "0.35") or 0.35)
    current_view = context.value("view", "analysis" if context.method == "POST" else "overview")
    upload = context.file("image")
    case_payload: dict[str, object] = {}
    image: Image.Image | None = None
    source_label = ""
    if source == "Upload" and upload:
        image = Image.open(BytesIO(upload.data)).convert("RGB")
        source_label = upload.filename
    else:
        image, case_payload = _open_case_image(selected_case_id, benchmark_manifest)
        source_label = str(case_payload.get("source_filename", selected_case_id))

    analysis_body = message("info", "Load a bundled benchmark case or upload an image to inspect scene attention.")
    if context.method == "POST" and image is not None:
        annotated, rows, meta = detect_image(image, confidence_threshold=confidence_threshold, source_filename=source_label)
        proposals = _proposal_table(rows)
        analysis_body = metric_grid(
            [
                ("Proposal count", len(proposals), "Ranked regions"),
                ("Detector mode", str(meta["detector_mode"]).replace("_", " "), "Default vs optional runtime"),
                ("Saved semantic upgrade", "Promotable" if saved_yolo_promotable else "Secondary", "Benchmark artifact"),
                ("Live YOLO runtime", "Ready" if capabilities["yolo_ready"] else "Not active", "Current process"),
                ("Semantic labels", "Available" if meta.get("semantic_labels_available") else "Off by default", "Fallback stays non-semantic"),
            ]
        )
        if meta["detector_mode"] != "ultralytics_yolo":
            analysis_body += message("info", str(meta.get("attention_story", "Fallback saliency detector active.")))
        analysis_body += media_cards(_analysis_media(annotated, meta))
        if not proposals.empty and "confidence" in proposals.columns:
            analysis_body += bar_summary(
                [
                    (f"Proposal {int(row.proposal_rank)}", float(row.confidence), str(row.label))
                    for row in proposals.head(4).itertuples()
                ],
                title="Ranked proposal confidence",
                max_value=1.0,
            )
        analysis_body += preview_table(proposals, 12)
        if case_payload:
            analysis_body += message("info", f"Focus summary: {case_payload.get('focus_summary', '')} | target objects: {case_payload.get('focus_count', 0)}")

    benchmark = json.loads(config.FPS_BENCHMARK_PATH.read_text(encoding="utf-8")) if config.FPS_BENCHMARK_PATH.exists() else {}
    benchmark_details = pd.read_csv(config.BENCHMARK_DETAILS_PATH) if config.BENCHMARK_DETAILS_PATH.exists() else pd.DataFrame()
    yolo_details = pd.read_csv(config.YOLO_BENCHMARK_DETAILS_PATH) if config.YOLO_BENCHMARK_DETAILS_PATH.exists() else pd.DataFrame()
    case_comparison = pd.DataFrame()
    if not benchmark_details.empty and not yolo_details.empty and "case_id" in benchmark_details.columns and "case_id" in yolo_details.columns:
        case_comparison = benchmark_details.merge(
            yolo_details,
            on="case_id",
            suffixes=("_fallback", "_yolo"),
        )
        if not case_comparison.empty:
            case_comparison = case_comparison.assign(
                coverage_gain=lambda frame: frame["best_box_coverage_iou_yolo"] - frame["best_box_coverage_iou_fallback"],
                count_error_delta=lambda frame: frame["count_error_yolo"] - frame["count_error_fallback"],
                semantic_match_gain=lambda frame: frame["semantic_label_match_rate_yolo"] - frame["semantic_label_match_rate_fallback"],
            )
    summary_cards = metric_grid(
        [
            ("Default story", "Scene attention", "Local-first"),
            ("Mean count error", f"{benchmark.get('mean_count_error', 0):.2f}", "Fallback benchmark"),
            ("Best-box IoU", f"{benchmark.get('mean_best_box_coverage_iou', benchmark.get('mean_coverage_iou', 0)):.2f}", "Coverage quality"),
            ("Estimated FPS", f"{benchmark.get('estimated_fps', 0):.1f}", "Fallback speed"),
            ("Benchmark cases", int(benchmark.get("cases", 0)), "Fixed manifest"),
        ]
    )
    comparison_body = metric_grid(
        [
            ("Saved benchmark", "Ready" if saved_yolo_ready else "Not evaluated", "Artifact state"),
            ("Promotion state", "Promotable" if saved_yolo_promotable else "Secondary", "Default story stays local-first"),
            ("Coverage gain", f"{float(detector_comparison.get('coverage_gain', 0.0)):+.2f}", "Vs fallback"),
            ("Count error delta", f"{float(detector_comparison.get('count_error_delta', 0.0)):+.2f}", "Vs fallback"),
            ("Semantic match rate", f"{float(detector_comparison.get('semantic_label_match_rate', 0.0)):.2%}", "Expected focus labels"),
        ]
    )
    comparison_body += message(
        "success" if detector_comparison.get("yolo_promotable") else "info",
        str(detector_comparison.get("promotion_reason", "YOLO comparison artifacts appear here when the opt-in runtime has been benchmarked.")),
    )
    comparison_body += raw_html(
        '<div class="viz-grid">'
        + score_band("Coverage gain", float(detector_comparison.get("coverage_gain", 0.0)), low=-0.25, high=0.5, note="YOLO vs fallback")
        + score_band("Semantic match rate", float(detector_comparison.get("semantic_label_match_rate", 0.0)), low=0.0, high=1.0, note="Expected focus labels")
        + score_band("Fallback best-box IoU", float(benchmark.get("mean_best_box_coverage_iou", benchmark.get("mean_coverage_iou", 0.0))), low=0.0, high=1.0, note="Default coverage quality")
        + "</div>"
    )
    comparison_body += article_card(
        "Default vs semantic upgrade",
        key_value_list(
            [
                ("Fallback runtime", "Scene attention and region analysis"),
                ("Optional runtime", "YOLO semantic detection"),
                ("Live runtime", "Ready" if capabilities["yolo_ready"] else "Disabled in current process"),
                ("Fallback FPS", f"{benchmark.get('estimated_fps', 0):.1f}"),
                ("YOLO FPS", f"{float(detector_comparison.get('optional_yolo', {}).get('estimated_fps', 0.0)):.1f}" if isinstance(detector_comparison.get("optional_yolo"), dict) else "n/a"),
            ]
        ),
        eyebrow="Narrative guardrail",
        note="Fallback stays the default because it is lightweight and local-first. YOLO is the promoted semantic comparison only when the opt-in runtime is healthy.",
    )
    comparison_body += article_card(
        "Semantic-upgrade memo",
        key_value_list(
            [
                ("Promotion gate", "Coverage gain + semantic labels + count discipline"),
                ("Artifact source", Path(config.DETECTOR_COMPARISON_PATH).name),
                ("Benchmark cases", detector_comparison.get("benchmark_cases", 0)),
                ("Upgrade state", "Promotable" if detector_comparison.get("yolo_promotable") else "Secondary comparison"),
            ]
        )
        + (
            '<div class="button-row">'
            + button_link("Open detector comparison JSON", asset_url(config.DETECTOR_COMPARISON_PATH), secondary=True)
            + (
                button_link("Open YOLO case details", asset_url(config.YOLO_BENCHMARK_DETAILS_PATH), secondary=True)
                if config.YOLO_BENCHMARK_DETAILS_PATH.exists()
                else ""
            )
            + '</div>'
        ),
        eyebrow="Saved evidence",
        note="The browser view reads from the saved benchmark artifacts so the semantic-upgrade story stays tied to reproducible evidence.",
    )

    form_html = raw_html(
        f"""
        <form method="post" enctype="multipart/form-data">
          <input type="hidden" name="view" value="analysis">
          {select_input("source", "Source", ["Bundled benchmark", "Upload"], source)}
          {select_input("benchmark_case", "Benchmark case", [case["case_id"] for case in benchmark_manifest.get("cases", [])] or ["bus-full"], selected_case_id)}
          <label for="confidence_threshold">Confidence threshold</label>
          <input id="confidence_threshold" name="confidence_threshold" type="number" value="{confidence_threshold}" step="0.05">
          <label for="image">Upload image</label>
          <input id="image" name="image" type="file" accept=".png,.jpg,.jpeg,.webp">
          <div class="button-row">{submit_button("Analyze scene")}</div>
        </form>
        """
    )

    sample_paths = sorted(config.ANNOTATED_SAMPLES_DIR.glob("*"))
    annotated_gallery = media_cards([(path.name, asset_url(path), "Saved benchmark sample") for path in sample_paths]) if sample_paths else message("info", "No annotated benchmark samples found.")
    tabs = tab_links(
        current_view,
        [
            ("overview", "Overview", f"/?view=overview&source={quote(source)}&benchmark_case={quote(selected_case_id)}&confidence_threshold={confidence_threshold}"),
            ("analysis", "Analysis", f"/?view=analysis&source={quote(source)}&benchmark_case={quote(selected_case_id)}&confidence_threshold={confidence_threshold}"),
            ("benchmark", "Benchmark", f"/?view=benchmark&source={quote(source)}&benchmark_case={quote(selected_case_id)}&confidence_threshold={confidence_threshold}"),
            ("comparison", "Comparison", f"/?view=comparison&source={quote(source)}&benchmark_case={quote(selected_case_id)}&confidence_threshold={confidence_threshold}"),
        ],
    )
    case_preview = ""
    raw_case_path = config.IMAGE_RAW_DIR / str(case_payload.get("source_filename", ""))
    if raw_case_path.exists():
        case_preview = media_cards([(raw_case_path.name, asset_url(raw_case_path), "Bundled benchmark preview")])

    if current_view == "benchmark":
        content = raw_html('<div class="split">') + section(
            "Benchmark explorer",
            summary_cards + preview_table(benchmark_details, 12) + annotated_gallery,
        ) + section(
            "Case story",
            article_card(
                "Selected benchmark case",
                key_value_list(
                    [
                        ("Case", selected_case_id),
                        ("Scene type", case_payload.get("scene_type", "unknown")),
                        ("Focus count", case_payload.get("focus_count", 0)),
                        ("Focus summary", case_payload.get("focus_summary", "No summary available.")),
                    ]
                )
                + case_preview,
                eyebrow="Manifest-backed demo path",
            ),
        ) + raw_html("</div>")
    elif current_view == "comparison":
        content = raw_html('<div class="split">') + section("Runtime comparison", comparison_body) + section(
            "YOLO benchmark details",
            (
                article_card(
                    "Case-level deltas",
                    preview_table(
                        case_comparison[
                            [
                                "case_id",
                                "coverage_gain",
                                "count_error_delta",
                                "semantic_match_gain",
                            ]
                        ]
                        if not case_comparison.empty
                        else pd.DataFrame(),
                        12,
                    ),
                    eyebrow="Fallback vs YOLO",
                    note="Each row shows whether the semantic runtime improved coverage without undermining count discipline.",
                )
                if not case_comparison.empty
                else message("info", "YOLO case-level details appear here after the opt-in benchmark writes its saved artifact.")
            )
            + preview_table(yolo_details, 12),
        ) + raw_html("</div>")
    elif current_view == "analysis":
        content = raw_html('<div class="split">') + panel("Scene input", form_html) + panel("Live analysis", analysis_body) + raw_html("</div>")
    else:
        content = raw_html('<div class="split">') + panel("Scene input", form_html) + panel(
            "Scene attention overview",
            article_card(
                "Default runtime story",
                key_value_list(
                    [
                        ("Detector mode", "Scene attention and region analysis"),
                        ("Saved semantic upgrade", "Promotable" if saved_yolo_promotable else "Secondary"),
                        ("Benchmark cases", int(benchmark.get("cases", 0))),
                        ("Focus summary", case_payload.get("focus_summary", "Choose a bundled case to preview the scene.")),
                    ]
                )
                + case_preview,
                eyebrow="Local-first overview",
                note="The initial page stays light and intentionally non-semantic. Full annotated media and YOLO comparisons are rendered only after you open the deeper analysis views.",
            )
            + summary_cards,
        ) + raw_html("</div>")

    return "".join(
        [
            hero(
                "Computer Vision",
                "Real-Time Object Detection System",
                "Default mode is a scene-attention and region-analysis studio with repeatable coverage evidence. YOLO remains a separate semantic upgrade path on a plain Python HTML UI.",
                badges=["6-case benchmark", "Heatmap + crop gallery", "Count / coverage evidence", "YOLO opt-in"],
                note="The default runtime is intentionally honest: it highlights where attention should go and how stable those proposals are. Semantic labels appear only when the YOLO runtime is explicitly enabled and healthy.",
            ),
            tabs,
            content,
        ]
    )


def main() -> None:
    serve_app(title="Real-Time Object Detection System", render=render_request, allowed_roots=[ROOT_DIR], default_port=8621)


if __name__ == "__main__":
    main()
