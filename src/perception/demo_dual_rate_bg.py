"""CLI demo for dual-rate background subtraction coarse screening.

Usage:
    python -m src.perception.demo_dual_rate_bg --video data/traffic.mp4
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .dfine_detector import ClosedSetDetection, DFineClosedSetDetector
from .dual_rate_bg import DualRateBackgroundSubtractor, DualRateConfig, FrameResult
from .l1_semantic_filter import (
    L1CandidateResult,
    L1FilterConfig,
    L1SemanticPrototypeFilter,
)
from .l2_vlm_arbiter import L2ArbiterConfig, L2Verdict, L2VLMArbiter


def draw_grid_reference(
    frame_bgr: np.ndarray,
    out_path: Path,
    roi_polygon_norm: list[list[float]] | None = None,
    roi_mask_u8: np.ndarray | None = None,
) -> None:
    """Save first frame overlaid with a normalized [0.0..1.0] coordinate grid."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    if roi_mask_u8 is not None:
        resized = (
            cv2.resize(roi_mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)
            if roi_mask_u8.shape[:2] != (h, w)
            else roi_mask_u8
        )
        overlay = canvas.copy()
        overlay[resized > 0] = (0, 180, 0)
        cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0.0, canvas)
        contours, _ = cv2.findContours(
            (resized > 0).astype(np.uint8) * 255,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(canvas, contours, -1, (0, 255, 100), 2, cv2.LINE_AA)
    elif roi_polygon_norm:
        pts = np.array(
            [[int(round(x * w)), int(round(y * h))] for x, y in roi_polygon_norm],
            dtype=np.int32,
        )
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [pts], (0, 180, 0))
        cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0.0, canvas)
        cv2.polylines(canvas, [pts], True, (0, 255, 100), 2, cv2.LINE_AA)
    for step in range(1, 10):
        frac = step / 10.0
        x = int(round(frac * w))
        y = int(round(frac * h))
        cv2.line(canvas, (x, 0), (x, h), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.line(canvas, (0, y), (w, y), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"x={frac:.1f}",
            (x + 4, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"y={frac:.1f}",
            (8, y - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    cv2.putText(
        canvas,
        f"Normalized ROI Grid ({w}x{h}) - pick polygon vertices in [0,1]",
        (12, h - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def _label_tile(tile: np.ndarray, title: str) -> np.ndarray:
    cv2.rectangle(tile, (0, 0), (tile.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(
        tile,
        title,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return tile


def compose_quad_view(
    frame_bgr: np.ndarray,
    result: FrameResult,
    roi_polygon_norm: list[list[float]] | None,
    min_stationary_sec: float,
    closed_detections: list[ClosedSetDetection] | None = None,
    l1_results: list[L1CandidateResult] | None = None,
    l2_verdicts: dict[int, L2Verdict] | None = None,
    roi_mask_u8: np.ndarray | None = None,
    tile_w: int = 640,
    tile_h: int = 360,
) -> np.ndarray:
    """Build a 2x2 diagnostic view (Input | Slow BG | Shadow/FG | Heatmap)."""
    h, w = frame_bgr.shape[:2]

    # Top-Left: Input frame + ROI + closed-set boxes + static candidates + HUD
    tl = frame_bgr.copy()
    if roi_mask_u8 is not None:
        resized_roi = (
            cv2.resize(roi_mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)
            if roi_mask_u8.shape[:2] != (h, w)
            else roi_mask_u8
        )
        contours, _ = cv2.findContours(
            (resized_roi > 0).astype(np.uint8) * 255,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(tl, contours, -1, (255, 200, 0), 2, cv2.LINE_AA)
    elif roi_polygon_norm:
        pts = np.array(
            [[int(round(x * w)), int(round(y * h))] for x, y in roi_polygon_norm],
            dtype=np.int32,
        )
        cv2.polylines(tl, [pts], True, (255, 200, 0), 2, cv2.LINE_AA)

    if closed_detections:
        for det in closed_detections:
            dx1, dy1, dx2, dy2 = det.bbox_xyxy
            cv2.rectangle(tl, (dx1, dy1), (dx2, dy2), (255, 190, 40), 1)
            cv2.putText(
                tl,
                f"{det.label_name} {det.score:.2f}",
                (dx1, max(32, dy1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 210, 80),
                1,
                cv2.LINE_AA,
            )

    surviving_count = len(result.candidates)
    l1_rejected_count = 0
    l2_rejected_count = 0
    if l1_results is not None:
        surviving_count = 0
        for idx, l1_res in enumerate(l1_results, start=1):
            cand = l1_res.candidate
            x1, y1, x2, y2 = cand.bbox_xyxy
            if l1_res.decision == "REJECTED_BG":
                l1_rejected_count += 1
                cv2.rectangle(tl, (x1, y1), (x2, y2), (160, 160, 160), 1)
                cv2.putText(
                    tl,
                    f"L1:BG d={l1_res.delta_s_txt:+.2f} s={l1_res.s_neg:.2f}",
                    (x1, max(36, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (180, 180, 180),
                    1,
                    cv2.LINE_AA,
                )
                continue

            verdict = l2_verdicts.get(idx - 1) if l2_verdicts is not None else None
            if verdict is not None and not verdict.is_debris:
                l2_rejected_count += 1
                cv2.rectangle(tl, (x1, y1), (x2, y2), (170, 200, 170), 1)
                cache_tag = "C" if verdict.from_cache else "VLM"
                cv2.putText(
                    tl,
                    f"L2:BG({cache_tag}) {verdict.category}",
                    (x1, max(36, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (180, 220, 180),
                    1,
                    cv2.LINE_AA,
                )
                continue

            surviving_count += 1
            if verdict is not None and verdict.is_debris:
                color = (0, 40, 255)
                label = f"C{idx}[L2:{verdict.category}] {verdict.confidence:.2f}"
            else:
                color = (0, 60, 255) if l1_res.decision == "POSITIVE" else (0, 215, 255)
                tag = "POS" if l1_res.decision == "POSITIVE" else "GRAY"
                label = (
                    f"C{idx}[{tag}] d={l1_res.delta_s_txt:+.2f} s={l1_res.s_neg:.2f}"
                )
            roi_slice = tl[y1:y2, x1:x2]
            overlay = roi_slice.copy()
            overlay[cand.mask] = color
            cv2.addWeighted(overlay, 0.45, roi_slice, 0.55, 0.0, roi_slice)
            cv2.rectangle(tl, (x1, y1), (x2, y2), color, 2)
            gx, gy = (
                int(round(cand.ground_point_xy[0])),
                int(round(cand.ground_point_xy[1])),
            )
            cv2.circle(tl, (gx, gy), 5, (0, 0, 255), -1)
            cv2.putText(
                tl,
                label,
                (x1, max(36, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                color,
                2,
                cv2.LINE_AA,
            )
    else:
        for idx, cand in enumerate(result.candidates, start=1):
            x1, y1, x2, y2 = cand.bbox_xyxy
            roi_slice = tl[y1:y2, x1:x2]
            overlay = roi_slice.copy()
            overlay[cand.mask] = (0, 140, 255)
            cv2.addWeighted(overlay, 0.45, roi_slice, 0.55, 0.0, roi_slice)
            cv2.rectangle(tl, (x1, y1), (x2, y2), (0, 220, 255), 2)
            gx, gy = (
                int(round(cand.ground_point_xy[0])),
                int(round(cand.ground_point_xy[1])),
            )
            cv2.circle(tl, (gx, gy), 5, (0, 0, 255), -1)
            cv2.putText(
                tl,
                f"C{idx} {cand.stationary_seconds:.1f}s ({cand.area_px}px)",
                (x1, max(36, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

    status = (
        "WARMUP"
        if result.warming_up
        else ("SURGE_PAUSED" if result.illumination_surge else "ACTIVE")
    )
    tl_tile = cv2.resize(tl, (tile_w, tile_h))
    closed_tag = (
        f" | Det={len(closed_detections)} Sup={result.suppressed_by_closed_set}"
        if closed_detections is not None
        else ""
    )
    l1_tag = f" L1Rej={l1_rejected_count}" if l1_results is not None else ""
    l2_tag = f" L2Rej={l2_rejected_count}" if l2_verdicts is not None else ""
    _label_tile(
        tl_tile,
        f"1. Input [{status}] Debris={surviving_count}{closed_tag}{l1_tag}{l2_tag} | "
        f"BG {result.total_ms:.1f}ms",
    )

    # Top-Right: Slow background model
    bg_bgr = (
        result.bg_slow_bgr
        if result.bg_slow_bgr is not None
        else np.zeros_like(frame_bgr)
    )
    tr_tile = cv2.resize(bg_bgr, (tile_w, tile_h))
    _label_tile(tr_tile, "2. Slow Background (Anti-Absorption Road Map)")

    # Bottom-Left: Raw FG (gray) vs Clean FG (green) vs Suppressed Shadow/Glare (red)
    fg_vis = np.zeros((h, w, 3), dtype=np.uint8)
    if result.raw_fg_mask is not None:
        fg_vis[result.raw_fg_mask > 0] = (90, 90, 90)
    if result.shadow_mask is not None:
        fg_vis[result.shadow_mask > 0] = (40, 40, 220)
    if result.clean_fg_mask is not None:
        fg_vis[result.clean_fg_mask > 0] = (60, 230, 60)
    bl_tile = cv2.resize(fg_vis, (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)
    _label_tile(
        bl_tile,
        f"3. FG Screening (Green=Clean, Red=Shadow/Glare) | "
        f"Raw={result.raw_fg_ratio * 100:.1f}%",
    )

    # Bottom-Right: Stationary duration heatmap
    if result.stationary_seconds_map is not None:
        norm = np.clip(
            result.stationary_seconds_map / max(min_stationary_sec * 2.0, 1.0),
            0.0,
            1.0,
        )
        heat_u8 = (norm * 255).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)
        heat_bgr[heat_u8 == 0] = (15, 15, 15)
        if result.stationary_mask is not None:
            contours, _ = cv2.findContours(
                result.stationary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(heat_bgr, contours, -1, (255, 255, 255), 2)
    else:
        heat_bgr = np.zeros((h, w, 3), dtype=np.uint8)
    br_tile = cv2.resize(heat_bgr, (tile_w, tile_h))
    _label_tile(
        br_tile,
        f"4. Stationary Duration Heatmap (White >= {min_stationary_sec:.1f}s)",
    )

    top = np.hstack([tl_tile, tr_tile])
    bottom = np.hstack([bl_tile, br_tile])
    return np.vstack([top, bottom])


def load_roi_polygon(roi_json_path: Path | None) -> list[list[float]] | None:
    """Load normalized polygon vertices from a JSON file if provided."""
    if roi_json_path is None:
        return None
    data = json.loads(roi_json_path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "road_roi_norm" in data:
        return data["road_roi_norm"]
    if isinstance(data, list):
        return data
    raise ValueError(
        "ROI JSON must be a list of [x, y] pairs or {'road_roi_norm': ...}."
    )


def run_demo(args: argparse.Namespace) -> dict:
    """Execute the dual-rate background subtraction demo on a video clip."""
    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 12.0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start_frame = max(0, int(round(args.start_sec * src_fps)))
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    max_frames = (
        int(round(args.duration_sec * src_fps))
        if args.duration_sec > 0
        else max(1, total_src_frames - start_frame)
    )

    work_w = args.width
    work_h = args.height if args.height > 0 else int(round(src_h * (work_w / src_w)))
    roi_polygon = load_roi_polygon(Path(args.roi_json)) if args.roi_json else None
    roi_mask_u8 = None
    if args.roi_mask_png:
        loaded_mask = cv2.imread(str(args.roi_mask_png), cv2.IMREAD_GRAYSCALE)
        if loaded_mask is None:
            raise FileNotFoundError(f"ROI mask PNG not found: {args.roi_mask_png}")
        roi_mask_u8 = (loaded_mask > 0).astype(np.uint8) * 255

    cfg = DualRateConfig(
        fps=src_fps,
        warmup_seconds=args.warmup_sec,
        min_stationary_seconds=args.min_stationary_sec,
        min_area_px=args.min_area_px,
        diff_thresh_slow=args.diff_thresh,
        use_shadow_suppression=not args.disable_shadow_suppression,
    )
    subtractor = DualRateBackgroundSubtractor(
        cfg,
        roi_polygon_norm=roi_polygon,
        roi_mask_u8=roi_mask_u8,
    )
    detector: DFineClosedSetDetector | None = None
    if args.closed_set_model:
        detector = DFineClosedSetDetector(
            model_id=args.closed_set_model,
            conf_thresh=args.conf_thresh,
            device=args.device,
            use_fp16=not args.disable_fp16,
            vram_fraction=args.vram_fraction,
        )

    l1_filter: L1SemanticPrototypeFilter | None = None
    if args.enable_l1_filter:
        l1_cfg = L1FilterConfig(
            siglip_model_id=args.siglip_model,
            dinov2_model_id=args.dinov2_model,
            tau_high=args.l1_tau_high,
            tau_low=args.l1_tau_low,
            s_neg_reject=args.l1_s_neg_reject,
            use_fp16=not args.disable_fp16,
        )
        l1_filter = L1SemanticPrototypeFilter(config=l1_cfg, device=args.device)

    l2_arbiter: L2VLMArbiter | None = None
    if args.enable_l2_vlm:
        l2_cfg = L2ArbiterConfig(
            model_id=args.l2_vlm_model,
            fps=src_fps,
            cooldown_seconds=args.l2_cooldown_sec,
            cache_iou_thresh=args.l2_cache_iou,
        )
        l2_arbiter = L2VLMArbiter(config=l2_cfg, device=args.device)

    out_video_path = out_dir / args.output_name
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_path), fourcc, src_fps, (1280, 720))

    grid_path = out_dir / "first_frame_grid.png"
    snapshot_path = out_dir / "demo_snapshot_mid.png"
    snapshot_frame = max(1, int(max_frames * 0.75))

    decode_ms_list: list[float] = []
    det_ms_list: list[float] = []
    l1_ms_list: list[float] = []
    l1_per_roi_ms_list: list[float] = []
    l2_ms_list: list[float] = []
    l2_call_ms_list: list[float] = []
    algo_ms_list: list[float] = []
    bg_ms_list: list[float] = []
    shadow_ms_list: list[float] = []
    post_ms_list: list[float] = []
    e2e_ms_list: list[float] = []

    processed = 0
    surge_frames = 0
    frames_with_raw_candidates = 0
    frames_with_candidates = 0
    max_candidates_seen = 0
    ghosts_unfrozen_total = 0
    closed_det_total = 0
    suppressed_by_closed_total = 0
    l1_rois_screened = 0
    l1_pos_total = 0
    l1_gray_total = 0
    l1_rej_total = 0
    l1_prototypes_seeded = False
    l1_num_prototypes = 0
    l1_sample_scores: list[dict] = []
    l2_gray_inputs = 0
    l2_actual_calls = 0
    l2_cache_hits = 0
    l2_confirmed_debris = 0
    l2_rejected_bg = 0
    l2_call_logs: list[dict] = []
    l2_dtype_name = l2_arbiter.dtype_name if l2_arbiter is not None else None
    detector_stats = None
    combined_peak_vram_mb = 0.0
    batch_size = max(1, args.batch_size if detector is not None else 1)
    t_wall_start = time.perf_counter()

    try:
        while processed < max_frames:
            batch_frames: list[np.ndarray] = []
            batch_dec_ms: list[float] = []
            while len(batch_frames) < batch_size and (
                processed + len(batch_frames) < max_frames
            ):
                t0 = time.perf_counter()
                ok, raw_frame = cap.read()
                if not ok:
                    break
                frame = (
                    cv2.resize(
                        raw_frame, (work_w, work_h), interpolation=cv2.INTER_AREA
                    )
                    if (raw_frame.shape[1] != work_w or raw_frame.shape[0] != work_h)
                    else raw_frame
                )
                batch_frames.append(frame)
                batch_dec_ms.append((time.perf_counter() - t0) * 1000.0)

            if not batch_frames:
                break

            if detector is not None:
                batch_dets, batch_det_ms = detector.detect_batch(batch_frames)
                per_frame_det_ms = batch_det_ms / float(len(batch_frames))
            else:
                batch_dets = [None] * len(batch_frames)
                per_frame_det_ms = 0.0

            for frame, dec_ms, dets in zip(batch_frames, batch_dec_ms, batch_dets):
                if processed == 0:
                    draw_grid_reference(
                        frame,
                        grid_path,
                        roi_polygon_norm=roi_polygon,
                        roi_mask_u8=roi_mask_u8,
                    )

                closed_boxes = [d.bbox_xyxy for d in dets] if dets is not None else None
                res = subtractor.process(
                    frame,
                    closed_set_boxes=closed_boxes,
                    return_debug=True,
                )

                # Auto-seed zero-annotation DINOv2 road negative prototypes once
                if (
                    l1_filter is not None
                    and not l1_prototypes_seeded
                    and not res.warming_up
                    and res.bg_slow_bgr is not None
                ):
                    l1_num_prototypes = l1_filter.seed_road_prototypes_from_background(
                        res.bg_slow_bgr, subtractor.roi_mask
                    )
                    l1_prototypes_seeded = True

                l1_results: list[L1CandidateResult] | None = None
                l1_ms = 0.0
                if l1_filter is not None:
                    if res.candidates:
                        l1_results, l1_ms = l1_filter.screen_candidates(
                            frame, res.candidates
                        )
                        l1_rois_screened += len(l1_results)
                        l1_per_roi_ms_list.append(l1_ms / float(len(l1_results)))
                        for lr in l1_results:
                            if lr.decision == "POSITIVE":
                                l1_pos_total += 1
                            elif lr.decision == "GRAY_ZONE":
                                l1_gray_total += 1
                            else:
                                l1_rej_total += 1
                            if len(l1_sample_scores) < 8:
                                l1_sample_scores.append(
                                    {
                                        "frame": processed + 1,
                                        "decision": lr.decision,
                                        "delta_s_txt": lr.delta_s_txt,
                                        "pos_score": lr.pos_score,
                                        "neg_score": lr.neg_score,
                                        "s_neg": lr.s_neg,
                                        "top_prompt": lr.top_prompt,
                                    }
                                )
                    else:
                        l1_results = []

                l2_verdicts: dict[int, L2Verdict] | None = None
                l2_ms = 0.0
                if l2_arbiter is not None and l1_results is not None:
                    l2_verdicts = {}
                    for r_idx, lr in enumerate(l1_results):
                        if lr.decision != "GRAY_ZONE":
                            continue
                        l2_gray_inputs += 1
                        verdict = l2_arbiter.arbitrate(
                            frame, lr, frame_index=processed + 1
                        )
                        l2_verdicts[r_idx] = verdict
                        if verdict.from_cache:
                            l2_cache_hits += 1
                        else:
                            l2_actual_calls += 1
                            l2_ms += verdict.latency_ms
                            l2_call_ms_list.append(verdict.latency_ms)
                            if len(l2_call_logs) < 12:
                                l2_call_logs.append(
                                    {
                                        "frame": processed + 1,
                                        "bbox": list(lr.candidate.bbox_xyxy),
                                        "is_debris": verdict.is_debris,
                                        "category": verdict.category,
                                        "confidence": verdict.confidence,
                                        "reason": verdict.reason,
                                        "parse_ok": verdict.parse_ok,
                                        "latency_ms": verdict.latency_ms,
                                    }
                                )
                        if verdict.is_debris:
                            l2_confirmed_debris += 1
                        else:
                            l2_rejected_bg += 1

                quad = compose_quad_view(
                    frame,
                    res,
                    roi_polygon_norm=roi_polygon,
                    min_stationary_sec=cfg.min_stationary_seconds,
                    closed_detections=dets,
                    l1_results=l1_results,
                    l2_verdicts=l2_verdicts,
                    roi_mask_u8=roi_mask_u8,
                )
                writer.write(quad)
                if processed + 1 == snapshot_frame:
                    cv2.imwrite(str(snapshot_path), quad)

                decode_ms_list.append(dec_ms)
                det_ms_list.append(per_frame_det_ms)
                l1_ms_list.append(l1_ms)
                l2_ms_list.append(l2_ms)
                algo_ms_list.append(res.total_ms)
                bg_ms_list.append(res.bg_ms)
                shadow_ms_list.append(res.shadow_ms)
                post_ms_list.append(res.post_ms)
                e2e_ms_list.append(
                    dec_ms + per_frame_det_ms + l1_ms + l2_ms + res.total_ms
                )

                if res.illumination_surge:
                    surge_frames += 1
                if res.candidates:
                    frames_with_raw_candidates += 1
                if l1_results is not None:
                    surviving = []
                    for r_idx, lr in enumerate(l1_results):
                        if lr.decision == "REJECTED_BG":
                            continue
                        v = l2_verdicts.get(r_idx) if l2_verdicts is not None else None
                        if v is not None and not v.is_debris:
                            continue
                        surviving.append(lr)
                else:
                    surviving = res.candidates
                if surviving:
                    frames_with_candidates += 1
                    max_candidates_seen = max(max_candidates_seen, len(surviving))
                if dets is not None:
                    closed_det_total += len(dets)
                suppressed_by_closed_total += res.suppressed_by_closed_set
                ghosts_unfrozen_total += res.ghosts_unfrozen

                processed += 1

        if detector is not None:
            detector_stats = detector.get_stats()
            combined_peak_vram_mb = detector_stats.peak_vram_mb
        elif l2_arbiter is not None and l2_arbiter._is_cuda:
            combined_peak_vram_mb = round(
                l2_arbiter._torch.cuda.max_memory_allocated(l2_arbiter._device)
                / (1024**2),
                1,
            )
        elif l1_filter is not None and l1_filter._is_cuda:
            combined_peak_vram_mb = round(
                l1_filter._torch.cuda.max_memory_allocated(l1_filter._device)
                / (1024**2),
                1,
            )
    finally:
        cap.release()
        writer.release()
        if l2_arbiter is not None:
            l2_arbiter.close()
        if l1_filter is not None:
            l1_filter.close()
        if detector is not None:
            detector.close()

    wall_s = time.perf_counter() - t_wall_start

    def _stats(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"mean": 0.0, "p95": 0.0, "max": 0.0}
        arr = np.array(vals, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "max": round(float(np.max(arr)), 2),
        }

    algo_stats = _stats(algo_ms_list)
    e2e_stats = _stats(e2e_ms_list)
    metrics = {
        "video": str(video_path),
        "source_resolution": f"{src_w}x{src_h}",
        "source_fps": round(src_fps, 2),
        "work_resolution": f"{work_w}x{work_h}",
        "start_sec": args.start_sec,
        "frames_processed": processed,
        "duration_processed_sec": round(processed / max(src_fps, 1e-3), 2),
        "wall_time_sec": round(wall_s, 2),
        "wall_fps_with_viz": round(processed / max(wall_s, 1e-3), 2),
        "algo_equiv_fps": round(1000.0 / max(algo_stats["mean"], 1e-3), 2),
        "decode_plus_algo_equiv_fps": round(1000.0 / max(e2e_stats["mean"], 1e-3), 2),
        "latency_ms": {
            "decode_resize": _stats(decode_ms_list),
            "closed_set_det": _stats(det_ms_list),
            "l1_semantic_amortized": _stats(l1_ms_list),
            "l1_per_roi": _stats(l1_per_roi_ms_list),
            "l2_vlm_amortized": _stats(l2_ms_list),
            "l2_per_call": _stats(l2_call_ms_list),
            "bg_diff": _stats(bg_ms_list),
            "shadow_suppression": _stats(shadow_ms_list),
            "post_state_machine": _stats(post_ms_list),
            "algo_total": algo_stats,
            "decode_plus_algo": e2e_stats,
        },
        "roi_json": args.roi_json,
        "closed_set_gpu": (
            {
                "model_id": detector_stats.model_id,
                "device": detector_stats.device,
                "dtype": detector_stats.dtype,
                "batch_size": batch_size,
                "vram_fraction_cap": detector_stats.vram_fraction_cap,
                "combined_peak_vram_mb": combined_peak_vram_mb,
                "total_closed_detections": closed_det_total,
            }
            if detector_stats is not None
            else None
        ),
        "l1_semantic_gpu": (
            {
                "siglip_model_id": args.siglip_model,
                "dinov2_model_id": args.dinov2_model,
                "road_prototypes_count": l1_num_prototypes,
                "total_rois_screened": l1_rois_screened,
                "positive_count": l1_pos_total,
                "gray_zone_count": l1_gray_total,
                "rejected_bg_count": l1_rej_total,
                "rejection_rate_pct": round(
                    100.0 * l1_rej_total / max(1, l1_rois_screened), 2
                ),
                "sample_scores": l1_sample_scores,
            }
            if args.enable_l1_filter
            else None
        ),
        "l2_vlm_gpu": (
            {
                "model_id": args.l2_vlm_model,
                "dtype": l2_dtype_name,
                "cooldown_sec": args.l2_cooldown_sec,
                "cache_iou_thresh": args.l2_cache_iou,
                "total_gray_inputs": l2_gray_inputs,
                "vlm_actual_calls": l2_actual_calls,
                "cache_hits": l2_cache_hits,
                "cache_hit_rate_pct": round(
                    100.0 * l2_cache_hits / max(1, l2_gray_inputs), 2
                ),
                "confirmed_debris_count": l2_confirmed_debris,
                "rejected_bg_count": l2_rejected_bg,
                "call_logs": l2_call_logs,
            }
            if args.enable_l2_vlm
            else None
        ),
        "detections_summary": {
            "frames_with_raw_static_candidates": frames_with_raw_candidates,
            "frames_with_static_candidates": frames_with_candidates,
            "max_candidates_in_frame": max_candidates_seen,
            "suppressed_by_closed_set_blobs": suppressed_by_closed_total,
            "ghosts_unfrozen_events": ghosts_unfrozen_total,
            "illumination_surge_frames": surge_frames,
        },
        "outputs": {
            "demo_video": str(out_video_path),
            "first_frame_grid": str(grid_path),
            "mid_snapshot": str(snapshot_path),
        },
    }

    metrics_path = out_dir / "dual_rate_bg_metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dual-rate background subtraction coarse screening demo"
    )
    parser.add_argument("--video", type=str, default="data/traffic.mp4")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--output-name", type=str, default="dual_rate_bg_demo.mp4")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--duration-sec", type=float, default=60.0)
    parser.add_argument("--warmup-sec", type=float, default=3.0)
    parser.add_argument("--min-stationary-sec", type=float, default=2.0)
    parser.add_argument("--min-area-px", type=int, default=250)
    parser.add_argument("--diff-thresh", type=float, default=24.0)
    parser.add_argument("--roi-json", type=str, default=None)
    parser.add_argument("--roi-mask-png", type=str, default=None)
    parser.add_argument("--disable-shadow-suppression", action="store_true")
    parser.add_argument(
        "--closed-set-model",
        type=str,
        default=None,
        help="HuggingFace D-FINE model ID, e.g. ustc-community/dfine-medium-coco",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--conf-thresh", type=float, default=0.30)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--vram-fraction", type=float, default=0.30)
    parser.add_argument("--disable-fp16", action="store_true")
    parser.add_argument("--enable-l1-filter", action="store_true")
    parser.add_argument(
        "--siglip-model",
        type=str,
        default="google/siglip-base-patch16-224",
    )
    parser.add_argument(
        "--dinov2-model",
        type=str,
        default="facebook/dinov2-small",
    )
    parser.add_argument("--l1-tau-high", type=float, default=0.20)
    parser.add_argument("--l1-tau-low", type=float, default=0.0)
    parser.add_argument("--l1-s-neg-reject", type=float, default=0.80)
    parser.add_argument("--enable-l2-vlm", action="store_true")
    parser.add_argument(
        "--l2-vlm-model",
        type=str,
        default="Qwen/Qwen2.5-VL-3B-Instruct",
    )
    parser.add_argument("--l2-cooldown-sec", type=float, default=4.0)
    parser.add_argument("--l2-cache-iou", type=float, default=0.45)
    return parser.parse_args()


if __name__ == "__main__":
    run_demo(parse_args())
