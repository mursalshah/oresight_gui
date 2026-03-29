# backend/oresight_pipeline.py
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import rasterio
from rasterio.windows import Window
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from transformers import SegformerConfig, SegformerForSemanticSegmentation


# -----------------------------
# Stats container
# -----------------------------
@dataclass
class OreSightStats:
    image_path: str
    image_size: str
    bands: int
    total_tiles: int
    tiles_with_minerals: int
    mineral_pixels: int
    coverage_percent: float
    mean_probability: float
    threshold: float
    tile_size: int
    overlap: int
    elapsed_sec: float
    clusters: int

    def to_dict(self) -> Dict:
        return {
            "image_path": self.image_path,
            "image_size": self.image_size,
            "bands": self.bands,
            "total_tiles": self.total_tiles,
            "tiles_with_minerals": self.tiles_with_minerals,
            "mineral_pixels": self.mineral_pixels,
            "coverage_percent": self.coverage_percent,
            "mean_probability": self.mean_probability,
            "threshold": self.threshold,
            "tile_size": self.tile_size,
            "overlap": self.overlap,
            "elapsed_sec": self.elapsed_sec,
            "clusters": self.clusters,
        }


# -----------------------------
# Utility: simple "hot" colormap
# black -> red -> yellow -> white
# -----------------------------
def hot_colormap_u8(p01: np.ndarray) -> np.ndarray:
    p = np.clip(p01, 0.0, 1.0).astype(np.float32)
    # piecewise ramps
    r = np.clip(3.0 * p, 0.0, 1.0)
    g = np.clip(3.0 * p - 1.0, 0.0, 1.0)
    b = np.clip(3.0 * p - 2.0, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0 + 0.5).astype(np.uint8)


def percentile_stretch_u8(x: np.ndarray, lo=2.0, hi=98.0) -> np.ndarray:
    """x: float array (H,W) or (H,W,3) -> uint8 stretched"""
    x = x.astype(np.float32)
    if x.ndim == 2:
        p_lo = np.percentile(x, lo)
        p_hi = np.percentile(x, hi)
        denom = max(1e-6, (p_hi - p_lo))
        y = (x - p_lo) / denom
        y = np.clip(y, 0.0, 1.0)
        return (y * 255.0 + 0.5).astype(np.uint8)

    # per-channel stretch for RGB
    out = np.zeros_like(x, dtype=np.uint8)
    for c in range(3):
        out[..., c] = percentile_stretch_u8(x[..., c], lo=lo, hi=hi)
    return out


def try_get_font(size: int = 14) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def draw_text_box(img: Image.Image, lines: list[str], pad: int = 8) -> None:
    draw = ImageDraw.Draw(img)
    font = try_get_font(14)
    # compute box size
    widths = []
    heights = []
    for t in lines:
        bb = draw.textbbox((0, 0), t, font=font)
        widths.append(bb[2] - bb[0])
        heights.append(bb[3] - bb[1])
    w = max(widths) + 2 * pad
    h = sum(heights) + 2 * pad + (len(lines) - 1) * 2

    box = Image.new("RGBA", (w, h), (0, 0, 0, 160))
    img_rgba = img.convert("RGBA")
    img_rgba.paste(box, (8, 8), box)

    draw2 = ImageDraw.Draw(img_rgba)
    y = 8 + pad
    for i, t in enumerate(lines):
        draw2.text((8 + pad, y), t, fill=(255, 255, 255, 255), font=font)
        y += heights[i] + 2

    img.paste(img_rgba.convert(img.mode))


def make_colorbar(height: int = 320, width: int = 36) -> Image.Image:
    # vertical bar from 1 at top -> 0 at bottom
    p = np.linspace(1.0, 0.0, height, dtype=np.float32)[:, None]
    rgb = hot_colormap_u8(p)  # (H,1,3)
    bar = np.repeat(rgb, width, axis=1)
    return Image.fromarray(bar, mode="RGB")


# -----------------------------
# Utility: connected components (8-connected) for mask clustering
# No scipy required.
# -----------------------------
def count_clusters_8(mask01: np.ndarray) -> int:
    mask = (mask01.astype(np.uint8) > 0)
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=np.uint8)

    def neighbors(y, x):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                yy = y + dy
                xx = x + dx
                if 0 <= yy < h and 0 <= xx < w:
                    yield yy, xx

    clusters = 0
    for y in range(h):
        for x in range(w):
            if mask[y, x] and not visited[y, x]:
                clusters += 1
                # BFS/stack
                stack = [(y, x)]
                visited[y, x] = 1
                while stack:
                    cy, cx = stack.pop()
                    for ny, nx in neighbors(cy, cx):
                        if mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = 1
                            stack.append((ny, nx))
    return clusters


# -----------------------------
# Pipeline
# -----------------------------
class OreSightPipeline:
    """
    Runs SegFormer inference on multi-band GeoTIFFs using sliding-window tiling,
    saves: mask, overlay, heatmap, preview RGB, and a 4-panel summary figure.
    """

    def __init__(
        self,
        model_path: str | Path,
        num_channels: int = 6,
        num_labels: int = 2,
        tile_size: int = 128,
        overlap: int = 16,
        device: str = "cpu",
    ):
        self.model_path = Path(model_path)
        self.num_channels = int(num_channels)
        self.num_labels = int(num_labels)

        self.tile_size = int(tile_size)
        self.overlap = int(overlap)
        self.stride = max(1, self.tile_size - self.overlap)

        self.device = torch.device(
            device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        )

        self.model = self._load_model(self.model_path)
        self.model.to(self.device)
        self.model.eval()

    def _load_model(self, model_path: Path) -> torch.nn.Module:
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        checkpoint = torch.load(model_path, map_location="cpu")

        config = SegformerConfig(
            num_channels=self.num_channels,
            num_labels=self.num_labels,
            image_size=self.tile_size,
        )
        model = SegformerForSemanticSegmentation(config)

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
        else:
            state = checkpoint

        # strict=False because your checkpoint keys look like "encoder.*" not "segformer.encoder.*"
        missing, unexpected = model.load_state_dict(state, strict=False)
        print("⚠️ Missing keys (up to 10):", missing[:10])
        print("⚠️ Unexpected keys (up to 10):", unexpected[:10])
        return model

    # --------------------------
    # Preprocess + Predict Tile
    # --------------------------
    def _normalize_tile(self, tile_chw: np.ndarray) -> np.ndarray:
        # tile_chw: (C,H,W)
        x = np.nan_to_num(tile_chw, nan=0.0).astype(np.float32)

        # keep your original scaling idea, but make it robust:
        # scale each channel using percentiles to avoid "all gray" outcomes
        # if values are already 0..1, this won't break.
        C, H, W = x.shape
        out = np.empty_like(x, dtype=np.float32)
        for c in range(C):
            v = x[c]
            lo = np.percentile(v, 1.0)
            hi = np.percentile(v, 99.0)
            denom = max(1e-6, float(hi - lo))
            out[c] = np.clip((v - lo) / denom, 0.0, 1.0)
        return out

    def preprocess_tile(self, tile_chw: np.ndarray) -> torch.Tensor:
        """
        Returns tensor (1,C,tile_size,tile_size) on device.
        Pads/resizes as needed.
        """
        x = self._normalize_tile(tile_chw)
        t = torch.from_numpy(x).float()  # (C,H,W)

        if t.shape[0] != self.num_channels:
            raise ValueError(f"Expected {self.num_channels} channels, got {t.shape[0]}")

        # Resize to tile_size if needed
        if t.shape[1:] != (self.tile_size, self.tile_size):
            t = F.interpolate(
                t.unsqueeze(0),
                size=(self.tile_size, self.tile_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

        return t.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict_tile(self, tile_chw: np.ndarray, threshold: float) -> Tuple[np.ndarray, np.ndarray]:
        x = self.preprocess_tile(tile_chw)  # (1,C,ts,ts)
        out = self.model(pixel_values=x)
        logits = out.logits  # (1,num_labels,h,w)

        probs = F.softmax(logits, dim=1)[:, 1:2]  # (1,1,h,w)

        prob_up = F.interpolate(
            probs,
            size=(self.tile_size, self.tile_size),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        prob = prob_up.detach().cpu().numpy().astype(np.float32)
        pred = (prob >= float(threshold)).astype(np.uint8)
        return pred, prob

    # --------------------------
    # Visualization helpers
    # --------------------------
    def _make_rgb_preview(self, src: rasterio.DatasetReader) -> np.ndarray:
        """
        Returns RGB uint8 (H,W,3) from a multi-band raster.
        If you have at least 3 bands, uses bands 1,2,3 as RGB (common case).
        If not, repeats band 1.
        """
        H, W = src.height, src.width
        if src.count >= 3:
            r = src.read(1).astype(np.float32)
            g = src.read(2).astype(np.float32)
            b = src.read(3).astype(np.float32)
            rgb = np.stack([r, g, b], axis=-1)
        else:
            g = src.read(1).astype(np.float32)
            rgb = np.stack([g, g, g], axis=-1)

        rgb_u8 = percentile_stretch_u8(rgb, lo=2.0, hi=98.0)
        return rgb_u8

    def _water_mask_heuristic(self, rgb_u8: np.ndarray) -> np.ndarray:
        """
        Very simple heuristic: "dark + bluish" pixels -> water.
        Returns bool mask (H,W).
        """
        rgb = rgb_u8.astype(np.float32) / 255.0
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        brightness = (r + g + b) / 3.0
        water = (brightness < 0.25) & (b > r * 1.15) & (b > g * 1.15)
        return water

    def _save_probability_heatmap(self, prob_map: np.ndarray, out_path: Path, title: str = "") -> None:
        """
        Saves colored heatmap + colorbar using PIL only (no matplotlib).
        """
        # normalize 0..1 for colormap
        p = np.clip(prob_map, 0.0, 1.0).astype(np.float32)
        heat_rgb = hot_colormap_u8(p)  # (H,W,3)

        heat = Image.fromarray(heat_rgb, mode="RGB")

        # append a colorbar
        bar = make_colorbar(height=heat.height, width=max(24, heat.width // 25))
        canvas = Image.new("RGB", (heat.width + bar.width + 20, heat.height), (0, 0, 0))
        canvas.paste(heat, (0, 0))
        canvas.paste(bar, (heat.width + 20, 0))

        if title:
            draw_text_box(canvas, [title])

        canvas.save(out_path)

    def _save_binary_mask(self, pred_map: np.ndarray, out_path: Path, header: str = "") -> None:
        img = Image.fromarray((pred_map.astype(np.uint8) * 255), mode="L").convert("RGB")
        if header:
            draw_text_box(img, [header])
        img.save(out_path)

    def _save_overlay(self, rgb_u8: np.ndarray, pred_map: np.ndarray, out_path: Path, alpha: float = 0.45) -> None:
        base = Image.fromarray(rgb_u8, mode="RGB").convert("RGBA")
        mask = (pred_map.astype(np.uint8) > 0)

        overlay = np.zeros((pred_map.shape[0], pred_map.shape[1], 4), dtype=np.uint8)
        # orange/red overlay like your friend's screenshot
        overlay[..., 0] = 255
        overlay[..., 1] = 120
        overlay[..., 2] = 40
        overlay[..., 3] = (mask.astype(np.uint8) * int(255 * alpha))

        ov = Image.fromarray(overlay, mode="RGBA")
        out = Image.alpha_composite(base, ov).convert("RGB")
        out.save(out_path)

    def _save_panel(
        self,
        rgb_u8: np.ndarray,
        heatmap_path: Path,
        mask_path: Path,
        overlay_path: Path,
        out_path: Path,
        title: str = "",
    ) -> None:
        a = Image.fromarray(rgb_u8, mode="RGB")
        b = Image.open(heatmap_path).convert("RGB")
        c = Image.open(mask_path).convert("RGB")
        d = Image.open(overlay_path).convert("RGB")

        # normalize widths
        target_w = min(a.width, b.width, c.width, d.width)
        def resize_w(img):
            if img.width == target_w:
                return img
            h = int(img.height * (target_w / img.width))
            return img.resize((target_w, h))

        a, b, c, d = map(resize_w, [a, b, c, d])
        # align heights
        target_h = min(a.height, b.height, c.height, d.height)
        def crop_h(img):
            if img.height == target_h:
                return img
            return img.crop((0, 0, img.width, target_h))

        a, b, c, d = map(crop_h, [a, b, c, d])

        gap = 16
        panel = Image.new("RGB", (target_w * 4 + gap * 3, target_h + 60), (255, 255, 255))
        panel.paste(a, (0, 60))
        panel.paste(b, (target_w + gap, 60))
        panel.paste(c, (2 * (target_w + gap), 60))
        panel.paste(d, (3 * (target_w + gap), 60))

        # top title
        draw = ImageDraw.Draw(panel)
        font = try_get_font(18)
        draw.text((12, 16), title, fill=(0, 0, 0), font=font)

        panel.save(out_path)

    # --------------------------
    # Full Image Processing
    # --------------------------
    def process_full_image(
        self,
        image_path: str | Path,
        output_dir: str | Path,
        threshold: float = 0.75,
        save_overlay: bool = True,
        save_panel: bool = True,
        water_mask: bool = True,
    ) -> OreSightStats:
        """
        Runs sliding-window inference across the entire raster.
        Saves:
          - mask.png
          - overlay.png
          - prob_heatmap.png
          - rgb_preview.png
          - binary_mask.png
          - panel.png
          - stats.json
        """
        start = time.time()

        image_path = Path(image_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # clear outputs
        for p in output_dir.glob("*"):
            try:
                p.unlink()
            except Exception:
                pass

        with rasterio.open(image_path) as src:
            H, W = src.height, src.width
            bands = src.count
            profile = src.profile.copy()

            if bands != self.num_channels:
                raise ValueError(
                    f"Image has {bands} bands but pipeline expects {self.num_channels}. "
                    f"Fix num_channels or use matching imagery."
                )

            # accumulators
            prob_accum = np.zeros((H, W), dtype=np.float32)
            pred_accum = np.zeros((H, W), dtype=np.float32)
            count_map = np.zeros((H, W), dtype=np.uint16)

            stride = self.stride
            ts = self.tile_size

            # tile positions (include edges)
            ys = list(range(0, H, stride))
            xs = list(range(0, W, stride))
            total_tiles = len(ys) * len(xs)

            mineral_tiles = 0

            for y in ys:
                for x in xs:
                    h = min(ts, H - y)
                    w = min(ts, W - x)

                    window = Window(x, y, w, h)
                    tile = src.read(window=window)  # (C,h,w)

                    # pad to (C,ts,ts) for the model
                    padded = np.zeros((tile.shape[0], ts, ts), dtype=tile.dtype)
                    padded[:, :h, :w] = tile

                    pred_tile, prob_tile = self.predict_tile(padded, threshold=float(threshold))  # (ts,ts)

                    # write back only the valid region (h,w)
                    prob_accum[y:y+h, x:x+w] += prob_tile[:h, :w]
                    pred_accum[y:y+h, x:x+w] += pred_tile[:h, :w]
                    count_map[y:y+h, x:x+w] += 1

                    if int(pred_tile[:h, :w].sum()) > 0:
                        mineral_tiles += 1

            count_map[count_map == 0] = 1

            prob_map = (prob_accum / count_map).astype(np.float32)
            pred_map = ((pred_accum / count_map) >= 0.5).astype(np.uint8)

            mineral_pixels = int(pred_map.sum())
            total_pixels = int(H * W)
            coverage_percent = float((mineral_pixels / max(1, total_pixels)) * 100.0)

            mean_probability = float(prob_map[pred_map > 0].mean()) if mineral_pixels > 0 else 0.0

            # --- compute cluster count on final mask
            clusters = count_clusters_8(pred_map)

            elapsed_sec = float(time.time() - start)

            stats = OreSightStats(
                image_path=str(image_path),
                image_size=f"{W}x{H}",
                bands=bands,
                total_tiles=int(total_tiles),
                tiles_with_minerals=int(mineral_tiles),
                mineral_pixels=mineral_pixels,
                coverage_percent=coverage_percent,
                mean_probability=mean_probability,
                threshold=float(threshold),
                tile_size=int(self.tile_size),
                overlap=int(self.overlap),
                elapsed_sec=elapsed_sec,
                clusters=int(clusters),
            )

            # -------------------------
            # Save outputs
            # -------------------------

            # 1) GeoTIFF outputs
            pred_profile = profile.copy()
            pred_profile.update({"count": 1, "dtype": "uint8"})
            with rasterio.open(output_dir / "mineral_prediction.tif", "w", **pred_profile) as dst:
                dst.write(pred_map.astype(np.uint8), 1)

            prob_profile = profile.copy()
            prob_profile.update({"count": 1, "dtype": "float32"})
            with rasterio.open(output_dir / "mineral_probability.tif", "w", **prob_profile) as dst:
                dst.write(prob_map.astype(np.float32), 1)

            # 2) Stats JSON
            with open(output_dir / "stats.json", "w") as f:
                json.dump(stats.to_dict(), f, indent=2)

            # 3) PNG mask
            Image.fromarray((pred_map * 255).astype(np.uint8), mode="L").save(output_dir / "mask.png")

            # 4) RGB preview from the TIFF (viewable)
            rgb_u8 = self._make_rgb_preview(src)
            Image.fromarray(rgb_u8, mode="RGB").save(output_dir / "rgb_preview.png")

            # 5) Optional water mask (applies to heatmap + mask visuals only)
            wm = None
            water_pct = 0.0
            if water_mask:
                wm = self._water_mask_heuristic(rgb_u8)
                water_pct = float(wm.mean() * 100.0)
                # set water to 0 in visuals (like your friend's)
                prob_vis = prob_map.copy()
                pred_vis = pred_map.copy()
                prob_vis[wm] = 0.0
                pred_vis[wm] = 0
            else:
                prob_vis = prob_map
                pred_vis = pred_map

            # 6) Colored heatmap image (PIL colormap)
            prob_max = float(prob_vis.max()) if prob_vis.size else 0.0
            heat_title = f"prob max={prob_max:.3f}"
            if water_mask:
                heat_title += f"  water masked={water_pct:.1f}%"
            self._save_probability_heatmap(prob_vis, output_dir / "prob_heatmap.png", title=heat_title)

            # 7) Binary mask with stats text (clusters + conf)
            # "conf" here = mean prob on positive pixels (same idea as your friend's text)
            conf = mean_probability
            header = f"{coverage_percent:.1f}% positive  {clusters} clusters  conf={conf:.2f}"
            self._save_binary_mask(pred_vis, output_dir / "binary_mask.png", header=header)

            # 8) Overlay on RGB preview
            if save_overlay:
                self._save_overlay(rgb_u8, pred_vis, output_dir / "overlay.png", alpha=0.45)

            # 9) 4-panel summary like your friend's screenshot
            if save_panel and save_overlay:
                title = f"Mineral Detection | threshold={threshold:.2f}"
                self._save_panel(
                    rgb_u8=rgb_u8,
                    heatmap_path=output_dir / "prob_heatmap.png",
                    mask_path=output_dir / "binary_mask.png",
                    overlay_path=output_dir / "overlay.png",
                    out_path=output_dir / "panel.png",
                    title=title,
                )

            # Print for debugging
            print(f"prob_map stats: min={float(prob_map.min()):.4f} max={float(prob_map.max()):.4f} mean={float(prob_map.mean()):.4f}")
            print(f"mask stats: mineral_pixels={mineral_pixels} coverage={coverage_percent:.2f}% clusters={clusters}")

            return stats