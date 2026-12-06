"""Segmentation inference geometry and post-processing shared with the demo."""

import cv2
import numpy as np
import torch.nn.functional as F


def segmentation_scores(model, images, input_size, grid_size):
    if images.shape[-2:] != (input_size, input_size):
        images = F.interpolate(images, (input_size, input_size), mode="bilinear", align_corners=False)
    scores = model(images).sigmoid()
    if scores.shape[-2:] != (grid_size, grid_size):
        scores = F.interpolate(scores, (grid_size, grid_size), mode="bilinear", align_corners=False)
    return scores


def filter_small_components(mask, minimum_pixels):
    if minimum_pixels <= 0 or not mask.any():
        return mask
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= minimum_pixels
    keep[0] = False
    return keep[labels]


def mask_surface_pct(mask, original_shape):
    scale = min(mask.shape[0] / original_shape[0], mask.shape[1] / original_shape[1])
    height, width = (max(1, round(dim * scale)) for dim in original_shape)
    top, left = (mask.shape[0] - height) // 2, (mask.shape[1] - width) // 2
    return float(100 * mask[top:top + height, left:left + width].mean())
