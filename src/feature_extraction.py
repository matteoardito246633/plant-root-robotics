"""
Feature Extraction Module for RootLens.

Extracts per-lane root lengths, paths, and confidence scores
from segmentation masks using column-based plant segmentation,
boundary merging, skeleton analysis, and BFS path tracing.
"""

import logging
from collections import deque

import cv2
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

logger = logging.getLogger(__name__)

LANES = 5

# Fixed column boundaries (4 dividing lines for 5 columns)
DEFAULT_COLUMN_LINES = [650, 1150, 1650, 2150]

DEFAULT_MIN_AREA_THRESHOLD = 50


# ------------------------------------------------------------------
# Column-based plant segmentation with boundary merging
# ------------------------------------------------------------------
def _segment_plants_by_columns(mask, column_lines, min_area_threshold):
    """Assign root pixels to plant IDs based on column boundaries.

    Divides the mask into vertical columns and assigns each pixel
    to a plant ID. Small components that cross boundaries are
    merged into their larger neighbour.

    :param mask: Binary mask (0/255) of segmented roots.
    :type mask: numpy.ndarray
    :param column_lines: X coordinates of column dividers.
    :type column_lines: list[int]
    :param min_area_threshold: Minimum pixel count to consider
        a plant as germinated.
    :type min_area_threshold: int
    :returns: Tuple of ``(label_map, plant_info)`` where label_map
        is an integer array of plant IDs and plant_info is a list
        of dictionaries with plant metadata.
    :rtype: tuple[numpy.ndarray, list[dict]]
    """
    h, w = mask.shape
    boundaries = [0] + sorted(column_lines) + [w]
    n_plants = len(boundaries) - 1

    label_map = np.zeros((h, w), dtype=int)
    plant_info = []

    for plant_id in range(1, n_plants + 1):
        col_left = boundaries[plant_id - 1]
        col_right = boundaries[plant_id]

        column_mask = (
            (mask > 0)
            & (np.arange(w)[None, :] >= col_left)
            & (np.arange(w)[None, :] < col_right)
        )
        ys, xs = np.where(column_mask)
        area = len(xs)
        germinated = area >= min_area_threshold

        if germinated:
            label_map[column_mask] = plant_id
            bbox = (
                xs.min(),
                ys.min(),
                xs.max() - xs.min(),
                ys.max() - ys.min(),
            )
            plant_info.append(
                {
                    "id": plant_id,
                    "germinated": True,
                    "area": area,
                    "bbox": bbox,
                    "column_bounds": (col_left, col_right),
                }
            )
        else:
            plant_info.append(
                {
                    "id": plant_id,
                    "germinated": False,
                    "area": area,
                    "bbox": None,
                    "column_bounds": (col_left, col_right),
                }
            )

    # Merge boundary-crossing components
    label_map, plant_info = _merge_boundary_crossings(
        label_map, plant_info, boundaries, min_area_threshold
    )

    return label_map, plant_info


def _merge_boundary_crossings(label_map, plant_info, boundaries, min_area_threshold):
    """Merge small components that cross column boundaries.

    Uses a 70% area ratio threshold to determine whether a
    component should be merged into its larger neighbour.

    :param label_map: Integer array of plant IDs.
    :type label_map: numpy.ndarray
    :param plant_info: List of plant metadata dictionaries.
    :type plant_info: list[dict]
    :param boundaries: Column boundary X coordinates including
        0 and image width.
    :type boundaries: list[int]
    :param min_area_threshold: Minimum pixel count for germination.
    :type min_area_threshold: int
    :returns: Updated ``(label_map, plant_info)`` after merging.
    :rtype: tuple[numpy.ndarray, list[dict]]
    """
    plant_areas = {p["id"]: p["area"] for p in plant_info if p["germinated"]}

    for col_idx in range(len(boundaries) - 2):
        boundary_x = boundaries[col_idx + 1]
        left_id = col_idx + 1
        right_id = col_idx + 2

        if left_id not in plant_areas or right_id not in plant_areas:
            continue

        # --- right-to-left ---
        left_mask = label_map == left_id
        right_mask = label_map == right_id
        labeled_left, n_left = ndimage.label(left_mask)
        labeled_right, n_right = ndimage.label(right_mask)

        for rc in range(1, n_right + 1):
            rc_mask = labeled_right == rc
            comp_xs = np.where(rc_mask)[1]
            if not np.any(comp_xs == boundary_x):
                continue
            comp_area = int(np.sum(rc_mask))
            dilated = ndimage.binary_dilation(rc_mask, iterations=1)
            touching = []
            for lc in range(1, n_left + 1):
                lc_mask = labeled_left == lc
                if np.any(dilated & lc_mask):
                    touching.append(int(np.sum(lc_mask)))
            if touching and comp_area < 0.7 * max(touching):
                label_map[rc_mask] = left_id
                plant_areas[left_id] += comp_area
                plant_areas[right_id] -= comp_area

        # --- left-to-right ---
        left_mask = label_map == left_id
        right_mask = label_map == right_id
        labeled_left, n_left = ndimage.label(left_mask)
        labeled_right, n_right = ndimage.label(right_mask)

        for lc in range(1, n_left + 1):
            lc_mask = labeled_left == lc
            comp_xs = np.where(lc_mask)[1]
            if not np.any(comp_xs == boundary_x - 1):
                continue
            comp_area = int(np.sum(lc_mask))
            dilated = ndimage.binary_dilation(lc_mask, iterations=1)
            touching = []
            for rc in range(1, n_right + 1):
                rc_mask = labeled_right == rc
                if np.any(dilated & rc_mask):
                    touching.append(int(np.sum(rc_mask)))
            if touching and comp_area < 0.7 * max(touching):
                label_map[lc_mask] = right_id
                plant_areas[right_id] += comp_area
                plant_areas[left_id] -= comp_area

    # Update plant_info after merges
    for plant in plant_info:
        if plant["germinated"]:
            pid = plant["id"]
            pmask = label_map == pid
            ys, xs = np.where(pmask)
            if len(xs) > 0:
                plant["area"] = len(xs)
                plant["bbox"] = (
                    xs.min(),
                    ys.min(),
                    xs.max() - xs.min(),
                    ys.max() - ys.min(),
                )
                if plant["area"] < min_area_threshold:
                    plant["germinated"] = False
            else:
                plant["germinated"] = False

    return label_map, plant_info


# ------------------------------------------------------------------
# BFS path tracing on skeleton (with √2 diagonal distance)
# ------------------------------------------------------------------
def _bfs_trace(skeleton, start, end):
    """BFS shortest path on the skeleton between two points.

    Traces the shortest path along skeleton pixels from start
    to end, accounting for diagonal steps with √2 distance.

    :param skeleton: Binary skeleton image.
    :type skeleton: numpy.ndarray
    :param start: Start coordinates as ``(y, x)``.
    :type start: tuple[int, int]
    :param end: End coordinates as ``(y, x)``.
    :type end: tuple[int, int]
    :returns: Tuple of ``(length, path)`` where length is the
        total path distance and path is a list of ``(y, x)`` tuples.
        Falls back to Euclidean distance if no path is found.
    :rtype: tuple[float, list[tuple]]
    """
    start = tuple(start)
    end = tuple(end)
    h, w = skeleton.shape

    visited = set()
    queue = deque([(start, 0.0, None)])
    parent_map = {}

    while queue:
        current, dist, parent = queue.popleft()

        if current in visited:
            continue
        visited.add(current)
        parent_map[current] = parent

        if current == end:
            path = []
            node = end
            while node is not None:
                path.append(node)
                node = parent_map[node]
            path.reverse()
            return dist, path

        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = current[0] + dy, current[1] + dx
                if (
                    0 <= ny < h
                    and 0 <= nx < w
                    and skeleton[ny, nx] > 0
                    and (ny, nx) not in visited
                ):
                    step = 2**0.5 if (dy != 0 and dx != 0) else 1.0
                    queue.append(((ny, nx), dist + step, current))

    # No path found — fallback
    eucl = float(np.sqrt((end[0] - start[0]) ** 2 + (end[1] - start[1]) ** 2))
    return eucl, [start, end]


# ------------------------------------------------------------------
# Per-plant primary root extraction
# ------------------------------------------------------------------
def _extract_primary_root(plant_mask):
    """Extract the primary root path for a single plant.

    Skeletonizes the plant mask, finds endpoints, identifies
    the crown (topmost pixel) and tip (furthest downward endpoint),
    and traces the path between them using BFS.

    :param plant_mask: Binary mask for a single plant.
    :type plant_mask: numpy.ndarray
    :returns: Tuple of ``(length, path)`` where length is the
        root length in pixels and path is a list of ``(y, x)``
        tuples from crown to tip.
    :rtype: tuple[float, list[tuple]]
    """
    skeleton = skeletonize(plant_mask > 0).astype(np.uint8)
    if skeleton.sum() == 0:
        return 0, []

    # Endpoint detection via neighbour count
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    nbr_count = cv2.filter2D(skeleton, -1, kernel) * skeleton
    endpoints = (nbr_count == 1) & (skeleton == 1)
    endpoint_coords = np.argwhere(endpoints)

    skel_coords = np.argwhere(skeleton > 0)
    if len(skel_coords) == 0:
        return 0, []

    # Crown = topmost skeleton pixel
    crown = skel_coords[np.argmin(skel_coords[:, 0])]

    # Primary tip = endpoint furthest (with downward bias)
    if len(endpoint_coords) > 0:
        scores = []
        for pt in endpoint_coords:
            vert = pt[0] - crown[0]
            eucl = np.sqrt((pt[0] - crown[0]) ** 2 + (pt[1] - crown[1]) ** 2)
            scores.append(eucl if vert > 0 else eucl * 0.5)
        tip = endpoint_coords[np.argmax(scores)]
    else:
        tip = crown

    length, path = _bfs_trace(skeleton, crown, tip)
    return length, path


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------
def extract_root_features(mask, prob_map=None):
    """Extract per-lane root lengths, paths, and confidences.

    Uses column-based segmentation with boundary merging and
    BFS path tracing to identify and measure the primary root
    in each of the five lanes.

    :param mask: Binary segmentation mask from the model.
    :type mask: numpy.ndarray
    :param prob_map: Pixel-level probability map for confidence
        calculation. If ``None``, all confidences are 0.0.
    :type prob_map: numpy.ndarray or None
    :returns: Tuple of ``(lengths, paths, confidences)`` where
        each is a list of 5 elements (one per lane). Lengths are
        in pixels, paths are lists of ``(y, x)`` tuples, and
        confidences are floats between 0.0 and 1.0.
    :rtype: tuple[list[int], list[list[tuple]], list[float]]
    """
    h, w = mask.shape
    logger.info("Extracting root features from mask: %dx%d", w, h)

    # Ensure uint8 with 0/255 values for OpenCV
    binary = ((mask > 0).astype(np.uint8)) * 255

    # 1. Column-based plant segmentation + boundary merging
    label_map, plant_info = _segment_plants_by_columns(
        binary,
        column_lines=DEFAULT_COLUMN_LINES,
        min_area_threshold=DEFAULT_MIN_AREA_THRESHOLD,
    )

    logger.debug(
        "%d / %d plants germinated",
        sum(1 for p in plant_info if p["germinated"]),
        len(plant_info),
    )

    # 2. Extract primary root per plant
    lengths = [0] * LANES
    paths = [[] for _ in range(LANES)]
    confidences = [0.0] * LANES

    for plant in plant_info:
        lane = plant["id"] - 1  # 0-indexed
        if not plant["germinated"]:
            logger.debug("Lane %d: not germinated", lane + 1)
            continue

        plant_mask = (label_map == plant["id"]).astype(np.uint8)
        length, path = _extract_primary_root(plant_mask)

        lengths[lane] = int(round(length))
        paths[lane] = path

        # Confidence from probability map
        if prob_map is not None and path:
            confidences[lane] = float(np.mean([prob_map[y, x] for y, x in path]))

        logger.info(
            "Lane %d: length=%d px, confidence=%.4f",
            lane + 1,
            lengths[lane],
            confidences[lane],
        )

    return lengths, paths, confidences
