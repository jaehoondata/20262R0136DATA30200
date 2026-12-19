"""Pipeline settings."""
from dataclasses import asdict, dataclass

import cv2

# Use CPU processing.
cv2.ocl.setUseOpenCL(False)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


@dataclass
class SfMConfig:
    # Intrinsics. focal=None uses the COLMAP default 1.2 * max(width, height).
    focal: float = None
    refine_intrinsics: bool = True  # shared focal and k1 in global BA

    # Features (OpenCV SIFT).
    max_features: int = 8000
    ratio_test: float = 0.8

    # Pair selection: "sequential" (video), "exhaustive", or sequential + loop pairs.
    matching: str = "sequential"
    window: int = 10  # match frame i with i+1 .. i+window
    loop_stride: int = 5  # also match all pairs of every loop_stride-th frame (0 = off)

    # Two-view geometric verification.
    f_ransac_px: float = 1.5
    min_inliers: int = 30

    # Initialization.
    init_min_inliers: int = 100
    init_min_angle_deg: float = 4.0
    init_max_h_ratio: float = 0.85  # reject pairs explained by a homography

    # Registration (own RANSAC PnP).
    pnp_ransac_px: float = 4.0
    pnp_min_inliers: int = 25
    pnp_max_iters: int = 2000
    max_reg_trials: int = 2

    # Triangulation and filtering.
    tri_min_angle_deg: float = 1.5
    max_reproj_px: float = 4.0

    # Bundle adjustment.
    local_ba_cameras: int = 10
    global_ba_growth: float = 1.25  # global BA once the model grew by this factor
    ba_loss_scale_px: float = 2.0
    local_ba_max_nfev: int = 25
    global_ba_max_nfev: int = 150

    def to_dict(self):
        return asdict(self)
