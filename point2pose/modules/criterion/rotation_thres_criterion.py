import numpy as np
import torch

from point2pose.core.base_criterion import SampleCriterion
from point2pose.core.module_registry import CRITERION
from point2pose.data_types.criterion_context import CriterionContext


@CRITERION.register_module("rotation_threshold")
class RotationThresholdCriterion(SampleCriterion):
    """
    Rotation threshold criterion checks for every N iterations and returns true.

    Optionally (min_valid_pts > 0) also returns true when the object's points
    used for registration this frame fall below min_valid_pts while its mask
    still covers at least min_mask_area pixels: a part turned or carried fast
    loses its tracked points well before it has turned max_angle_deg, and
    registration on the few left (3 at least) was accepted at any rotation.
    At most once every topup_min_gap_frames frames per object. Sampling only
    happens on frames the key frame manager lets the map grow on (enough
    inliers, residual within its gate), so points are topped up while the
    pose is still good, not after it has gone wrong.

    Optionally (max_total_angle_deg > 0) also returns true when the object's
    whole rotation is max_total_angle_deg or more from that of every key frame
    this criterion made (the init's the identity). The direction test alone
    looks only at where the camera's optical axis is turned to, which a turn
    about that axis leaves where it was: a part turned about the vertical
    under a camera looking down got no new points through 90 degrees, and
    TAPIR's points, their query features fixed when sampled, slid or were
    lost as the image turned under them, the tracked turn lagging the part's.
    """

    def __init__(self, config):
        super().__init__()
        self._max_angle_deg = config.get("max_angle_deg", 60)
        self._min_valid_pts = int(config.get("min_valid_pts", 0))
        self._min_mask_area = int(config.get("min_mask_area", 100))
        self._topup_min_gap_frames = int(config.get("topup_min_gap_frames", 3))
        self._max_total_angle_deg = float(config.get("max_total_angle_deg", 0.0))

        # v is a list of direction vectors. (num_dirs, 3)
        # we assume the first vector to be the initial direction as (0, 0, 1)
        self._num_obj = 0
        self._v_list = []
        self._last_topup = {}
        # Per object, the rotations of the key frames made here, (num_kf, 3, 3).
        self._R_list = []

    def initialize(self, crit_ctx: CriterionContext):
        self._num_obj = len(crit_ctx.objects)
        # v is a list of direction vectors. (num_dirs, 3)
        self._v_list = []
        self._R_list = []
        for obj_id in range(self._num_obj):
            self._v_list.append(np.array([[0, 0, 1]]))
            self._R_list.append(np.eye(3)[None])
        self._last_topup = {}

    def _remember_rotation(self, obj_id: int, R: np.ndarray):
        if obj_id < len(self._R_list):
            self._R_list[obj_id] = np.concatenate(
                [self._R_list[obj_id], np.asarray(R, dtype=np.float64)[None]], axis=0
            )

    def _turned_from_every_key_frame(self, context: CriterionContext, obj_id: int, R) -> bool:
        if self._max_total_angle_deg <= 0 or obj_id >= len(self._R_list):
            return False
        R = np.asarray(R, dtype=np.float64)
        # trace(Ri^T R) for every stored Ri: the angle between each and R.
        traces = np.einsum("kij,ij->k", self._R_list[obj_id], R)
        angles = np.degrees(np.arccos(np.clip((traces - 1.0) / 2.0, -1.0, 1.0)))
        nearest = float(angles.min())
        if nearest < self._max_total_angle_deg:
            return False
        print(
            f"[Criterion] Frame {int(context.frame.id)} - Object {obj_id}: turned {nearest:.1f} deg "
            f"from every key frame (>= {self._max_total_angle_deg:g}); sampling new points"
        )
        return True

    def _needs_topup(self, context: CriterionContext, obj_id: int) -> bool:
        if self._min_valid_pts <= 0:
            return False
        reg_stats = (context.reg_stats or {}).get(obj_id) or {}
        pts = reg_stats.get("correspond_curr3d")
        if pts is None:
            return False
        num_pts = int(np.asarray(pts).reshape(-1, 3).shape[0])
        if num_pts >= self._min_valid_pts:
            return False
        frame = context.frame
        frame_id = int(frame.id)
        last = self._last_topup.get(obj_id)
        if last is not None and frame_id - last < self._topup_min_gap_frames:
            return False
        mask = getattr(frame, "mask", None)
        if mask is None:
            return False
        mask_area = int(torch.count_nonzero(mask[obj_id, 0] > 0).item())
        if mask_area < self._min_mask_area:
            return False
        self._last_topup[obj_id] = frame_id
        print(
            f"[Criterion] Frame {frame_id} - Object {obj_id}: {num_pts} points registered "
            f"< {self._min_valid_pts}, mask {mask_area} px; topping up its points"
        )
        return True

    def check_sample_criterion(self, context: CriterionContext, obj_id: int) -> bool:
        obj = context.objects[obj_id]
        R = obj.pose[:3, :3]

        if self._needs_topup(context, obj_id):
            self._remember_rotation(obj_id, R)
            return True

        R_relative = R

        u = R_relative @ self._v_list[obj_id][0, :]

        # compute inner product of u and v (clipped: 1 + eps gave NaN, and a
        # NaN angle compared as "far from every direction", a key frame)
        inner_product = np.clip(u @ self._v_list[obj_id].T, -1.0, 1.0)
        angle = np.arccos(inner_product)
        angle_deg = np.rad2deg(angle)

        # print(f"[Criterion] angle_deg: {angle_deg}")

        if np.any(angle_deg < self._max_angle_deg):
            if not self._turned_from_every_key_frame(context, obj_id, R):
                return False
            self._remember_rotation(obj_id, R)
            return True
        else:
            self._v_list[obj_id] = np.concatenate(
                [self._v_list[obj_id], u.reshape(1, -1)], axis=0
            )
            self._remember_rotation(obj_id, R)
            return True
