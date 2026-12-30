import os
import time
import numpy as np
import copy
from typing import Optional

import torch
import torch.nn.functional as F


import cv2

from tapnet.torch import tapir_model
from tapnet.utils import transforms
from tapnet.utils import viz_utils

from point2pose.data_types.query_feature import QueryFeatures
from point2pose.core.base_tracker import Tracker
from point2pose.core.module_registry import TRACKER

# if torch.cuda.is_available():
#     torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()
#     if torch.cuda.get_device_properties(0).major >= 8:
#         # turn on tfloat32 for Ampere GPUs
#         torch.backends.cuda.matmul.allow_tf32 = True
#         torch.backends.cudnn.allow_tf32 = True


@TRACKER.register_module("tapir")
class TapirTracker(Tracker):
    """
    TAPIR tracker implementation.
    TAPIR performs 2D point tracking in RGB image streams.
    """

    # Keep each loaded model for later trackers of the same settings, so a
    # process that rebuilds its pipeline (pose_server, on every init) loads
    # the weights once. Off by default.
    keep_models = False
    _kept = {}

    def __init__(self, config):
        super().__init__(config)
        self.name = "tapir"

        # image related variables
        self._img_height = config.get("img_height", 480)
        self._img_width = config.get("img_width", 640)
        self._resize_height = config.get("resize_height", 256)
        self._resize_width = config.get("resize_width", 256)
        self._visible_threshold = config.get("visible_threshold", 0.5)

        self._device = config.get("device", "cpu")
        # self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Number of PIPs refinement iterations; 4 is the upstream tapnet default.
        self._num_pips_iter = config.get("num_pips_iter", 4)

        checkpoint_path = config.get(
            "checkpoint_path", "causal_bootstapir_checkpoint.pt"
        )

        # TAPIR model (it holds no tracking state: that is the tracker's own)
        key = (os.path.abspath(checkpoint_path), self._num_pips_iter, str(self._device))
        self._model = self._kept.get(key) if self.keep_models else None
        if self._model is None:
            self._model = tapir_model.TAPIR(
                pyramid_level=1,
                use_casual_conv=True,
                num_pips_iter=self._num_pips_iter,
            )
            self._model.load_state_dict(torch.load(checkpoint_path))
            self._model = self._model.to(self._device)
            self._model = self._model.eval()
            if self.keep_models:
                TapirTracker._kept[key] = self._model
        # Grad mode is per thread: this turns it off only on the thread that
        # builds the tracker. pose_server's track thread had it on, so each
        # keyframe's add_query_points() kept its feature grids' whole autograd
        # graph (~720 MiB a keyframe), and released pipelines did not free it
        # (2026-11-06: 7.9 GB held). Parameters that need no grad build no graph
        # on any thread.
        self._model.requires_grad_(False)
        torch.set_grad_enabled(False)

        # model related variables
        self.query_points = None
        self.query_features = None
        self._causal_state = None
        self._initialized = False
        # The global index (as add_query_points() returned it) of each point
        # the model still tracks, row for row of query_points, query_features
        # and the causal state; retire() drops rows, never renumbers. Every
        # point ever added keeps its index in track_once()'s output, a retired
        # one at its last place, invisible.
        self._ids = np.empty(0, dtype=np.int64)
        self._num_total = 0
        self._last_tracks = np.empty((0, 2), dtype=np.float32)

    def initialize(self, frame):
        """
        Initialize the tracker with the first frame and the selected points.
        This function assumes add_query_points has been called to add the selected points.
        Args:
            frame: [height, width, 3], np.uint8
        """
        self._img_height = frame.rgb.shape[0]
        self._img_width = frame.rgb.shape[1]
        print(
            f"[TAPIR] Initialized with image size {self._img_height}x{self._img_width}."
        )
        # if no query points, return False
        if self.query_points is None:
            return False

        print(f"[TAPIR] Initialized with {self.query_points.shape[0]} points.")
        return True

    def track_once(self, frame):
        """
        Track the points in the frame once.
        Args:
            frame: Frame object. Must contain rgb [H,W,3].

        Returns:
            tracks: tracked points in the original image coordinates.
                    np.ndarray, shape (num_points, 2), [y, x]
            uncertainties: np.ndarray, shape (num_points, 1), [uncertainty]
            visibles: np.ndarray, shape (num_points, 1), [visible]
        """
        n_total = self._num_total
        tracks_all = self._last_tracks.copy()
        uncertainty_all = np.ones(n_total, dtype=np.float32)
        visible_all = np.zeros(n_total, dtype=bool)
        if len(self._ids) == 0:
            # Every point retired: nothing for the model to track.
            return tracks_all, uncertainty_all, visible_all

        rgb_resize = cv2.resize(frame.rgb, (self._resize_width, self._resize_height))
        rgb_resize_pinned = torch.from_numpy(rgb_resize).pin_memory()
        rgb_resize_tensor = rgb_resize_pinned.to(self._device, non_blocking=True)

        with torch.no_grad():
            # Predict trajectories and occlusions
            tracks_resized, uncertainty, visibles, self._causal_state = (
                self._online_model_predict(
                    self._model,
                    rgb_resize_tensor[None, None],
                    self.query_features,
                    self._causal_state,
                )
            )
            tracks = transforms.convert_grid_coordinates(
                tracks_resized.cpu(),
                (self._resize_width, self._resize_height),
                (self._img_width, self._img_height),
            ).view(-1, 2)

            tracks_all[self._ids] = tracks.float().numpy()
            uncertainty_all[self._ids] = uncertainty.cpu().float().numpy().reshape(-1)
            visible_all[self._ids] = visibles.cpu().numpy().reshape(-1)
            self._last_tracks = tracks_all.copy()
            return tracks_all, uncertainty_all, visible_all

    def active_ids(self):
        """The global indices of the points still tracked (not retired)."""
        return self._ids.copy()

    def retire(self, ids):
        """Stop tracking the points of global indices `ids`, for good: their
        rows go from the query features and the causal state (~2 MB of GPU
        memory a point: 12 mixer blocks x 8 levels x 5120 floats), so the
        model's time and memory go with the points still tracked. Indices are
        kept; track_once() gives a retired point invisible. How many retired."""
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        if not len(ids) or not len(self._ids):
            return 0
        keep = ~np.isin(self._ids, ids)
        dropped = int((~keep).sum())
        if not dropped:
            return 0
        rows = torch.as_tensor(np.flatnonzero(keep), dtype=torch.long, device=self._device)
        self._ids = self._ids[keep]
        self.query_points = self.query_points.index_select(0, rows)
        qf = self.query_features
        self.query_features = QueryFeatures(
            lowres=tuple(t.index_select(1, rows) for t in qf.lowres),
            hires=tuple(t.index_select(1, rows) for t in qf.hires),
            resolutions=qf.resolutions,
        )
        # A new dict and tensor for each level: the initial state's levels are
        # one dict (construct_initial_causal_state()).
        self._causal_state = [
            {k: (v.index_select(1, rows) if torch.is_tensor(v) and v.dim() > 1 else v)
             for k, v in level.items()}
            for level in self._causal_state
        ]
        return dropped

    def add_query_points(self, frame, new_points):
        """
        Add new query points to the tracker.
        Args:
            frame_id: int
            new_points: np.ndarray, shape (num_new_points, 2), [y, x]
        Returns:
            newly added indices
        """
        frame_id = frame.id
        new_query_points = self._convert_select_points_to_query_points(
            frame_id, new_points
        )  # [num_new_points, 3], [t, y, x]
        new_query_points = torch.tensor(
            new_query_points, dtype=torch.float32, device=self._device
        )

        rgb_resize = cv2.resize(frame.rgb, (self._resize_width, self._resize_height))
        rgb_resize_tensor = torch.tensor(rgb_resize).to(self._device)

        old_len = self._num_total
        new_len = old_len + new_query_points.shape[0]
        self._ids = np.concatenate([self._ids, np.arange(old_len, new_len, dtype=np.int64)])
        self._last_tracks = np.concatenate(
            [self._last_tracks, np.asarray(new_points, dtype=np.float32).reshape(-1, 2)]
        )
        self._num_total = new_len

        if self.query_points is None:
            self.query_points = new_query_points
            # Initialize query features
            self.query_features = self._online_model_init(
                self._model,
                rgb_resize_tensor.unsqueeze(0).unsqueeze(0),
                self.query_points[None],
            )
            # Initialize causal state
            self._causal_state = self._model.construct_initial_causal_state(
                self.query_points.shape[0],
                len(self.query_features.resolutions) - 1,
            )
            # self._causal_state = tree.map_structure(lambda x: x.to(self._device), self._causal_state)
            with torch.no_grad():
                for i in range(len(self._causal_state)):
                    for k, v in self._causal_state[i].items():
                        self._causal_state[i][k] = v.to(self._device)
        else:
            self.query_points = torch.cat((self.query_points, new_query_points), axis=0)

            new_qf = self._online_model_init(
                self._model, rgb_resize_tensor[None, None], new_query_points[None]
            )
            # print(self.query_features.shape, new_qf.shape)
            self.query_features = self._concat_query_features(
                self.query_features, new_qf
            )

            # expand causal state
            self._causal_state = self._expand_causal_state(new_query_points.shape[0])

        # global indices of the newly added points
        return np.arange(old_len, new_len)

    def _expand_causal_state(self, n_new: int, point_axis: int = 1):
        """
        Grow every per-point tensor in your causal_state list-of-dicts by n_new along point_axis.
        Leaves non-tensors untouched. Returns a structure with the same nesting.
        """
        if self._causal_state is None or n_new <= 0:
            return self._causal_state

        out = []
        for level_dict in self._causal_state:
            new_level = {}
            for k, v in level_dict.items():
                if torch.is_tensor(v) and v.dim() > point_axis:
                    shape = list(v.shape)
                    shape[point_axis] = n_new
                    pad = torch.zeros(shape, dtype=v.dtype, device=v.device)
                    new_level[k] = torch.cat([v, pad], dim=point_axis)
                else:
                    new_level[k] = v
            out.append(new_level)
        return out

    def _concat_query_features(
        self, a: QueryFeatures, b: QueryFeatures, point_axis: int = 1
    ) -> QueryFeatures:
        """
        Concatenate two QueryFeatures along the point axis (default 1: [B, N, C]).
        Assumes same number of pyramid levels and identical resolutions.
        """
        assert (
            len(a.lowres) == len(b.lowres) == len(a.hires) == len(b.hires)
        ), "Pyramid length mismatch."
        if hasattr(a, "resolutions") and hasattr(b, "resolutions"):
            assert a.resolutions == b.resolutions, "Resolutions must match."

        lowres_cat = [
            torch.cat([a.lowres[i], b.lowres[i]], dim=point_axis)
            for i in range(len(a.lowres))
        ]
        hires_cat = [
            torch.cat([a.hires[i], b.hires[i]], dim=point_axis)
            for i in range(len(a.hires))
        ]

        # Rebuild the NamedTuple by name
        return QueryFeatures(
            lowres=tuple(lowres_cat),
            hires=tuple(hires_cat),
            resolutions=a.resolutions,  # keep a's (identical to b's)
        )

    def _preprocess_frames(self, frames):
        """Preprocess frames to model inputs.

        Args:
        frames: [num_frames, height, width, 3], [0, 255], np.uint8

        Returns:
        frames: [num_frames, height, width, 3], [-1, 1], np.float32
        """
        frames = frames.float()
        frames = frames / 255 * 2 - 1
        return frames

    def _convert_select_points_to_query_points(self, frame_id, points):
        """Convert select points to query points.

        Args:
            points: [num_points, 2], [y, x]

        Returns:
            query_points: [frame_id, num_points, 3], [t, y, x]
        """
        points = np.stack(points)
        query_points = np.zeros(shape=(points.shape[0], 3), dtype=np.float32)
        query_points[:, 0] = frame_id
        query_points[:, 1] = points[:, 1] / self._img_height * self._resize_height
        query_points[:, 2] = points[:, 0] / self._img_width * self._resize_width
        return query_points

    def _postprocess_occlusions(self, occlusions, expected_dist):
        visibles = (1 - F.sigmoid(occlusions)) * (1 - F.sigmoid(expected_dist))
        visibles = (visibles >= self._visible_threshold).to(torch.bool)
        return visibles

    def _online_model_init(self, model, frames, query_points):
        """Initialize query features for the query points."""
        frames = self._preprocess_frames(frames)
        feature_grids = model.get_feature_grids(frames, is_training=False)

        query_features = model.get_query_features(
            frames,
            is_training=False,
            query_points=query_points,
            feature_grids=feature_grids,
        )
        return query_features

    def _online_model_predict(self, model, frames, query_features, causal_context):
        """Compute point tracks and occlusions given frames and query points."""

        frames = self._preprocess_frames(frames)

        # obtain feature grids for the frames
        feature_grids = model.get_feature_grids(frames, is_training=False)

        # feature_grid = feature_grids.lowres[0]
        # hires_feats = feature_grids.hires[0]
        # query_feature_hires = query_features.hires[0]
        # print(f"feature_grid lowres: {feature_grid.shape}")
        # print(f"feature_grid hires: {hires_feats.shape}")
        # print(f"feature_grid resolutions: {feature_grids.resolutions}")
        # print(f"query_feature lowres: {query_features.lowres[0].shape}")
        # print(f"query_features hires: {query_feature_hires.shape}")

        # print(f"query_features resolutions: {query_features.resolutions}")

        trajectories = model.estimate_trajectories(
            frames.shape[-3:-1],
            is_training=False,
            feature_grids=feature_grids,
            query_features=query_features,
            query_points_in_video=None,
            query_chunk_size=64,
            causal_context=causal_context,
            get_causal_context=True,
        )

        causal_context = trajectories["causal_context"]
        del trajectories["causal_context"]

        # Take only the predictions for the final resolution.
        # For running on higher resolution, it's typically better to average across
        # resolutions.
        tracks = trajectories["tracks"][-1]
        occlusions = trajectories["occlusion"][-1]
        expected_distance = trajectories["expected_dist"][-1]
        uncertainty = copy.deepcopy(F.sigmoid(expected_distance))
        visibles = self._postprocess_occlusions(occlusions, expected_distance)

        return tracks, uncertainty, visibles, causal_context
