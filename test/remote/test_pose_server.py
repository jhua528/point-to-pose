"""Tests of scripts/remote/pose_server.py's mesh pose handling, without the GPU pipeline: rendered depth (ray cast
with open3d), the demonstration meshes of assets/test/scene, and a PoseServer stub whose tracked motion each test sets.

Slow (each mesh fit takes seconds): pick with -k, e.g.
    python -m pytest test/remote/test_pose_server.py -k "set_down or prior"
"""

import importlib.util
import json
import threading
import time
import types
import zlib
from concurrent.futures import Future
from pathlib import Path

import cv2
import numpy as np
import pytest

o3d = pytest.importorskip("open3d")

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("pose_server_under_test", ROOT / "scripts/remote/pose_server.py")
ps = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ps)

# The test scenes' camera: K, the bench 0.469 m below, tilted as measured on them.
W, H = 640, 480
K = np.array([[348.0045527399691, 0, 320.5], [0, 348.0045527399691, 240.5], [0, 0, 1.0]])
NORMAL = np.array([0.0, 0.808, 0.589]) / np.linalg.norm([0.0, 0.808, 0.589])
UP = -NORMAL
EX = np.array([1.0, 0.0, 0.0])
TABLE = np.column_stack([EX, np.cross(UP, EX), UP])        # bench (a, b, up) to camera
ORIGIN = np.array([0.0, 0.0, 0.469 / NORMAL[2]])
DEPTH_NOISE_M = 0.001


def rot(axis, deg):
    a = np.asarray(axis, float)
    return cv2.Rodrigues((np.radians(deg) * a / np.linalg.norm(a)).reshape(3, 1))[0]


def scene_mesh(scene, name):
    """A demonstration mesh of assets/test/scene, about its box's centre."""
    d = ROOT / "assets/test/scene" / scene
    meta = json.loads((d / "meta_init.json").read_text())
    order = json.loads((d / "order.json").read_text())
    spec = meta["models"][order["objects"].index(name)]
    raw = zlib.decompress((d / f"mesh_{name}.f32i32.zlib").read_bytes())
    nv, nf = int(spec["vertices"]), int(spec["faces"])
    v = np.frombuffer(raw, "<f4", 3 * nv).reshape(nv, 3).astype(np.float64)
    f = np.frombuffer(raw, "<i4", 3 * nf, offset=12 * nv).reshape(nf, 3).astype(np.int64)
    return v - (v.min(0) + v.max(0)) / 2, f


def box_mesh(ex, ey, ez):
    v = np.array([[x, y, z] for x in (-ex / 2, ex / 2) for y in (-ey / 2, ey / 2) for z in (-ez / 2, ez / 2)])
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                  [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return v, f


def resting(v, R_body, a=0.0, b=0.0, lift=0.0):
    """Mesh frame -> camera for a part turned by R_body (bench frame), on the bench at (a, b)."""
    low = (v @ R_body.T)[:, 2].min()
    T = np.eye(4)
    T[:3, :3] = TABLE @ R_body
    T[:3, 3] = TABLE @ np.array([a, b, -low + lift]) + ORIGIN
    return T


def render(parts, seed=0):
    """(depth, ids): the bench and `parts` ([(vertices in the camera frame, faces)]) ray cast; ids index parts."""
    scene = o3d.t.geometry.RaycastingScene()
    bench = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0.0]]) @ TABLE.T + ORIGIN
    scene.add_triangles(o3d.core.Tensor(bench.astype(np.float32)), o3d.core.Tensor(np.array([[0, 1, 2], [0, 2, 3]], np.uint32)))
    for P, f in parts:
        scene.add_triangles(o3d.core.Tensor(P.astype(np.float32)), o3d.core.Tensor(f.astype(np.uint32)))
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    hit = scene.cast_rays(o3d.core.Tensor(np.concatenate([np.zeros_like(d), d], -1).astype(np.float32)))
    z = hit["t_hit"].numpy().astype(np.float64)
    gid = hit["geometry_ids"].numpy().astype(np.int64)
    depth = np.where(np.isfinite(z), z + np.random.default_rng(seed).normal(0, DEPTH_NOISE_M, z.shape), 0.0)
    ids = np.where(np.isfinite(z) & (gid >= 1), gid - 1, -1)
    return depth.astype(np.float32), ids


class SyncExecutor:
    """mesh_fit_executor's stand-in: a background fit done before submit() returns."""

    def submit(self, fn, *args, **kwargs):
        fut = Future()
        fut.set_result(fn(*args, **kwargs))
        return fut


def stub_server(models):
    """A PoseServer as fit_boxes() leaves it, without the pipeline."""
    s = object.__new__(ps.PoseServer)
    n = len(models)
    s.pipeline = types.SimpleNamespace(objects=[types.SimpleNamespace(lost=False) for _ in range(n)])
    s.models = list(models)
    s.fitted_models = [None] * n
    s.model_required = [True] * n
    s.model_errors = [None] * n
    s.model_retry_after = [0.0] * n
    s.model_check_fails = [0] * n
    s.model_withheld = [False] * n
    s.model_corrections = [None] * n
    s.sent_model_poses = [None] * n
    s.bindings = [None] * n
    s.still_motions, s.holding = [None] * n, [False] * n
    s.pose_priors, s.last_fitted, s.pending_binds = {}, {}, {}
    s.scale_hints = [None] * n
    s.locate_shapes, s.known_scales = {}, {}
    s.mesh_session, s.mesh_fit_job, s.mesh_fit_executor = 1, None, SyncExecutor()
    s.track_robot, s.init_report, s.archive_dir = None, None, None
    s.boxes = [None] * n
    s.surfaces, s.frame_id = [], 0
    return s


def frame(fid, depth, masks):
    return types.SimpleNamespace(id=fid, depth=depth, depth_factor=1.0, intrinsics=K,
                                 rgb=np.zeros((H, W, 3), np.uint8), mask=np.asarray(masks, np.float32)[:, None])


def init_fit(s, index, depth, mask):
    """fit_boxes()'s fit of one object on the init frame."""
    model = s.models[index]
    view = ps.observe(mask, depth.astype(np.float64), K)
    fit, reason = ps.fit_model_box(model, view, K)
    assert fit is not None, reason
    s.fitted_models[index] = model
    s.boxes[index] = fit[:2]
    s.still_motions[index] = np.eye(4)        # handle_init(): the init's motion


def turned(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def mesh_error(model, pose, v_true_cam):
    """Mean distance (m) of the fitted mesh's points from the same points of the part."""
    P = (model.points_source @ np.asarray(model.fitted_linear).T) @ pose[:3, :3].T + pose[:3, 3]
    return float(np.linalg.norm(P - v_true_cam, axis=1).mean())


TESTER = scene_mesh("PP-S1-1", "tester")
TESTER_K = 2.44                         # the simulated tester is about this many times its reconstruction


def make_tester(R_init, R_down, a=0.04, b=0.03):
    v, f = TESTER
    true_v = v * TESTER_K
    model = ps.ObjectModel(v, f)
    model.points_source = v             # the mesh's own vertices, for mesh_error()
    T_A = resting(true_v, R_init)
    T_B = resting(true_v, R_down, a, b)
    return model, true_v, f, T_A, T_B


def run_set_down(model, true_v, f, T_A, T_B, frames, motion_of, prior_on=None):
    """Init on T_A, then the part lies at T_B; motion_of(t) is the tracker's motion on frame t. Per frame: None
    (nothing sent) or (turn deg, mean mm) of the pose sent."""
    s = stub_server([model])
    depth, ids = render([(true_v @ T_A[:3, :3].T + T_A[:3, 3], f)])
    init_fit(s, 0, depth, ids == 0)
    depth, ids = render([(true_v @ T_B[:3, :3].T + T_B[:3, 3], f)], seed=1)
    v_true = true_v @ T_B[:3, :3].T + T_B[:3, 3]
    out = []
    for t in range(1, frames + 1):
        fr = frame(t, depth, [ids == 0])
        motions = s.check_carried_meshes(motion_of(t)[None], fr, None)
        if prior_on == t:
            s.take_priors({"priors": [{"object": 0, "pose": T_B.tolist(), "source": "robot_set_down"}]}, t)
        motions = s.apply_priors(motions, fr, None)
        s.update_bindings(motions, fr, None, None, observe=True)
        s.retry_pending_meshes(motions, fr, None)
        m = s.fitted_models[0]
        if m is None or s.model_withheld[0]:
            out.append(None)
            continue
        pose = motions[0] @ m.fitted_pose
        m.points_source = model.points_source
        out.append((turned(pose[:3, :3], T_B[:3, :3]), 1000 * mesh_error(m, pose, v_true)))
    return s, out


def wrong_motion(T_A, T_B, seed=3, deg=6.0, mm=6.0):
    """The tracker after a set-down: the true motion, off by a turn and a shift that grow every frame."""
    rng = np.random.default_rng(seed)
    axis = rng.normal(size=3)

    def motion(t):
        M = T_B @ np.linalg.inv(T_A)
        bad = rot(axis + 0.3 * rng.normal(size=3), deg * (t + 2))
        c = T_B[:3, 3]
        out = np.eye(4)
        out[:3, :3] = bad @ M[:3, :3]
        out[:3, 3] = bad @ (M[:3, 3] - c) + c + mm / 1000 * (t + 2) * np.array([1.0, -0.5, 0.3])
        return out
    return motion


# 1. A part set down turned over, the tracked motion wrong (MODEL_CHECK_FAILS).

@pytest.mark.parametrize("R_down", [rot([0, 0, 1], 70) @ rot([1, 0, 0], 180), rot([0, 0, 1], 40) @ rot([0, 1, 0], 90)],
                         ids=["turned-over", "stood-up"])
def test_set_down_refit_checked_and_held(R_down):
    model, true_v, f, T_A, T_B = make_tester(rot([0, 0, 1], 30), R_down)
    _, out = run_set_down(model, true_v, f, T_A, T_B, 12, wrong_motion(T_A, T_B))
    sent = [e for e in out if e is not None]
    # Nothing sent turned another way round; the motion's first frames off it by what the carried check lets
    # through, then the part held where it lies.
    assert len(sent) >= len(out) - 2
    assert all(deg < 30 for deg, _ in sent), out
    assert all(e is not None and e[0] < 15 and e[1] < 15 for e in out[3:]), out


def test_set_down_prior_taken_at_once():
    model, true_v, f, T_A, T_B = make_tester(rot([0, 0, 1], 30), rot([0, 0, 1], 70) @ rot([1, 0, 0], 180))
    s, out = run_set_down(model, true_v, f, T_A, T_B, 8, wrong_motion(T_A, T_B), prior_on=1)
    assert all(e is not None and e[0] < 15 and e[1] < 15 for e in out), out
    assert s.pose_priors[0]["status"] in ("adopted", "agrees")


def test_set_down_prior_refused_where_the_view_says_otherwise():
    model, true_v, f, T_A, T_B = make_tester(rot([0, 0, 1], 30), rot([0, 0, 1], 70))
    s = stub_server([model])
    depth, ids = render([(true_v @ T_A[:3, :3].T + T_A[:3, 3], f)])
    init_fit(s, 0, depth, ids == 0)
    fr = frame(1, depth, [ids == 0])
    motions = s.check_carried_meshes(np.eye(4)[None], fr, None)
    wrong = T_A.copy()
    wrong[:3, 3] += 0.15 * TABLE[:, 0]                       # 15 cm off: nothing there
    s.take_priors({"priors": [{"object": 0, "pose": wrong.tolist(), "source": "robot_set_down"}]}, 1)
    s.apply_priors(motions, fr, None)
    assert s.pose_priors[0]["status"] == "pending" and "off the part" in s.pose_priors[0]["why"]
    assert turned((motions[0] @ s.fitted_models[0].fitted_pose)[:3, :3], T_A[:3, :3]) < 10


def test_held_part_released_when_the_robot_moves_it():
    model, true_v, f, T_A, _ = make_tester(rot([0, 0, 1], 30), np.eye(3))
    s = stub_server([model])
    depth, ids = render([(true_v @ T_A[:3, :3].T + T_A[:3, 3], f)])
    init_fit(s, 0, depth, ids == 0)
    bad = wrong_motion(T_A, T_A)
    for t in range(1, 13):
        if t <= 5:
            T, motion = T_A, bad(t)                          # still, the tracker wrong
        else:
            M = np.eye(4)
            M[:3, :3] = rot(UP, 6.0 * (t - 5))
            M[:3, 3] = T_A[:3, 3] - M[:3, :3] @ T_A[:3, 3] + TABLE @ np.array([0.008, 0.004, 0.012]) * (t - 5)
            T = M @ T_A
            motion = M                                       # moved, the tracker right
        depth, ids = render([(true_v @ T[:3, :3].T + T[:3, 3], f)], seed=t)
        motions = s.check_carried_meshes(motion[None], frame(t, depth, [ids == 0]), None)
        assert not s.model_withheld[0]
        pose = motions[0] @ s.fitted_models[0].fitted_pose
        assert turned(pose[:3, :3], T[:3, :3]) < 15, t
        assert np.linalg.norm(pose[:3, 3] - T[:3, 3]) < 0.02, t
        if t > 7:
            assert not s.holding[0], t


# 2. The binding's evidence counted in votes (BINDING_CONFIDENCE).

def turning_binding(R_body, frames, step_deg, lift=0.0):
    """A tester turning about the bench's up by step_deg a frame, its fit published turned end for end, every
    box turn a hypothesis: the binding after `frames` frames, and the truth's index in it."""
    v, f = TESTER
    true_v = v * TESTER_K
    model = ps.ObjectModel(v, f)
    T0 = resting(true_v, R_body, lift=lift)
    s = stub_server([model])
    depth, ids = render([(true_v @ T0[:3, :3].T + T0[:3, 3], f)])
    init_fit(s, 0, depth, ids == 0)
    B, c = model.box[:3, :3], model.box[:3, 3]
    fit = ps._ModelFit(model, ps.observe(ids == 0, depth.astype(np.float64), K), K, np.random.default_rng(0))
    scale = ps.fitted_axis_scale(model)
    ways = []
    for P in [np.eye(3)] + list(model.box_turns):
        D = np.eye(4)
        D[:3, :3] = B @ P @ B.T
        D[:3, 3] = model.fitted_linear @ c - D[:3, :3] @ (model.fitted_linear @ c)
        start = model.fitted_pose @ D
        R2, t2, terms = fit.icp(scale, start[:3, :3], start[:3, 3], ps.MODEL_FINE_ROUNDS, ps.MODEL_SAMPLES,
                                ps.MODEL_FINE_POINTS, 2 * fit.tol)
        if terms is not None:
            refit = np.eye(4)
            refit[:3, :3], refit[:3, 3] = R2, t2
            if not any(ps.same_way(model, R2, w[:3, :3]) for w in ways):
                ways.append(refit)
    truth = next(i for i, w in enumerate(ways) if ps.same_way(model, w[:3, :3], T0[:3, :3]))
    wrong = next(i for i, w in enumerate(ways) if i != truth)
    model.fitted_pose = ways[wrong]
    model.fitted_doubts = [np.linalg.inv(ways[wrong]) @ w for i, w in enumerate(ways) if i != wrong]
    model.fitted_unlikely = []
    model.fitted_spin_doubt = model.fitted_ends_doubt = None
    s.update_bindings(np.eye(4)[None], frame(0, depth, [ids == 0]), None, None, observe=True)
    centre = T0[:3, 3]
    for t in range(1, frames + 1):
        M = np.eye(4)
        M[:3, :3] = rot(UP, step_deg * t)
        M[:3, 3] = centre - M[:3, :3] @ centre
        T = M @ T0
        depth, ids = render([(true_v @ T[:3, :3].T + T[:3, 3], f)], seed=t)
        fr = frame(t, depth, [ids == 0])
        motions = s.check_carried_meshes(M[None], fr, None)
        s.update_bindings(motions, fr, None, None, observe=True)
    b = s.bindings[0]
    m = s.fitted_models[0]
    truth_now = [k for k in range(len(b.turns))
                 if ps.same_way(m, (motions[0] @ m.fitted_pose @ b.turns[k])[:3, :3], T[:3, :3])]
    return b, truth_now


def test_one_view_rules_nothing_out():
    b, truth = turning_binding(rot([0, 0, 1], 30), 6, 0.0)
    assert truth and all(b.alive[k] for k in truth)
    assert not any(r and r[0] == "evidence" for r in b.ruled)
    _, _, pairs = b.odds()
    # Votes, not samples: the odds of one view stay those of a few votes.
    assert max(lo for lo, *_ in pairs.values()) < np.log(1e4)


def test_views_rule_the_wrong_ways_round_out_and_never_the_truth():
    b, truth = turning_binding(rot([0, 0, 1], 30), 14, 12.0)
    assert truth and all(b.alive[k] for k in truth)
    assert sum(1 for r in b.ruled if r and r[0] == "evidence") >= 1
    for r in b.ruled:
        if r and r[0] == "evidence":
            assert "votes" in r[1] and "frames" in r[1]


# 3. Every half turn a hypothesis (MODEL_DOUBT_HALF_TURNS).

def test_half_turns_kept_as_hypotheses():
    v, f = TESTER
    true_v = v * TESTER_K
    model = ps.ObjectModel(v, f)
    T0 = resting(true_v, rot([0, 0, 1], 0))
    occluder, of = box_mesh(0.20, 0.10, 0.13)
    O = resting(occluder, rot([0, 0, 1], 0), 0.07, -0.08)
    depth, ids = render([(true_v @ T0[:3, :3].T + T0[:3, 3], f), (occluder @ O[:3, :3].T + O[:3, 3], of)])
    view = ps.observe(ids == 0, depth.astype(np.float64), K)
    fit, reason = ps.fit_model_box(model, view, K)
    assert fit is not None, reason
    model.fitted_id = "test00"
    b = ps.Binding(model)
    B = model.box[:3, :3]
    halves = [P for P in model.box_turns if np.allclose(np.abs(P), np.eye(3))]
    found = 0
    for P in halves:
        R = model.fitted_pose[:3, :3] @ B @ P @ B.T
        found += any(ps.same_way(model, (model.fitted_pose @ T)[:3, :3], R) for T in b.turns)
    # The half turns that fit at all are kept as the binding's ways round, for
    # the views after to tell apart: some other way round than the fit is kept,
    # and the part's own is among them. (How many fit is the mesh's: two for the
    # reconstruction this was written on, one for the refined model of
    # 2026-11-19, the true one still kept.)
    assert found >= 1
    assert any(ps.same_way(model, (model.fitted_pose @ T)[:3, :3], T0[:3, :3]) for T in b.turns)


# 4. A bar's length held by the end the view shows (_ModelFit.axial()).

def test_bar_slid_back_onto_its_seen_end():
    v, f = scene_mesh("RI-S1-1", "bar")
    model = ps.ObjectModel(v, f)
    a = model.box[:3, int(np.argmax(model.extent))]
    length, radius = 0.34, 0.0135
    n = 48
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.column_stack([radius * np.cos(ang), radius * np.sin(ang)])
    cv = np.vstack([np.column_stack([ring, np.full(n, -length / 2)]), np.column_stack([ring, np.full(n, length / 2)]),
                    [[0, 0, -length / 2], [0, 0, length / 2]]])
    cf = []
    for i in range(n):
        j = (i + 1) % n
        cf += [[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]]
    cf = np.array(cf)
    axis = np.cross([0, 0, 1.0], a)
    align = rot(axis, np.degrees(np.arccos(np.clip(a[2], -1, 1)))) if np.linalg.norm(axis) > 1e-9 else np.eye(3)
    true_v = cv @ align.T
    T0 = resting(true_v, rot([0, 0, 1], 20))
    along_cam = T0[:3, :3] @ a
    hand, hf = box_mesh(0.09, 0.09, 0.07)
    hand = hand + T0[:3, 3] + 0.17 * along_cam
    depth, ids = render([(true_v @ T0[:3, :3].T + T0[:3, 3], cf), (hand, hf)])
    s = stub_server([model])
    init_fit(s, 0, depth, ids == 0)
    ends = [e["seen"] for e in model.fitted_axial["ends"]]
    assert ends.count(True) == 1                             # one end behind the hand
    for t in range(1, 6):
        motion = np.eye(4)
        motion[:3, 3] = 0.008 * t * along_cam                 # the tracker drifting along the bar
        motions = s.check_carried_meshes(motion[None], frame(t, depth, [ids == 0]), None)
        m = s.fitted_models[0]
        pose = motions[0] @ m.fitted_pose
        P = (m.points @ np.asarray(m.fitted_linear).T) @ pose[:3, :3].T + pose[:3, 3]
        seen_end = ((P - T0[:3, 3]) @ along_cam).min()
        assert abs(seen_end + length / 2) < 0.009, (t, seen_end)     # 1.5 of the 6 mm TOL these renders had
        assert m.carried_axial is not None


# 5. A plate's thickness from the support (MODEL_SUPPORT_TOP_PERCENTILE).

def test_plate_thickness_from_the_support():
    v, f = box_mesh(0.07, 0.025, 0.005)                      # the mesh: 5 mm thick
    true_v = v * np.array([2.4, 2.4, 0.6])                    # the part: 3 mm thick
    model = ps.ObjectModel(v, f)
    T0 = resting(true_v, rot([0, 0, 1], 25))
    depth, ids = render([(true_v @ T0[:3, :3].T + T0[:3, 3], f)])
    view = ps.observe(ids == 0, depth.astype(np.float64), K)
    fit, reason = ps.fit_model_box(model, view, K)
    assert fit is not None, reason
    scale = ps.fitted_axis_scale(model)
    k = int(np.argmin(scale * model.extent))
    assert model.fitted_axis_source[k] == "support"
    assert abs(scale[k] * model.extent[k] - 0.003) < 0.0015
    P = (model.points @ np.asarray(model.fitted_linear).T) @ model.fitted_pose[:3, :3].T + model.fitted_pose[:3, 3]
    heights = (P - ORIGIN) @ UP
    assert abs(heights.min()) < 0.0015                       # on the bench, not into it


# 7. Every way round in doubt said of what kind, about which axis.

def test_doubt_kinds_in_the_reply():
    model, true_v, f, T_A, _ = make_tester(rot([0, 0, 1], 30), np.eye(3))
    s = stub_server([model])
    depth, ids = render([(true_v @ T_A[:3, :3].T + T_A[:3, 3], f)])
    init_fit(s, 0, depth, ids == 0)
    B, c = model.box[:3, :3], model.box[:3, 3]
    doubts = []
    for P in (np.diag([-1.0, -1, 1]), np.diag([-1.0, 1, -1]), np.diag([1.0, -1, -1])):
        D = np.eye(4)
        D[:3, :3] = B @ P @ B.T
        D[:3, 3] = model.fitted_linear @ c - D[:3, :3] @ (model.fitted_linear @ c)
        doubts.append(D)
    model.fitted_doubts = doubts
    model.fitted_spin_doubt = model.fitted_ends_doubt = None
    reply = s.bboxes(np.eye(4)[None], frame(0, depth, [ids == 0]))[0]
    kinds = reply["model_doubt_kinds"]
    assert len(kinds) == len(reply["model_doubts"]) == 3
    assert sum(k["kind"] == "ends" for k in kinds) == 2 and len(reply["model_ends_doubts"]) == 2
    assert all(abs(k["deg"] - 180) < 1 for k in kinds)


# 6. A track request answered in time though its frame is not (SERVER_REPLY_SHARE).

def test_track_answered_stale_while_a_frame_takes_long():
    s = object.__new__(ps.PoseServer)
    s.frame_id, s.last_reply = 7, {"ok": True, "frame_id": 6, "poses": [], "lost": []}
    s.init_report = None
    slow = threading.Event()

    def frame_reply(cmd, meta, parts, t0):
        if meta.get("slow"):
            slow.wait(3.0)
        s.frame_id += 1
        s.last_reply = {"ok": True, "frame_id": s.frame_id - 1}
        return s.last_reply

    s.frame_reply = frame_reply
    t0 = time.time()
    reply = s.answer_track({"cmd": "track", "timeout_ms": 1000, "slow": True}, [], t0)
    assert reply["stale"]["working_on"] == 7 and reply["frame_id"] == 6
    assert time.time() - t0 < 0.5 + 0.3
    t1 = time.time()
    again = s.answer_track({"cmd": "track", "timeout_ms": 1000}, [], t1)
    assert "stale" in again and time.time() - t1 < 0.1      # still busy: answered at once, the frame dropped
    slow.set()
    s.track_job["future"].result(timeout=5)
    fresh = s.answer_track({"cmd": "track", "timeout_ms": 1000}, [], time.time())
    assert "stale" not in fresh and fresh["frame_id"] == 8
    plain = s.answer_track({"cmd": "track"}, [], time.time())  # a client that says nothing: as before
    assert "stale" not in plain and plain["frame_id"] == 9


# 7. The pose search shared among fit worker processes (FIT_WORKERS).

def test_fit_workers_fit_as_one_process_does():
    """The fit with its starts shared among workers comes out as fitted in
    one process, to the bit: the starts are independent and taken in order."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts/remote"))
    import pose_server as named               # by a name the workers can import it by
    v, f = TESTER
    true_v = v * TESTER_K
    T = resting(true_v, rot([0, 0, 1], 30.0), 0.02, 0.01)
    depth, ids = render([(true_v @ T[:3, :3].T + T[:3, 3], f)], seed=5)
    view = named.observe(ids == 0, depth.astype(np.float64), K)

    def fitted():
        model = named.ObjectModel(v, f)
        fit, reason = named.fit_model_box(model, view, K)
        assert fit is not None, reason
        return fit, model.fitted_pose, model.fitted_linear, model.fitted_doubts, model.fitted_unlikely

    alone = fitted()
    assert named.start_fit_pool(2) == 2
    try:
        shared = fitted()
    finally:
        named.stop_fit_pool()
    (T1, e1, n1), *rest1 = alone
    (T2, e2, n2), *rest2 = shared
    assert np.array_equal(T1, T2) and np.array_equal(e1, e2) and n1 == n2
    assert np.array_equal(rest1[0], rest2[0]) and np.array_equal(rest1[1], rest2[1])
    for a, b in zip(rest1[2:], rest2[2:]):
        assert len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def test_locate_fits_each_set_of_inputs_once(monkeypatch):
    """A later locate round's proposal, seen as before, is not fitted again:
    the fit is reused, a copy each time; any input changed, it is fitted.
    The fits of one batch are made side by side, their results in order."""
    calls = []

    def quick_fit(model, view, K, screen=False, through=None, image=None):
        calls.append(screen)
        if view[4] == "fails":
            raise ValueError("no fit")
        return (True, float(view[1].sum())), (np.eye(3), np.zeros(3), np.ones(3))
    monkeypatch.setattr(ps, "_quick_fit", quick_fit)
    kept = types.SimpleNamespace(done={}, reused=0)
    model, K = object(), np.eye(3)
    mask = np.zeros((6, 6), bool)
    mask[1:4, 2:5] = True
    view = (np.zeros((6, 6, 3)), mask, mask.copy(), None, "raw mask")
    same = tuple(np.copy(v) if isinstance(v, np.ndarray) else v for v in view)
    first, again = ps._kept_quick_fits(kept, model, K, [(view, None), (same, None)])
    assert calls == [False] and kept.reused == 1
    assert first is not again and first[1][0] is not again[1][0]
    assert first[0] == again[0] and all(np.array_equal(a, b) for a, b in zip(first[1], again[1]))
    moved = mask.copy()
    moved[0, 0] = True
    found = ps._kept_quick_fits(kept, model, K, [
        (view, None),                                   # made before: reused
        (view[:1] + (moved,) + view[2:], None),         # another mask
        (view, mask),                                   # joined through
        (view[:4] + ("fails",), None),                  # raises: None
    ])
    assert len(calls) == 4 and kept.reused == 2
    assert [f[0][1] if f else None for f in found] == [9.0, 10.0, 9.0, None]
    ps._kept_quick_fits(kept, model, K, [(view, None)], screen=True)
    ps._kept_quick_fits(kept, object(), K, [(view, None)])
    assert calls[-2:] == [True, False] and kept.reused == 2
    ps._kept_quick_fits(None, model, K, [(view, None)])
    assert len(calls) == 7


# 9. A way round ruled out holds while tracked through, and is in doubt again after a loss
#    (LOCK_CONTINUITY_MAX_GAP_S).

def bar_with_hidden_bump():
    """A bar with a small bump under one end, and its pose on the bench with the bump in the bench:
    the depth shows the bar alike either way round about the vertical, the bump being where it is not."""
    v, f = box_mesh(0.20, 0.04, 0.03)
    bv, bf = box_mesh(0.012, 0.006, 0.006)
    bv = bv + np.array([0.07, 0.0, -0.018])
    v, f = np.vstack([v, bv]), np.vstack([f, bf + len(v)])
    return v, f, resting(v, np.eye(3), lift=-0.006)


def locked_flip_server(turned_first=False):
    """(server, model, P, T, M, v, f): the bar published at P, fitted at its own size -- where it lies, or
    with `turned_first` turned from there by T; its binding P's way round and T, the half turn about its box
    axis up the bench, T ruled out by the person; M, the tracker's motion that turns P by T in place. The
    depth is the same either way round, the bump in the bench."""
    v, f, P = bar_with_hidden_bump()
    model = ps.ObjectModel(v, f)
    s = stub_server([model])
    model.fitted_pose, model.fitted_linear, model.fitted_scale = P.copy(), np.eye(3), 1.0
    model.fitted_quality, model.fitted_measured, model.fitted_tol = "fit", True, None
    model.fitted_id = "abcdef" + "0" * 26
    B, c = model.box[:3, :3], model.box[:3, 3]
    up = int(np.argmax(np.abs((P[:3, :3] @ B).T @ UP)))
    flip = -np.ones(3)
    flip[up] = 1.0
    T = np.eye(4)
    T[:3, :3] = B @ np.diag(flip) @ B.T
    T[:3, 3] = c - T[:3, :3] @ c
    if turned_first:
        P = P @ T
        model.fitted_pose = P.copy()
    model.fitted_doubts, model.fitted_unlikely = [T], []
    model.fitted_spin_doubt = model.fitted_ends_doubt = None
    s.fitted_models[0] = model
    s.still_motions[0] = np.eye(4)
    b = s.bindings[0] = ps.Binding(model)
    assert len(b.turns) == 2, "the half turn is a way round of its own"
    assert b.choose(b.ids[0], "person") and b.state() == "locked"
    return s, model, P, T, P @ T @ np.linalg.inv(P), v, f


def scene(v, f, pose, seed):
    depth, ids = render([(v @ pose[:3, :3].T + pose[:3, 3], f)], seed=seed)
    return depth, ids


def view_costs(model, depth, ids, *poses):
    fit = ps.carried_view(model, ids == 0, depth.astype(np.float64), K)
    return [ps.correct_carried_pose(fit, model, pose)[1] for pose in poses]


def test_ruled_out_turn_undone_while_tracked_through():
    """Tracked through, the tracker's half turn onto the way round the person ruled out is undone. The
    view prefers that turn, by less than its noise: before, it was sent."""
    s, model, P, T, M, v, f = locked_flip_server()
    b = s.bindings[0]
    depth, ids = scene(v, f, P, 5)
    c_P, c_turned = view_costs(model, depth, ids, P, P @ T)
    assert c_turned < c_P - ps.MODEL_CORRECT_MIN_GAIN and c_P - c_turned < ps.MODEL_TURN_COST_SLACK
    for t in range(1, 4):
        fr = frame(t, depth, [ids == 0])
        motions = s.check_carried_meshes(M[None], fr, None)
        s.update_bindings(motions, fr, None, None, observe=True)
        sent = motions[0] @ model.fitted_pose
        assert not s.model_withheld[0]
        assert turned(sent[:3, :3], P[:3, :3]) < 5.0, f"frame {t}: the tracker's half turn sent"
        assert s.ruled_undoing[0] == b.ids[1]
    assert b.state() == "locked"
    # The worker's check undoes it alike (CHECK_IN_WORKER) ...
    found = ps.carried_check_of(model, ids == 0, depth, 1.0, K, None, None, M @ P, M @ P, np.eye(4), False,
                                False, [(b.ids[1], b.turns[1])], True)
    assert found["fit"] and not found["why"] and found["undone"] == b.ids[1]
    assert turned(found["pose"][:3, :3], P[:3, :3]) < 5.0
    # ... and with nothing ruled out sends it as tracked, as before.
    found = ps.carried_check_of(model, ids == 0, depth, 1.0, K, None, None, M @ P, M @ P, np.eye(4), False,
                                False, [], True)
    assert found["undone"] is None and turned(found["pose"][:3, :3], (P @ T)[:3, :3]) < 5.0


def test_ruled_out_turn_in_doubt_again_after_a_loss():
    """Found again after a loss turned by the ruled-out way round, the part may really have turned so: sent
    as tracked -- neither undone, nor held where it was for fitting the view better by the depth's noise, as
    before -- and the way round undoing the turn is in doubt again."""
    s, model, P, T, M, v, f = locked_flip_server(turned_first=True)
    b = s.bindings[0]
    depth, ids = scene(v, f, P, 5)
    c_P, c_turned = view_costs(model, depth, ids, P, P @ T)
    assert c_P < c_turned - ps.MODEL_CORRECT_MIN_GAIN and c_turned - c_P < ps.MODEL_TURN_COST_SLACK
    s.pipeline.objects[0].lost = True
    s.check_carried_meshes(np.eye(4)[None], frame(1, depth, [ids == 0]), None)
    assert s.track_gaps[0]["lost"]
    s.pipeline.objects[0].lost = False
    fr = frame(2, depth, [ids == 0])
    motions = s.check_carried_meshes(M[None], fr, None)
    s.update_bindings(motions, fr, None, None, observe=True)
    sent = motions[0] @ model.fitted_pose
    assert turned(sent[:3, :3], (P @ T)[:3, :3]) < 5.0
    assert s.ruled_undoing[0] is None and not s.holding[0]
    assert b.state() == "ambiguous" and b.by == "reopened after tracking was lost"
    assert model.fitted_doubts and ps.same_way(model, model.fitted_doubts[0][:3, :3], np.linalg.inv(T)[:3, :3])
    assert not s.track_gaps[0]["lost"]
    # The worker's check keeps the tracked pose alike; tracked through, it would hold it where it was.
    for continuous, held in ((False, False), (True, True)):
        found = ps.carried_check_of(model, ids == 0, depth, 1.0, K, None, None, M @ P, M @ P, np.eye(4), False,
                                    False, [(b.ids[1], T)], continuous)
        assert found["held_here"] == held
        assert turned(found["pose"][:3, :3], (P if held else P @ T)[:3, :3]) < 5.0


def test_a_long_gap_is_no_tracking_through():
    """No frame on the part for longer than LOCK_CONTINUITY_MAX_GAP_S is as a loss."""
    s, model, P, T, M, v, f = locked_flip_server(turned_first=True)
    depth, ids = scene(v, f, P, 5)
    fr = frame(1, depth, [ids == 0])
    fr.timestamp = 100.0
    s.check_carried_meshes(np.eye(4)[None], fr, None)
    assert s.track_gaps[0] == {"lost": False, "time": 100.0}
    fr = frame(2, depth, [ids == 0])
    fr.timestamp = 100.0 + ps.LOCK_CONTINUITY_MAX_GAP_S + 1.0
    motions = s.check_carried_meshes(M[None], fr, None)
    sent = motions[0] @ model.fitted_pose
    assert turned(sent[:3, :3], (P @ T)[:3, :3]) < 5.0
    assert 0 in s.binding_reopen


def guide_box(sent_mm, mask_mm, frames=2):
    """guide_scale() on a part with no mesh, its box sent `sent_mm` and its
    mask's `mask_mm` (both along the camera's axes, at its origin), on
    `frames` frames MASK_SCALE_EVERY_S apart: (the box after, the entry)."""
    s = stub_server([None])
    T0 = np.eye(4)
    s.boxes[0] = (T0, np.array(sent_mm, float) / 1000)
    entry = {"similarity": ps.box_similarity(np.array(mask_mm, float), np.array(sent_mm, float))}
    motions = np.eye(4)[None].copy()
    for k in range(frames):
        frame = types.SimpleNamespace(id=k, timestamp=10.0 + k * (ps.MASK_SCALE_EVERY_S + 1))
        s.guide_scale(0, entry, motions, frame, None, np.eye(4), np.array(mask_mm, float) / 1000, T0, s.boxes[0])
    return s.boxes[0], entry


def test_side_similarities():
    np.testing.assert_allclose(ps.side_similarities([0.060, 0.300, 0.011], [0.120, 0.011, 0.060]),
                               [1.0, 1.0, 0.4])
    assert not ps.side_similarities([0.0, 0.1, 0.1], [0.1, 0.1, 0.1]).any()


def test_mask_box_guides_size_with_two_sides_alike():
    """Two sides alike, the third the mask's half: guided, though the volume is x0.40 (once refused at x0.5)."""
    box, entry = guide_box([60, 300, 11], [60, 120, 11])
    assert entry["guide"] == pytest.approx(0.4)
    np.testing.assert_allclose(box[1] * 1000, [60, 120, 11], atol=1e-6)


def test_mask_box_does_not_guide_size_with_one_side_alike():
    """One side alike, the others 0.73-0.75 of it: not guided, though the volume is x1.82 (once guided)."""
    box, entry = guide_box([60, 300, 11], [80, 300, 15])
    assert entry.get("guide") is None
    np.testing.assert_allclose(box[1] * 1000, [60, 300, 11], atol=1e-6)


def box_turn(Ra, Rb):
    """The least turn (deg) between two boxes' axes, over a box's 24 turns onto itself."""
    return min(turned(Ra, Rb @ M) for M in ps._BOX_TURNS)


def test_mask_box_along_fixed_axes():
    """A tester standing on an edge: min_obb() boxes it across the faces seen, 20+ deg off; along the axes of
    the box sent (MASK_BOX_AXES), 1 deg off them, it is boxed along them, its cross-section the part's."""
    v, f = TESTER
    true_v = v * TESTER_K
    T = resting(true_v, rot([0, 0, 1], 40) @ rot([0, 1, 0], 45))
    depth, ids = render([(true_v @ T[:3, :3].T + T[:3, 3], f)])
    metres = depth.astype(np.float64)
    T_free, _, _ = ps.mask_depth_box(ids == 0, metres, K)
    assert box_turn(T[:3, :3], T_free[:3, :3]) > 20.0       # what the fixed axes are for
    axes = T[:3, :3] @ rot([1, 1, 0], 1.0)
    T_box, extent, _ = ps.mask_depth_box(ids == 0, metres, K, axes)
    np.testing.assert_allclose(T_box[:3, :3], ps.fixed_axes(axes), atol=1e-9)
    along = np.ptp(true_v, 0)                                # the mesh's axes are its box's
    assert np.all(np.abs(extent[:2] - along[:2]) < 0.012)   # its cross-section within 12 mm
    assert 0.6 * along[2] < extent[2] <= along[2] + 0.005   # its length as far as it is seen


def test_fixed_axes():
    R = rot([1, 2, 3], 40)
    np.testing.assert_allclose(ps.fixed_axes(R), R, atol=1e-12)
    np.testing.assert_allclose(ps.fixed_axes(1.01 * R), R, atol=1e-9)          # made a rotation
    assert np.linalg.det(ps.fixed_axes(R @ np.diag([1, 1, -1]))) > 0           # a reflected box's axes
    for bad in (None, np.zeros((3, 3)), np.full((3, 3), np.nan), np.eye(2)):
        assert ps.fixed_axes(bad) is None


def test_mask_box_axes():
    """The reply's mask boxes: each tracked part's along its box in "bboxes"; a lost one's, or one with no box,
    its own; all their own with MASK_BOX_AXES off."""
    s = stub_server([None, None, None])
    R = rot([0, 0, 1], 30)
    pose = np.eye(4)
    pose[:3, :3] = R
    bboxes = [{"pose": pose.tolist()}, {"pose": pose.tolist()}, None]
    axes = s.mask_box_axes(bboxes, [False, True, False])
    np.testing.assert_allclose(axes[0], R)
    assert axes[1] is None and axes[2] is None
    old = ps.MASK_BOX_AXES
    try:
        ps.MASK_BOX_AXES = False
        assert s.mask_box_axes(bboxes, [False, False, False]) is None
    finally:
        ps.MASK_BOX_AXES = old


def test_centre_on_seen_axes():
    """Moved along the axes the mask box spans within MASK_CORRECT_SEEN_SHARE either way, kept along the rest."""
    T_ref = np.eye(4)
    T_ref[:3, :3] = rot([0, 0, 1], 90)                       # its axis 0 is the camera's y
    T_box = np.eye(4)
    T_box[:3, :3] = T_ref[:3, :3]
    T_box[:3, 3] = [0.01, 0.02, 0.03]                        # along its axes: 0.02, -0.01, 0.03
    out, spans = ps.centre_on_seen_axes(T_ref, [0.1, 0.05, 0.02], T_box, [0.095, 0.03, 0.03])
    assert spans.tolist() == [True, False, False]            # 0.95; 0.6 (an end hidden); 1.5 (past the part)
    np.testing.assert_allclose(out[:3, 3], [0.0, 0.02, 0.0], atol=1e-12)
    np.testing.assert_allclose(out[:3, :3], T_box[:3, :3])


def test_mask_box_correction_does_not_move_box_off():
    """A tester standing on an edge, no mesh, its box sent 8 mm off: corrected to its mask's box only along the
    axes the box spans end to end, it ends no farther off (the mask box's own centre: 13 mm off, its length seen
    168 of 194 mm)."""
    v, f = TESTER
    true_v = v * TESTER_K
    T = resting(true_v, rot([0, 0, 1], 40) @ rot([0, 1, 0], 45))
    s = stub_server([None])
    s.objects_lost = lambda fr: [False]
    T0 = T.copy()
    T0[:3, :3] = T[:3, :3] @ rot([1, 1, 0], 1.0)
    T0[:3, 3] = T[:3, 3] + [0.008, 0.0, 0.0]
    s.boxes[0] = (T0, np.ptp(true_v, 0))
    depth, ids = render([(true_v @ T[:3, :3].T + T[:3, 3], f)])
    fr = frame(0, depth, [ids == 0])
    fr.timestamp = 100.0
    motions = s.trust_mask_boxes(np.eye(4)[None], fr, None)
    entry = s.mask_trust[1][0]
    assert entry["trusted"] and entry["recovered"] == "corrected"
    sent = motions[0] @ T0
    assert turned(sent[:3, :3], T0[:3, :3]) < 0.01           # its axes kept (MASK_BOX_AXES)
    assert np.linalg.norm(sent[:3, 3] - T[:3, 3]) <= 0.0085


def drawn_out_rescale(v, f, k, R_body, factor=1.6, frames=4):
    """A part (mesh v, f; the part k times it) lying at R_body, its mesh fitted on the init, then drawn out
    `factor` times along its length about its box's centre (as a live run's sample was, 207 -> 310 mm) and
    tracked still: (its length after the rescales, the part's), m."""
    true_v = v * k
    T = resting(true_v, R_body, a=0.0, b=0.02)
    P = true_v @ T[:3, :3].T + T[:3, 3]
    s = stub_server([ps.ObjectModel(v, f)])
    s.objects_lost = lambda fr: [False]
    depth, ids = render([(P, f)])
    init_fit(s, 0, depth, ids == 0)
    m = s.fitted_models[0]
    sc = ps.fitted_axis_scale(m).copy()
    j = int(np.argmax(sc * m.extent))
    B, c = m.box[:3, :3], m.box[:3, 3]
    centre = m.fitted_pose[:3, :3] @ (np.asarray(m.fitted_linear) @ c) + m.fitted_pose[:3, 3]
    sc[j] *= factor
    m.fitted_linear, m.fitted_scale = (B * sc) @ B.T, ps._overall(sc)
    m.fitted_pose = m.fitted_pose.copy()
    m.fitted_pose[:3, 3] = centre - m.fitted_pose[:3, :3] @ (m.fitted_linear @ c)
    s.boxes[0] = ps.fitted_box(m)
    for t in range(1, frames + 1):
        depth, ids = render([(P, f)], seed=t)
        fr = frame(t, depth, [ids == 0])
        fr.timestamp = 100.0 + 2.0 * t
        s.trust_mask_boxes(np.eye(4)[None], fr, None)
    after = ps.fitted_axis_scale(s.fitted_models[0]) * m.extent
    return after[j], float(np.ptp(true_v, 0).max())


def test_rescale_takes_mask_length_of_drawn_out_tester():
    """Its mask box 170 of its 194 mm (its ends come down to the bench, cut with it): from 298 mm back to within
    5 % of the part, started past the mask box's length (MASK_SCALE_MEASURED_SLACK); kept at 298 before."""
    length, true = drawn_out_rescale(*TESTER, TESTER_K, rot([0, 0, 1], 30))
    assert abs(length / true - 1) < 0.05


def test_rescale_takes_mask_length_of_drawn_out_block():
    """A flat-ended block, its mask box its length: back from 281 mm to within 3 % of its 180, not grown past
    it to the most the polish may (MASK_SCALE_MEASURED_SLACK); kept at 281 before."""
    length, true = drawn_out_rescale(*box_mesh(0.016, 0.016, 0.075), 2.4, rot([0, 0, 1], 30))
    assert abs(length / true - 1) < 0.03


def rendered_tester_view():
    v, f = TESTER
    true_v = v * TESTER_K
    T = resting(true_v, rot([0, 0, 1], 30))
    depth, ids = render([(true_v @ T[:3, :3].T + T[:3, 3], f)])
    model = ps.ObjectModel(v, f)
    return model, true_v, ps.observe(ids == 0, depth.astype(np.float64), K)


# A live run's tester, remembered from one wrong fit (17 x 7 x 3 mm) and a rescale of it, as its mesh's scales.
TINY_TESTER_MM = np.array([14.9, 6.0, 2.6])


def test_remembered_size_does_not_cut_view():
    """A remembered shape a third of the part's no longer cuts the view to its size (OBS_CUT_BY_VIEW_ONLY): the
    mesh is fitted on all its points, at the part's size; cut, 138 of 2185 were left, fitted 107 mm long."""
    model, true_v, view = rendered_tester_view()
    tiny = TINY_TESTER_MM / 1000 / model.extent
    fit, reason = ps.fit_model_box(model, view, K, known_shape=tiny, scale_hint=float(ps._overall(tiny)))
    assert fit is not None, reason
    np.testing.assert_allclose(np.sort(fit[1]), np.sort(np.ptp(true_v, 0)), rtol=0.1)


def test_cover_refuses_fit_of_cut_view():
    """The view cut to a remembered size as before: the fit explains 6 % of its points, and is refused
    (MODEL_MIN_COVER), though its fitness on the points kept is 0.96."""
    model, _, view = rendered_tester_view()
    tiny = TINY_TESTER_MM / 1000 / model.extent
    old = ps.OBS_CUT_BY_VIEW_ONLY
    try:
        ps.OBS_CUT_BY_VIEW_ONLY = False
        fit, reason = ps.fit_model_box(model, view, K, known_shape=tiny, scale_hint=float(ps._overall(tiny)))
    finally:
        ps.OBS_CUT_BY_VIEW_ONLY = old
    assert fit is None and "of the part's depth points" in reason


def test_model_pose_rejection_cover():
    terms = {"fitness": 0.95, "contradiction": 0.0, "penetration": 0.0, "open_points": 500, "p95_distance": 0.001,
             "obs_points": 500, "mesh_points": 500, "tol": 0.005}
    assert ps.model_pose_rejection(dict(terms, cover=0.9)) == ""
    assert "depth points" in ps.model_pose_rejection(dict(terms, cover=0.07), coarse=True)
    assert ps.model_pose_rejection(terms) == ""                   # terms made without it: not judged on it


def test_mesh_outline_check():
    """The published mesh's outline against the part's mask (MODEL_OUTLINE_STEP): at the part's pose it covers
    the mask; narrowed inside the part's points it is all on the mask, a third of the mask uncovered -- what the
    fit's cost does not see (a live tester: 1 % outside, 34 % uncovered); turned, the mask is uncovered too."""
    v, f = TESTER
    model = ps.ObjectModel(v, f)
    B = model.box[:3, :3]
    L = B @ np.diag([2.0, 2.5, 2.8]) @ B.T
    T = resting(v @ L.T, rot([0, 0, 1], 30))                 # standing on an end
    depth, ids = render([((v @ L.T) @ T[:3, :3].T + T[:3, 3], f)])
    mask = (ids == 0)[::ps.MODEL_OUTLINE_STEP, ::ps.MODEL_OUTLINE_STEP]
    centre = T[:3, :3] @ (L @ model.box[:3, 3]) + T[:3, 3]

    def about_centre(Lx, turn=np.eye(3)):
        P = T.copy()
        P[:3, :3] = T[:3, :3] @ turn
        P[:3, 3] = centre - P[:3, :3] @ (Lx @ model.box[:3, 3])
        return P

    true = ps.mesh_outline_check(model, T, L, K, mask)
    assert true["iou"] > 0.9 and true["uncovered"] < 0.03
    narrow = B @ np.diag([1.4, 1.75, 2.8]) @ B.T
    inside = ps.mesh_outline_check(model, about_centre(narrow), narrow, K, mask)
    assert inside["outside"] < 0.02 and inside["uncovered"] > 0.25
    turned = ps.mesh_outline_check(model, about_centre(L, rot(T[:3, :3].T @ (TABLE @ [1.0, 0, 0]), 25)), L, K, mask)
    assert turned["iou"] < true["iou"] - 0.1 and turned["uncovered"] > 0.1
    # out of sight behind the robot: neither side counts it
    hidden = ps.mesh_outline_check(model, T, L, K, mask, exclude=mask.copy())
    assert hidden["uncovered"] is None and hidden["iou"] == 0.0


def test_reply_has_model_outline():
    v, f = TESTER
    true_v = v * TESTER_K
    T = resting(true_v, rot([0, 0, 1], 30))
    depth, ids = render([(true_v @ T[:3, :3].T + T[:3, 3], f)])
    s = stub_server([ps.ObjectModel(v, f)])
    init_fit(s, 0, depth, ids == 0)
    outline = s.bboxes(np.eye(4)[None], frame(1, depth, [ids == 0]))[0]["model_outline"]
    assert outline["iou"] > 0.85 and set(outline) == {"iou", "outside", "uncovered"}


def test_outline_cost_regrows_narrowed_mesh(monkeypatch):
    """With the outline in the fit's cost (MODEL_OUTLINE_COST), a mesh narrowed on the part's seen face -- its
    sides behind the part's points, so "hidden" -- grows back across; without it, nothing in the cost asks it to."""
    v, f = TESTER
    model = ps.ObjectModel(v, f)
    B = model.box[:3, :3]
    s_true = np.array([2.0, 2.5, 2.8])
    L = B @ np.diag(s_true) @ B.T
    T = resting(v @ L.T, rot([0, 0, 1], 30))
    depth, ids = render([((v @ L.T) @ T[:3, :3].T + T[:3, 3], f)])
    view = ps.observe(ids == 0, depth, K)
    R0, centre = T[:3, :3], T[:3, :3] @ (L @ model.box[:3, 3]) + T[:3, 3]
    across = np.arange(3) != np.argmax(s_true * model.extent)
    s0 = s_true * np.where(across, 0.8, 1.0)
    grown = {}
    for on in (False, True):
        monkeypatch.setattr(ps, "MODEL_OUTLINE_COST", on)
        fit = ps._ModelFit(model, view, K, np.random.default_rng(0))
        t0 = centre - R0 @ (fit.linear(s0) @ model.box[:3, 3])
        terms = fit.terms(s0, R0, t0, ps.MODEL_SAMPLES, ps.MODEL_FINE_POINTS)
        assert ("outline" in terms) == on
        _, _, _, s = fit.polish(s0, R0, t0, terms, free_axes=True)
        grown[on] = (np.asarray(s) / s_true)[across]
    assert np.all(grown[False] < 0.82)
    assert np.all(grown[True] > 0.86)


def tracked_tester():
    """A stub server tracking the tester at rest, fitted on its init frame; that frame's depth and mask."""
    v, f = TESTER
    true_v = v * TESTER_K
    T = resting(true_v, rot([0, 0, 1], 30))
    depth, ids = render([(true_v @ T[:3, :3].T + T[:3, 3], f)])
    s = stub_server([ps.ObjectModel(v, f)])
    init_fit(s, 0, depth, ids == 0)
    return s, depth, ids == 0, true_v, f


def test_points_topped_up_where_few_registered():
    """Its mesh pose checked on the part, a part registered on fewer than TOPUP_MIN_POINTS has its points
    sampled afresh there (reseed_requests), at most once in TOPUP_EVERY_FRAMES frames; on enough, not."""
    s, depth, mask, _, _ = tracked_tester()
    s.registered_now = lambda: [ps.TOPUP_MIN_POINTS + 10]
    s.check_carried_meshes(np.eye(4)[None], frame(1, depth, [mask]), None)
    assert not getattr(s, "reseed_requests", None)
    s.registered_now = lambda: [5]
    s.check_carried_meshes(np.eye(4)[None], frame(2, depth, [mask]), None)
    fr, motion = s.reseed_requests.pop(0)
    assert fr.id == 2 and np.allclose(motion, s.still_motions[0])
    s.check_carried_meshes(np.eye(4)[None], frame(3, depth, [mask]), None)
    assert 0 not in s.reseed_requests
    s.check_carried_meshes(np.eye(4)[None], frame(2 + ps.TOPUP_EVERY_FRAMES, depth, [mask]), None)
    assert 0 in s.reseed_requests


def test_lost_part_found_again_where_held():
    """Lost to the tracker, the part still where it was last on it: found again by its mesh there (FOUND_MIN_IOU),
    sent as seen and the tracker started again; moved away, not."""
    s, depth, mask, true_v, f = tracked_tester()
    s.pipeline.objects[0].lost = True
    frozen = np.eye(4)
    frozen[:3, 3] = [0.08, -0.05, 0.0]                 # where the front end froze it: off the part
    motions = s.check_carried_meshes(frozen[None], frame(5, depth, [mask]), None)
    assert s.hold_seen[0] == 5 and 0 in s.reseed_requests
    assert np.linalg.norm(motions[0][:3, 3]) < 0.01     # back where it was, not where the front end left it
    # moved 15 cm off: not where it was held
    s2, _, _, _, _ = tracked_tester()
    s2.pipeline.objects[0].lost = True
    T = resting(true_v, rot([0, 0, 1], 30), a=0.15)
    depth2, ids2 = render([(true_v @ T[:3, :3].T + T[:3, 3], f)])
    s2.check_carried_meshes(np.eye(4)[None], frame(5, depth2, [ids2 == 0]), None)
    assert 0 not in (getattr(s2, "hold_seen", None) or {}) and not getattr(s2, "reseed_requests", None)


def test_session_scale_from_covering_outlines():
    """The size a mesh is tracked at is remembered from frames its outline covers its mask (LOCATE_SESSION_MIN_IOU)
    and looked for at when located again; poorly covering ones -- a speck fitted -- are not."""
    s, _, _, _, _ = tracked_tester()
    model = s.fitted_models[0]
    model.model_id = "tester"
    s.note_session_scale(model, {"iou": 0.4, "outside": 0.6, "uncovered": 0.0})
    assert s.session_scale(model) is None
    s.note_session_scale(model, {"iou": 0.85, "outside": 0.05, "uncovered": 0.1})
    assert np.isclose(s.session_scale(model), ps._overall(ps.fitted_axis_scale(model)))


def test_located_within_session_scale():
    """Located again (no click) after it was tracked, a mesh is looked for at the size it was tracked at
    (LOCATE_SESSION_SCALE_SLACK): a speck of its shape, fitting well at a fifth of it, is refused by its size."""
    v, f = TESTER
    big, small = v * TESTER_K, v * TESTER_K * 0.2
    Tb = resting(big, rot([0, 0, 1], 30), a=-0.08)
    Ts = resting(small, rot([0, 0, 1], 70), a=0.12, b=0.06)
    depth, ids = render([(big @ Tb[:3, :3].T + Tb[:3, 3], f), (small @ Ts[:3, :3].T + Ts[:3, 3], f)])
    model = ps.ObjectModel(v, f)
    model.session_scale = TESTER_K
    within = (TESTER_K / ps.LOCATE_SESSION_SCALE_SLACK, TESTER_K * ps.LOCATE_SESSION_SCALE_SLACK)
    why = []
    _, region, _, fit = ps.locate_with_mesh(model, [ids == 1, ids == 0], depth.astype(np.float64), K, why=why,
                                            scales=within)
    assert (region & (ids == 0)).sum() > 0.9 * region.sum()
    assert within[0] <= fit[1] <= within[1]
    assert any(which == 0 and "not" in said for which, said in why)
