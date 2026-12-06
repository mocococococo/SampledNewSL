from __future__ import annotations

import contextlib
import gc
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
import torch
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[3]
NEWSL_DIR = REPO_ROOT / "NewSL"
KURA_DIR = REPO_ROOT / "Kuracurling_SHOT"
KURA_SIM_DIR = KURA_DIR / "mcts" / "FCV1Simulation" / "src"
KURA_SIM_RELEASE_DIR = KURA_SIM_DIR / "build" / "Release"

_SHARED_MODULE_PREFIXES = (
    "board",
    "common",
    "dc3client",
    "learning_param",
    "mcts",
    "nn",
    "other",
    "policy_shot",
    "shot",
)


def _prepend_sys_path(path: Path) -> None:
    path_str = str(path)
    if path_str in sys.path:
        sys.path.remove(path_str)
    sys.path.insert(0, path_str)


def _remove_sys_path(path: Path) -> None:
    path_str = str(path)
    while path_str in sys.path:
        sys.path.remove(path_str)


def _purge_shared_modules() -> None:
    for module_name in list(sys.modules):
        if any(
            module_name == prefix or module_name.startswith(prefix + ".")
            for prefix in _SHARED_MODULE_PREFIXES
        ):
            del sys.modules[module_name]


# Kura modules use top-level names that overlap with NewSL modules.
_prepend_sys_path(KURA_DIR)
from other.other import index_to_shot as kura_index_to_shot
from other.other import load_checkpoint_to_model as kura_load_checkpoint_to_model
from other.other_2 import decompose_and_collate as kura_decompose_and_collate

_prepend_sys_path(KURA_SIM_RELEASE_DIR)
from simulator import StoneSimulator as KuraStoneSimulator

_remove_sys_path(KURA_SIM_RELEASE_DIR)
_remove_sys_path(KURA_DIR)
_purge_shared_modules()

_prepend_sys_path(NEWSL_DIR)
from remote_generate.remote_config import (
    get_model_root,
)
from common.translate_state import (
    convert_team_stoi,
    scores_to_scorediff_for_team0,
    stones_listdict_to_xy16,
)
from mcts.rollout import _end_score_diff_team0_minus_team1
from mcts.simulate import simulator_step_continuous
from mcts.state import State
from mcts.search import mcts_search
from nn.utility import get_torch_device, load_network
from shot.params import DEFAULT_SHOT_TIME_LIMIT_SEC
from shot.search import shot_search, set_root_state as set_shot_root_state
from transformer.utility import load_transformer_network
from sampled_mcts.params import DEFAULT_K_SAMPLE as DEFAULT_CONTINUOUS_K_SAMPLE

from experiment.src.mini_match_report import print_report_from_records, save_position_json


RESULT_WIN_IDX = 0
RESULT_DRAW_IDX = 1
RESULT_LOSE_IDX = 2

KURA_ACTION_CLASSES = 32 * 32 * 2
KURA_POLICY_MODELS_BY_SHOT = {
    1: "checkpoint_2_policy_depth1_epoch_050.pt",
    2: "checkpoint_3_policy_depth1_epoch_050.pt",
    3: "checkpoint_4_policy_depth1_epoch_050.pt",
    4: "checkpoint_5_policy_depth1_epoch_050.pt",
    5: "checkpoint_6_policy_depth1_epoch_050.pt",
    6: "checkpoint_7_policy_depth1_epoch_050.pt",
    7: "checkpoint_8_policy_depth1_epoch_050.pt",
    8: "checkpoint_9_policy_depth1_epoch_050.pt",
    9: "checkpoint_10_policy_depth1_epoch_050.pt",
    10: "checkpoint_11_policy_depth1_epoch_034.pt",
    11: "checkpoint_12_policy_depth1_epoch_032.pt",
    12: "checkpoint_13_policy_depth1_epoch_050.pt",
    13: "checkpoint_14_policy_depth1_epoch_048.pt",
    14: "checkpoint_15_score_visit_18955_epoch_033.pt",
    15: "checkpoint_score_visit_17274_epoch_050.pt",
}
KURA_VALUE_MODELS_BY_SHOT = {
    2: "checkpoint_3_value_depth1_epoch_050.pt",
    3: "checkpoint_4_value_depth1_epoch_050.pt",
    4: "checkpoint_5_value_depth1_epoch_050.pt",
    5: "checkpoint_6_value_depth1_epoch_050.pt",
    6: "checkpoint_7_value_depth1_epoch_050.pt",
    7: "checkpoint_8_value_depth1_epoch_050.pt",
    8: "checkpoint_9_value_depth1_epoch_050.pt",
    9: "checkpoint_10_value_depth1_epoch_050.pt",
    10: "checkpoint_11_value_depth1_epoch_050.pt",
    11: "checkpoint_12_value_depth1_epoch_047.pt",
    12: "checkpoint_13_value_depth1_epoch_050.pt",
    13: "checkpoint_14_value_depth1_epoch_050.pt",
    14: "checkpoint_15_value_1229_epoch_050.pt",
    15: "checkpoint_16_value_1228_epoch_046.pt",
}
KURA_NONFINAL_TOP_K = 6
KURA_NONFINAL_NUM_TRIALS = 3
KURA_FINAL_TOP_K = 36
KURA_FINAL_NUM_TRIALS = 9
KURA_REL_KEEP = 0.0
KURA_STDDV_SPEED = 0.0076
KURA_STDDV_ANGLE = 0.0018
KURA_TEE_Y = 17.3735
KURA_HACK_Y = 21.0315
KURA_HOUSE_RADIUS = 1.829
KURA_STONE_RADIUS = 0.145


@contextlib.contextmanager
def _pushd(path: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _build_distributed_transformer_models(
    run_name: str,
    target_end: int,
    target_shot: int,
    final_end: int = 9,
) -> dict[tuple[int, int], Path]:
    if not (0 <= target_end <= final_end <= 9):
        raise ValueError(
            "0 <= target_end <= final_end <= 9 が必要です。"
        )
    if not (0 <= target_shot <= 15):
        raise ValueError(
            "target_shot は 0〜15 で指定してください。"
        )

    model_root = get_model_root(NEWSL_DIR, run_name)

    return {
        (end, shot): (
            model_root
            / f"end_{end}"
            / f"shot-end{end}-shot{shot}.bin"
        )
        for end in range(target_end, final_end + 1)
        for shot in range(
            target_shot if end == target_end else 0,
            16,
        )
    }


def _resolve_newsl_model(model: str | Path) -> Path:
    model_path = Path(model)
    if model_path.is_absolute():
        return model_path
    return NEWSL_DIR / "model" / model_path


def _resolve_kura_model(model: str | Path) -> Path:
    model_path = Path(model)
    if model_path.is_absolute():
        return model_path
    return KURA_DIR / "model" / model_path


def _kura_device(use_gpu: bool) -> torch.device:
    if use_gpu:
        torch.cuda.set_device(0)
        return torch.device("cuda")
    return torch.device("cpu")


def _move_tensors_to_device(
    stones_tensor: torch.Tensor,
    game_feat: torch.Tensor,
    mask: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return stones_tensor.to(device), game_feat.to(device), mask.to(device)


def _shot_team_to_name(shot_team: int) -> str:
    if shot_team == 0:
        return "team0"
    if shot_team == 1:
        return "team1"
    raise ValueError(f"shot_team must be 0 or 1, got {shot_team}")


def _kura_rotation_to_string(rotation: object) -> str:
    value = getattr(rotation, "value", rotation)
    return "cw" if value == "cw" else "ccw"


def _rotation_string_to_newsl_spin(rotation: str) -> int:
    return 0 if rotation == "cw" else 1


def _state_to_raw_stones(state: State) -> list[Optional[dict[str, Any]]]:
    stones: list[Optional[dict[str, Any]]] = []
    for stone in state.stones:
        if stone is None:
            stones.append(None)
        else:
            x, y = stone
            stones.append({"position": {"x": float(x), "y": float(y)}})
    return stones


def _prepare_stones_for_kura(
    stones: list[Optional[dict[str, Any]]],
    shot: int,
    shot_team: int,
) -> tuple[list[Optional[dict[str, Any]]], str]:
    stones_list = list(stones)
    my_team = _shot_team_to_name(shot_team)
    change_team = my_team

    if (my_team == "team0" and shot % 2 != 0) or (
        my_team == "team1" and shot % 2 == 0
    ):
        stones_list = stones_list[8:16] + stones_list[0:8]
        change_team = "team1"
        if my_team == "team1":
            change_team = "team0"

    return stones_list, change_team


def _kura_calculate_score(result: np.ndarray) -> int:
    coordinates = np.asarray(result, dtype=float).reshape(-1, 2)
    target_point = np.array([0.0, KURA_HACK_Y + KURA_TEE_Y])
    max_distance = KURA_HOUSE_RADIUS + KURA_STONE_RADIUS
    filtered_and_sorted_indices = sorted(
        [
            i
            for i in range(len(coordinates))
            if np.linalg.norm(coordinates[i] - target_point) < max_distance
        ],
        key=lambda i: np.linalg.norm(coordinates[i] - target_point),
    )

    score = 0
    if filtered_and_sorted_indices:
        if filtered_and_sorted_indices[0] < 8:
            for i in filtered_and_sorted_indices:
                if i < 8:
                    score += 1
                else:
                    break
        else:
            for i in filtered_and_sorted_indices:
                if i >= 8:
                    score -= 1
                else:
                    break
    return score


def _kura_result_to_stone_list(
    result: np.ndarray,
    angle_default: float = 0.0,
    tol: float = 1e-8,
) -> list[Optional[dict[str, Any]]]:
    values = np.asarray(result, dtype=float)
    if values.ndim == 2:
        if values.shape[0] != 1:
            raise ValueError(f"unexpected simulator result shape: {values.shape}")
        values = values[0]
    if values.ndim != 1 or values.size % 2 != 0:
        raise ValueError(f"unexpected simulator result size: {values.size}")

    stones: list[Optional[dict[str, Any]]] = []
    for i in range(0, values.size, 2):
        x = float(values[i])
        y = float(values[i + 1])
        if abs(x) < tol and abs(y) < tol:
            stones.append(None)
        else:
            stones.append(
                {
                    "angle": float(angle_default),
                    "angular_velocity": 0.0,
                    "linear_velocity": {"x": 0.0, "y": 0.0},
                    "position": {"x": x, "y": y},
                }
            )
    return stones


def _kura_add_noise_to_vector(
    x: float,
    y: float,
    stddev_speed: float,
    stddev_angle: float,
) -> tuple[float, float]:
    magnitude = np.sqrt(x**2 + y**2)
    angle = np.arctan2(y, x)
    noisy_magnitude = magnitude + np.random.normal(0.0, stddev_speed)
    noisy_angle = angle + np.random.normal(0.0, stddev_angle)
    return (
        float(noisy_magnitude * np.cos(noisy_angle)),
        float(noisy_magnitude * np.sin(noisy_angle)),
    )


def score_diff_for_team_view(score_diff_for_team0: int, team: int) -> int:
    return score_diff_for_team0 if team == 0 else -score_diff_for_team0


def bucket_root_view_score_diff(score_diff: int) -> str:
    if score_diff <= -2:
        return "<=-2"
    if score_diff == -1:
        return "-1"
    if score_diff == 0:
        return "0"
    if score_diff == 1:
        return "+1"
    return ">=+2"


def release_position_memory(use_gpu: bool) -> None:
    gc.collect()
    if use_gpu and torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclass(frozen=True)
class ShotAction:
    vx: float
    vy: float
    spin: int
    meta: dict[str, Any]


class MiniMatchPlayer:
    key: str
    label: str
    search_method: Optional[str]

    def select_action(self, state: State) -> ShotAction:
        raise NotImplementedError


class KuraPlayer(MiniMatchPlayer):
    def __init__(
        self,
        policy_models_by_shot: Optional[dict[int, str | Path]] = None,
        value_models_by_shot: Optional[dict[int, str | Path]] = None,
        use_gpu: bool = False,
        nonfinal_top_k: int = KURA_NONFINAL_TOP_K,
        nonfinal_num_trials: int = KURA_NONFINAL_NUM_TRIALS,
        final_top_k: int = KURA_FINAL_TOP_K,
        final_num_trials: int = KURA_FINAL_NUM_TRIALS,
        rel_keep: float = KURA_REL_KEEP,
    ) -> None:
        self.key = "kura"
        self.label = "Kura"
        self.search_method = "kura_original"
        self.device = _kura_device(use_gpu)
        policy_models_by_shot = policy_models_by_shot or KURA_POLICY_MODELS_BY_SHOT
        value_models_by_shot = value_models_by_shot or KURA_VALUE_MODELS_BY_SHOT
        self.policy_model_paths_by_shot = {
            int(shot): _resolve_kura_model(model_path)
            for shot, model_path in policy_models_by_shot.items()
        }
        self.value_model_paths_by_shot = {
            int(shot): _resolve_kura_model(model_path)
            for shot, model_path in value_models_by_shot.items()
        }
        self.policy_models_by_shot: dict[int, Any] = {
            shot: self._load_model(model_path)
            for shot, model_path in self.policy_model_paths_by_shot.items()
        }
        self.value_models_by_shot: dict[int, Any] = {
            shot: self._load_model(model_path)
            for shot, model_path in self.value_model_paths_by_shot.items()
        }
        self.nonfinal_top_k = int(nonfinal_top_k)
        self.nonfinal_num_trials = int(nonfinal_num_trials)
        self.final_top_k = int(final_top_k)
        self.final_num_trials = int(final_num_trials)
        self.rel_keep = float(rel_keep)
        self.score_values = torch.arange(
            -8,
            9,
            dtype=torch.float32,
            device=self.device,
        )

        with _pushd(KURA_SIM_DIR):
            self.stone_simulator = KuraStoneSimulator()

    def _load_model(self, model_path: Path) -> Any:
        model = kura_load_checkpoint_to_model(
            checkpoint_path=str(model_path),
            device=self.device,
            action_classes=KURA_ACTION_CLASSES,
        )
        model.eval()
        return model

    def _policy_model_for_shot(self, shot: int) -> Any:
        if shot not in self.policy_models_by_shot:
            raise ValueError(f"Kura policy model for shot {shot} is not configured.")
        return self.policy_models_by_shot[shot]

    def _value_model_for_shot(self, shot: int) -> Any:
        if shot not in self.value_models_by_shot:
            raise ValueError(f"Kura value model for shot {shot} is not configured.")
        return self.value_models_by_shot[shot]

    def _policy_probs(
        self,
        stones_list: list[Optional[dict[str, Any]]],
        end: int,
        shot: int,
        my_team: str,
    ) -> torch.Tensor:
        policy_model = self._policy_model_for_shot(shot)
        stones_tensor, game_feat, mask = kura_decompose_and_collate(
            stones=stones_list,
            scores=None,
            end=int(end) + 1,
            shot=int(shot),
            my_team=my_team,
        )
        stones_tensor, game_feat, mask = _move_tensors_to_device(
            stones_tensor,
            game_feat,
            mask,
            self.device,
        )

        with torch.no_grad():
            policy_logits, _, _ = policy_model(stones_tensor, game_feat, mask=mask)
            return F.softmax(policy_logits[:, -1, :], dim=-1)[0]

    def _value_expected_score(
        self,
        stones_list: list[Optional[dict[str, Any]]],
        end: int,
        shot: int,
        my_team: str,
    ) -> float:
        value_model = self._value_model_for_shot(shot)
        stones_tensor, game_feat, mask = kura_decompose_and_collate(
            stones=stones_list,
            scores=None,
            end=int(end),
            shot=int(shot),
            my_team=my_team,
        )
        stones_tensor, game_feat, mask = _move_tensors_to_device(
            stones_tensor,
            game_feat,
            mask,
            self.device,
        )

        with torch.no_grad():
            _, _, value_logits = value_model(stones_tensor, game_feat, mask=mask)
            value = F.softmax(value_logits[:, -1, :], dim=1)
            expected_score = (value * self.score_values).sum(dim=1)
        return float(expected_score.item())

    def _decode_action(self, action_index: int) -> tuple[float, float, str, int]:
        vx, vy, rotation = kura_index_to_shot(int(action_index))
        rotation_str = _kura_rotation_to_string(rotation)
        return float(vx), float(vy), rotation_str, _rotation_string_to_newsl_spin(rotation_str)

    def _step_once(
        self,
        stones_list: list[Optional[dict[str, Any]]],
        shot: int,
        vx: float,
        vy: float,
        rotation: str,
    ) -> np.ndarray:
        rand_x, rand_y = _kura_add_noise_to_vector(
            vx,
            vy,
            KURA_STDDV_SPEED,
            KURA_STDDV_ANGLE,
        )
        rotation_index = 1.0
        if rotation == "ccw":
            rotation_index = -1.0

        position: list[float] = []
        for stone in stones_list:
            if stone is None:
                position.extend([0.0, 0.0])
            else:
                position.extend(
                    [
                        float(stone["position"]["x"]),
                        float(stone["position"]["y"]),
                    ]
                )

        with _pushd(KURA_SIM_DIR):
            result, _ = self.stone_simulator.simulator(
                np.array(position),
                int(shot),
                np.array([rand_x]),
                np.array([rand_y]),
                np.array([rotation_index]),
            )
        return result

    def select_action(self, state: State) -> ShotAction:
        if state.shot_index == 0:
            return ShotAction(
                vx=-0.121424,
                vy=2.30874,
                spin=0,
                meta={"source": "kura_fixed_first_shot"},
            )

        shot_team = state.to_move()
        stones_list, my_team = _prepare_stones_for_kura(
            _state_to_raw_stones(state),
            state.shot_index,
            shot_team,
        )
        probs = self._policy_probs(stones_list, state.end, state.shot_index, my_team)

        top_k = self.final_top_k if state.shot_index == 15 else self.nonfinal_top_k
        num_trials = (
            self.final_num_trials
            if state.shot_index == 15
            else self.nonfinal_num_trials
        )
        keep_threshold = probs.max() * self.rel_keep
        candidate_indices = torch.nonzero(probs >= keep_threshold, as_tuple=False).view(-1)
        if candidate_indices.numel() > top_k:
            candidate_probs = probs[candidate_indices]
            selected = torch.topk(candidate_probs, k=top_k, dim=-1).indices
            candidate_indices = candidate_indices[selected]

        best_action_index: Optional[int] = None
        best_mean: Optional[float] = None
        best_move: Optional[tuple[float, float, str, int]] = None
        enemy_team = "team1" if my_team == "team0" else "team0"

        for action_index in candidate_indices.detach().cpu().tolist():
            vx, vy, rotation, spin = self._decode_action(int(action_index))
            trial_scores = []
            for _ in range(num_trials):
                result = self._step_once(stones_list, state.shot_index, vx, vy, rotation)
                if state.shot_index == 15:
                    score_raw = _kura_calculate_score(result)
                    trial_scores.append(float(-score_raw))
                else:
                    stone_list = _kura_result_to_stone_list(result)
                    expected_score = self._value_expected_score(
                        stone_list,
                        state.end,
                        state.shot_index + 1,
                        enemy_team,
                    )
                    trial_scores.append(float(expected_score))

            if state.shot_index == 15:
                mean_expected = float(np.mean(trial_scores))
            else:
                mean_expected = float(-1.0 * np.mean(trial_scores))
                if state.shot_index == 12:
                    mean_expected = -1.0 * mean_expected
            if best_mean is None or mean_expected > best_mean:
                best_mean = mean_expected
                best_action_index = int(action_index)
                best_move = (vx, vy, rotation, spin)

        if best_action_index is None or best_mean is None or best_move is None:
            raise RuntimeError("Kura search produced no candidate action.")

        vx, vy, rotation, spin = best_move
        return ShotAction(
            vx=vx,
            vy=vy,
            spin=spin,
            meta={
                "action_index": int(best_action_index),
                "rotation": rotation,
                "mean_expected_score": float(best_mean),
                "policy_model": str(self.policy_model_paths_by_shot[state.shot_index]),
                "value_model": (
                    None
                    if state.shot_index == 15
                    else str(self.value_model_paths_by_shot[state.shot_index + 1])
                ),
            },
        )


class NewSLCNNPlayer(MiniMatchPlayer):
    def __init__(
        self,
        model_path: str | Path,
        use_gpu: bool,
        max_simulations: int,
        search_time_limit: Optional[float] = DEFAULT_SHOT_TIME_LIMIT_SEC,
        search_method: str = "shot",
    ) -> None:
        self.key = "cnn"
        self.label = "CNN"
        self.search_method = search_method.strip().lower()
        if self.search_method not in ("shot", "puct"):
            raise ValueError(
                "search_method は shot または puct を指定してください。"
            )
        self.model_path = _resolve_newsl_model(model_path)
        self.max_simulations = int(max_simulations)
        self.search_time_limit = search_time_limit
        device = get_torch_device(use_gpu=use_gpu)
        self.network = load_network(self.model_path, use_gpu=use_gpu)
        self.network.to(device)

    def select_action(self, state: State) -> ShotAction:
        root = set_shot_root_state(
            network=self.network,
            stones=_state_to_raw_stones(state),
            score_diff=state.score_diff,
            end=state.end,
            shot_index=state.shot_index,
            hammer_team=state.hammer_team,
            use_transformer=False,
        )
        search = (
            shot_search
            if self.search_method == "shot"
            else mcts_search
        )
        vx, vy, spin = search(
            root_state=root,
            max_simulations=self.max_simulations,
            search_time_limit=self.search_time_limit,
        )
        return ShotAction(
            vx=float(vx),
            vy=float(vy),
            spin=1 if int(spin) == 1 else 0,
            meta={"model": str(self.model_path)},
        )


class NewSLTransformerPlayer(MiniMatchPlayer):
    def __init__(
        self,
        models_by_shot: dict[int | tuple[int, int], str | Path],
        use_gpu: bool,
        max_simulations: int,
        target_end: int,
        search_time_limit: Optional[float] = DEFAULT_SHOT_TIME_LIMIT_SEC,
        search_method: str = "shot",
    ) -> None:
        self.key = "transformer"
        self.label = "Transformer"
        self.search_method = search_method.strip().lower()
        if self.search_method not in ("shot", "puct"):
            raise ValueError(
                "search_method は shot または puct を指定してください。"
            )
        self.max_simulations = int(max_simulations)
        self.search_time_limit = search_time_limit
        self.target_end = int(target_end)

        self.model_paths_by_end_shot = {}

        for key, model_path in models_by_shot.items():
            if isinstance(key, tuple):
                end, shot = key
            else:
                # 旧方式の {shot: path} は開始endのモデルとして扱う。
                end, shot = self.target_end, key

            self.model_paths_by_end_shot[
                (int(end), int(shot))
            ] = _resolve_newsl_model(model_path)

        self.networks_by_end_shot = {
            (end, shot): load_transformer_network(
                model_path,
                use_gpu=use_gpu,
            )
            for (end, shot), model_path
            in self.model_paths_by_end_shot.items()
        }

    def select_action(self, state: State) -> ShotAction:
        key = (state.end, state.shot_index)
        if key not in self.networks_by_end_shot:
            raise ValueError(
                f"Transformer model for end {state.end}, "
                f"shot {state.shot_index} is not configured."
            )

        # 探索中の後続shotにも使えるよう、現在のendのモデルを渡す。
        networks_by_shot = {
            shot: network
            for (end, shot), network
            in self.networks_by_end_shot.items()
            if end == state.end
        }

        root = set_shot_root_state(
            network=None,
            stones=_state_to_raw_stones(state),
            score_diff=state.score_diff,
            end=state.end,
            shot_index=state.shot_index,
            hammer_team=state.hammer_team,
            transformer_network=networks_by_shot,
            use_transformer=True,
            transformer_target_end=(state.end,),
            transformer_target_shot=tuple(sorted(networks_by_shot)),
        )

        search = (
            shot_search
            if self.search_method == "shot"
            else mcts_search
        )
        vx, vy, spin = search(
            root_state=root,
            max_simulations=self.max_simulations,
            search_time_limit=self.search_time_limit,
        )

        return ShotAction(
            vx=float(vx),
            vy=float(vy),
            spin=1 if int(spin) == 1 else 0,
            meta={
                "end": int(state.end),
                "models_by_shot": {
                    int(shot): str(path)
                    for (end, shot), path
                    in self.model_paths_by_end_shot.items()
                    if end == state.end
                },
            },
        )


class NewSLContinuousTransformerPlayer(MiniMatchPlayer):
    def __init__(
        self,
        models_by_shot: dict[int | tuple[int, int], str | Path],
        use_gpu: bool,
        max_simulations: int,
        target_end: int,
        search_time_limit: Optional[float] = DEFAULT_SHOT_TIME_LIMIT_SEC,
        search_method: str = "shot",
        value_mode: str = "score",
        k_sample: int = DEFAULT_CONTINUOUS_K_SAMPLE,
        k_g: int | None = None,
    ) -> None:
        from transformer_continuous.network import TransformerNetwork
        from transformer_continuous.params import DEFAULT_TRANSFORMER_CONFIG

        self.key = "transformer_continuous"
        self.label = "TransformerContinuous"
        self.search_method = search_method.strip().lower()
        if self.search_method not in ("shot", "puct"):
            raise ValueError(
                "search_method は shot または puct を指定してください。"
            )
        self.max_simulations = int(max_simulations)
        self.search_time_limit = search_time_limit
        self.target_end = int(target_end)
        self.value_mode = value_mode
        self.k_sample = k_sample

        self.model_paths_by_end_shot = {}

        for key, model_path in models_by_shot.items():
            if isinstance(key, tuple):
                end, shot = key
            else:
                # 旧方式の {shot: path} は開始endのモデルとして扱う。
                end, shot = self.target_end, key

            self.model_paths_by_end_shot[
                (int(end), int(shot))
            ] = Path(model_path)

        device = get_torch_device(use_gpu=use_gpu)
        self.networks_by_end_shot = {}
        for key, model_path in self.model_paths_by_end_shot.items():
            network = TransformerNetwork(
                k_g=DEFAULT_TRANSFORMER_CONFIG.k_g if k_g is None else k_g,
                value_mode=self.value_mode,
            )
            state_dict = torch.load(model_path, map_location=device)
            network.load_state_dict(state_dict)
            network.to(device)
            network.eval()
            self.networks_by_end_shot[key] = network

    def select_action(self, state: State) -> ShotAction:
        from sampled_shot.search import shot_search, set_root_state as set_shot_root_state
        from sampled_mcts.search import mcts_search

        key = (state.end, state.shot_index)
        if key not in self.networks_by_end_shot:
            raise ValueError(
                f"Continuous Transformer model for end {state.end}, "
                f"shot {state.shot_index} is not configured."
            )

        # 後続局面や最終エンド同点後の評価にも使えるよう、設定済みモデルを渡す。
        root = set_shot_root_state(
            network=None,
            stones=_state_to_raw_stones(state),
            score_diff=state.score_diff,
            end=state.end,
            shot_index=state.shot_index,
            hammer_team=state.hammer_team,
            transformer_network=self.networks_by_end_shot,
            use_transformer=True,
            transformer_target_end=tuple(sorted({end for end, _ in self.networks_by_end_shot})),
            transformer_target_shot=tuple(sorted({shot for _, shot in self.networks_by_end_shot})),
            value_mode=self.value_mode, k_sample=self.k_sample,
        )

        search = (
            shot_search
            if self.search_method == "shot"
            else mcts_search
        )
        vx, vy, spin = search(
            root_state=root,
            max_simulations=self.max_simulations,
            search_time_limit=self.search_time_limit,
        )

        return ShotAction(
            vx=float(vx),
            vy=float(vy),
            spin=1 if int(spin) == 1 else 0,
            meta={
                "end": int(state.end),
                "models_by_shot": {
                    int(shot): str(path)
                    for (end, shot), path
                    in self.model_paths_by_end_shot.items()
                    if end == state.end
                },
            },
        )


def build_player(
    kind: str,
    *,
    use_gpu: bool,
    target_end: int,
    cnn_model: str | Path,
    transformer_models_by_shot: dict[int | tuple[int, int], str | Path],
    kura_policy_models_by_shot: dict[int, str | Path],
    kura_value_models_by_shot: dict[int, str | Path],
    max_simulations: int,
    search_time_limit: Optional[float] = DEFAULT_SHOT_TIME_LIMIT_SEC,
    search_method: str = "shot",
    continuous_models_by_shot: dict[int | tuple[int, int], str | Path] | None = None,
    continuous_value_mode: str = "score",
    continuous_k_sample: int = DEFAULT_CONTINUOUS_K_SAMPLE,
    continuous_k_g: int | None = None,
) -> MiniMatchPlayer:
    normalized = kind.strip().lower()
    if normalized == "kura":
        return KuraPlayer(
            kura_policy_models_by_shot,
            kura_value_models_by_shot,
            use_gpu=use_gpu,
        )
    if normalized == "cnn":
        return NewSLCNNPlayer(
            cnn_model,
            use_gpu=use_gpu,
            max_simulations=max_simulations,
            search_time_limit=search_time_limit,
            search_method=search_method,
        )
    if normalized == "transformer":
        return NewSLTransformerPlayer(
            transformer_models_by_shot,
            use_gpu=use_gpu,
            max_simulations=max_simulations,
            target_end=target_end,
            search_time_limit=search_time_limit,
            search_method=search_method,
        )
    if normalized == "transformer_continuous":
        return NewSLContinuousTransformerPlayer(
            continuous_models_by_shot or {},
            use_gpu=use_gpu,
            max_simulations=max_simulations,
            target_end=target_end,
            search_time_limit=search_time_limit,
            search_method=search_method,
            value_mode=continuous_value_mode,
            k_sample=continuous_k_sample,
            k_g=continuous_k_g,
        )
    raise ValueError(f"Unknown player kind: {kind}")


def print_mini_match_header(
    first_player: MiniMatchPlayer,
    second_player: MiniMatchPlayer,
    repeat_index: int,
    x_repeats: int,
) -> None:
    print("")
    print(f"{first_player.label} vs {second_player.label} ({repeat_index + 1}/{x_repeats})")


def print_search_header(state: State, player: MiniMatchPlayer) -> None:
    print(f"end = {state.end}, shot = {state.shot_index}, {player.label} search")


def print_selected_action(player: MiniMatchPlayer, action: ShotAction) -> None:
    print(
        f"{player.label} selected "
        f"vx={action.vx:.6f}, vy={action.vy:.6f}, spin={action.spin}"
    )


def run_suffix_game(
    root_state: State,
    player_a: MiniMatchPlayer,
    player_b: MiniMatchPlayer,
    start_with_a: bool,
    repeat_index: int,
    x_repeats: int,
    final_end: int = 9,
) -> tuple[State, list[dict[str, Any]]]:
    if not (0 <= root_state.end <= final_end <= 9):
        raise ValueError(
            "0 <= 開始end <= final_end <= 9 が必要です。"
        )
    if root_state.is_end_terminal():
        raise ValueError("開始局面はend終了前の局面を指定してください。")

    state = root_state
    action_log: list[dict[str, Any]] = []

    # 開始局面で、プレイヤーAが担当するチームを固定する。
    a_team = (
        root_state.to_move()
        if start_with_a
        else 1 - root_state.to_move()
    )

    first_player = player_a if start_with_a else player_b
    second_player = player_b if start_with_a else player_a
    print_mini_match_header(first_player, second_player, repeat_index, x_repeats)

    while True:
        if state.is_end_terminal():
            if state.end == final_end:
                break

            end_score = _end_score_diff_team0_minus_team1(
                state.stones
            )

            # 得点された側が次endのハンマー。
            # ブランクなら現在のハンマーを保持する。
            if end_score > 0:
                next_hammer = 1
            elif end_score < 0:
                next_hammer = 0
            else:
                next_hammer = state.hammer_team

            state = State.initial(
                stones=[None] * 16,
                end=state.end + 1,
                hammer_team=next_hammer,
                shot_index=0,
                score_diff=state.score_diff + end_score,
            )

        # ハンマーが変わっても、担当チームは変えない。
        player = (
            player_a if state.to_move() == a_team else player_b
        )

        print_search_header(state, player)
        action = player.select_action(state)
        print_selected_action(player, action)

        action_log.append(
            {
                "end": int(state.end),
                "shot": int(state.shot_index),
                "team": int(state.to_move()),
                "player_key": player.key,
                "player_label": player.label,
                "vx": float(action.vx),
                "vy": float(action.vy),
                "spin": int(action.spin),
                "meta": action.meta,
            }
        )

        state = simulator_step_continuous(
            state,
            action.vx,
            action.vy,
            action.spin,
        )

    return state, action_log


def evaluate_start_pattern(
    root_state: State,
    player_a: MiniMatchPlayer,
    player_b: MiniMatchPlayer,
    start_with_a: bool,
    x_repeats: int,
    root_view_team: int,
    root_view_score_diff_before_shot: int,
    final_end: int = 9,
) -> tuple[np.ndarray, float, float, float, float, list[dict[str, Any]]]:
    counts = np.zeros(3, dtype=np.int32)
    sample_action_log: list[dict[str, Any]] = []

    for repeat_index in range(x_repeats):
        final_state, action_log = run_suffix_game(
            root_state,
            player_a,
            player_b,
            start_with_a=start_with_a,
            repeat_index=repeat_index,
            x_repeats=x_repeats,
            final_end=final_end,
        )
        if repeat_index == 0:
            sample_action_log = action_log

        # 最終endの得点は、まだscore_diffに含まれていない。
        raw_score = _end_score_diff_team0_minus_team1(
            final_state.stones
        )

        # 対戦開始後に終了したendの得点 + 最終endの得点。
        suffix_score = (
            final_state.score_diff
            - root_state.score_diff
            + raw_score
        )

        score_from_root_view = score_diff_for_team_view(
            suffix_score,
            root_view_team,
        )
        total_score_from_root_view = (
            root_view_score_diff_before_shot
            + score_from_root_view
        )

        if total_score_from_root_view > 0:
            counts[RESULT_WIN_IDX] += 1
        elif total_score_from_root_view < 0:
            counts[RESULT_LOSE_IDX] += 1
        else:
            counts[RESULT_DRAW_IDX] += 1

    win_rate = float(counts[RESULT_WIN_IDX] / x_repeats)
    draw_rate = float(counts[RESULT_DRAW_IDX] / x_repeats)
    lose_rate = float(counts[RESULT_LOSE_IDX] / x_repeats)
    result_mean = win_rate - lose_rate
    return counts, result_mean, win_rate, draw_rate, lose_rate, sample_action_log


def build_output_stem(
    player_a: str,
    player_b: str,
    target_end: int,
    target_shot: int,
    data_size: int,
    x_repeats: int,
    run_name: str | None,
    final_end: int,
) -> str:
    run_label = (
        f"_{run_name}"
        if run_name is not None
        else ""
    )
    end_label = (
        f"_through_end{final_end}"
        if final_end != target_end
        else ""
    )

    return (
        f"mini_match_{player_a.lower()}_vs_{player_b.lower()}"
        f"{run_label}"
        f"_end{target_end}_shot{target_shot}"
        f"{end_label}"
        f"_datasize{data_size}_x{x_repeats}"
    )


def main(
    log_path: str | Path = NEWSL_DIR / "LearnLog" / "all",
    save_path: str | Path = Path(__file__).resolve().parents[1] / "data",
    player_a_kind: str = "Kura",
    player_b_kind: str = "Transformer",
    target_end: int = 9,
    target_shot: int = 14,
    run_name: str | None = None,
    data_size: int = 1000,
    X: int = 1,
    use_gpu: bool = True,
    max_simulations: int = 1000,
    cnn_model: str | Path = "js20000CP-32-9-LeaRate1000-vx32-vy25-batchsize1024.bin",
    transformer_models_by_shot: Optional[dict[int | tuple[int, int], str | Path]] = None,
    kura_policy_models_by_shot: Optional[dict[int, str | Path]] = None,
    kura_value_models_by_shot: Optional[dict[int, str | Path]] = None,
    shuffle_seed: Optional[int] = 12345,
    final_end: int = 9,
    search_time_limit: Optional[float] = DEFAULT_SHOT_TIME_LIMIT_SEC,
    player_a_search_method: str = "shot",
    player_b_search_method: str = "shot",
) -> None:
    if not (0 <= target_shot <= 15):
        raise ValueError(f"target_shot must be in [0, 15], got {target_shot}")
    if X <= 0:
        raise ValueError(f"X must be positive, got {X}")

    if (
        run_name is not None
        and transformer_models_by_shot is not None
    ):
        raise ValueError(
            "run_name と transformer_models_by_shot は "
            "同時に指定できません。"
        )

    if transformer_models_by_shot is None:

        if run_name is not None:
            transformer_models_by_shot = (
                _build_distributed_transformer_models(
                    run_name,
                    target_end,
                    target_shot,
                    final_end=final_end,
                )
            )

        else:
            transformer_models_by_shot = {
                14: (
                    "transformer-sl-9-14-model-"
                    "06-04-adamw-epoch50-shot.bin"
                ),
                15: (
                    "transformer-sl-9-15-model-"
                    "06-02-adamw-epoch50-shot.bin"
                ),
            }
    if kura_policy_models_by_shot is None:
        kura_policy_models_by_shot = KURA_POLICY_MODELS_BY_SHOT
    if kura_value_models_by_shot is None:
        kura_value_models_by_shot = KURA_VALUE_MODELS_BY_SHOT

    if not (0 <= target_end <= final_end <= 9):
        raise ValueError(
            "0 <= target_end <= final_end <= 9 が必要です。"
        )

    # 新旧どちらの指定も、確認用に (end, shot) へ統一する。
    transformer_models_by_end_shot = {}

    for key, model_path in transformer_models_by_shot.items():
        if isinstance(key, tuple):
            end, shot = key
        else:
            end, shot = target_end, key

        transformer_models_by_end_shot[
            (int(end), int(shot))
        ] = _resolve_newsl_model(model_path)

    if any(
        kind.strip().lower() == "transformer"
        for kind in (player_a_kind, player_b_kind)
    ):
        needed_end_shots = [
            (end, shot)
            for end in range(target_end, final_end + 1)
            for shot in range(
                target_shot if end == target_end else 0,
                16,
            )
        ]

        missing = [
            key
            for key in needed_end_shots
            if key not in transformer_models_by_end_shot
        ]
        if missing:
            raise ValueError(
                f"Transformerモデルの指定が不足しています: {missing}"
            )

        missing_files = [
            f"end={end}, shot={shot}: {path}"
            for (end, shot), path
            in transformer_models_by_end_shot.items()
            if not path.is_file()
        ]
        if missing_files:
            raise FileNotFoundError(
                "Transformerモデルのファイルが見つかりません:\n"
                + "\n".join(missing_files)
            )

    if any(
        kind.strip().lower() == "kura"
        for kind in (player_a_kind, player_b_kind)
    ):
        # 次のendへ進む場合、そのendではshot0から投げる。
        first_kura_shot = (
            0 if final_end > target_end else target_shot
        )

        # shot0は固定投球なのでpolicyモデル不要。
        needed_kura_policy_shots = tuple(
            range(max(first_kura_shot, 1), 16)
        )
        missing_policy = [
            shot
            for shot in needed_kura_policy_shots
            if shot not in kura_policy_models_by_shot
        ]

        # shot1〜14の候補評価には、次shotのvalueモデルを使う。
        needed_kura_value_shots = tuple(
            range(max(first_kura_shot + 1, 2), 16)
        )
        missing_value = [
            shot
            for shot in needed_kura_value_shots
            if shot not in kura_value_models_by_shot
        ]

        if missing_policy:
            raise ValueError(
                f"Missing Kura policy models for shots: {missing_policy}"
            )
        if missing_value:
            raise ValueError(
                f"Missing Kura value models for shots: {missing_value}"
            )

    player_a = build_player(
        player_a_kind,
        use_gpu=use_gpu,
        target_end=target_end,
        cnn_model=cnn_model,
        transformer_models_by_shot=transformer_models_by_shot,
        kura_policy_models_by_shot=kura_policy_models_by_shot,
        kura_value_models_by_shot=kura_value_models_by_shot,
        max_simulations=max_simulations,
        search_time_limit=search_time_limit,
        search_method=player_a_search_method,
    )
    player_b = build_player(
        player_b_kind,
        use_gpu=use_gpu,
        target_end=target_end,
        cnn_model=cnn_model,
        transformer_models_by_shot=transformer_models_by_shot,
        kura_policy_models_by_shot=kura_policy_models_by_shot,
        kura_value_models_by_shot=kura_value_models_by_shot,
        max_simulations=max_simulations,
        search_time_limit=search_time_limit,
        search_method=player_b_search_method,
    )

    save_dir = Path(save_path)
    save_dir.mkdir(parents=True, exist_ok=True)
    output_stem = build_output_stem(
        player_a.key,
        player_b.key,
        target_end,
        target_shot,
        data_size,
        X,
        run_name,
        final_end=final_end,
    )
    output_stem += (
        f"_a-{player_a.search_method}"
        f"_b-{player_b.search_method}"
    )
    json_dir = save_dir / output_stem
    json_dir.mkdir(parents=True, exist_ok=True)
    position_index_width = max(6, len(str(max(data_size - 1, 0))))

    experiment_metadata = {
        "experiment_type": "mini_match",
        "target_end": int(target_end),
        "target_shot": int(target_shot),
        "final_end": int(final_end),
        "requested_data_size": int(data_size),
        "execution_repeats_x": int(X),
        "player_a_start_method_key": f"{player_a.key}_start",
        "player_a_start_method_label": f"{player_a.label}-start",
        "player_b_start_method_key": f"{player_b.key}_start",
        "player_b_start_method_label": f"{player_b.label}-start",
        "player_a_kind": player_a_kind,
        "player_b_kind": player_b_kind,
        "player_a_label": player_a.label,
        "player_b_label": player_b.label,
        "player_a_search_method": player_a.search_method,
        "player_b_search_method": player_b.search_method,
        "max_simulations": int(max_simulations),
        "search_time_limit": (
            None
            if search_time_limit is None
            else float(search_time_limit)
        ),
        "transformer_run_name": run_name,
        "cnn_model": str(_resolve_newsl_model(cnn_model)),
        # 旧項目は、開始endのモデル一覧として残す。
        "transformer_models_by_shot": {
            int(shot): str(path)
            for (end, shot), path
            in transformer_models_by_end_shot.items()
            if end == target_end
        },

        # 全対象endのモデル一覧を保存する。
        "transformer_models_by_end_shot": {
            str(end): {
                str(shot): str(path)
                for (model_end, shot), path
                in transformer_models_by_end_shot.items()
                if model_end == end
            }
            for end in sorted({
                end
                for end, _ in transformer_models_by_end_shot
            })
        },
        "kura_policy_models_by_shot": {
            int(shot): str(_resolve_kura_model(model_path))
            for shot, model_path in kura_policy_models_by_shot.items()
        },
        "kura_value_models_by_shot": {
            int(shot): str(_resolve_kura_model(model_path))
            for shot, model_path in kura_value_models_by_shot.items()
        },
    }

    log_files = os.listdir(log_path)
    rng = random.Random(shuffle_seed)
    shuffled_log_files = rng.sample(log_files, len(log_files))

    position_records: list[dict[str, Any]] = []
    position_count = 0

    for one_log in shuffled_log_files:
        if position_count >= data_size:
            break
        if not os.path.isdir(os.path.join(log_path, one_log)):
            continue

        dcl2_path = os.path.join(log_path, one_log, "game.dcl2")
        if not os.path.exists(dcl2_path):
            continue
        with open(dcl2_path, encoding="utf-8") as dclfile:
            dcl2_data = dclfile.readlines()

        for line_index in range(9, len(dcl2_data) - 2, 2):
            if position_count >= data_size:
                break
            try:
                dcl2_log = json.loads(dcl2_data[line_index])["log"]
                dcl2_state = dcl2_log["state"]
                stones = dcl2_state["stones"]["team0"] + dcl2_state["stones"]["team1"]
                scores_for_scorediff = dcl2_state["scores"]
                end = int(dcl2_state["end"])
                shot = int(dcl2_state["shot"])
                hammer = convert_team_stoi(dcl2_state["hammer"])
                if not ((end == target_end) and (shot == target_shot)):
                    continue
            except KeyError:
                continue

            scorediff_for_team0 = scores_to_scorediff_for_team0(scores_for_scorediff)
            root_state = State.initial(
                stones=stones_listdict_to_xy16(stones),
                end=end,
                hammer_team=hammer,
                shot_index=shot,
                score_diff=scorediff_for_team0,
            )
            root_view_team = int(root_state.to_move())
            root_view_score_diff_before_shot = score_diff_for_team_view(
                scorediff_for_team0,
                root_view_team,
            )
            root_view_score_diff_bucket = bucket_root_view_score_diff(
                root_view_score_diff_before_shot
            )

            print(
                f"Processing position {position_count + 1}: "
                f"log={one_log}, end={end}, shot={shot}"
            )
            (
                a_start_counts,
                a_start_result_mean,
                a_start_win_rate,
                a_start_draw_rate,
                a_start_lose_rate,
                a_start_action_log,
            ) = evaluate_start_pattern(
                root_state,
                player_a,
                player_b,
                start_with_a=True,
                x_repeats=X,
                final_end=final_end,
                root_view_team=root_view_team,
                root_view_score_diff_before_shot=root_view_score_diff_before_shot,
            )
            (
                b_start_counts,
                b_start_result_mean,
                b_start_win_rate,
                b_start_draw_rate,
                b_start_lose_rate,
                b_start_action_log,
            ) = evaluate_start_pattern(
                root_state,
                player_a,
                player_b,
                start_with_a=False,
                x_repeats=X,
                final_end=final_end,
                root_view_team=root_view_team,
                root_view_score_diff_before_shot=root_view_score_diff_before_shot,
            )

            diff_result_mean_x = float(b_start_result_mean - a_start_result_mean)
            if diff_result_mean_x > 0.0:
                better_by_result_mean_x = "player_b_start"
            elif diff_result_mean_x < 0.0:
                better_by_result_mean_x = "player_a_start"
            else:
                better_by_result_mean_x = "tie"

            position_result = {
                "experiment": experiment_metadata,
                "position": {
                    "position_index": int(position_count),
                    "log_name": one_log,
                    "line_index": int(line_index),
                    "end": int(end),
                    "shot": int(shot),
                    "hammer_team": int(hammer),
                    "score_diff_for_team0": int(scorediff_for_team0),
                    "root_view_team": int(root_view_team),
                    "root_view_score_diff_before_shot": int(
                        root_view_score_diff_before_shot
                    ),
                    "root_view_score_diff_bucket": root_view_score_diff_bucket,
                },
                "player_a_start": {
                    "method_key": f"{player_a.key}_start",
                    "method_label": f"{player_a.label}-start",
                    "result_mean_x": float(a_start_result_mean),
                    "win_count_x": int(a_start_counts[RESULT_WIN_IDX]),
                    "draw_count_x": int(a_start_counts[RESULT_DRAW_IDX]),
                    "lose_count_x": int(a_start_counts[RESULT_LOSE_IDX]),
                    "win_rate_x": float(a_start_win_rate),
                    "draw_rate_x": float(a_start_draw_rate),
                    "lose_rate_x": float(a_start_lose_rate),
                    "sample_action_log": a_start_action_log,
                },
                "player_b_start": {
                    "method_key": f"{player_b.key}_start",
                    "method_label": f"{player_b.label}-start",
                    "result_mean_x": float(b_start_result_mean),
                    "win_count_x": int(b_start_counts[RESULT_WIN_IDX]),
                    "draw_count_x": int(b_start_counts[RESULT_DRAW_IDX]),
                    "lose_count_x": int(b_start_counts[RESULT_LOSE_IDX]),
                    "win_rate_x": float(b_start_win_rate),
                    "draw_rate_x": float(b_start_draw_rate),
                    "lose_rate_x": float(b_start_lose_rate),
                    "sample_action_log": b_start_action_log,
                },
                "comparison": {
                    "diff_result_mean_x_player_b_start_minus_player_a_start": diff_result_mean_x,
                    "better_by_result_mean_x": better_by_result_mean_x,
                },
            }

            position_json_path = json_dir / f"{position_count:0{position_index_width}d}.json"
            save_position_json(position_json_path, position_result)
            position_records.append(position_result)
            position_count += 1
            release_position_memory(use_gpu)

        del dcl2_data
        release_position_memory(use_gpu)

    if position_count == 0:
        raise RuntimeError(
            f"No positions found in {log_path} for end={target_end}, shot={target_shot}."
        )

    print_report_from_records(json_dir, position_records)


if __name__ == "__main__":
    main(
        log_path=NEWSL_DIR / "LearnLog" / "all",
        save_path=Path(__file__).resolve().parents[1] / "data",
        player_a_kind="cnn",
        player_b_kind="Transformer",
        player_a_search_method="puct",
        player_b_search_method="puct",
        run_name="jiritsu-vs-silicon",
        target_end=8,
        target_shot=10,
        final_end=9,
        transformer_models_by_shot=None,
        data_size=100,
        X=1,
        use_gpu=True,
        max_simulations=1022,
        search_time_limit=None,
        kura_policy_models_by_shot=KURA_POLICY_MODELS_BY_SHOT,
        kura_value_models_by_shot=KURA_VALUE_MODELS_BY_SHOT,
        shuffle_seed=12345,
    )
