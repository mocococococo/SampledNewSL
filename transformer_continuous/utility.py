"""Transformer 学習用のユーティリティ。"""

from __future__ import annotations

import copy
import gc
import json
import os
import time
from pathlib import Path
from typing import Dict, List, NoReturn, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

from board.constant import VX_SIZE, VY_SIZE
from transformer_continuous.network import TransformerNetwork
from transformer.params import (
    DEFAULT_TRANSFORMER_CONFIG,
    GAME_FEAT_DIM,
    MAX_STONES,
    STONE_FEAT_DIM,
    TRANSFORMER_ACTION_DIM,
)


N_ACTIONS = DEFAULT_TRANSFORMER_CONFIG.action_dim

TransformerDataSet = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


from transformer.utility import (
    get_torch_device, split_train_test_set, save_model, make_loss_history_path,
    print_evaluation_information, print_learning_process, save_loss_history,
    _normalize_distribution, _count_team_stones_on_sheet, _cleanup_after_save,
    _mirror_stones_x,
)


def load_transformer_data_set(path: str | Path, value_mode: str = "score") -> TransformerDataSet:
    """Transformer 用 npz を読み込み、サンプル順をシャッフルして返す。

    戻り値:
        stones:      (N, 16, 5) float32
        games:       (N, 4) float32
        stone_masks: (N, 16) bool
        actions:     (N, candidate_count, 3) float32
        policy:      (N, candidate_count) float32
        value:       (N, value_dim) float32
    """

    with np.load(path) as data:
        required_keys = {"stones", "games", "stone_masks", "actions", "policy", "value"}
        missing_keys = required_keys.difference(data.files)
        if missing_keys:
            raise KeyError(f"{path} is missing keys: {sorted(missing_keys)}")

        sample_count = len(data["value"])
        permutation = np.random.permutation(sample_count)

        stones = np.asarray(data["stones"][permutation], dtype=np.float32)
        games = np.asarray(data["games"][permutation], dtype=np.float32)
        stone_masks = np.asarray(data["stone_masks"][permutation], dtype=np.bool_)
        actions = np.asarray(data["actions"][permutation], dtype=np.float32)
        policy = np.asarray(data["policy"][permutation], dtype=np.float32)
        value = np.asarray(data["value"][permutation], dtype=np.float32)

    _validate_transformer_data_set(stones, games, stone_masks, policy, value, path, actions.shape[1], value_mode)
    return stones, games, stone_masks, actions, policy, value


def _validate_transformer_data_set(
    stones: np.ndarray,
    games: np.ndarray,
    stone_masks: np.ndarray,
    policy: np.ndarray,
    value: np.ndarray,
    path: str | Path,
    expected_action_dim: int,
    value_mode: str,
) -> None:
    """npz 内の shape と target 分布を検証する。"""

    sample_count = len(value)
    expected_value_dim = 17 if value_mode == "score" else 1

    expected_shapes = {
        "stones": (sample_count, MAX_STONES, STONE_FEAT_DIM),
        "games": (sample_count, GAME_FEAT_DIM),
        "stone_masks": (sample_count, MAX_STONES),
        "policy": (sample_count, expected_action_dim),
        "value": (sample_count, expected_value_dim),
    }
    actual_shapes = {
        "stones": stones.shape,
        "games": games.shape,
        "stone_masks": stone_masks.shape,
        "policy": policy.shape,
        "value": value.shape,
    }
    for name, expected_shape in expected_shapes.items():
        if actual_shapes[name] != expected_shape:
            raise ValueError(
                f"{path}: {name} must have shape {expected_shape}, "
                f"got {actual_shapes[name]}"
            )

    for name, target in (("policy", policy), ("value", value)):
        if not np.all(np.isfinite(target)):
            raise ValueError(f"{path}: {name} contains non-finite values")
        if name == "value" and value_mode == "win":
            continue
        if np.any(target < 0):
            raise ValueError(f"{path}: {name} contains negative values")
        if not np.allclose(target.sum(axis=1), 1.0, atol=1e-4, rtol=1e-4):
            raise ValueError(f"{path}: {name} rows must sum to 1.0")


def load_transformer_network(
    model_file_path: str | Path,
    use_gpu: bool,
    k_g: int = 2,
    value_mode: str = "score",
) -> TransformerNetwork:
    """学習済み TransformerNetwork を読み込んで返す。"""

    device = get_torch_device(use_gpu=use_gpu)
    model_path = Path(model_file_path)
    if not model_path.exists():
        raise FileNotFoundError(f"model file not found: {model_path}")

    network = TransformerNetwork(
        k_g=k_g, value_mode=value_mode,
    )
    state_dict = torch.load(model_path, map_location=device)
    network.load_state_dict(state_dict)
    network.to(device)
    network.eval()

    print(f"Success to load {model_path}.")
    return network



def flip_actions(actions):
    mirrored = np.asarray(actions).copy()
    mirrored[..., 0] *= -1
    mirrored[..., 2] = 1 - mirrored[..., 2]
    return mirrored


def load_position_networks(model_paths, use_gpu: bool, k_g: int = 2, value_mode: str = "score"):
    return {
        tuple(int(part) for part in position.split(":")): load_transformer_network(
            path, use_gpu=use_gpu, k_g=k_g, value_mode=value_mode,
        )
        for position, path in model_paths.items()
    }
