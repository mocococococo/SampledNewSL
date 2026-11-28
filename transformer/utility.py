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
from transformer.network import TransformerNetwork
from transformer.params import (
    DEFAULT_TRANSFORMER_CONFIG,
    GAME_FEAT_DIM,
    MAX_STONES,
    STONE_FEAT_DIM,
    TRANSFORMER_ACTION_DIM,
)


N_ACTIONS = DEFAULT_TRANSFORMER_CONFIG.action_dim

TransformerDataSet = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def load_supervised_data_set(path: str | Path) -> TransformerDataSet:
    """クラス番号教師のデータセットを読み込む。

    Args:
        path (str | Path): データセットのファイルパス。

    Returns:
        TransformerDataSet:
            ストーン特徴量、ゲーム特徴量、ストーンマスク、Policy、Value。
    """
    data = np.load(path, mmap_mode="r")
    perm = np.random.permutation(len(data["value"]))
    return (
        data["stones"][perm],
        data["games"][perm],
        data["stone_masks"][perm],
        data["policy"][perm].astype(np.float32),
        data["value"][perm].astype(np.float32),
    )


def get_torch_device(use_gpu: bool) -> torch.device:
    """学習に使う torch.device を返す。"""

    if use_gpu:
        if not torch.cuda.is_available():
            print("CUDA が使えないため CPU で学習します。")
            return torch.device("cpu")
        return torch.device("cuda")
    return torch.device("cpu")


def _calculate_losses(
    loss: dict[str, float],
    iteration: int,
) -> Tuple[float, float, float]:
    """各 loss の平均値を計算する。"""

    return (
        loss["loss"] / iteration,
        loss["policy"] / iteration,
        loss["value"] / iteration,
    )


def print_learning_process(
    loss_data: dict[str, float],
    epoch: int,
    index: int,
    iteration: int,
    start_time: float,
) -> None:
    """学習中の loss 情報を表示する。"""

    loss, policy_loss, value_loss = _calculate_losses(loss_data, iteration)
    training_time = time.time() - start_time

    print(f"epoch {epoch}, data-{index} : loss = {loss:6f}, time = {training_time:3f} seconds.")
    print(f"\tpolicy loss : {policy_loss:6f}")
    print(f"\tvalue loss  : {value_loss:6f}")


def print_evaluation_information(
    loss_data: dict[str, float],
    epoch: int,
    iteration: int,
    start_time: float,
    data_name: str = "Test",
) -> None:
    """評価用データの loss 情報を表示する。"""

    loss, policy_loss, value_loss = _calculate_losses(loss_data, iteration)
    testing_time = time.time() - start_time

    print(f"{data_name} {epoch} : loss = {loss:6f}, time = {testing_time:3f} seconds.")
    print(f"\tpolicy loss : {policy_loss:6f}")
    print(f"\tvalue loss  : {value_loss:6f}")


def load_transformer_data_set(path: str | Path) -> TransformerDataSet:
    """Transformer 用 npz を読み込み、サンプル順をシャッフルして返す。

    戻り値:
        stones:      (N, 16, 5) float32
        games:       (N, 4) float32
        stone_masks: (N, 16) bool
        policy:      (N, action_dim) float32
        value:       (N, value_dim) float32
    """

    with np.load(path) as data:
        required_keys = {"stones", "games", "stone_masks", "policy", "value"}
        missing_keys = required_keys.difference(data.files)
        if missing_keys:
            raise KeyError(f"{path} is missing keys: {sorted(missing_keys)}")

        sample_count = len(data["value"])
        permutation = np.random.permutation(sample_count)

        stones = np.asarray(data["stones"][permutation], dtype=np.float32)
        games = np.asarray(data["games"][permutation], dtype=np.float32)
        stone_masks = np.asarray(data["stone_masks"][permutation], dtype=np.bool_)
        policy = np.asarray(data["policy"][permutation], dtype=np.float32)
        value = np.asarray(data["value"][permutation], dtype=np.float32)

    _validate_transformer_data_set(stones, games, stone_masks, policy, value, path)
    return stones, games, stone_masks, policy, value


def _validate_transformer_data_set(
    stones: np.ndarray,
    games: np.ndarray,
    stone_masks: np.ndarray,
    policy: np.ndarray,
    value: np.ndarray,
    path: str | Path,
) -> None:
    """npz 内の shape と target 分布を検証する。"""

    sample_count = len(value)
    expected_action_dim = DEFAULT_TRANSFORMER_CONFIG.action_dim
    expected_value_dim = DEFAULT_TRANSFORMER_CONFIG.value_dim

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
        if np.any(target < 0):
            raise ValueError(f"{path}: {name} contains negative values")
        if not np.allclose(target.sum(axis=1), 1.0, atol=1e-4, rtol=1e-4):
            raise ValueError(f"{path}: {name} rows must sum to 1.0")


def split_train_test_set(
    file_list: List[str],
    train_data_ratio: float,
) -> Tuple[List[str], List[str]]:
    """npz ファイル一覧を train/test に分ける。"""

    if not file_list:
        raise ValueError("file_list is empty")
    if not (0.0 < train_data_ratio <= 1.0):
        raise ValueError(f"train_data_ratio must be in (0, 1], got {train_data_ratio}")

    split_index = int(len(file_list) * train_data_ratio)
    if len(file_list) > 1:
        split_index = min(max(split_index, 1), len(file_list) - 1)
    else:
        split_index = 1

    train_data_set = file_list[:split_index]
    test_data_set = file_list[split_index:]

    print(f"Training data set : {train_data_set}")
    print(f"Testing data set  : {test_data_set}")
    return train_data_set, test_data_set


def load_transformer_network(
    model_file_path: str | Path,
    use_gpu: bool,
) -> TransformerNetwork:
    """学習済み TransformerNetwork を読み込んで返す。"""

    device = get_torch_device(use_gpu=use_gpu)
    model_path = Path(model_file_path)
    if not model_path.exists():
        raise FileNotFoundError(f"model file not found: {model_path}")

    network = TransformerNetwork(
        action_dim=TRANSFORMER_ACTION_DIM,
    )
    state_dict = torch.load(model_path, map_location=device)
    network.load_state_dict(state_dict)
    network.to(device)
    network.eval()

    print(f"Success to load {model_path}.")
    return network


def save_model(network: torch.nn.Module, path: str | Path) -> None:
    """モデルの state_dict を保存する。"""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(network.state_dict(), path)


def make_loss_history_path(program_dir: str | Path, model_name: str) -> Path:
    """loss history を保存する JSON ファイルパスを作る。"""

    record_dir = Path(program_dir) / "record"
    record_dir.mkdir(parents=True, exist_ok=True)
    path = record_dir / f"{model_name}.json"
    if not path.exists():
        path.write_text("{}", encoding="utf-8")
    return path


def save_loss_history(loss_history: dict[str, list[float]], path: str | Path) -> None:
    """loss history を JSON として保存する。"""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(loss_history, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )


def make_json(model_name: str) -> str:
    data = {}
    dir = os.path.join("record", f"{model_name}.json")
    with open(dir, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

    print(f"Success to make {dir}.")

    return dir


def load_loss_history(file_path: str) -> Dict[str, List[float]]:
    """テキストファイルから loss_history を読み込む関数。

    Args:
        file_path (str): 読み込み元のファイルパス。

    Returns:
        Dict[str, List[float]]: 読み込んだ損失値を含む辞書。
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        loss_history = json.load(f)
    return loss_history


def plot_loss_history(file_path: str) -> None:
    """テキストファイルから loss_history を読み込み、学習結果をプロットする関数。

    Args:
        file_path (str): 読み込み元のファイルパス。
    """
    loss_history = load_loss_history(file_path)
    print_learning_result(loss_history)


def print_learning_result(loss_history: Dict[str, float]) -> NoReturn:
    """学習結果を表示する。

    Args:
        epoch (int): 学習エポック数。
        start_time (float): 学習開始時間。
    """

    epochs = range(1,len(loss_history["loss"]) + 1)
    plt.figure(figsize=(8, 6))
    plt.plot(epochs, loss_history["loss"], label='Loss', marker='o', linestyle='-')
    plt.plot(epochs, loss_history["policy"], label='Policy Loss', marker='s', linestyle='--')
    plt.plot(epochs, loss_history["value"], label='Value Loss', marker='*', linestyle=':')
    plt.title('Training Loss Over Epochs', fontsize=16)
    plt.xlabel('Epochs', fontsize=14)
    plt.ylabel('Loss', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True)
    plt.xlim(left=0)
    plt.ylim(bottom=0)
    plt.show()


def load_data_set(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """学習データセットを読み込む。

    Args:
        path (str): データセットのファイルパス。

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: 入力データ、Policy、Value。
    """
    data = np.load(path, mmap_mode="r")
    perm = np.random.permutation(len(data["value"]))
    return data["input"][perm], data["policy"][perm].astype(np.float32), \
        data["value"][perm].astype(np.float32)


def apply_softmax(logits: np.array) -> np.array:
    """Softmax関数を適用する。

    Args:
        logits (np.array): Softmax関数の入力値。

    Returns:
        np.array: Softmax関数適用後の値。
    """
    shift_exp = np.exp(logits - np.max(logits))

    return shift_exp / np.sum(shift_exp)


def _flip_policy_target(policy_target):
    policy = np.asarray(policy_target)
    if policy.size != N_ACTIONS:
        raise ValueError(f"policy_target size must be {N_ACTIONS}, got {policy.size}")

    policy_3d = policy.reshape(2, VY_SIZE, VX_SIZE)
    flipped = policy_3d[::-1, :, ::-1]
    return flipped.reshape(N_ACTIONS).copy()


def _normalize_distribution(target, expected_size: int, name: str) -> np.ndarray:
    """KLD 用に、MCTS のカウント列を合計 1.0 の確率分布へ変換する。"""

    distribution = np.asarray(target, dtype=np.float32)
    if distribution.shape != (expected_size,):
        raise ValueError(f"{name} must have shape ({expected_size},), got {distribution.shape}")
    if not np.all(np.isfinite(distribution)):
        raise ValueError(f"{name} contains non-finite values")
    if np.any(distribution < 0):
        raise ValueError(f"{name} contains negative values")

    total = float(distribution.sum())
    if total <= 0.0:
        raise ValueError(f"{name} sum must be positive, got {total}")

    return (distribution / total).astype(np.float32, copy=False)


def _count_team_stones_on_sheet(stones, team: int) -> int:
    if len(stones) != MAX_STONES:
        raise ValueError(f"stones must have length {MAX_STONES}, got {len(stones)}")
    if team == 0:
        team_stones = stones[:8]
    elif team == 1:
        team_stones = stones[8:16]
    else:
        raise ValueError(f"team must be 0 or 1, got {team}")
    return sum(stone is not None for stone in team_stones)


def _cleanup_after_save(use_gpu: bool) -> None:
    gc.collect()
    if use_gpu and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _mirror_stones_x(stones):
    """左右反転用に、raw stones の x 座標だけ符号反転する。"""

    mirrored_stones = []
    for stone in stones:
        if stone is None:
            mirrored_stones.append(None)
            continue

        mirrored_stone = copy.deepcopy(stone)
        try:
            mirrored_stone["position"]["x"] = -float(mirrored_stone["position"]["x"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("stone must have position.x for mirroring") from exc
        mirrored_stones.append(mirrored_stone)

    return mirrored_stones


__all__ = [
    "TransformerDataSet",
    "get_torch_device",
    "load_transformer_network",
    "load_transformer_data_set",
    "load_supervised_data_set",
    "print_learning_process",
    "print_evaluation_information",
    "split_train_test_set",
    "save_model",
    "make_loss_history_path",
    "save_loss_history",
    "make_json",
    "load_loss_history",
    "plot_loss_history",
    "print_learning_result",
    "load_data_set",
    "apply_softmax",
]
