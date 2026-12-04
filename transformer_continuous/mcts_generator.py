"""
dcl2 の局面から shot16 の policy , value を学習するためのデータ生成のためのコード

1. 15投目まで終了時の dcl2 の局面を読み込む
2. 盤面を特徴平面に変換する
3. 16投目を選択するための探索を行う
"""
import numpy as np
import os
import sys
import json
import random
from pathlib import Path
from typing import List, Optional

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.translate_state import convert_team_stoi, scores_to_scorediff_for_team0
from transformer_continuous.utility import (
    flip_actions, load_position_networks,
    _normalize_distribution,
    _count_team_stones_on_sheet,
    _cleanup_after_save,
    _mirror_stones_x,
    load_transformer_network,
)
from transformer.feature import generate_input_features, _shot_team
from transformer.params import (
    DEFAULT_TRANSFORMER_CONFIG,
    GAME_FEAT_DIM,
    MAX_STONES,
    STONE_FEAT_DIM,
)
from sampled_mcts.search import mcts_search, set_root_state
from learning_param import BATCH_SIZE, DATA_SET_SIZE
from transformer.utility import load_transformer_network as load_discrete_network
from sampled_mcts.params import DEFAULT_K_SAMPLE

N_ACTIONS = DEFAULT_TRANSFORMER_CONFIG.action_dim
N_VALUE_CLASSES = DEFAULT_TRANSFORMER_CONFIG.value_dim


def _save_data(
    save_file_path: str,
    stones_data: np.ndarray,
    games_data: np.ndarray,
    stone_masks_data: np.ndarray,
    policy_data: np.ndarray,
    value_data: np.ndarray,
    log_counter: int,
    actions_data: np.ndarray,
    value_mode: str = "score",
) -> None:
    """学習データをnpzファイルとして出力する。

    Args:
        save_file_path (str): 保存するファイルパス。
        stones_data (np.ndarray): stone token の特徴量。
        games_data (np.ndarray): game token の特徴量。
        stone_masks_data (np.ndarray): padding stone を True にする mask。
        policy_data (np.ndarray): Policyのデータ。
        value_data (np.ndarray): Valueのデータ
        log_counter (int): データセットにある棋譜データの個数。
    """
    Path(save_file_path).parent.mkdir(parents=True, exist_ok=True)

    stones = np.asarray(stones_data[0:DATA_SET_SIZE], dtype=np.float32)
    games = np.asarray(games_data[0:DATA_SET_SIZE], dtype=np.float32)
    stone_masks = np.asarray(stone_masks_data[0:DATA_SET_SIZE], dtype=np.bool_)
    actions = np.asarray(actions_data[0:DATA_SET_SIZE], dtype=np.float32)
    action_count = actions.shape[1]
    value_dim = 17 if value_mode == "score" else 1
    policy = np.asarray(policy_data[0:DATA_SET_SIZE], dtype=np.float32)
    value = np.asarray(value_data[0:DATA_SET_SIZE], dtype=np.float32)

    if stones.ndim != 3 or stones.shape[1:] != (MAX_STONES, STONE_FEAT_DIM):
        raise ValueError(f"stones must have shape (N, {MAX_STONES}, {STONE_FEAT_DIM}), got {stones.shape}")
    if games.ndim != 2 or games.shape[1:] != (GAME_FEAT_DIM,):
        raise ValueError(f"games must have shape (N, {GAME_FEAT_DIM}), got {games.shape}")
    if stone_masks.ndim != 2 or stone_masks.shape[1:] != (MAX_STONES,):
        raise ValueError(f"stone_masks must have shape (N, {MAX_STONES}), got {stone_masks.shape}")
    if policy.ndim != 2 or policy.shape[1:] != (action_count,):
        raise ValueError(f"policy must have shape (N, {action_count}), got {policy.shape}")
    if value.ndim != 2 or value.shape[1:] != (value_dim,):
        raise ValueError(f"value must have shape (N, {value_dim}), got {value.shape}")

    save_data = {
        "stones": stones,
        "games": games,
        "stone_masks": stone_masks,
        "actions": actions,
        "policy": policy,
        "value": value,
        "log_count": np.array(log_counter)
    }
    print(f"Saving data to {save_file_path}")
    np.savez_compressed(save_file_path, **save_data)


def generate_data(
    log_path: str = "path/to/dcl2/records",
    save_path: str = "path/to/save/data",
    data_size: int = 1000,
    target_end: int = 9,
    target_shot: List[int] = [15],
    model: str = "path/to/shot16/model",
    max_simulations: int = 20000,
    use_gpu: bool = True,
    shuffle_seed: int = 0,
    chunk_index: int = 0,
    chunk_size: Optional[int] = None,
    value_mode: str = "score",
    k_sample: int = DEFAULT_K_SAMPLE,
    position_models: Optional[dict[str, str]] = None,
    sl_model: str | Path = "transformer-supervised-model-AdamW.bin",
) -> None:
    log_size = 0
    log_counter = 1
    data_counter = 0
    stones_data = []
    games_data = []
    stone_masks_data = []
    actions_data = []
    policy_data = []
    value_data = []
    
    model_path = Path(__file__).resolve().parents[1] / "model" / model
    network = load_transformer_network(model_path, use_gpu=use_gpu, value_mode=value_mode)
    discrete_path = Path(__file__).resolve().parents[1] / "model" / sl_model
    discrete_network = load_discrete_network(discrete_path, use_gpu=use_gpu)
    networks = load_position_networks(position_models or {}, use_gpu, value_mode)
    networks.update({(target_end, shot): network for shot in target_shot})

    log_files = os.listdir(log_path)

    rng = random.Random(shuffle_seed)
    shuffled_log_files = rng.sample(log_files, len(log_files))

    if chunk_size is not None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if chunk_index < 0:
            raise ValueError(f"chunk_index must be non-negative, got {chunk_index}")

        chunk_start = chunk_index * chunk_size
        chunk_end = min(chunk_start + chunk_size, len(shuffled_log_files))
        target_log_files = shuffled_log_files[chunk_start:chunk_end]

        print(
            f"chunk {chunk_index}: "
            f"logs[{chunk_start}:{chunk_end}] "
            f"= {len(target_log_files)} files"
        )
    else:
        target_log_files = shuffled_log_files

    for one_log in target_log_files:
        if not os.path.isdir(os.path.join(log_path, one_log)):
            continue
        if log_size >= data_size:
            break
        
        dcl2_path = os.path.join(log_path, one_log, "game.dcl2")
        if not os.path.exists(dcl2_path):
            continue
        with open(dcl2_path) as dclfile:
            dcl2_data = dclfile.readlines()
        try:
            if json.loads(dcl2_data[-2])['log']['state'] :
                log_size += 1
                print(f"Processing log: {one_log}, total processed logs: {log_size}")
        except KeyError:
            continue
        
        for i in range(9, len(dcl2_data)-2, 2):
            try:
                dcl2_log = json.loads(dcl2_data[i])['log']
                dcl2_state = dcl2_log['state']
                stones = dcl2_state['stones']['team0'] + dcl2_state['stones']['team1']
                shot = dcl2_state['shot']
                next_team = dcl2_log['next_team']
                hammer = convert_team_stoi(dcl2_state['hammer'])
                if not shot in target_shot:
                    continue
            except KeyError:
                continue
            
            # データ拡張を行う
            for j in range(-8, 9):
                end = target_end
                expanded_score_diff = j
                try:
                    shot_team = convert_team_stoi(next_team)
                    expected_shot_team = _shot_team(shot, hammer)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid next_team {next_team!r}, shot {shot}, or hammer {hammer} "
                        f"in log {one_log}"
                    ) from exc

                if shot_team != expected_shot_team:
                    raise ValueError(
                        f"next_team mismatch in log {one_log}: "
                        f"next_team={next_team!r}, shot_team={shot_team}, "
                        f"expected_shot_team={expected_shot_team}, shot={shot}, hammer={hammer}"
                    )

                scorediff_for_shot_team = expanded_score_diff if shot_team == 0 else -expanded_score_diff
                print(f"shot: {shot}, expanded_score_diff: {scorediff_for_shot_team}")
                
                if value_mode == "score" or (value_mode == "win" and end == 9):
                    # まず、絶対に勝てない局面を排除する
                    # シートに残っているストーンの数を数える
                    max_possible_end_score = _count_team_stones_on_sheet(stones, shot_team) + (8 - shot // 2 if value_mode == "win" else 1)
                
                    # 現在のスコア差と、シート上のストーンの数から、絶対に勝てない局面を排除する
                    if max_possible_end_score + scorediff_for_shot_team < 0:
                        print(f"Skip at shot {shot} due to unWinnable position: "
                              f"max_possible_end_score={max_possible_end_score}, "
                              f"scorediff_for_shot_team={scorediff_for_shot_team}")
                        continue

                # 勝てる可能性が少しでもある局面について、探索を行って教師データを生成する
                root = set_root_state(
                    sl_model=discrete_network,
                    stones=stones,
                    score_diff=expanded_score_diff,
                    end=end,
                    shot_index=shot,
                    hammer_team=hammer,
                    search_based_model=networks, use_search_based_model=True,
                    transformer_target_end=tuple(range(10)), transformer_target_shot=tuple(range(16)),
                    value_mode=value_mode, k_sample=k_sample,
                )
                # Transformer 用の stone/game/mask 特徴量を生成する。
                stones_feature, game_feature, stone_mask = generate_input_features(
                    stones=stones,
                    end=end,
                    shot=shot,
                    hammer=hammer,
                    score_diff_for_team0=expanded_score_diff
                )
                # 探索して、action, policy_target, value_target を得る
                _, candidate_actions, policy_target, value_target, q_values = mcts_search(
                    root_state=root,
                    max_simulations=max_simulations,
                    is_create_data=True,
                )
                policy_distribution = _normalize_distribution(policy_target, len(candidate_actions), "policy_target")
                if value_mode == "win":
                    value_distribution = np.asarray(value_target, dtype=np.float32)
                    if max(q for n, q in zip(policy_target, q_values) if n > 0) == -1.0:
                        print(f"Skip at shot {shot} after MCTS due to max visited Q=-1")
                        continue
                else:
                    value_distribution = _normalize_distribution(value_target, N_VALUE_CLASSES, "value_target")
                    
                    for k in range(len(value_target)):
                        if value_target[k] > 0:
                            max_possible_end_score = k - (N_VALUE_CLASSES // 2)
                    
                    # 実行時枝刈りで、絶対に勝てない局面を排除する
                    if max_possible_end_score + scorediff_for_shot_team < 0:
                        print(f"Skip at shot {shot} after MCTS due to unWinnable position: "
                              f"max_possible_end_score={max_possible_end_score}, "
                              f"scorediff_for_shot_team={scorediff_for_shot_team}")
                        continue

                # 生成した特徴量と target 分布を保存する。
                stones_data.append(stones_feature)
                games_data.append(game_feature)
                stone_masks_data.append(stone_mask)
                actions_data.append(np.asarray(candidate_actions, dtype=np.float32))
                policy_data.append(policy_distribution)
                value_data.append(value_distribution)

                mirrored_stones = _mirror_stones_x(stones)
                flipped_stones_feature, flipped_game_feature, flipped_stone_mask = generate_input_features(
                    stones=mirrored_stones,
                    end=end,
                    shot=shot,
                    hammer=hammer,
                    score_diff_for_team0=expanded_score_diff
                )
                flipped_policy_target = np.asarray(policy_target).copy()
                flipped_policy_distribution = _normalize_distribution(
                    flipped_policy_target,
                    len(candidate_actions),
                    "flipped_policy_target",
                )
                stones_data.append(flipped_stones_feature)
                games_data.append(flipped_game_feature)
                stone_masks_data.append(flipped_stone_mask)
                actions_data.append(flip_actions(candidate_actions))
                policy_data.append(flipped_policy_distribution)
                value_data.append(value_distribution.copy())

                # 生成したデータを保存するコード
                if len(value_data) >= DATA_SET_SIZE:
                    print(f"sl_data{data_counter}")
                    _save_data(os.path.join
                            (
                                save_path,
                                f"sl_data_chunk{chunk_index}_{data_counter}"
                            ),
                        stones_data,
                        games_data,
                        stone_masks_data,
                        policy_data,
                        value_data,
                        log_counter, actions_data, value_mode=value_mode
                    )
                    stones_data = stones_data[DATA_SET_SIZE:]
                    games_data = games_data[DATA_SET_SIZE:]
                    stone_masks_data = stone_masks_data[DATA_SET_SIZE:]
                    actions_data = actions_data[DATA_SET_SIZE:]
                    policy_data = policy_data[DATA_SET_SIZE:]
                    value_data = value_data[DATA_SET_SIZE:]
                    log_counter = 1
                    data_counter += 1
                    _cleanup_after_save(use_gpu)
                    print("data counter: ", data_counter)
                
                log_counter += 1
    
    # 端数データの保存
    n_batches = len(value_data) // BATCH_SIZE
    print("n_batches: ", n_batches)
    if n_batches > 0:
        _save_data(os.path.join(save_path, f"sl_data_chunk{chunk_index}_{data_counter}"), \
            stones_data[0:n_batches*BATCH_SIZE], games_data[0:n_batches*BATCH_SIZE], \
            stone_masks_data[0:n_batches*BATCH_SIZE], policy_data[0:n_batches*BATCH_SIZE], \
            value_data[0:n_batches*BATCH_SIZE], log_counter, actions_data[0:n_batches*BATCH_SIZE], value_mode=value_mode)
        _cleanup_after_save(use_gpu)
    
if __name__ == "__main__":
    generate_data(
        log_path=Path(__file__).resolve().parents[1] / "LearnLog" / "all",
        save_path=Path(__file__).resolve().parents[1] / "data",
        data_size=70000,
        target_end=9,
        target_shot=[15],
        model=Path(__file__).resolve().parents[1] / "model" / "end_9" / "shot-end9-shot15.bin",
        max_simulations=10000,
        use_gpu=True,
        shuffle_seed=12345,
        chunk_index=22,
        chunk_size=BATCH_SIZE
    )
