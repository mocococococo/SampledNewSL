# hybrid_policy.py
from __future__ import annotations

from typing import Dict, List, Set, Tuple

from transformer_continuous.network import TransformerNetwork
from transformer.params import TRANSFORMER_ACTION_DIM

from . import transformer_policy
from .params import DEFAULT_K_SAMPLE
from mcts.state import State


_SL_TRANSFORMER_MODEL: TransformerNetwork | None = None
_USE_SEARCH_BASED_MODEL = False
_SEARCH_BASED_TARGET_END = (9,)
_SEARCH_BASED_TARGET_SHOT = (15,)
_SEARCH_BASED_MODEL: TransformerNetwork | None = None
_SEARCH_BASED_MODEL_BY_SHOT: Dict[int | Tuple[int, int], TransformerNetwork] = {}
_SCORE_DIFF = 0
_VALUE_MODE = "score"
_K_SAMPLE = DEFAULT_K_SAMPLE
_LOGGED_END_SHOTS: Set[Tuple[int, int]] = set()


def set_policy_context(
    sl_model: TransformerNetwork,
    score_diff: int,
    search_based_model: TransformerNetwork | Dict[int | Tuple[int, int], TransformerNetwork] | None = None,
    use_search_based_model: bool = False,
    transformer_target_end: Tuple[int, ...] = (9, 10),
    transformer_target_shot: Tuple[int, ...] = (15,),
    value_mode: str = "score",
    k_sample: int = DEFAULT_K_SAMPLE,
) -> None:
    """教師ありモデルと探索統計学習モデルの推論 context をセットする。"""

    global _SL_TRANSFORMER_MODEL, _VALUE_MODE, _K_SAMPLE
    global _USE_SEARCH_BASED_MODEL
    global _SEARCH_BASED_TARGET_END, _SEARCH_BASED_TARGET_SHOT
    global _SEARCH_BASED_MODEL, _SEARCH_BASED_MODEL_BY_SHOT, _SCORE_DIFF

    if use_search_based_model and search_based_model is None:
        raise RuntimeError(
            "探索統計学習モデルを使用する場合はsearch_based_modelが必要です。"
        )

    _SL_TRANSFORMER_MODEL = sl_model

    if isinstance(search_based_model, dict):
        _SEARCH_BASED_MODEL = None
        _SEARCH_BASED_MODEL_BY_SHOT = {
            k: v for k, v in search_based_model.items()
        }
    else:
        _SEARCH_BASED_MODEL = search_based_model
        _SEARCH_BASED_MODEL_BY_SHOT = {}

    _SCORE_DIFF = int(score_diff)
    _VALUE_MODE = value_mode
    _K_SAMPLE = k_sample
    _USE_SEARCH_BASED_MODEL = use_search_based_model
    _SEARCH_BASED_TARGET_END = tuple(min(end, 9) for end in transformer_target_end)
    _SEARCH_BASED_TARGET_SHOT = transformer_target_shot


def _should_use_search_based_model(state: State) -> bool:
    """延長では最終エンドの同じshotを選択する。"""
    end = min(state.end, 9)
    return (
        _USE_SEARCH_BASED_MODEL
        and end in _SEARCH_BASED_TARGET_END
        and state.shot_index in _SEARCH_BASED_TARGET_SHOT
        and (
            _SEARCH_BASED_MODEL is not None
            or (end, state.shot_index) in _SEARCH_BASED_MODEL_BY_SHOT
            or state.shot_index in _SEARCH_BASED_MODEL_BY_SHOT
        )
    )


def _select_search_based_model(state: State) -> TransformerNetwork:
    if _SEARCH_BASED_MODEL_BY_SHOT:
        position = (min(state.end, 9), state.shot_index)
        if position in _SEARCH_BASED_MODEL_BY_SHOT:
            return _SEARCH_BASED_MODEL_BY_SHOT[position]
        return _SEARCH_BASED_MODEL_BY_SHOT[state.shot_index]
    return _SEARCH_BASED_MODEL


def _use_transformer(model: TransformerNetwork) -> None:
    transformer_policy.set_policy_context(model, _SCORE_DIFF)


def _check_transformer_action_space(
    model: TransformerNetwork,
) -> None:
    action_dim = 2 + 10 * model.config.k_g if isinstance(model, TransformerNetwork) else TRANSFORMER_ACTION_DIM
    network_action_dim = model.config.action_dim
    if action_dim != network_action_dim:
        raise RuntimeError(
            "固定の行動数とTransformerの行動数が異なります: "
            f"{action_dim} != {network_action_dim}"
        )


def reset_policy_selection_log() -> None:
    """mcts_search ごとにネットワーク選択ログをリセットする。"""

    _LOGGED_END_SHOTS.clear()


def _log_selected_policy_once(state: State, selected_policy: str) -> None:
    """同じ end / shot に対するログを 1 回だけ出す。"""

    key = (state.end, state.shot_index)
    if key in _LOGGED_END_SHOTS:
        return

    _LOGGED_END_SHOTS.add(key)
    print(
        f"[HYBRID] Using {selected_policy} "
        f"(end={state.end}, shot={state.shot_index})"
    )


def get_policy_and_value(
    state: State,
) -> Tuple[List[float], List[float]]:
    """局面に応じて教師ありモデルと探索統計学習モデルを切り替える。"""

    if _should_use_search_based_model(state):
        model = _select_search_based_model(state)
        _check_transformer_action_space(model)
        _log_selected_policy_once(state, "Search-based Transformer")
        _use_transformer(model)
        return transformer_policy.get_policy_and_value(state)

    model = _SL_TRANSFORMER_MODEL if _VALUE_MODE == "score" else _select_search_based_model(state)
    _check_transformer_action_space(model)
    _log_selected_policy_once(state, "Supervised Transformer" if _VALUE_MODE == "score" else "Search-based Transformer")
    _use_transformer(model)
    return transformer_policy.get_policy_and_value(state)


def get_value_probs(
    state: State,
) -> List[float]:
    """通常の推論と同じモデルを選び、末端評価用の value 分布だけを返す。"""

    if _should_use_search_based_model(state):
        model = _select_search_based_model(state)
        _check_transformer_action_space(model)
        _log_selected_policy_once(state, "Search-based Transformer")
        _use_transformer(model)
        return transformer_policy.get_value_probs(state)

    model = _SL_TRANSFORMER_MODEL if _VALUE_MODE == "score" else _select_search_based_model(state)
    _check_transformer_action_space(model)
    _log_selected_policy_once(state, "Supervised Transformer" if _VALUE_MODE == "score" else "Search-based Transformer")
    _use_transformer(model)
    return transformer_policy.get_value_probs(state)


def get_value_probs_batch(
    states: List[State],
) -> List[List[float]]:
    """同じ推論context内の局面をモデル別にまとめ、入力順にvalueを返す。"""
    if not states:
        return []
    if len(states) == 1:
        return [get_value_probs(states[0])]

    groups: Dict[TransformerNetwork, List[Tuple[int, State]]] = {}
    for index, state in enumerate(states):
        if _should_use_search_based_model(state):
            model = _select_search_based_model(state)
            _check_transformer_action_space(model)
            label = "Search-based Transformer"
        else:
            model = _SL_TRANSFORMER_MODEL if _VALUE_MODE == "score" else _select_search_based_model(state)
            _check_transformer_action_space(model)
            label = "Supervised Transformer"
        _log_selected_policy_once(state, label)
        groups.setdefault(model, []).append((index, state))

    results: List[List[float]] = [[] for _ in states]
    for model, indexed_states in groups.items():
        batch = [state for _, state in indexed_states]
        _use_transformer(model)
        values = transformer_policy.get_value_probs_batch(batch)
        for (index, _), value in zip(indexed_states, values):
            results[index] = value
    return results


def get_policy(
    state: State,
) -> List[float]:
    """局面に応じて教師ありモデルと探索統計学習モデルを切り替える。"""

    if _should_use_search_based_model(state):
        model = _select_search_based_model(state)
        _check_transformer_action_space(model)
        _log_selected_policy_once(state, "Search-based Transformer")
        _use_transformer(model)
        return transformer_policy.get_policy(state)

    _check_transformer_action_space(_SL_TRANSFORMER_MODEL)
    _log_selected_policy_once(state, "Supervised Transformer")
    _use_transformer(_SL_TRANSFORMER_MODEL)
    return transformer_policy.get_policy(state)


def get_value_mode() -> str:
    return _VALUE_MODE


def get_sample_count() -> int:
    return _K_SAMPLE


def is_continuous_policy(state: State) -> bool:
    model = _select_search_based_model(state) if _should_use_search_based_model(state) else _SL_TRANSFORMER_MODEL
    return isinstance(model, TransformerNetwork)
