# rollout.py
import math

from board.constant import Y_TEE, R_HOUSE, STONE_RADIUS
from mcts.state import State, is_end_terminal
from mcts.simulate import simulator_step, simulator_step_continuous, decode_action
import torch
from transformer_continuous.sampling import sample_actions
from .hybrid_policy import get_policy, get_value_probs, get_value_probs_batch, get_value_mode, is_continuous_policy, _should_use_search_based_model
from .params import PUCT_DEBUG_SCORE_FLAG, PUCT_DEBUG_SCORE_LIMIT, EXTRA_END_HAMMER_WIN_VALUE


_SCORE_DEBUG = PUCT_DEBUG_SCORE_FLAG
_SCORE_DEBUG_LIMIT = PUCT_DEBUG_SCORE_LIMIT
_SCORE_DEBUG_COUNT = 0


def _dbg(msg: str) -> None:
    global _SCORE_DEBUG_COUNT
    if not _SCORE_DEBUG:
        return
    # if _SCORE_DEBUG_COUNT >= _SCORE_DEBUG_LIMIT:
    #     return
    _SCORE_DEBUG_COUNT += 1
    print(msg)


def _end_score_diff_team0_minus_team1(stones) -> int:
    """終端石配置から、このエンドの得点差(= team0 - team1)を返す"""
    in_house = []
    all_d = []  # (d, i, team, x, y, d2)

    thr2 = (R_HOUSE + STONE_RADIUS) ** 2

    for i, p in enumerate(stones):
        if p is None:
            continue
        x, y = float(p[0]), float(p[1])
        d2 = x * x + (y - Y_TEE) ** 2
        team = 0 if i < 8 else 1
        d = math.sqrt(d2)

        all_d.append((d, i, team, x, y, d2))

        if d2 <= thr2:
            in_house.append((d, team))

    if not in_house:
        if all_d:
            all_d.sort(key=lambda t: t[0])
            dmin, imin, tmin, xmin, ymin, d2min = all_d[0]
            _dbg(
                "[SCORE] in_house=0  thr2={:.6f}  Y_TEE={:.6f} R_HOUSE={:.6f} STONE_RADIUS={:.6f}   "
                "min_d={:.6f} (i={} team={} x={:.6f} y={:.6f} d2={:.6f})".format(
                    thr2, Y_TEE, R_HOUSE, STONE_RADIUS,
                    dmin, imin, tmin, xmin, ymin, d2min
                )
            )
            top = all_d[:5]
            _dbg(
                "[SCORE] nearest5: " + " | ".join(
                    "d={:.4f} i={} t={} x={:.3f} y={:.3f}".format(d, i, t, x, y)
                    for (d, i, t, x, y, _) in top
                )
            )
        else:
            _dbg(
                "[SCORE] in_house=0 and no stones exist  thr2={:.6f}  Y_TEE={:.6f} R_HOUSE={:.6f} STONE_RADIUS={:.6f}".format(
                    thr2, Y_TEE, R_HOUSE, STONE_RADIUS
                )
            )
        return 0

    in_house.sort(key=lambda t: t[0])
    scoring_team = in_house[0][1]
    score = 0
    for _, team in in_house:
        if team == scoring_team:
            score += 1
        else:
            break

    out = score if scoring_team == 0 else -score
    _dbg("[SCORE] in_house={} scoring_team={} raw_score={}".format(len(in_house), scoring_team, out))
    return out


def _to_move_defined_even_if_terminal(state: State) -> int:
    """終端でも『直前に投げたチーム』を定義して返す（= 直前手番視点）"""
    if state.is_end_terminal():
        # 最後に投げたのは (shot_index-1)
        last_shot = state.shot_index - 1
        h = state.hammer_team
        nh = 1 - h
        last_mover = nh if (last_shot % 2 == 0) else h
        return last_mover

    # 非終端：いま次に投げるチーム(state.to_move)の逆が「直前に投げたチーム」
    return 1 - state.to_move()


def rollout_to_end_score(
    state: State,
    debug: bool = False,
    next_end_value: float | None = None,
) -> float:
    """終端までプレイアウトし、返り値は「stateの手番視点」のスカラー"""
    global _SCORE_DEBUG
    if debug:
        _SCORE_DEBUG = True

    leaf_view_team = _to_move_defined_even_if_terminal(state)

    s = state
    depth = 0
    while not is_end_terminal(s):
        s = simulator_step_continuous(s, *rollout_action(s))
        depth += 1

    raw = _end_score_diff_team0_minus_team1(s.stones)

    # leaf_view_team 視点へ変換
    score_end = raw if leaf_view_team == 0 else -raw
    score_diff_leaf = s.score_diff if leaf_view_team == 0 else -s.score_diff

    # 「このエンドで leaf_view_team がハンマーだったか」
    had_hammer_this_end = (leaf_view_team == s.hammer_team)

    if get_value_mode() == "win":
        v = end_win_value(s, leaf_view_team, next_end_value=next_end_value)
    else:
        v = score_to_winvalue(s.end, score_end, score_diff_leaf, had_hammer_this_end)

    # if _SCORE_DEBUG:
    _dbg("[ROLLOUT] depth={} terminal_shot_index={} leaf_view_team={} raw={} v={}".format(
        depth, getattr(s, "shot_index", None), leaf_view_team, raw, v
    ))
        
    return v

def score_to_winvalue(end: int, score: int, score_diff: int, had_hammer_this_end: bool) -> float:
    """
    score: このエンドの得点差（チーム視点）
    score_diff: エンド開始時点までの累積得点差（チーム視点）
    had_hammer_this_end: このエンド開始時点で自分がハンマーだったか
    """
    from mcts.wintable import WIN_TABLE

    if score > 0:
        next_is_hammer = "non-hammer"
    elif score < 0:
        next_is_hammer = "hammer"
    else:
        # ブランクはハンマー保持
        next_is_hammer = "hammer" if had_hammer_this_end else "non-hammer"

    score_index = max(min(score + score_diff, 8), -8) + 8
    winvalue = WIN_TABLE[next_is_hammer][end + 1][score_index]  # 次エンド開始時点 :contentReference[oaicite:4]{index=4}
    if winvalue is None:
        if score + score_diff > 0:
            return 1.0
        elif score + score_diff < 0:
            return -1.0
        else:
            raise ValueError("Unexpected: winvalue is None but score+score_diff == 0")

    return winvalue * 2 - 1.0


def rollout_action(state: State):
    policy = get_policy(state)
    if is_continuous_policy(state):
        action = sample_actions(torch.tensor(policy, dtype=torch.float32), 1)[0].tolist()
        return action[0], action[1], int(action[2])
    action_id = max(range(len(policy)), key=lambda i: policy[i])
    return decode_action(action_id)


def next_end_state(state: State, end_score: int) -> State:
    hammer = 1 if end_score > 0 else 0 if end_score < 0 else state.hammer_team
    return State.initial(
        stones=[None] * 16,
        end=state.end + 1,
        hammer_team=hammer,
        shot_index=0,
        score_diff=state.score_diff + end_score,
    )


def end_win_value(state: State, view_team: int, next_end_value: float | None = None) -> float:
    """エンド終了後の継続評価。同点の延長開始局面は学習済みWin-Valueを優先する。"""
    end_score = _end_score_diff_team0_minus_team1(state.stones)
    following = next_end_state(state, end_score)
    if state.end < 9 or (
        following.score_diff == 0 and _should_use_search_based_model(following)
    ):
        value = float(get_value_probs(following)[0]) if next_end_value is None else next_end_value
        return value if following.to_move() == view_team else -value
    if following.score_diff != 0:
        value = 1.0 if following.score_diff > 0 else -1.0
        return value if view_team == 0 else -value
    return EXTRA_END_HAMMER_WIN_VALUE if following.hammer_team == view_team else -EXTRA_END_HAMMER_WIN_VALUE


def get_next_end_value_probs_batch(states: list[State]) -> list[list[float] | None]:
    """終端局面から次エンド開始局面を作り、必要なWin-Valueだけをまとめて推論する。"""
    following_states = [
        next_end_state(state, _end_score_diff_team0_minus_team1(state.stones))
        for state in states
    ]
    value_indices = [
        i for i, (state, following) in enumerate(zip(states, following_states))
        if state.end < 9 or (
            following.score_diff == 0 and _should_use_search_based_model(following)
        )
    ]
    predictions = get_value_probs_batch([following_states[i] for i in value_indices])
    values_by_index = dict(zip(value_indices, predictions))
    return [values_by_index.get(i) for i in range(len(states))]
