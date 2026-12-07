"""mini_match を並列実行し、各試合の終了時に GUI 用の dcl2 を保存する。

設定は末尾の main(...) で変更する。X は 1 固定。
JSON・実行ログと同じ実行フォルダの dcl2/ に、局面ごとの
000000_a_start.dcl2 / 000000_b_start.dcl2 を出力する。
再開前の履歴は元ログを使用し、再開後の角度は 0、残り時間は再開時の値。
各エンドの最終投直後の盤面も dcl2 に保存する。
軌跡ログは出力しない。既存の mini_match*.py とシミュレータは変更しない。
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4


_repo_dir = Path(__file__).resolve().parents[2]
if (_repo_dir / "experiment" / "src" / "mini_match.py").is_file():
    sys.path.insert(0, str(_repo_dir))

from experiment.src import mini_match_parallel as parallel
from mcts import simulate as sim
from remote_generate_continuous.remote_config import get_model_root as get_continuous_model_root


mm = parallel.mm
NEWSL_DIR = mm.NEWSL_DIR
TRANSFORMER_RUN_NAME = "jiritsu-vs-silicon-wintable-fixed"
_WORKER = parallel._WORKER
DCL2_FORMAT_VERSION = 1


def _atomic_write(path: Path, contents: str) -> None:
    """完成したファイルだけを公開する。ワーカー間ではファイル名が異なる。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp")
    try:
        temporary.write_text(contents, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path: Path, value: Any) -> None:
    _atomic_write(
        path, json.dumps(value, ensure_ascii=False, indent=4, allow_nan=False) + "\n",
    )


def _stones_to_dcl2(stones) -> dict[str, list]:
    flat = [
        None if p is None else {
            "angle": 0.0,
            "position": {"x": float(p[0]), "y": float(p[1])},
        }
        for p in stones
    ]
    return {"team0": flat[:8], "team1": flat[8:]}


def _stones_to_xy(stones: dict) -> tuple:
    return tuple(mm.stones_listdict_to_xy16(stones["team0"] + stones["team1"]))


def _move(vx: float, vy: float, spin: int) -> dict:
    return {
        "type": "shot", "rotation": "ccw" if int(spin) == 1 else "cw",
        "velocity": {"x": float(vx), "y": float(vy)},
    }


def _step_and_record(state, action, player) -> tuple:
    # 元の simulator_step_continuous と同じ順番・分布で乱数を2個だけ消費する。
    # 同じ noise を渡すことで、記録値と実際のシミュレータ入力を一致させる。
    noise = (
        float(mm.np.random.normal(0.0, sim.STDDV_SPEED)),
        float(mm.np.random.normal(0.0, sim.STDDV_ANGLE)),
    )
    vx, vy = sim._add_noise_to_vector(
        float(action.vx), float(action.vy), sim.STDDV_SPEED, sim.STDDV_ANGLE,
        noise=noise,
    )
    spin = 1 if int(action.spin) == 1 else 0
    after = mm.simulator_step_continuous(
        state, action.vx, action.vy, action.spin, noise=noise,
    )
    record = {
        "end": int(state.end), "shot": int(state.shot_index),
        "team": int(state.to_move()),
        "player_key": player.key, "player_label": player.label,
        "vx": float(action.vx), "vy": float(action.vy), "spin": spin,
        "meta": action.meta,
        "actual_move": _move(vx, vy, spin),
        "stones_after": _stones_to_dcl2(after.stones),
    }
    return after, record


def _is_protected_guard(position) -> bool:
    # fast_simulator.hpp の is_in_freeguard_zone と同じ定数・厳密不等号。
    # board.constant のハウス半径などとは丸めが異なるため、混用しない。
    x, y = position
    radius, house_radius, tee_y = 0.145, 1.829, 38.405
    x_max = 4.75 / 2
    x_min = x_max - 4.75
    y_min = tee_y + house_radius - 8.23
    if not (x_min + radius < x < x_max - radius
            and y_min + radius < y < tee_y - radius):
        return False
    dy = y - tee_y
    house_limit = house_radius + radius
    return not (x * x + dy * dy < house_limit * house_limit)


def _fgz_foul(before: tuple, after: tuple, action: dict) -> bool:
    shot = action["shot"]
    if shot >= 5 or before != after:
        return False
    # 盤面一致だけでは、接触せず投球石だけが盤外に出たケースと区別できない。
    opponent = 1 - action["team"]
    protected = [
        i for i in range(opponent * 8, opponent * 8 + 8)
        if before[i] is not None and _is_protected_guard(before[i])
    ]
    if not protected:
        return False
    hammer = action["team"] if shot % 2 else 1 - action["team"]
    ordered = sim._teamblock_to_shotorder(list(before), hammer)
    stones_in = [(0.0, 0.0) if p is None else p for p in ordered]
    actual = action["actual_move"]
    results = sim.fast_simulator.simulate(
        stones_in, shot,
        (actual["velocity"]["x"], actual["velocity"]["y"],
         1 if actual["rotation"] == "ccw" else 0),
        False,
    )
    teamblock = sim._shotorder_to_teamblock(results, hammer)
    return any(teamblock[i][1] <= 0 for i in protected)


def _finish_fgz_flags(root, actions: list[dict]) -> None:
    """探索・試合の終了後に、判定が必要な実投球だけ再シミュレーションする。"""
    before = tuple(root.stones)
    end = root.end
    for action in actions:
        if action["end"] != end:
            before = (None,) * 16
            end = action["end"]
        after = _stones_to_xy(action["stones_after"])
        action["free_guard_zone_foul"] = _fgz_foul(before, after, action)
        before = after


def _run_suffix_game(root, player_a, player_b, start_with_a: bool, final_end: int):
    """mini_match.run_suffix_game と同じ試合進行で、実投球の結果を記録する。"""
    state = root
    actions = []
    a_team = root.to_move() if start_with_a else 1 - root.to_move()
    first, second = (player_a, player_b) if start_with_a else (player_b, player_a)
    mm.print_mini_match_header(first, second, 0, 1)
    while True:
        if state.is_end_terminal():
            if state.end == final_end:
                break
            score = mm._end_score_diff_team0_minus_team1(state.stones)
            hammer = 1 if score > 0 else 0 if score < 0 else state.hammer_team
            state = mm.State.initial(
                stones=[None] * 16, end=state.end + 1, shot_index=0,
                hammer_team=hammer, score_diff=state.score_diff + score,
            )
        player = player_a if state.to_move() == a_team else player_b
        mm.print_search_header(state, player)
        action = player.select_action(state)
        mm.print_selected_action(player, action)
        state, recorded = _step_and_record(state, action, player)
        actions.append(recorded)
    _finish_fgz_flags(root, actions)
    return state, actions


def _source_prefix(job: dict, log_path: Path) -> list[dict]:
    path = log_path / job["log_name"] / "game.dcl2"
    lines = path.read_text(encoding="utf-8").splitlines()
    prefix = [json.loads(line) for line in lines[:job["line_index"] + 1]]
    state = prefix[-1]["log"]["state"]
    if (
        (state["end"], state["shot"]) != (job["end"], job["shot"])
        or mm.convert_team_stoi(state["hammer"]) != job["hammer_team"]
        or mm.scores_to_scorediff_for_team0(state["scores"]) != job["score_diff_for_team0"]
        or _stones_to_xy(state["stones"]) != tuple(job["stones"])
    ):
        raise ValueError(f"元ログの開始局面が一致しません: {path}")
    return prefix


def _adjust_end_count(value: Any, end_count: int) -> None:
    """途中エンド終了にも対応し、元ログの設定・得点配列の長さを揃える。"""
    if isinstance(value, dict):
        if "max_end" in value:
            value["max_end"] = end_count
        if "scores" in value:
            for team in ("team0", "team1"):
                scores = value["scores"][team]
                value["scores"][team] = (scores + [None] * end_count)[:end_count]
        for child in value.values():
            _adjust_end_count(child, end_count)
    elif isinstance(value, list):
        for child in value:
            _adjust_end_count(child, end_count)


def _write_dcl2(
    path: Path, source_prefix: list[dict], actions: list[dict],
    team_names: dict[str, str], final_end: int,
) -> None:
    records = copy.deepcopy(source_prefix)
    game_id = str(uuid4())
    for record in records:
        log = record["log"]
        if log["cmd"] == "dc":
            log["game_id"] = game_id
        elif log["cmd"] == "dc_ok":
            log["name"] = team_names[log["team"]]
        elif log["cmd"] == "new_game":
            log["name"] = dict(team_names)
        _adjust_end_count(log, final_end + 1)

    state = copy.deepcopy(records[-1]["log"]["state"])
    frozen_time = copy.deepcopy(state["thinking_time_remaining"])
    stamp = datetime.now().astimezone().isoformat(timespec="milliseconds")

    def append(log: dict) -> None:
        records.append({
            "ver": list(records[0]["ver"]), "tag": "gam",
            "id": records[-1]["id"] + 1, "date_time": stamp,
            "thread": str(os.getpid()), "log": copy.deepcopy(log),
        })

    for action in actions:
        if (action["end"], action["shot"]) != (state["end"], state["shot"]):
            raise ValueError("投球履歴と dcl2 のエンド・投球番号が一致しません。")
        if state["game_result"] is not None:
            raise ValueError("終了済みの試合に投球履歴が残っています。")
        append({
            "cmd": "move", "team": f"team{action['team']}",
            "move": _move(action["vx"], action["vy"], action["spin"]),
        })
        state["thinking_time_remaining"] = copy.deepcopy(frozen_time)
        state["stones"] = action["stones_after"]
        state["shot"] += 1
        if state["shot"] == 16:
            score = mm._end_score_diff_team0_minus_team1(_stones_to_xy(state["stones"]))
            state["scores"]["team0"][state["end"]] = max(score, 0)
            state["scores"]["team1"][state["end"]] = max(-score, 0)
            state["end"] += 1
            state["shot"] = 0
            # GUI は投球直後の update.stones を最終盤面として表示する。
            # エンド開始時の表示は GUI 側で空盤面になるため、ここでは
            # 最終投後の配置を残す。試合側のリセットは _run_suffix_game が行う。
            if state["end"] == final_end + 1:
                total0 = sum(s or 0 for s in state["scores"]["team0"])
                total1 = sum(s or 0 for s in state["scores"]["team1"])
                state["hammer"] = None
                state["game_result"] = {
                    "winner": "team0" if total0 > total1 else "team1" if total1 > total0 else None,
                    "reason": "score" if total0 != total1 else "draw",
                }
            elif score:
                state["hammer"] = "team1" if score > 0 else "team0"
        hammer = state["hammer"]
        next_team = None if state["game_result"] else (
            hammer if state["shot"] % 2 else "team1" if hammer == "team0" else "team0"
        )
        append({
            "cmd": "update", "next_team": next_team, "state": state,
            "last_move": {
                "actual_move": action["actual_move"],
                "free_guard_zone_foul": action["free_guard_zone_foul"],
            },
        })
    if not actions or state["game_result"] is None:
        raise ValueError("試合終了までの投球履歴が必要です。")
    append({"cmd": "game_over"})
    _atomic_write(path, "".join(
        json.dumps(r, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        for r in records
    ))


def _game_path(output_dir: Path, index: int, side: str, width: int) -> Path:
    return output_dir / "dcl2" / f"{index:0{width}d}_{side}_start.dcl2"


def _team_names(root, player_a, player_b, start_with_a: bool) -> dict[str, str]:
    a_team = root.to_move() if start_with_a else 1 - root.to_move()
    return {
        f"team{a_team}": f"A: {player_a.label} ({player_a.search_method})",
        f"team{1 - a_team}": f"B: {player_b.label} ({player_b.search_method})",
    }


def _evaluate_position(job):
    config = _WORKER["config"]
    position = dict(job)
    stones = position.pop("stones")
    root = mm.State.initial(
        stones=stones, end=position["end"], shot_index=position["shot"],
        hammer_team=position["hammer_team"], score_diff=position["score_diff_for_team0"],
    )
    root_team = int(root.to_move())
    root_score = mm.score_diff_for_team_view(root.score_diff, root_team)
    position.update(
        root_view_team=root_team, root_view_score_diff_before_shot=root_score,
        root_view_score_diff_bucket=mm.bucket_root_view_score_diff(root_score),
    )
    prefix = _source_prefix(job, Path(config["log_path"]))
    seed = config["simulation_seed"]
    if seed is not None:
        seed = (seed + position["position_index"]) % (2 ** 32)
        random.seed(seed)
        mm.np.random.seed(seed)
        mm.torch.manual_seed(seed)
    captured = io.StringIO()
    started = time.perf_counter()
    result = {"experiment": _WORKER["metadata"], "position": position}
    try:
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            for side, start_with_a in (("a", True), ("b", False)):
                final_state, actions = _run_suffix_game(
                    root, _WORKER["player_a"], _WORKER["player_b"],
                    start_with_a, config["final_end"],
                )
                total = final_state.score_diff + mm._end_score_diff_team0_minus_team1(
                    final_state.stones,
                )
                viewed = mm.score_diff_for_team_view(total, root_team)
                win, draw, lose = int(viewed > 0), int(viewed == 0), int(viewed < 0)
                player = _WORKER[f"player_{side}"]
                output = Path(config["output_dir"])
                dcl2 = _game_path(output, job["position_index"], side, config["width"])
                names = _team_names(root, _WORKER["player_a"], _WORKER["player_b"], start_with_a)
                # A-start の出力も B-start 開始前に完了させる。
                _write_dcl2(dcl2, prefix, actions, names, config["final_end"])
                result[f"player_{side}_start"] = {
                    "method_key": f"{player.key}_start",
                    "method_label": f"{player.label}-start",
                    "result_mean_x": float(win - lose),
                    "win_count_x": win, "draw_count_x": draw, "lose_count_x": lose,
                    "win_rate_x": float(win), "draw_rate_x": float(draw),
                    "lose_rate_x": float(lose), "sample_action_log": actions,
                    "dcl2_file": dcl2.relative_to(output).as_posix(),
                    "dcl2_team_names": names,
                }
    except Exception as exc:
        raise RuntimeError(
            f"position={position['position_index']}, log={position['log_name']} "
            f"で失敗しました: {exc}\n{captured.getvalue()[-4000:]}"
        ) from exc
    finally:
        mm.release_position_memory(config["use_gpu"])
    diff = result["player_b_start"]["result_mean_x"] - result["player_a_start"]["result_mean_x"]
    result["comparison"] = {
        "diff_result_mean_x_player_b_start_minus_player_a_start": diff,
        "better_by_result_mean_x": "player_b_start" if diff > 0 else "player_a_start" if diff < 0 else "tie",
    }
    _WORKER["positions_processed"] += 1
    result["execution"] = {
        "worker_pid": os.getpid(), "worker_position_number": _WORKER["positions_processed"],
        "model_load_seconds": _WORKER["model_load_seconds"],
        "position_seconds": time.perf_counter() - started, "simulation_seed": seed,
    }
    return result, captured.getvalue()


def _restore_missing_dcl2(records, jobs, output_dir: Path, log_path: Path, width: int, final_end: int):
    """再開時、完了済み JSON の記録から欠けた dcl2 だけを復元する。"""
    by_index = {job["position_index"]: job for job in jobs}
    for record in records:
        index = record["position"]["position_index"]
        prefix = None
        for side in ("a", "b"):
            path = _game_path(output_dir, index, side, width)
            if path.is_file():
                continue
            if prefix is None:
                prefix = _source_prefix(by_index[index], log_path)
            saved = record[f"player_{side}_start"]
            _write_dcl2(
                path, prefix, saved["sample_action_log"], saved["dcl2_team_names"], final_end,
            )
            print(f"保存済み JSON から復元: {path}", flush=True)


def main(
    log_path: str | Path = NEWSL_DIR / "LearnLog" / "all",
    save_path: str | Path = _repo_dir / "experiment" / "data",
    player_a_kind: str = "Kura",
    player_b_kind: str = "Transformer",
    target_end: int = 9,
    target_shot: int = 14,
    run_name: str | None = None,
    data_size: int = 1000,
    use_gpu: bool = True,
    max_simulations: int = 1000,
    cnn_model: str | Path = "js20000CP-32-9-LeaRate1000-vx32-vy25-batchsize1024.bin",
    kura_policy_models_by_shot: dict[int, str | Path] | None = None,
    kura_value_models_by_shot: dict[int, str | Path] | None = None,
    shuffle_seed: int | None = 12345,
    final_end: int = 9,
    search_time_limit: float | None = mm.DEFAULT_SHOT_TIME_LIMIT_SEC,
    num_workers: int = 2,
    simulation_seed: int | None = 12345,
    torch_threads_per_worker: int = 1,
    player_a_search_method: str = "shot",
    player_b_search_method: str = "shot",
    resume_dir: str | Path | None = None,
    continuous_models_by_shot: dict[int | tuple[int, int], str | Path] | None = None,
    continuous_value_mode: str = "score",
    continuous_k_sample: int = mm.DEFAULT_CONTINUOUS_K_SAMPLE,
    continuous_k_g: int | None = None,
) -> Path:
    """局面を並列評価する。各ワーカーは1試合ずつ dcl2 を保存する。"""
    started = time.perf_counter()
    for name, number in (
        ("num_workers", num_workers), ("data_size", data_size),
        ("max_simulations", max_simulations),
        ("torch_threads_per_worker", torch_threads_per_worker),
    ):
        if type(number) is not int or number <= 0:
            raise ValueError(f"{name} は正の整数で指定してください。")
    if not (0 <= target_end <= final_end <= 9 and 0 <= target_shot <= 15):
        raise ValueError("0 <= target_end <= final_end <= 9、0 <= target_shot <= 15 が必要です。")
    if search_time_limit is not None:
        search_time_limit = float(search_time_limit)
        if not math.isfinite(search_time_limit) or search_time_limit <= 0:
            raise ValueError("search_time_limit は正の秒数、または None で指定してください。")
    kinds = (player_a_kind.strip().lower(), player_b_kind.strip().lower())
    if any(kind not in {"kura", "cnn", "transformer", "transformer_continuous"} for kind in kinds):
        raise ValueError("player_a_kind / player_b_kind は Kura、cnn、Transformer、transformer_continuous のいずれかです。")
    if (
        "transformer_continuous" in kinds
        and continuous_models_by_shot is None
        and run_name is not None
    ):
        model_root = get_continuous_model_root(_repo_dir, run_name, continuous_value_mode)
        continuous_models_by_shot = {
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
    models = parallel._prepare_models(
        kinds, target_end, target_shot, final_end, TRANSFORMER_RUN_NAME, cnn_model,
        None, kura_policy_models_by_shot, kura_value_models_by_shot,
        continuous_models_by_shot=continuous_models_by_shot,
    )
    log_path = Path(log_path).resolve()
    jobs = parallel._read_positions(log_path, target_end, target_shot, data_size, shuffle_seed)
    if not jobs:
        raise RuntimeError(f"{log_path} に end={target_end}, shot={target_shot} の局面がありません。")
    actual_workers = min(num_workers, len(jobs))
    width = max(6, len(str(len(jobs) - 1)))
    config = dict(
        player_a_kind=player_a_kind, player_b_kind=player_b_kind,
        player_a_search_method=player_a_search_method,
        player_b_search_method=player_b_search_method,
        target_end=target_end, final_end=final_end, X=1, use_gpu=use_gpu,
        max_simulations=max_simulations, search_time_limit=search_time_limit,
        simulation_seed=simulation_seed, torch_threads_per_worker=torch_threads_per_worker,
        log_path=str(log_path), width=width,
        continuous_value_mode=continuous_value_mode, continuous_k_sample=continuous_k_sample,
        continuous_k_g=continuous_k_g,
    )
    transformers = models["transformer_models_by_shot"]
    metadata = {
        "experiment_type": "mini_match", "execution_mode": "process_pool",
        "dcl2_format_version": DCL2_FORMAT_VERSION, "source_log_path": str(log_path),
        "dcl2_resumed_angle": 0.0, "dcl2_thinking_time": "fixed_at_resume",
        "dcl2_trajectory": False,
        "target_end": target_end, "target_shot": target_shot, "final_end": final_end,
        "requested_data_size": data_size, "actual_data_size": len(jobs),
        "execution_repeats_x": 1, "player_a_kind": player_a_kind,
        "player_b_kind": player_b_kind, "max_simulations": max_simulations,
        "search_time_limit": search_time_limit, "use_gpu": use_gpu,
        "requested_num_workers": num_workers, "num_workers": actual_workers,
        "shuffle_seed": shuffle_seed, "simulation_seed": simulation_seed,
        "torch_threads_per_worker": torch_threads_per_worker,
        "transformer_run_name": TRANSFORMER_RUN_NAME, "cnn_model": str(models["cnn_model"]),
        "transformer_models_by_shot": {
            int(shot): str(path) for (end, shot), path in transformers.items() if end == target_end
        },
        "transformer_models_by_end_shot": {
            str(end): {str(shot): str(path) for (e, shot), path in transformers.items() if e == end}
            for end in sorted({e for e, _ in transformers})
        },
        **{name: {int(shot): str(path) for shot, path in models[name].items()}
           for name in ("kura_policy_models_by_shot", "kura_value_models_by_shot")},
    }
    if "transformer_continuous" in kinds:
        continuous_transformers = models["continuous_models_by_shot"]
        metadata.update(
            continuous_value_mode=continuous_value_mode,
            continuous_k_sample=continuous_k_sample,
            continuous_models_by_end_shot={
                str(end): {
                    str(shot): str(path)
                    for (e, shot), path in continuous_transformers.items() if e == end
                }
                for end in sorted({e for e, _ in continuous_transformers})
            },
        )
    labels = [
        "kura" if kind == "kura" else f"{kind}-{method.strip().lower()}"
        for kind, method in zip(kinds, (player_a_search_method, player_b_search_method))
    ]
    if resume_dir is None:
        stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
        output_dir = (
            Path(save_path).resolve() / "mini_match_dcl2_parallel" / (run_name or "manual")
            / f"{labels[0]}_vs_{labels[1]}"
            / f"end{target_end}-shot{target_shot}_to_end{final_end}"
            / f"{stamp}_workers{actual_workers}"
        )
        output_dir.mkdir(parents=True, exist_ok=False)
        records = []
    else:
        output_dir = Path(resume_dir).resolve()
        records = parallel._load_resume_records(output_dir, jobs, metadata, config)
        _restore_missing_dcl2(records, jobs, output_dir, log_path, width, final_end)
    (output_dir / "dcl2").mkdir(exist_ok=True)
    config["output_dir"] = str(output_dir)
    completed = {record["position"]["position_index"] for record in records}
    pending = [job for job in jobs if job["position_index"] not in completed]
    print(f"保存済み {len(records)}/{len(jobs)}局面、残り {len(pending)}局面", flush=True)
    print(f"保存先: {output_dir}", flush=True)
    print(f"dcl2 保存先: {output_dir / 'dcl2'}", flush=True)
    if pending:
        actual_workers = min(num_workers, len(pending))
        metadata["num_workers"] = actual_workers
        print(f"残りを {actual_workers}プロセスで実行します。X=1 固定。", flush=True)
        with ProcessPoolExecutor(
            max_workers=actual_workers, mp_context=mp.get_context("spawn"),
            initializer=parallel._init_worker, initargs=(config, models, metadata),
        ) as executor:
            futures = [executor.submit(_evaluate_position, job) for job in pending]
            try:
                for future in as_completed(futures):
                    record, search_log = future.result()
                    index = record["position"]["position_index"]
                    _write_json(output_dir / f"{index:0{width}d}.json", record)
                    _atomic_write(output_dir / f"{index:0{width}d}.log", search_log)
                    records.append(record)
                    print(
                        f"完了 {len(records)}/{len(jobs)}: position={index}, "
                        f"worker={record['execution']['worker_pid']}, "
                        f"{record['execution']['position_seconds']:.1f}秒、dcl2 2試合保存済み",
                        flush=True,
                    )
            except BaseException:
                for future in futures:
                    future.cancel()
                print(f"実行を中断しました。完了した試合の dcl2 は保存済みです: {output_dir}", flush=True)
                raise
    records.sort(key=lambda record: record["position"]["position_index"])
    print(f"対戦・dcl2 保存の経過時間: {time.perf_counter() - started:.1f}秒", flush=True)
    mm.print_report_from_records(output_dir, records)
    return output_dir


if __name__ == "__main__":
    mp.freeze_support()
    # 必要な設定をここで変更する。
    result_dir = main(
        log_path=NEWSL_DIR / "LearnLog" / "all",
        save_path=_repo_dir / "experiment" / "data",
        player_a_kind="Transformer_continuous",
        player_b_kind="Transformer",
        player_a_search_method="shot",
        player_b_search_method="shot",
        run_name="jiritsu-vs-silicon-wintable-fixed",
        continuous_value_mode="win",
        continuous_k_sample=mm.DEFAULT_CONTINUOUS_K_SAMPLE,
        continuous_k_g=2,
        target_end=9,
        target_shot=15,
        final_end=9,
        data_size=1000,
        num_workers=4,
        use_gpu=True,
        max_simulations=1022,
        search_time_limit=None,
        shuffle_seed=12345,
        simulation_seed=12345,
        torch_threads_per_worker=1,
        # resume_dir=NEWSL_DIR \
        # / "experiment" \
        # / "data" \
        # / "mini_match_dcl2_parallel" \
        # / "jiritsu-vs-silicon-wintable-fixed" \
        # / "transformer-shot_vs_cnn-shot" \
        # / "end0-shot0_to_end9" \
        # / "20261111_050727_324625_workers4",
    )
    print(f"評価完了。保存先: {result_dir}", flush=True)
