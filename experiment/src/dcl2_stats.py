#!/usr/bin/env python3
"""指定ディレクトリ以下の全 .dcl2 を読み、登場する全AIのエンド成績を集計する。

実行例:
    python dcl2_stats.py
    python dcl2_stats.py --dir "..\\test\\log"

未指定時の対象は、スクリプトの場所ではなく実行時のカレントディレクトリ。
すべてのサブディレクトリも検索し、見つかった .dcl2 をまとめて集計する。
AI名は new_game.name の文字列をそのまま使用し、各試合の team0/team1 に対応させる。
通常・延長の完了エンドを対象とし、未完了エンドは除外する。

CSV列: ai,end,score_diff,metric,count,denominator,rate_percent
    end: all (全体)、0～9 (通常エンド番号)、extra (全延長エンドの合算)。
    score_diff: エンド開始時の対象AI累計得点－相手AI累計得点。空欄は得点差を分けない既存集計。
    metric:
        steal_rate:          先攻得点エンド数 / 先攻完了エンド数
        blank_end_rate:      後攻で両チーム0点のエンド数 / 後攻完了エンド数
        two_plus_rate:       2点以上獲得エンド数 / 完了エンド数
        two_plus_first_rate: 先攻2点以上獲得エンド数 / 先攻完了エンド数
        two_plus_last_rate:  後攻2点以上獲得エンド数 / 後攻完了エンド数
    全体は5指標、エンド別は最初の3指標。分母0の率は空欄。
    エンド番号×得点差別の集計は5指標すべてを出力する。

CSV・表PNG・棒グラフPNG・HTMLをNewSL/experiment/data/dcl2_stats/<集計対象ディレクトリ名>/以下に保存する。
集計対象ディレクトリ名は、入力ディレクトリのNewSL/以下の相対パスの区切りを_に置換する。
ファイル名はstats.csv・stats.png・graphs.png・stats.htmlとする。
得点差別PNGは、対象の完了エンドがある区分ごとにscore_diff_end0_stats.png・
score_diff_end0_graphs.png等を追加する。延長はend0の代わりにextraとする。
HTMLにもエンド番号ごとの得点差別の表・グラフを追加する。
例: 入力NewSL/test/log/ → NewSL/experiment/data/dcl2_stats/test_log/stats.csv
同名の保存先が存在する場合は、.dcl2の読み込み・集計を始める前にエラーで終了する。
PNGはMatplotlibで描画する。HTMLには表と棒グラフを掲載し、保存後にHTMLだけを開く。
指標別の表を5段、縦に並べる。各段はAI名を行、対象エンドを列に揃える。
段の順序はスティール率、ブランクエンド率、2点以上獲得率（全体・先攻・後攻）。
同じ5指標の棒グラフも縦5段で作成する。対象エンドごとにAI別の棒を並べる。
棒グラフPNGは400dpi、HTMLのグラフは埋め込みSVGとして出力する。
分母0は棒を描画しない。0%は基線上の短線で表示する。
表の率は小数点以下2桁の百分率、分母0は空欄。エラーは標準エラーへ出力する。
不正・情報不足のファイルは全体を除外し、他のファイルの処理を継続する。
ファイル除外や入出力エラーがあった場合の終了コードは1、正常終了は0。
コマンドライン引数の処理には、他のコードと同じClickを使用する。
"""

import base64
import csv
import html
import io
import json
import re
import sys
import webbrowser
from dataclasses import dataclass
from pathlib import Path

import click


NEWSL_DIR = Path(__file__).resolve().parents[2]
TEAMS = ("team0", "team1")
END_BUCKETS = tuple(str(number) for number in range(10)) + ("extra",)
METRICS = ("steal_rate", "blank_end_rate", "two_plus_rate",
           "two_plus_first_rate", "two_plus_last_rate")
DISPLAY_TITLES = ("スティール率", "ブランクエンド率", "2点以上獲得率（全体）",
                  "2点以上獲得率（先攻）", "2点以上獲得率（後攻）")
FINISH_REASONS = ("score", "draw", "concede", "time_limit")


class Dcl2Error(ValueError):
    """ファイル全体を集計から除外すべき入力エラー。"""


@dataclass(frozen=True)
class Snapshot:
    end: int
    shot: int
    hammer: object
    scores: tuple
    extra_score: object
    has_extra_score: bool
    finish_reason: object


@dataclass(frozen=True)
class CompletedEnd:
    number: int
    hammer: str
    scores: tuple
    extra: bool


@dataclass
class Counts:
    ends: int = 0
    first_ends: int = 0
    last_ends: int = 0
    steals: int = 0
    blanks: int = 0
    two_plus: int = 0
    two_plus_first: int = 0
    two_plus_last: int = 0

    def add(self, own_score, other_score, has_hammer):
        self.ends += 1
        self.two_plus += int(own_score >= 2)
        if has_hammer:
            self.last_ends += 1
            self.blanks += int(own_score == 0 and other_score == 0)
            self.two_plus_last += int(own_score >= 2)
        else:
            self.first_ends += 1
            self.steals += int(own_score > 0)
            self.two_plus_first += int(own_score >= 2)

    def measurements(self):
        return (
            (self.steals, self.first_ends),
            (self.blanks, self.last_ends),
            (self.two_plus, self.ends),
            (self.two_plus_first, self.first_ends),
            (self.two_plus_last, self.last_ends),
        )


def _object(value, label):
    if not isinstance(value, dict):
        raise Dcl2Error("{} はオブジェクトである必要があります".format(label))
    return value


def _required(value, key, label):
    if key not in value:
        raise Dcl2Error("{}.{} がありません".format(label, key))
    return value[key]


def _nonnegative_int(value, label):
    if type(value) is not int or value < 0:
        raise Dcl2Error("{} は0以上の整数である必要があります".format(label))
    return value


def _score_pair(score0, score1, label):
    if score0 is None and score1 is None:
        return None
    if score0 is None or score1 is None:
        raise Dcl2Error("{} の片方のチームだけ得点が確定しています".format(label))
    _nonnegative_int(score0, label + ".team0")
    _nonnegative_int(score1, label + ".team1")
    if score0 > 0 and score1 > 0:
        raise Dcl2Error("{} で両チームが得点しています".format(label))
    return (score0, score1)


def _snapshot(log):
    state = _object(_required(log, "state", "update"), "state")
    end = _nonnegative_int(_required(state, "end", "state"), "state.end")
    shot = _nonnegative_int(_required(state, "shot", "state"), "state.shot")
    if shot > 15:
        raise Dcl2Error("state.shot が0～15の範囲外です")
    hammer = _required(state, "hammer", "state")
    if hammer is not None and hammer not in TEAMS:
        raise Dcl2Error("state.hammer が team0/team1/null ではありません")

    result = _required(state, "game_result", "state")
    reason = None
    if result is not None:
        result = _object(result, "state.game_result")
        reason = _required(result, "reason", "state.game_result")
        if reason not in FINISH_REASONS:
            raise Dcl2Error("state.game_result.reason を解釈できません: {!r}".format(reason))
    elif hammer is None:
        raise Dcl2Error("進行中のエンドの後攻権がありません")

    scores = _object(_required(state, "scores", "state"), "state.scores")
    arrays = [_required(scores, team, "state.scores") for team in TEAMS]
    if any(not isinstance(array, list) for array in arrays):
        raise Dcl2Error("state.scores.team0/team1 は配列である必要があります")
    if not arrays[0] or len(arrays[0]) != len(arrays[1]):
        raise Dcl2Error("通常エンドの得点配列が空、または長さが一致しません")
    pairs = tuple(_score_pair(a, b, "scores[{}]".format(number))
                  for number, (a, b) in enumerate(zip(*arrays)))
    for number, pair in enumerate(pairs):
        if pair is not None and number >= end:
            raise Dcl2Error("未完了の通常エンド{}に確定得点があります".format(number))

    has_extra = "extra_end_score" in state
    extra = None
    if has_extra:
        value = _object(state["extra_end_score"], "state.extra_end_score")
        extra = _score_pair(*[_required(value, team, "state.extra_end_score")
                              for team in TEAMS], label="extra_end_score")
        if extra is not None and end <= len(pairs):
            raise Dcl2Error("延長エンド完了前に延長の確定得点があります")
    return Snapshot(end, shot, hammer, pairs, extra, has_extra, reason)


def _move_type(value, label):
    move = _object(value, label)
    kind = _required(move, "type", label)
    if kind not in ("shot", "concede"):
        raise Dcl2Error("{} の投球種別を解釈できません: {!r}".format(label, kind))
    return kind


def _actual_move_type(log, pending_move):
    last_move = log.get("last_move")
    if last_move is None:
        return pending_move
    last_move = _object(last_move, "update.last_move")
    actual = _required(last_move, "actual_move", "update.last_move")
    return _move_type(actual, "update.last_move.actual_move")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise Dcl2Error("JSON内のキーが重複しています: {!r}".format(key))
        result[key] = value
    return result


def _invalid_constant(value):
    raise Dcl2Error("JSONに無効な数値があります: {}".format(value))


def read_game(path):
    """全行の検証に成功してからAI名と完了エンドを返す。途中結果は公開しない。"""
    names = None
    previous = None
    normal_count = None
    hammers = {}
    regular_scores = {}
    extra_scores = {}
    interrupted = set()
    pending_move = None

    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line, object_pairs_hook=_unique_object,
                                    parse_constant=_invalid_constant)
                record = _object(record, "record")
                log = _object(_required(record, "log", "record"), "log")
                command = _required(log, "cmd", "log")
                if not isinstance(command, str) or not command:
                    raise Dcl2Error("log.cmd が空、または文字列ではありません")

                if command == "new_game":
                    value = _object(_required(log, "name", "new_game"), "new_game.name")
                    current_names = {team: _required(value, team, "new_game.name")
                                     for team in TEAMS}
                    if any(not isinstance(name, str) or not name
                           for name in current_names.values()):
                        raise Dcl2Error("AI名が空、または文字列ではありません")
                    if names is not None and names != current_names:
                        raise Dcl2Error("ファイル内でAI名とチームIDの対応が変化しています")
                    names = current_names
                    continue

                if command == "move":
                    pending_move = _move_type(_required(log, "move", "move"), "move.move")
                    continue
                if command != "update":
                    continue

                current = _snapshot(log)
                actual_move = _actual_move_type(log, pending_move)
                pending_move = None
                if normal_count is None:
                    normal_count = len(current.scores)
                    if current.end != 0:
                        raise Dcl2Error("最初のupdateより前のエンドの後攻権を確認できません")
                elif normal_count != len(current.scores):
                    raise Dcl2Error("通常エンドの得点配列の長さが途中で変化しています")

                if previous is not None:
                    if previous.finish_reason is not None and current != previous:
                        raise Dcl2Error("試合終了後に状態が変化しています")
                    if current.end < previous.end or current.end > previous.end + 1:
                        raise Dcl2Error("エンド番号の逆行、またはエンドの記録の欠落があります")
                    if current.end == previous.end and current.shot < previous.shot:
                        raise Dcl2Error("同じエンド内で投球番号が逆行しています")
                    if current.end == previous.end + 1:
                        number = previous.end
                        # DC3は最終投前のconcede/time_limitでもendを進めることがある。
                        # 投球によらず終了したそのエンドは、得点欄があっても未完了。
                        cancelled = (actual_move == "concede" or
                                     current.finish_reason in ("concede", "time_limit"))
                        if cancelled:
                            interrupted.add(number)
                        elif number >= normal_count:
                            if not current.has_extra_score:
                                raise Dcl2Error("延長エンドの確定得点情報がありません")
                            # DC3は延長のブランク時にはextra_end_scoreをnullのままにする。
                            # endが1つ進んだことを確認した場合に限り0対0と判定する。
                            extra_scores[number] = current.extra_score or (0, 0)

                if current.finish_reason is None:
                    old_hammer = hammers.get(current.end)
                    if old_hammer is not None and old_hammer != current.hammer:
                        raise Dcl2Error("同じエンド内で後攻権が変化しています")
                    hammers[current.end] = current.hammer

                for number, pair in enumerate(current.scores):
                    if number in regular_scores and regular_scores[number] != pair:
                        raise Dcl2Error("通常エンド{}の確定得点が変化しています".format(number))
                    if pair is not None:
                        regular_scores[number] = pair
                previous = current

            except (Dcl2Error, json.JSONDecodeError, RecursionError) as error:
                raise Dcl2Error("{}行目: {}".format(line_number, error)) from error

    if names is None:
        raise Dcl2Error("AI名を記録したnew_gameがありません")
    if previous is None:
        raise Dcl2Error("エンド情報を記録したupdateがありません")

    completed = []
    for number in range(previous.end):
        if number in interrupted:
            continue
        if number not in hammers:
            raise Dcl2Error("エンド{}の後攻権を確認できません".format(number))
        score_map = regular_scores if number < normal_count else extra_scores
        if number not in score_map:
            raise Dcl2Error("エンド{}の確定得点を確認できません".format(number))
        completed.append(CompletedEnd(number, hammers[number], score_map[number],
                                      number >= normal_count))
    return names, completed


def add_game(totals, names, completed, score_diff_totals=None):
    for name in names.values():
        totals.setdefault(name, {bucket: Counts() for bucket in ("all",) + END_BUCKETS})
        if score_diff_totals is not None:
            score_diff_totals.setdefault(name, {})
    cumulative = [0, 0]
    for end in completed:
        bucket = "extra" if end.extra else str(end.number)
        for index, team in enumerate(TEAMS):
            counts = totals[names[team]]
            counts.setdefault(bucket, Counts())
            for selected in (counts["all"], counts[bucket]):
                selected.add(end.scores[index], end.scores[1 - index], end.hammer == team)
            if score_diff_totals is not None:
                difference = cumulative[index] - cumulative[1 - index]
                by_difference = score_diff_totals[names[team]].setdefault(bucket, {})
                by_difference.setdefault(difference, Counts()).add(
                    end.scores[index], end.scores[1 - index], end.hammer == team)
        # 両AIの区分を決めてから今回の得点を加え、次のエンド開始時の累計にする。
        for index in range(2):
            cumulative[index] += end.scores[index]


def write_csv(totals, output, score_diff_totals=None):
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("ai", "end", "score_diff", "metric", "count", "denominator", "rate_percent"))
    for name in sorted(totals):
        counts = totals[name]
        numbered = sorted((key for key in counts if key not in ("all", "extra")), key=int)
        for bucket in ["all"] + numbered + ["extra"]:
            measurements = counts[bucket].measurements()
            metrics = METRICS if bucket == "all" else METRICS[:3]
            for metric, (numerator, denominator) in zip(metrics, measurements):
                rate = 100.0 * numerator / denominator if denominator else ""
                writer.writerow((name, bucket, "", metric, numerator, denominator, rate))
        if score_diff_totals is not None:
            for bucket in _score_diff_buckets(score_diff_totals):
                for difference, selected in sorted(score_diff_totals.get(name, {}).get(bucket, {}).items()):
                    for metric, (numerator, denominator) in zip(METRICS, selected.measurements()):
                        rate = 100.0 * numerator / denominator if denominator else ""
                        writer.writerow((name, bucket, difference, metric, numerator, denominator, rate))


def _score_diff_buckets(score_diff_totals):
    buckets = {bucket for counts in score_diff_totals.values()
               for bucket, differences in counts.items() if differences}
    return sorted(buckets - {"extra"}, key=int) + (["extra"] if "extra" in buckets else [])


def _end_label(bucket):
    return "延長エンド" if bucket == "extra" else "{}エンド目".format(bucket)


def _score_diff_view(totals, score_diff_totals, bucket):
    """既存の表・棒グラフと同じ描画処理へ、得点差を列として渡す。"""
    differences = sorted({difference for counts in score_diff_totals.values()
                          for difference in counts.get(bucket, {})})
    columns = [str(difference) for difference in differences]
    labels = {str(difference): "{:+d}".format(difference) if difference else "0"
              for difference in differences}
    view = {name: {str(difference): counts
                   for difference, counts in score_diff_totals.get(name, {}).get(bucket, {}).items()}
            for name in totals}
    return view, columns, labels


def _table_label(text):
    return text.replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")


def _rate_label(measurement):
    count, denominator = measurement
    return "{:.2f}%".format(100.0 * count / denominator) if denominator else ""


def _table_model(totals, columns=None, labels=None):
    """PNGとHTMLで共用する、指標別の5段の表のデータ。"""
    if columns is None:
        numbered = sorted(set(END_BUCKETS[:-1]) |
                          {bucket for counts in totals.values() for bucket in counts
                           if bucket not in ("all", "extra")}, key=int)
        columns = ["all"] + numbered + ["extra"]
    buckets = columns
    if labels is None:
        labels = {"all": "全エンド", "extra": "延長"}
    names = sorted(totals)
    column_count = 1 + len(buckets)
    panel_rows = 2 + max(1, len(names))
    titles = DISPLAY_TITLES
    cells = []
    for metric_index, title in enumerate(titles):
        start = metric_index * (panel_rows + 1)
        cells.append((start, 0, 1, column_count, title, "major"))
        cells.append((start + 1, 0, 1, 1, "AI名", "ai-header"))
        for index, bucket in enumerate(buckets, 1):
            cells.append((start + 1, index, 1, 1, labels.get(bucket, bucket), "end"))
        for offset, name in enumerate(names):
            row = start + 2 + offset
            cells.append((row, 0, 1, 1, _table_label(name), "ai"))
            for column, bucket in enumerate(buckets, 1):
                measurement = totals[name].get(bucket, Counts()).measurements()[metric_index]
                cells.append((row, column, 1, 1, _rate_label(measurement), "data"))
        if not names:
            cells.append((start + 2, 0, 1, column_count,
                          "集計対象のAIがありません。", "empty"))
    return names, column_count, len(titles) * panel_rows + len(titles) - 1, cells


def _matplotlib_font():
    from matplotlib.font_manager import FontProperties, fontManager
    for family in ("Yu Gothic", "Meiryo", "MS Gothic", "Noto Sans CJK JP", "IPAexGothic"):
        matches = [entry for entry in fontManager.ttflist if entry.name == family]
        match = next((entry for entry in matches if entry.weight == 400),
                     matches[0] if matches else None)
        if match is not None:
            return FontProperties(fname=match.fname)
    raise RuntimeError("描画に使用できる日本語フォントが見つかりません")


def render_png(totals, score_diff_totals=None, bucket=None):
    """Matplotlibで指標別の5段の表を描画する。"""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
        from matplotlib.figure import Figure
        from matplotlib.patches import Rectangle
        font = _matplotlib_font()
    except ImportError as error:
        raise RuntimeError("画像表の描画にはMatplotlibが必要です") from error

    if bucket is None:
        model = _table_model(totals)
        title = "カーリング AI エンド別成績"
        note = "率は小数点以下2桁の百分率。空欄は分母0。延長は全延長エンドの合算。"
    else:
        view, columns, labels = _score_diff_view(totals, score_diff_totals, bucket)
        model = _table_model(view, columns, labels)
        title = "カーリング AI 得点差別成績 — {}".format(_end_label(bucket))
        note = "得点差はエンド開始時の対象AI累計得点－相手AI累計得点。率は百分率。空欄は分母0。"
    names, column_count, row_count, cells = model
    row_height, top, dpi = 34, 64, 120
    font.set_size(9)
    measure = RendererAgg(1, 1, dpi)
    ai_width = max([220] + [measure.get_text_width_height_descent(
        _table_label(name), font, ismath=False)[0] + 24 for name in names])
    data_width = (max(80, (1212 - 32 - ai_width) / max(1, column_count - 1))
                  if bucket is not None else 80)
    widths = [ai_width] + [data_width] * (column_count - 1)
    xs = [16]
    for width in widths:
        xs.append(xs[-1] + width)
    image_width, image_height = xs[-1] + 16, top + row_count * row_height + 42
    figure = Figure(figsize=(image_width / dpi, image_height / dpi), dpi=dpi,
                    facecolor="white")
    canvas = FigureCanvasAgg(figure)
    axis = figure.add_axes([0, 0, 1, 1])
    axis.set_xlim(0, image_width)
    axis.set_ylim(image_height, 0)
    axis.set_axis_off()
    axis.text(16, 28, title, fontproperties=font,
              fontsize=14, color="#172B4D", va="center")
    panel_stride = 3 + max(1, len(names))
    for row, column, rowspan, colspan, text, kind in cells:
        x, y = xs[column], top + row * row_height
        width, height = xs[column + colspan] - x, rowspan * row_height
        if kind in ("major", "ai-header"):
            fill, color = "#233E60", "white"
        elif kind == "end":
            fill, color = "#E8EEF6", "#172B4D"
        else:
            fill = "#F8FAFC" if (row % panel_stride - 2) % 2 else "white"
            color = "#172B4D"
        axis.add_patch(Rectangle((x, y), width, height, facecolor=fill,
                                 edgecolor="#CFD8E3", linewidth=0.6))
        align = "left" if kind == "ai" else "right" if kind == "data" else "center"
        text_x = x + 10 if align == "left" else x + width - 9 if align == "right" else x + width / 2
        axis.text(text_x, y + height / 2, text, ha=align, va="center",
                  fontproperties=font, fontsize=10.5 if kind == "major" else 9,
                  color=color, parse_math=False)
    axis.text(16, image_height - 16, note,
              fontproperties=font, fontsize=8.5, color="#53657A", va="center")
    output = io.BytesIO()
    canvas.print_png(output)
    figure.clear()
    figure.set_canvas(None)
    return output.getvalue()


def _graph_model(totals, buckets=None):
    names = sorted(totals)
    if buckets is None:
        numbered = sorted(set(END_BUCKETS[:-1]) |
                          {bucket for counts in totals.values() for bucket in counts
                           if bucket not in ("all", "extra")}, key=int)
        buckets = ["all"] + numbered + ["extra"]
    series = []
    for metric_index in range(len(METRICS)):
        per_ai = []
        for name in names:
            values = []
            for bucket in buckets:
                count, denominator = totals[name].get(bucket, Counts()).measurements()[metric_index]
                values.append(100.0 * count / denominator if denominator else None)
            per_ai.append(values)
        series.append(per_ai)
    return names, buckets, series


def _graph_figure(totals, score_diff_totals=None, bucket=None):
    """PNGとSVGで共用する図。レイアウトは120dpi相当の座標で計算する。"""
    try:
        from matplotlib import colormaps
        from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
        from matplotlib.figure import Figure
        from matplotlib.patches import Patch
        font = _matplotlib_font()
    except ImportError as error:
        raise RuntimeError("棒グラフの描画にはMatplotlibが必要です") from error

    if bucket is None:
        names, buckets, series = _graph_model(totals)
        title = "カーリング AI エンド別指標 — AI比較"
        labels = {"all": "全エンド", "extra": "延長"}
        xlabel = "対象エンド"
        note = "各エンドの棒はAI別。0%は基線上の短線、分母0は描画なし。延長は全延長エンドの合算。"
    else:
        view, columns, labels = _score_diff_view(totals, score_diff_totals, bucket)
        names, buckets, series = _graph_model(view, columns)
        title = "カーリング AI 得点差別指標 — {}".format(_end_label(bucket))
        xlabel = "エンド開始時の得点差"
        note = "得点差は対象AI累計得点－相手AI累計得点。0%は基線上の短線、分母0は描画なし。"
    font.set_size(11)
    dpi = 120
    measure = RendererAgg(1, 1, dpi)
    label_width = max([0] + [measure.get_text_width_height_descent(
        _table_label(name), font, ismath=False)[0] for name in names])
    legend_columns = max(1, min(5, len(names)))
    legend_rows = (len(names) + legend_columns - 1) // legend_columns
    image_width = max(1212, legend_columns * (label_width + 70) + 50)
    if bucket is not None:
        image_width = max(image_width, 100 + len(buckets) * 72)
    header_height = 86 + max(1, legend_rows) * 28
    image_height = header_height + 1250 + 84
    figure = Figure(figsize=(image_width / dpi, image_height / dpi), dpi=dpi,
                    facecolor="white")
    canvas = FigureCanvasAgg(figure)
    figure.text(0.5, 1 - 26 / image_height, title,
                ha="center", va="center", fontproperties=font, fontsize=16, color="#172B4D")
    colors = [colormaps['tab10'](index % 10) for index in range(len(names))]
    hatches = [('', '//', '\\\\', 'xx', '..')[(index // 10) % 5] for index in range(len(names))]
    handles = [Patch(facecolor=colors[index], hatch=hatches[index], label=_table_label(name))
               for index, name in enumerate(names)]
    if handles:
        legend = figure.legend(handles=handles, loc="upper center", ncol=legend_columns,
                               bbox_to_anchor=(0.5, 1 - 53 / image_height), frameon=False,
                               prop=font, borderaxespad=0)
        for text in legend.get_texts():
            text.set_parse_math(False)
    grid = figure.add_gridspec(5, 1, left=0.075, right=0.985,
                              top=1 - header_height / image_height,
                              bottom=84 / image_height, hspace=0.58)
    group_width = 0.8
    bar_width = group_width / max(1, len(names))
    xlabels = [labels.get(column, column) for column in buckets]
    for metric_index, title in enumerate(DISPLAY_TITLES):
        axis = figure.add_subplot(grid[metric_index, 0])
        axis.set_title(title, fontproperties=font, fontsize=12, color="#172B4D", pad=10)
        for ai_index, name in enumerate(names):
            values = series[metric_index][ai_index]
            positions = [index - group_width / 2 + bar_width * (ai_index + 0.5)
                         for index, value in enumerate(values) if value is not None]
            heights = [value for value in values if value is not None]
            axis.bar(positions, heights, width=bar_width * 0.92, color=colors[ai_index],
                     hatch=hatches[ai_index], label=_table_label(name), zorder=3)
            zero_positions = [position for position, value in zip(positions, heights) if value == 0]
            axis.scatter(zero_positions, [0] * len(zero_positions), marker='_',
                         s=max(3, min(12, bar_width * 20)) ** 2,
                         color=colors[ai_index], linewidths=1.2, zorder=4, clip_on=False)
        axis.set_xlim(-0.6, len(buckets) - 0.4)
        axis.set_ylim(0, 100)
        axis.set_xticks(range(len(buckets)), xlabels, fontproperties=font)
        axis.set_yticks((0, 25, 50, 75, 100), ("0%", "25%", "50%", "75%", "100%"),
                       fontproperties=font)
        axis.set_xlabel(xlabel, fontproperties=font, fontsize=11, labelpad=4)
        axis.set_ylabel("率（%）", fontproperties=font, fontsize=11)
        axis.tick_params(axis='both', labelsize=11, color="#9EADBF")
        axis.set_axisbelow(True)
        axis.grid(axis='y', color="#D9E1EA", linewidth=0.7)
        for side in ('top', 'right'):
            axis.spines[side].set_visible(False)
        for side in ('bottom', 'left'):
            axis.spines[side].set_color("#9EADBF")
            axis.spines[side].set_linewidth(0.7)
        if not names:
            axis.text(0.5, 0.5, "集計対象のAIがありません。", transform=axis.transAxes,
                      ha='center', va='center', fontproperties=font, color="#53657A")
    figure.text(0.5, 15 / image_height, note,
                ha='center', va='center', fontproperties=font, fontsize=9.5, color="#53657A")
    return figure


def _render_graph_formats(totals, formats, score_diff_totals=None, bucket=None):
    figure = _graph_figure(totals, score_diff_totals, bucket)
    from matplotlib import rc_context
    results = {}
    try:
        for image_format in formats:
            output = io.BytesIO()
            if image_format == 'png':
                figure.savefig(output, format='png', dpi=400, facecolor='white')
            elif image_format == 'svg':
                # 文字もパスにして、閲覧環境のフォントに依存せず拡大できるようにする。
                with rc_context({'svg.fonttype': 'path', 'svg.hashsalt': 'dcl2-stats'}):
                    figure.savefig(output, format='svg', metadata={'Date': None})
            else:
                raise ValueError('未対応の画像形式です: {}'.format(image_format))
            results[image_format] = output.getvalue()
        return results
    finally:
        figure.clear()
        figure.set_canvas(None)


def render_graphs(totals):
    """400dpiの棒グラフPNG。"""
    return _render_graph_formats(totals, ('png',))['png']


def render_graph_svg(totals):
    """拡大可能な棒グラフSVG。ファイルには保存せずHTMLに埋め込む。"""
    return _render_graph_formats(totals, ('svg',))['svg']


_HTML_STYLE = """
:root { color-scheme: light dark; --paper:#fff; --ink:#172b4d; --line:#cfd8e3;
  --major:#233e60; --major-ink:#fff; --end:#e8eef6; --role:#f1f5f9; --alternate:#f8fafc; }
* { box-sizing:border-box; }
body { margin:0; padding:24px; background:var(--paper); color:var(--ink);
  font-family:"Yu Gothic",Meiryo,sans-serif; font-size:14px; }
h1 { margin:0 0 12px; font-size:22px; }
.note { margin:0 0 18px; }
.metric-section { margin:0 0 24px; }
.graphs { margin-top:24px; }
.graphs h2 { font-size:18px; margin:0 0 12px; }
.graphs img { display:block; width:100%; height:auto; }
.table-scroll { width:100%; max-height:calc(100vh - 130px); overflow:auto;
  border:1px solid var(--line); }
table { border-collapse:separate; border-spacing:0; font-variant-numeric:tabular-nums;
  table-layout:fixed; width:100%; min-width:var(--table-min-width); }
col.ai-column { width:220px; }
th, td { min-width:80px; height:44px; padding:0 12px; white-space:nowrap;
  border-right:1px solid var(--line); border-bottom:1px solid var(--line); }
thead th { position:sticky; text-align:center; font-weight:600; z-index:3; }
thead tr:nth-child(1) th { top:0; }
thead tr:nth-child(2) th { top:44px; }
.major, .ai-header { background:var(--major); color:var(--major-ink); }
.end { background:var(--end); }
.ai-header { left:0; min-width:220px; z-index:6; }
tbody td { text-align:right; background:var(--paper); }
tbody .ai { position:sticky; left:0; z-index:2; min-width:220px; text-align:left;
  font-weight:500; background:var(--paper); white-space:normal; overflow-wrap:anywhere; }
tbody tr:nth-child(even) td, tbody tr:nth-child(even) .ai { background:var(--alternate); }
.empty { text-align:left; }
@media (prefers-color-scheme:dark) {
  :root { --paper:#111923; --ink:#e1e9f4; --line:#37475a; --major:#233e60;
    --end:#24354b; --role:#1c2c40; --alternate:#172330; }
}
@media (max-width:600px) { body { padding:12px; } .table-scroll { max-height:calc(100vh - 160px); } }
"""


def _html_tables(model):
    names, column_count, row_count, cells = model
    lines = []
    panel_rows = 2 + max(1, len(names))
    for start, _, _, _, title, kind in (cell for cell in cells if cell[5] == 'major'):
        lines.extend(['<section class="metric-section" aria-label="{}">'.format(html.escape(title)),
                      '<div class="table-scroll" role="region" aria-label="{}">'.format(html.escape(title)),
                      '<table aria-label="{}" style="--table-min-width:{}px">'.format(
                          html.escape(title), 220 + (column_count - 1) * 88),
                      '<colgroup><col class="ai-column"><col span="{}"></colgroup><thead>'.format(
                          column_count - 1)])
        for row in range(start, start + panel_rows):
            if row == start + 2:
                lines.append('</thead><tbody>')
            lines.append('<tr>')
            for _, column, rowspan, colspan, text, kind in sorted(
                    (cell for cell in cells if cell[0] == row), key=lambda cell: cell[1]):
                tag = 'th' if row < start + 2 or kind == 'ai' else 'td'
                attributes = ['class="{}"'.format(kind)]
                if tag == 'th':
                    scope = 'row' if kind == 'ai' else 'colgroup' if colspan > 1 else 'col'
                    attributes.append('scope="{}"'.format(scope))
                if colspan > 1:
                    attributes.append('colspan="{}"'.format(colspan))
                lines.append('<{tag} {attributes}>{text}</{tag}>'.format(
                    tag=tag, attributes=' '.join(attributes), text=html.escape(text)))
            lines.append('</tr>')
        lines.append('</tbody></table></div></section>')
    return lines


def _svg_html(svg, description):
    encoded = base64.b64encode(svg).decode('ascii')
    return '<img src="data:image/svg+xml;base64,{}" alt="{}">'.format(
        encoded, html.escape(description, quote=True))


def render_html(totals, graph_svg=None, score_diff_totals=None, score_diff_svgs=None):
    """既存集計とエンド番号×得点差別の表・棒グラフを掲載するHTML。"""
    lines = ['<!doctype html>', '<html lang="ja"><head><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width,initial-scale=1">',
             '<title>カーリング AI エンド別成績</title><style>', _HTML_STYLE, '</style></head><body>',
             '<h1>カーリング AI エンド別成績</h1>',
             '<p class="note">率は小数点以下2桁の百分率。空欄は分母0。延長は全延長エンドの合算。</p>']
    lines.extend(_html_tables(_table_model(totals)))
    if graph_svg is None:
        graph_svg = render_graph_svg(totals)
    lines.extend(['<section class="graphs" aria-label="AI別棒グラフ">',
                  '<h2>AI別棒グラフ</h2>',
                  _svg_html(graph_svg, '5指標のAI別比較。横軸は対象エンド、縦軸は率。'),
                  '</section>'])
    buckets = _score_diff_buckets(score_diff_totals or {})
    if buckets:
        lines.extend(['<section aria-label="エンド番号別・得点差別集計">',
                      '<h2>エンド番号別・得点差別集計</h2>',
                      '<p class="note">得点差はエンド開始時の「対象AIの累計得点－相手AIの累計得点」。'
                      '正はリード、負はビハインド、0は同点。空欄は分母0。延長は全延長エンドの合算。</p>'])
        for bucket in buckets:
            label = _end_label(bucket)
            lines.extend(['<section class="score-diff-end" aria-label="{}の得点差別集計">'.format(label),
                          '<h3>{}</h3>'.format(label)])
            view, columns, labels = _score_diff_view(totals, score_diff_totals, bucket)
            lines.extend(_html_tables(_table_model(view, columns, labels)))
            svg = (score_diff_svgs or {}).get(bucket)
            if svg is None:
                svg = _render_graph_formats(totals, ('svg',), score_diff_totals, bucket)['svg']
            lines.extend(['<div class="graphs">', '<h4>{}の得点差別棒グラフ</h4>'.format(label),
                          _svg_html(svg, '{}の5指標。横軸はエンド開始時の得点差、縦軸は率。AI別の棒。'.format(label)),
                          '</div></section>'])
        lines.append('</section>')
    lines.append('</body></html>')
    return '\n'.join(lines)


def _score_diff_output_key(bucket, kind):
    label = 'extra' if bucket == 'extra' else 'end' + bucket
    return 'score_diff_{}_{}'.format(label, kind)


def _report_paths(csv_path, score_diff_buckets=()):
    paths = {extension: csv_path.with_suffix('.' + extension) for extension in ('csv', 'png', 'html')}
    paths['graphs'] = csv_path.with_name('graphs.png')
    for bucket in score_diff_buckets:
        for kind in ('stats', 'graphs'):
            key = _score_diff_output_key(bucket, kind)
            paths[key] = csv_path.with_name(key + '.png')
    return paths


def _existing_score_diff_paths(csv_path):
    """区分の判明前でも、得点差別PNGとの衝突をログ読み込み前に検出する。"""
    flags = re.IGNORECASE if sys.platform == 'win32' else 0
    pattern = r'score_diff_(?:end[0-9]+|extra)_(?:stats|graphs)\.png'
    return sorted(path for path in csv_path.parent.glob('score_diff_*.png')
                  if re.fullmatch(pattern, path.name, flags) and
                  (path.exists() or path.is_symlink()))


def save_reports(totals, paths, score_diff_totals=None):
    """全形式をメモリ内で作成し、上書きせず保存する。"""
    csv_output = io.StringIO()
    write_csv(totals, csv_output, score_diff_totals)
    graph_formats = _render_graph_formats(totals, ('png', 'svg'))
    contents = {'csv': csv_output.getvalue().encode('utf-8'),
                'png': render_png(totals),
                'graphs': graph_formats['png']}
    score_diff_svgs = {}
    for bucket in _score_diff_buckets(score_diff_totals or {}):
        formats = _render_graph_formats(totals, ('png', 'svg'), score_diff_totals, bucket)
        contents[_score_diff_output_key(bucket, 'stats')] = render_png(totals, score_diff_totals, bucket)
        contents[_score_diff_output_key(bucket, 'graphs')] = formats['png']
        score_diff_svgs[bucket] = formats['svg']
    contents['html'] = render_html(totals, graph_formats['svg'], score_diff_totals,
                                   score_diff_svgs).encode('utf-8')
    handles = []
    try:
        paths['csv'].parent.mkdir(parents=True, exist_ok=True)
        for extension, path in paths.items():
            handles.append((path, path.open('xb'), contents[extension]))
        for path, output, content in handles:
            output.write(content)
        for path, output, content in handles:
            output.close()
    except OSError:
        for path, output, content in handles:
            output.close()
            path.unlink()
        raise


def _open_reports(paths):
    path = paths['html'].resolve()
    try:
        if not webbrowser.open(path.as_uri()):
            raise OSError('表示するアプリケーションを起動できません')
    except OSError as error:
        print('[ERROR] {} を開けません: {}'.format(path, error), file=sys.stderr)
        return False
    return True


def _csv_path(directory):
    relative = directory.relative_to(NEWSL_DIR)
    if not relative.parts:
        raise ValueError("保存名に使うNewSL/以下の入力ディレクトリ名がありません")
    directory_name = "_".join(relative.parts)
    return NEWSL_DIR / "experiment" / "data" / "dcl2_stats" / directory_name / "stats.csv"


@click.command(help=__doc__, context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--dir", "directory", type=str, default=lambda: str(Path.cwd()),
              help="対象ディレクトリ（サブディレクトリも含む。未指定時: 実行時のカレントディレクトリ）")
def main(directory):
    try:
        directory = Path(directory).resolve()
        output_path = _csv_path(directory)
        report_paths = _report_paths(output_path)
        for extension, path in report_paths.items():
            if path.exists() or path.is_symlink():
                raise FileExistsError("保存先{}が既に存在します: {}".format(extension.upper(), path))
        existing_score_diff = _existing_score_diff_paths(output_path)
        if existing_score_diff:
            raise FileExistsError("保存先PNGが既に存在します: {}".format(existing_score_diff[0]))
        if not directory.is_dir():
            raise OSError("対象がディレクトリではありません: {}".format(directory))
        paths = sorted(path for path in directory.rglob("*.dcl2") if path.is_file())
    except (OSError, ValueError) as error:
        print("[ERROR] {}".format(error), file=sys.stderr)
        raise click.exceptions.Exit(1) from error

    totals = {}
    score_diff_totals = {}
    errors = False
    for path in paths:
        try:
            names, completed = read_game(path)
        except (Dcl2Error, OSError, UnicodeError) as error:
            print("[ERROR] {}: {}（ファイル全体を集計から除外）".format(path, error),
                  file=sys.stderr)
            errors = True
            continue
        add_game(totals, names, completed, score_diff_totals)
    try:
        report_paths = _report_paths(output_path, _score_diff_buckets(score_diff_totals))
        save_reports(totals, report_paths, score_diff_totals)
    except (OSError, RuntimeError, ValueError) as error:
        print("[ERROR] 結果を保存できません: {}".format(error), file=sys.stderr)
        raise click.exceptions.Exit(1) from error
    for extension, path in report_paths.items():
        print('{}: {}'.format(extension.upper(), path))
    if not _open_reports(report_paths):
        errors = True
    if errors:
        raise click.exceptions.Exit(1)
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace", newline="")
    main()
