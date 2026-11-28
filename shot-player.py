import click
from pathlib import Path

from dc3client import SocketClient
from dc3client.models import StoneRotation
from transformer.utility import load_transformer_network
from common.translate_state import convert_scores_to_dict, convert_stones_to_list, \
    scores_to_scorediff_for_team0, convert_team_stoi

from shot.search import set_root_state, shot_search


DEFAULT_TRANSFORMER_MODELS_BY_SHOT = {
    7: "transformer-sl-9-07-model-06-18-adamw-epoch50-shot.bin",
    8: "transformer-sl-9-08-model-06-16-adamw-epoch50-shot.bin",
    9: "transformer-sl-9-09-model-06-14-adamw-epoch50-shot.bin",
    10: "transformer-sl-9-10-model-06-11-adamw-epoch50-shot.bin",
    11: "transformer-sl-9-11-model-06-09-adamw-epoch50-shot.bin",
    12: "transformer-sl-9-12-model-06-08-adamw-epoch50-shot.bin",
    13: "transformer-sl-9-13-model-06-06-adamw-epoch50-shot.bin",
    14: "transformer-sl-9-14-model-06-04-adamw-epoch50-shot.bin",
    15: "transformer-sl-9-15-model-06-02-adamw-epoch50-shot.bin",
}


def _model_path(model_name: str) -> Path:
    return Path(__file__).resolve().parents[0] / "model" / model_name


def _load_transformer_networks_by_shot(
    transformer_model: str | None,
    transformer_models_by_shot: dict[int, str],
    transformer_target_shot: tuple[int, ...],
    use_gpu: bool,
):
    networks_by_shot = {}
    for shot in sorted(set(int(shot) for shot in transformer_target_shot)):
        model_name = transformer_models_by_shot.get(shot, transformer_model)
        if model_name is None:
            raise ValueError(f"transformer model for shot {shot} is not configured")

        model_path = _model_path(model_name)
        if not model_path.exists():
            raise FileNotFoundError(f"transformer model for shot {shot} not found: {model_path}")
        networks_by_shot[shot] = load_transformer_network(model_path, use_gpu=use_gpu)
    return networks_by_shot


@click.command()
@click.option('--host', type=str, default="localhost", help='Host name (default: localhost)')
@click.option('--port', type=int, default=10000, help='Port number (default: 10000)')
@click.option('--sl_model', type=str, default="transformer-supervised-model-AdamW.bin", help='教師あり学習モデル名 (default: transformer-supervised-model-AdamW.bin)')
@click.option('--use_gpu', type=bool, default=True, help='use_gpu (default: True)')
@click.option('--name', type=str, default="SHOT_NewSL", help='AIname (default: SHOT_NewSL)')
@click.option('--debug', type=bool, default=False, help='debug (default: False)')
@click.option('--use_search_based_model', type=bool, default=False, help='探索統計学習モデルを使用するかどうか (default: False)')
@click.option('--transformer_target_end', type=int, multiple=True, default=(9, 10), help='transformer_target_end (default: 9, 10). Can specify multiple values.')
@click.option('--transformer_target_shot', type=int, multiple=True, default=(7, 8, 9, 10, 11, 12, 13, 14, 15,), help='transformer_target_shot (default: 7, 8, 9, 10, 11, 12, 13, 14, 15). Can specify multiple values.')

def main(**kwargs):
    host = kwargs['host']
    port = kwargs['port']
    sl_model_path = _model_path(kwargs['sl_model'])
    use_gpu = kwargs['use_gpu']
    cli_name = kwargs['name']
    debug = kwargs['debug']

    cli = SocketClient(host=host, port=port, client_name=cli_name, auto_start=True, rate_limit=0.5)
    remove_trajectory = True

    my_team = cli.get_my_team()
    cli.logger.info(f"my_team :{my_team}")

    dc = cli.get_dc()
    dc_message = cli.convert_dc(dc)
    is_ready = cli.get_is_ready()

    sl_model = load_transformer_network(
        sl_model_path,
        use_gpu=use_gpu,
    )

    is_ready_message = cli.convert_is_ready(is_ready)

    while True:
        cli.update()
        match_data = cli.get_match_data()

        if (winner := cli.get_winner()) is not None:
            if my_team == winner:
                cli.logger.info("WIN")
            else:
                cli.logger.info("LOSE")
            break

        next_team = cli.get_next_team()

        if my_team == next_team:
            stones = convert_stones_to_list(match_data.update_list[-1].state.stones)
            scores = convert_scores_to_dict(match_data.update_list[-1].state.scores)
            end = match_data.update_list[-1].state.end
            shot = match_data.update_list[-1].state.shot
            hammer = convert_team_stoi(match_data.update_list[-1].state.hammer)
            score_diff_for_team0 = scores_to_scorediff_for_team0(scores)

            root_state = set_root_state(
                network=sl_model,
                stones=stones,
                score_diff=score_diff_for_team0,
                end=end,
                shot_index=shot,
                hammer_team=hammer,
            )
            vx, vy, spin = shot_search(root_state, debug=debug)
            spin = StoneRotation.clockwise if spin == 0 else StoneRotation.counterclockwise

            cli.move(x=vx, y=vy, rotation=spin)
        else:
            continue

    move_info = cli.get_move_info()
    update_list, trajectory_list = cli.get_update_and_trajectory(remove_trajectory)


if __name__ == '__main__':
    main()
