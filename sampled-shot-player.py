import click
from pathlib import Path

from dc3client import SocketClient
from dc3client.models import StoneRotation
from transformer.utility import load_transformer_network as load_discrete_network
from transformer_continuous.utility import load_transformer_network
from common.translate_state import convert_scores_to_dict, convert_stones_to_list, \
    scores_to_scorediff_for_team0, convert_team_stoi

from sampled_shot.search import set_root_state, shot_search





def _model_path(model_name: str) -> Path:
    return Path(__file__).resolve().parents[0] / "model" / model_name


def _load_transformer_networks_by_position(
    model_dir: Path,
    transformer_target_end: tuple[int, ...],
    transformer_target_shot: tuple[int, ...],
    use_gpu: bool,
    k_g: int,
    value_mode: str,
):
    networks = {}
    for end in sorted(set(min(int(end), 9) for end in transformer_target_end)):
        for shot in sorted(set(int(shot) for shot in transformer_target_shot)):
            model_path = model_dir / f"shot-end{end}-shot{shot}.bin"
            if not model_path.exists():
                raise FileNotFoundError(f"transformer model for end {end} shot {shot} not found: {model_path}")
            networks[end, shot] = load_transformer_network(
                model_path, use_gpu=use_gpu, k_g=k_g, value_mode=value_mode,
            )
    return networks


@click.command()
@click.option('--transformer_target_end', type=int, multiple=True, default=tuple(range(10)))
@click.option('--transformer_target_shot', type=int, multiple=True, default=tuple(range(16)))
@click.option('--model-dir', type=click.Path(path_type=Path), default=None, help='Continuous model directory')
@click.option('--value-mode', type=click.Choice(['score', 'win']), default='score')
@click.option('--k-g', type=int, default=2)
@click.option('--k-sample', type=int, default=256)
@click.option('--host', type=str, default="localhost", help='Host name (default: localhost)')
@click.option('--port', type=int, default=10000, help='Port number (default: 10000)')
@click.option('--sl_model', type=str, default="transformer-supervised-model-AdamW.bin", help='教師あり学習モデル名 (default: transformer-supervised-model-AdamW.bin)')
@click.option('--use_gpu', type=bool, default=True, help='use_gpu (default: True)')
@click.option('--name', type=str, default="SHOT_NewSL", help='AIname (default: SHOT_NewSL)')
@click.option('--debug', type=bool, default=False, help='debug (default: False)')

def main(**kwargs):
    host = kwargs['host']
    port = kwargs['port']
    sl_model_path = _model_path(kwargs['sl_model'])
    use_gpu = kwargs['use_gpu']
    value_mode = kwargs['value_mode']
    model_dir = kwargs['model_dir'] or Path(__file__).resolve().parent / 'continuous' / value_mode / 'model'
    cli_name = kwargs['name']
    debug = kwargs['debug']

    cli = SocketClient(host=host, port=port, client_name=cli_name, auto_start=True, rate_limit=0.5)
    remove_trajectory = True

    my_team = cli.get_my_team()
    cli.logger.info(f"my_team :{my_team}")

    dc = cli.get_dc()
    dc_message = cli.convert_dc(dc)
    is_ready = cli.get_is_ready()

    sl_model = load_discrete_network(
        sl_model_path,
        use_gpu=use_gpu,
    )

    transformer_target_end = kwargs['transformer_target_end']
    transformer_target_shot = kwargs['transformer_target_shot']
    networks = _load_transformer_networks_by_position(
        model_dir, transformer_target_end, transformer_target_shot,
        use_gpu, kwargs['k_g'], value_mode,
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
                transformer_network=networks, use_transformer=True,
                transformer_target_end=transformer_target_end,
                transformer_target_shot=transformer_target_shot,
                value_mode=value_mode, k_sample=kwargs["k_sample"],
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
