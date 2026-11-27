import click
import logging
from pathlib import Path

from dc3client import SocketClient
from dc3client.models import StoneRotation
from nn.utility import get_torch_device
from transformer.network import TransformerNetwork
from transformer.utility import load_transformer_network
from common.translate_state import convert_scores_to_dict, convert_stones_to_list, \
    scores_to_scorediff_for_team0, convert_team_stoi

from shot.search import set_root_state, shot_search




PROJECT_ROOT = Path(__file__).resolve().parent

RCL_MODEL_DIR = (
    PROJECT_ROOT / "model" / "distribute" / "jiritsu-vs-silicon-wintable-fixed"
)


class RCLModelManager:
    """全160モデルを読み込み、選択したデバイスに常駐させる。"""

    def __init__(self, use_gpu: bool, logger: logging.Logger | None = None):
        self.model_dir = RCL_MODEL_DIR
        self.models_by_end: dict[int, dict[int, TransformerNetwork]] = {}
        self.logger = logger if logger is not None else logging.getLogger(__name__)

        model_paths = {
            (end, shot): self.model_dir / f"end_{end}" / f"shot-end{end}-shot{shot}.bin"
            for end in range(10)
            for shot in range(16)
        }
        missing_paths = [path for path in model_paths.values() if not path.is_file()]
        if missing_paths:
            raise FileNotFoundError(
                f"Missing RCL model files ({len(missing_paths)}/160):\n"
                + "\n".join(str(path) for path in missing_paths)
            )

        self.device = get_torch_device(use_gpu=use_gpu)
        self.logger.info("Loading 160 RCL models on %s from %s", self.device, self.model_dir)
        for end in range(10):
            networks_by_shot = {}
            for shot in range(16):
                model_path = model_paths[end, shot]
                try:
                    networks_by_shot[shot] = load_transformer_network(
                        model_path,
                        use_gpu=use_gpu,
                        action_type="default",
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"Failed to load RCL model (end={end}, shot={shot}): {model_path}"
                    ) from exc
            self.models_by_end[end] = networks_by_shot
            self.logger.info("Loaded RCL models for end=%d (%d/160)", end, (end + 1) * 16)
        self.logger.info("All 160 RCL models are resident on %s", self.device)


@click.command()
@click.option('--host', type=str, default="localhost", help='Host name (default: localhost)')
@click.option('--port', type=int, default=10000, help='Port number (default: 10000)')
@click.option('--use_gpu', type=bool, default=True, help='use_gpu (default: True)')
@click.option(
    '--name', type=str, default="RCL_NewSL",
    help='Client name (default: RCL_NewSL)',
)
@click.option('--debug', type=bool, default=False, help='debug (default: False)')
@click.option(
    '--initial_candidates',
    type=click.IntRange(1, 1600),
    default=1600,
    show_default=True,
    help='SHOTの初期候補数',
)

def main(**kwargs):
    # 機械学習のモデルなど、時間のかかる処理はここで行います。
    # 通信プロトコルの解説において、is_readyを受け取ってからreadyを返すまでに行うことを推奨しています。
    # しかしながら、そのタイミングでエラーが生じるとサーバー自体の動作が停止してしまうため、すべての準備が終わってから接続を行うことを推奨します。
    # dc3の推奨に従う場合、以下のようになります。
    # 1. auto_startをFalseにしてSocketClientを初期化する
    #   cli = SocketClient(auto_start=False)
    # 2. サーバーに接続する
    #   cli.connect(cli.server)
    # 3. dcを受け取る
    #   cli.dc_receive()
    # 4. dc_okを送信する
    #   cli.dc_ok()
    # 5. is_readyを受け取る
    #   cli.is_ready_recv()
    # 6. モデルを読み込むなどの準備を行う
    # 7. ready_okを送信する
    #   cli.ready_ok()
    # 8. サーバーからの開始指示を待つ
    #   cli.get_new_game()
    host = kwargs['host']
    port = kwargs['port']
    use_gpu = kwargs['use_gpu']
    cli_name = kwargs['name']
    debug = kwargs['debug']
    initial_candidates = kwargs['initial_candidates']

    # SocketClientには以下の引数を渡すことができます
    # host : デジタルカーリングを実行しているサーバーのIPアドレスを指定します。名前解決可能であればホスト名でも指定可能です。
    # port : デジタルカーリングを実行しているサーバーの指定されたポート番号を指定します。
    # client_name : クライアントの名前を指定します。デフォルトでは"AI0"となっています。
    # auto_start : サーバーに接続した際に自動で試合を開始するかどうかを指定します。デフォルトではTrueとなっています。
    # これは、dc3のコンバート機能のみを使用したいときにサーバーを起動する必要をなくすために用意されています。
    # rate_limit : 通信のレート制限を指定します。デフォルトでは2.0秒に1回となっています。早すぎるとサーバーから切断される可能性があります。
    model_manager = RCLModelManager(use_gpu=use_gpu)

    cli = SocketClient(
        host=host,
        port=port,
        client_name=cli_name,
        auto_start=True,
        rate_limit=0.5,
    )

    # ログを出力するディレクトリを指定します。デフォルトでは"logs/"となっています。
    #log_dir = pathlib.Path("logs")

    # データ保存時に、軌跡データを削除するかどうかを指定します。デフォルトではTrueとなっています。
    # 軌跡データを保存すると容量が膨大になるため、必要ない場合はTrueにしてください。
    remove_trajectory = True

    # 自分がteam0かteam1かを取得します
    my_team = cli.get_my_team()
    cli.logger.info(f"my_team :{my_team}")

    # dcやis_readyをdataclass形式で取得し、保存しやすいようにdict形式に変換します。
    dc = cli.get_dc()
    dc_message = cli.convert_dc(dc)
    is_ready = cli.get_is_ready()
        
    
        
    is_ready_message = cli.convert_is_ready(is_ready)

    # 試合を開始します
    while True:

        # updateを受け取ります
        cli.update()

        # 試合状況を取得します
        # 現在の情報は、match_data.update_listに順番に格納されています
        match_data = cli.get_match_data()
        #print("match_data :", match_data.update_list[-1].state.stones.team0)
        
        

        # winnerが存在するかどうかで、試合が終了しているかどうかを確認します
        if (winner := cli.get_winner()) is not None:
            # game end
            if my_team == winner:
                # 勝利
                cli.logger.info("WIN")
            else:
                # 敗北
                cli.logger.info("LOSE")
            # 試合が終了したらループを抜けます
            break

        # 次のチームが自分のチームかどうかを確認します
        next_team = cli.get_next_team()

        # 次のチームが自分のチームであれば、moveを送信します
        if my_team == next_team:
            # 実際の投球は、move関数を呼び出すことで行います
            # move関数の引数は、x, y, rotationの3つです
            # x, yはそれぞれ投球する石のx(横)方向成分、y(縦)方向成分を指定します
            # rotationは投球する石の回転方向を指定します
            # このとき、rotationにはStoneRotationクラスの値を指定します
            # StoneRotation.clockwise : 時計回り
            # StoneRotation.inturn : インターン = 時計回り
            # StoneRotation.counterclockwise : 反時計回り
            # StoneRotation.outturn : アウトターン = 反時計回り
            state = match_data.update_list[-1].state

            stones = convert_stones_to_list(state.stones)
            scores = convert_scores_to_dict(state.scores)
            end = min(state.end, 9)
            shot = state.shot
            hammer = convert_team_stoi(state.hammer)
            score_diff_for_team0 = scores_to_scorediff_for_team0(scores)

            models_by_shot = model_manager.models_by_end[end]

            root_state = set_root_state(
                network=models_by_shot[shot],
                stones=stones,
                score_diff=score_diff_for_team0,
                end=end,
                shot_index=shot,
                hammer_team=hammer,
                transformer_network=models_by_shot,
                sl_model_is_cnn=False,
                use_transformer=True,
                transformer_target_end=(end,),
                transformer_target_shot=tuple(range(16)),
                debug=debug,
            )
            vx, vy, spin = shot_search(
                root_state,
                initial_candidates=initial_candidates,
                max_simulations=16382,
                max_depth=1,
                debug=debug,
                stats_log_path=None,
                use_value=True,
                action_type="default",
                search_time_limit=2.6,
            )
            rotation = (
                StoneRotation.clockwise
                if spin == 0
                else StoneRotation.counterclockwise
            )

            cli.move(x=vx, y=vy, rotation=rotation)
        else:
            # 次のチームが自分のチームでなければ、何もしません
            continue

    # 試合が終了したら、clientから試合データを取得します
    move_info = cli.get_move_info()
    update_list, trajectory_list = cli.get_update_and_trajectory(remove_trajectory)


if __name__ == '__main__':
    main()
