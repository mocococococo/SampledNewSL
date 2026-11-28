"""Transformer ネットワークの教師あり学習。"""

from __future__ import annotations

import glob
import json
import time
from pathlib import Path

import torch

from learning_param import (
    BATCH_SIZE,
    EPOCHS,
    LEARNING_SCHEDULE_SGD,
    LEARNING_SCHEDULE_ADAMW,
    MOMENTUM,
    SL_LEARNING_RATE_SGD,
    SL_LEARNING_RATE_ADAMW,
    SL_VALUE_WEIGHT,
    RL_VALUE_WEIGHT,
    WEIGHT_DECAY,
    OPTIMIZER_NAME,
    ADAM_BETA1,
    ADAM_BETA2,
    ADAM_EPS,
)
from transformer_continuous.loss import calculate_policy_loss, calculate_win_value_loss
from transformer.loss import (
    calculate_kld_loss,
    calculate_sl_policy_loss,
    calculate_value_loss,
)
from transformer_continuous.network import TransformerNetwork
from transformer.params import TRANSFORMER_SUPERVISED_DATA_DIRECTORY
from transformer_continuous.utility import (
    get_torch_device,
    load_transformer_data_set,
    make_loss_history_path,
    print_evaluation_information,
    print_learning_process,
    save_loss_history,
    save_model,
    split_train_test_set,
)


def train(
    program_dir: str | Path = ".",
    batch_size: int = BATCH_SIZE,
    epochs: int = EPOCHS,
    model_name: str = "transformer-sl-model",
    use_gpu: bool = True,
    data_dir: str | Path | None = None,
    loss_history_dir: str | Path | None = None,
    model_output_path: str | Path | None = None,
    k_g: int = 2,
    value_mode: str = "score",
) -> None:
    """TransformerNetwork を教師あり学習する。"""
    torch.set_grad_enabled(True)
    program_dir = Path(program_dir)
    
    if loss_history_dir is None:
        loss_history_path = make_loss_history_path(
            program_dir,
            model_name,
        )
    else:
        loss_history_dir = Path(loss_history_dir)
        loss_history_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        loss_history_path = (
            loss_history_dir
            / f"{model_name}.json"
        )

        if not loss_history_path.exists():
            loss_history_path.write_text(
                "{}",
                encoding="utf-8",
            )
    
    data_dir = Path(data_dir) if data_dir is not None else program_dir / "data"

    print(data_dir / "sl_data_*.npz")
    data_set = sorted(glob.glob(str(data_dir / "sl_data_*.npz")))
    if not data_set:
        raise FileNotFoundError(f"学習データが見つかりません: {data_dir / 'sl_data_*.npz'}")
    print("success to get data_set.")
    print(data_set)

    train_data_set, test_data_set = split_train_test_set(data_set, 0.9)

    device = get_torch_device(use_gpu=use_gpu)

    transformer_net = TransformerNetwork(k_g=k_g, value_mode=value_mode)
    transformer_net.to(device)

    if OPTIMIZER_NAME == "sgd":
        optimizer = torch.optim.SGD(
            transformer_net.parameters(),
            lr=SL_LEARNING_RATE_SGD,
            momentum=MOMENTUM,
            weight_decay=WEIGHT_DECAY,
        )
        current_lr = SL_LEARNING_RATE_SGD
        learning_schedule = LEARNING_SCHEDULE_SGD
    elif OPTIMIZER_NAME == "adamw":
        optimizer = torch.optim.AdamW(
            transformer_net.parameters(),
            lr=SL_LEARNING_RATE_ADAMW,
            betas=(ADAM_BETA1, ADAM_BETA2),
            eps=ADAM_EPS,
            weight_decay=WEIGHT_DECAY,
        )
        current_lr = SL_LEARNING_RATE_ADAMW
        learning_schedule = LEARNING_SCHEDULE_ADAMW
    else:
        raise ValueError(f"Unknown optimizer: {OPTIMIZER_NAME}")
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    loss_history = {
        "loss": [],
        "policy": [],
        "value": [],
    }

    for epoch in range(epochs):
        for data_index, train_data_path in enumerate(train_data_set):
            stones_data, games_data, stone_masks_data, actions_data, policy_data, value_data = load_transformer_data_set(
                train_data_path, value_mode=value_mode
            )

            train_loss = {
                "loss": 0.0,
                "policy": 0.0,
                "value": 0.0,
            }
            iteration = 0
            transformer_net.train()
            epoch_time = time.time()

            for i in range(0, len(value_data) - batch_size + 1, batch_size):
                stones = torch.tensor(
                    stones_data[i:i + batch_size],
                    dtype=torch.float32,
                    device=device,
                )
                games = torch.tensor(
                    games_data[i:i + batch_size],
                    dtype=torch.float32,
                    device=device,
                )
                stone_masks = torch.tensor(
                    stone_masks_data[i:i + batch_size],
                    dtype=torch.bool,
                    device=device,
                )
                actions = torch.tensor(actions_data[i:i + batch_size], dtype=torch.float32, device=device)
                policy = torch.tensor(
                    policy_data[i:i + batch_size],
                    dtype=torch.float32,
                    device=device,
                )
                value = torch.tensor(
                    value_data[i:i + batch_size],
                    dtype=torch.float32,
                    device=device,
                )

                optimizer.zero_grad()
                with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                    policy_predict, value_predict = transformer_net.forward_for_sl(
                        stones,
                        games,
                        stone_masks,
                    )

                    policy_loss = calculate_policy_loss(policy_predict, actions, policy)
                    value_loss = (calculate_win_value_loss(value_predict, value) if value_mode == "win"
                                  else calculate_kld_loss(value_predict, value))

                    loss = policy_loss + RL_VALUE_WEIGHT * value_loss

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                train_loss["loss"] += loss.item()
                train_loss["policy"] += policy_loss.item()
                train_loss["value"] += value_loss.item()
                iteration += 1

            if iteration > 0:
                print_learning_process(train_loss, epoch, data_index, iteration, epoch_time)
            else:
                print(f"epoch {epoch}, data-{data_index} : no train batch.")

        test_loss = {
            "loss": 0.0,
            "policy": 0.0,
            "value": 0.0,
        }
        test_iteration = 0
        testing_time = time.time()

        for data_index, test_data_path in enumerate(test_data_set):
            transformer_net.eval()
            stones_data, games_data, stone_masks_data, actions_data, policy_data, value_data = load_transformer_data_set(
                test_data_path, value_mode=value_mode
            )

            with torch.no_grad():
                for i in range(0, len(value_data) - batch_size + 1, batch_size):
                    stones = torch.tensor(
                        stones_data[i:i + batch_size],
                        dtype=torch.float32,
                        device=device,
                    )
                    games = torch.tensor(
                        games_data[i:i + batch_size],
                        dtype=torch.float32,
                        device=device,
                    )
                    stone_masks = torch.tensor(
                        stone_masks_data[i:i + batch_size],
                        dtype=torch.bool,
                        device=device,
                    )
                    actions = torch.tensor(actions_data[i:i + batch_size], dtype=torch.float32, device=device)
                    policy = torch.tensor(
                        policy_data[i:i + batch_size],
                        dtype=torch.float32,
                        device=device,
                    )
                    value = torch.tensor(
                        value_data[i:i + batch_size],
                        dtype=torch.float32,
                        device=device,
                    )

                    with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                        policy_predict, value_predict = transformer_net.forward_for_sl(
                            stones,
                            games,
                            stone_masks,
                        )

                        policy_loss = calculate_policy_loss(policy_predict, actions, policy)
                        value_loss = (calculate_win_value_loss(value_predict, value) if value_mode == "win"
                                  else calculate_kld_loss(value_predict, value))

                        loss = policy_loss + RL_VALUE_WEIGHT * value_loss

                    test_loss["loss"] += loss.item()
                    test_loss["policy"] += policy_loss.item()
                    test_loss["value"] += value_loss.item()
                    test_iteration += 1

        if test_iteration > 0:
            print_evaluation_information(test_loss, epoch, test_iteration, testing_time)

            loss_history["loss"].append(test_loss["loss"] / test_iteration)
            loss_history["policy"].append(test_loss["policy"] / test_iteration)
            loss_history["value"].append(test_loss["value"] / test_iteration)

            save_loss_history(loss_history, loss_history_path)
        else:
            print(f"Test {epoch} : no test batch.")

        if epoch in learning_schedule["learning_rate"]:
            previous_lr = current_lr
            for group in optimizer.param_groups:
                group["lr"] = learning_schedule["learning_rate"][epoch]
            current_lr = learning_schedule["learning_rate"][epoch]
            print(f"Epoch {epoch}, learning rate has changed {previous_lr} -> {current_lr}")

    model_path = (
        Path(model_output_path)
        if model_output_path is not None
        else program_dir / "model" / f"{model_name}.bin"
    )
    save_model(transformer_net, model_path)
    print("Finished Training.")
    print(f"Saved model to {model_path}")
