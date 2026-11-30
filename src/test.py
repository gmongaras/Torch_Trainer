# Huggingface is annoying
from src.init_hf_path import init_hf_path
init_hf_path()

import torch
import click
from src.distributed_helpers import is_main_process
from src.Trainer import Trainer
import wandb





@torch.no_grad()
@click.command()
@click.option("--model_save_path", required=True, type=str)
@click.option("--step", required=True, type=int)
@click.option("--num_devices", required=True, type=int,)
@click.option("--log_to_wandb", required=False, is_flag=True, help="Add flag to log test loss metrics to wandb.")
def main(
        model_save_path: str,
        step: int,
        num_devices: str,
        log_to_wandb: bool,
    ):

    # Loading in a model and training from that cp
    trainer: Trainer = Trainer.load_checkpoint(
        model_save_path=model_save_path,
        step=step,
        reset_wandb=False,
        new_wandb_name="",
        num_devices=num_devices,
    )

    # Load in dataset
    trainer.set_train_dataloader()

    # Init wandb
    if log_to_wandb:
        trainer.init_wandb()

    # Wait until the dataloader is read
    batch = trainer.dataset.sample_batch()
    assert batch is not None

    # Run the test loop
    test_metrics = trainer.test_model(
        step=step,
        log_to_wandb=log_to_wandb
    )

    for metric_name, metric in test_metrics.metrics.items():
        if log_to_wandb:
            metric_val = metric
            reduce_op = torch.distributed.ReduceOp.AVG
        else:
            metric_val = metric.metric
            reduce_op = metric.reduce_op
        torch.distributed.reduce(
            metric_val.to(f"cuda:{trainer.rank}"),
            dst=0,
            op=reduce_op
        )
        if trainer.rank == 0:
            print(f"{metric_name}: ", metric_val.item())
    




if __name__ == "__main__":
    main()
