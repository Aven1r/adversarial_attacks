"""pytorchexample: A Flower / PyTorch app."""

import os

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord, Message
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg, FedAdagrad, FedAdam
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np

from src.task import Net, load_centralized_dataset, test, plot_partitioner, preload_data
from src.configurations.settings import settings

# Create ServerApp
app = ServerApp()
settings.export_to_env(proxy=False)


class MlflowLoggingFedAvg(FedAvg):
    def __init__(self, run_id: str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.run_id = run_id

    @staticmethod
    def log_metrics_from_message(msg: "Message", step: int, prefix: str, run_id: str) -> None:
        """Extract scalar metrics from Message.content.metric_records and log to MLflow."""

        cid = None
        metric_records = getattr(msg.content, "metric_records", None)

        for rec_name, mrec in metric_records.items():
            cid = mrec["partition_id"]
            for k, v in mrec.items():
                if k == "partition_id":
                    continue
                if isinstance(v, (int, float)):
                    mlflow.log_metric(
                        f"{prefix}/client_{cid}/{rec_name}/{k}",
                        float(v),
                        step=step,
                        run_id=run_id,
                    )

    def aggregate_fit(self, server_round, results, failures=None):
        for msg in results:
            self.log_metrics_from_message(msg, step=server_round, prefix="fit", run_id=self.run_id)

        try:
            return super().aggregate_fit(server_round, results, failures)
        except TypeError:
            return super().aggregate_fit(server_round, results)

    def aggregate_evaluate(self, server_round, results, failures=None):
        for msg in results:
            self.log_metrics_from_message(msg, step=server_round, prefix="eval", run_id=self.run_id)

        try:
            return super().aggregate_evaluate(server_round, results, failures)
        except TypeError:
            return super().aggregate_evaluate(server_round, results)



@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""
    
    # Read run config
    fraction_evaluate: float = context.run_config["fraction-evaluate"]
    num_rounds: int = context.run_config["num-server-rounds"]
    lr: float = context.run_config["learning-rate"]
    num_partitions: str = context.run_config['num-partitions']
    partitioner_name: str = context.run_config["partitioner-name"]
    dirichlet_alpha: float = float(context.run_config["dirichlet-alpha"])
    
    run_name: str = context.run_config["run-name"]

    # Load global model
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    global_model = Net()
    global_model.to(device)
    arrays = ArrayRecord(global_model.state_dict())
    
    def setup_mlflow(context):
        tracking_uri = (
            os.getenv("MLFLOW_TRACKING_URI")
        )
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient()

        experiment_name = context.run_config.get("mlflow-experiment", "fl-cifar100")
        mlflow.set_experiment(experiment_name)
        experiment = client.get_experiment_by_name(experiment_name)
        
        run = client.create_run(
            experiment_id=experiment.experiment_id,
            run_name=context.run_config.get("run-name", "fedavg-cifar100")
        )
        
        return run
    
    run = setup_mlflow(context)

    run_id = run.info.run_id
    rc = context.run_config
    
    strategy = MlflowLoggingFedAvg(
        run_id=run_id,
        fraction_train=1.0,
        fraction_evaluate=fraction_evaluate,
    )
    
    mlflow.log_params({
        "num_server_rounds": rc["num-server-rounds"],
        "num_clients": 10,
        "local_epochs": rc["local-epochs"],
        "batch_size": rc["batch-size"],
        "base_lr": rc["learning-rate"],
        "fraction_evaluate": rc["fraction-evaluate"],
        "model_name": rc.get("model", "mobilenet_v3_large"),
        "dataset": "uoft-cs/cifar100",
        "partitioner": partitioner_name,
        "dirichlet_alpha": rc['dirichlet-alpha'],
        "public_enabled": rc['public-enabled'],
        "public_size": rc['public-size'],
    }, run_id=run_id)
    
    def evaluate_with_mlflow(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        return global_evaluate(server_round, arrays, run_id)

    with mlflow.start_run(run_name=run.info.run_name, run_id=run_id) as run:
        
        preload_data(num_partitions=num_partitions, alpha=dirichlet_alpha, partitioner_name=partitioner_name)
        plot_partitioner(run_id=run_id)
        
        result = strategy.start(
            grid=grid,
            initial_arrays=arrays,
            train_config=ConfigRecord({
                "lr": lr,
                "public_enabled": rc['public-enabled'],
                "public_size": rc['public-size'],
            }),
            num_rounds=num_rounds,
            evaluate_fn=evaluate_with_mlflow,
        )

    # Save final model to disk
    print("\nSaving final model to disk...")
    state_dict = result.arrays.to_torch_state_dict()
    torch.save(state_dict, f"artifacts/{run_name}.pt")
    

def global_evaluate(server_round: int, arrays: ArrayRecord, run_id: str) -> MetricRecord:
    model = Net()
    model.load_state_dict(arrays.to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    test_dataloader = load_centralized_dataset()
    metrics_dict = test(model, test_dataloader, device)
    test_loss, test_acc = metrics_dict['loss'], metrics_dict['accuracy']

    mlflow.log_metric("centralized/loss", float(test_loss), step=server_round, run_id=run_id)
    mlflow.log_metric("centralized/acc", float(metrics_dict["accuracy"]), step=server_round, run_id=run_id)
    mlflow.log_metric("centralized/f1", float(metrics_dict["f1_score"]), step=server_round, run_id=run_id)
    mlflow.log_metric("centralized/precision", float(metrics_dict["precision"]), step=server_round, run_id=run_id)
    mlflow.log_metric("centralized/recall", float(metrics_dict["recall"]), step=server_round, run_id=run_id)

    return MetricRecord({"accuracy": test_acc, "loss": test_loss})
