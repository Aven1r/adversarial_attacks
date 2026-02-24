"""pytorchexample: A Flower / PyTorch app."""

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from torch.utils.data import ConcatDataset, DataLoader

from src.task import Net, load_data, load_public_subset
from src.task import test as test_fn
from src.task import train as train_fn

# Flower ClientApp
app = ClientApp()


@app.train()
def train(msg: Message, context: Context):
    """Train the model on local data."""

    # Load the model and initialize it with the received weights
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load the data
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    batch_size = context.run_config["batch-size"]
    dirichlet_alpha = context.run_config["dirichlet-alpha"]
    partitioner_name = context.run_config["partitioner-name"]
    
    trainloader, _ = load_data(partition_id, batch_size, num_partitions=num_partitions, alpha=dirichlet_alpha, partitioner_name=partitioner_name)
    
    # data mixing
    cfg = msg.content["config"]
    public_enabled = bool(cfg.get("public_enabled", False))
    public_size = int(cfg.get("public_size", 0))
    public_seed = int(cfg.get("public_seed", 123))
    public_same_for_all = True

    # if public_enabled and public_size > 0:
    #     seed_eff = public_seed if public_same_for_all else (public_seed + int(partition_id))
    #     public_ds = load_public_subset(public_size=public_size, seed=seed_eff, is_train=True)

    #     # Concat HF datasets
    #     mixed_ds = ConcatDataset([trainloader.dataset, public_ds])
    #     trainloader = DataLoader(
    #         mixed_ds,
    #         batch_size=batch_size,
    #         shuffle=True,
    #         num_workers=2,
    #         pin_memory=True,
    #     )

    # Call the training function
    train_loss = train_fn(
        model,
        trainloader,
        context.run_config["local-epochs"],
        msg.content["config"]["lr"],
        device,
    )

    # Construct and return reply Message
    model_record = ArrayRecord(model.state_dict())
    metrics = {
        "train_loss": train_loss,
        "num-examples": len(trainloader.dataset),
        "partition_id": int(partition_id),
        "public_enabled": 1 if public_enabled else 0,
        "public_size": float(public_size),
    }
    metric_record = MetricRecord(metrics)
    content = RecordDict({"arrays": model_record, "metrics": metric_record})
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context):
    """Evaluate the model on local data."""

    # Load the model and initialize it with the received weights
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load the data
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    batch_size = context.run_config["batch-size"]
    dirichlet_alpha = context.run_config["dirichlet-alpha"]
    partitioner_name = context.run_config["partitioner-name"]
    _, valloader = load_data(partition_id, batch_size, num_partitions=num_partitions, alpha=dirichlet_alpha, partitioner_name=partitioner_name)
    
    metrics_dict = test_fn(model, valloader, device)

    metrics = {
        "eval_loss": float(metrics_dict["loss"]),
        "eval_acc": float(metrics_dict["accuracy"]),
        "eval_f1": float(metrics_dict["f1_score"]),
        "eval_precision": float(metrics_dict["precision"]),
        "eval_recall": float(metrics_dict["recall"]),
        "num-examples": len(valloader.dataset),
        "partition_id": int(partition_id)
    }

    metric_record = MetricRecord(metrics)
    content = RecordDict({"metrics": metric_record})
    return Message(content=content, reply_to=msg)
