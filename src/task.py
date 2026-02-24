"""pytorchexample: A Flower / PyTorch app."""
import os

from typing import Dict

import matplotlib.pyplot as plt 
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset, DatasetDict
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner, DirichletPartitioner, NaturalIdPartitioner
from torch.utils.data import DataLoader
from torchvision.transforms import (
    Compose, ToTensor, Normalize,
    RandomHorizontalFlip, RandomCrop
)
import mlflow
import torchvision.models as models
from flwr_datasets.visualization import plot_label_distributions
from src.sampling_strategy import (
    make_stratified_equal_client_id,
    make_equal_size_label_skew_client_id,
    make_equal_size_label_skew_with_global_zero_classes,
    make_missing_coarse_equal_size_client_id
)


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()

        self.model = models.resnet18(weights=None)
        self.model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.model.maxpool = nn.Identity()

        num_ftrs = self.model.fc.in_features
        self.model.fc = nn.Linear(num_ftrs, 100)

    def forward(self, x):
        return self.model(x)

fds = None
train_partitioner = None

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD  = (0.2675, 0.2565, 0.2761)

train_transforms = Compose([
    RandomCrop(32, padding=4),
    RandomHorizontalFlip(),
    ToTensor(),
    Normalize(CIFAR100_MEAN, CIFAR100_STD),
])

eval_transforms = Compose([
    ToTensor(),
    Normalize(CIFAR100_MEAN, CIFAR100_STD),
])

def apply_transforms(batch, is_train: bool):
    transforms = train_transforms if is_train else eval_transforms
    batch["img"] = [transforms(img) for img in batch["img"]]
    return batch


def plot_partitioner(run_id):
    
    global train_partitioner
    
    plt.figure()
    
    fig, ax, df = plot_label_distributions(
        train_partitioner,
        label_name="coarse_label",
        plot_type="heatmap",
        size_unit="percent",
        partition_id_axis="x",
        legend=True,
        verbose_labels=True,
        title="Per Partition Coarse Labels Distribution",
        plot_kwargs={"annot": True},
    )
    
    os.makedirs("artifacts", exist_ok=True)
    fig_path = "artifacts/client_distributions_heatmap.png"
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200)
    plt.close()
    mlflow.log_artifact(fig_path, artifact_path="oracle", run_id=run_id)
    
    plt.figure()
    
    fix, ax, df = plot_label_distributions(
        partitioner=train_partitioner,
        label_name="fine_label",
        max_num_partitions=10,
        plot_type="bar",
        size_unit="percent",
        partition_id_axis="x",
        title="Per Client Labels Distribution",
        legend_kwargs={"ncols": 2, "bbox_to_anchor": (1.25, 0.5)},
    )

    os.makedirs("artifacts", exist_ok=True)
    fig_path = "artifacts/client_distributions_barplot.png"
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200)
    plt.close()
    mlflow.log_artifact(fig_path, artifact_path="oracle", run_id=run_id)


def load_data(
    partition_id: int,
    batch_size: int,
    num_partitions: int,
    alpha: float = 0.3,
    partitioner_name: str = "DirichletPartitioner"
):
    global fds
    
    if fds == None:
        preload_data(num_partitions=num_partitions, alpha=alpha, partitioner_name=partitioner_name)

    partition = fds.load_partition(partition_id)
    split = partition.train_test_split(test_size=0.2, seed=42)

    trainset = split["train"].with_transform(lambda b: apply_transforms(b, is_train=True))
    testset  = split["test"].with_transform(lambda b: apply_transforms(b, is_train=False))

    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    testloader  = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return trainloader, testloader


def preload_data(num_partitions: int, alpha: float = 0.3, partitioner_name = "DirichletPartitioner"):
    
    global fds
    global train_partitioner
    
    if partitioner_name == "GroupDropPartitioner":
        partitioner = NaturalIdPartitioner(partition_by="client_id")

        fds = FederatedDataset(
            dataset="uoft-cs/cifar100",
            partitioners={"train": partitioner},
            preprocessor=lambda ds: make_missing_coarse_equal_size_client_id(
                ds,
                split="train",
                coarse_col="coarse_label",
                fine_col="fine_label",
                num_clients=10,
                p_miss_coarse=0.2,
                seed=42,
                drop_remainder=True,
            ),
        )
        
        
        
    
    if partitioner_name == "LabelDropPartitioner":
        
        partitioner = NaturalIdPartitioner(partition_by="client_id")

        fds = FederatedDataset(
            dataset="uoft-cs/cifar100",
            partitioners={"train": partitioner},
            preprocessor=lambda ds: make_equal_size_label_skew_with_global_zero_classes(
                ds,
                split="train",
                label_col="fine_label",
                num_clients=num_partitions,
                clients_per_class=7,
                p_zero_classes=0.2,
                seed=42,
                drop_remainder=True,
            ),
        )
    
    if partitioner_name == "LabelSkewPartitioner":
        
        partitioner = NaturalIdPartitioner(partition_by="client_id")

        fds = FederatedDataset(
            dataset="uoft-cs/cifar100",
            partitioners={"train": partitioner},
            preprocessor=lambda ds: make_equal_size_label_skew_client_id(
                ds,
                split="train",
                label_col="fine_label",
                num_clients=num_partitions,
                clients_per_class=7,
                seed=42,
                drop_remainder=True,
            ),
        )
    
    if partitioner_name == 'BalancedPartitioner':
        
        partitioner = NaturalIdPartitioner(partition_by="client_id")

        fds = FederatedDataset(
            dataset="uoft-cs/cifar100",
            partitioners={"train": partitioner},
            preprocessor=lambda ds: make_stratified_equal_client_id(
                ds,
                split="train",
                label_col="fine_label",
                num_clients=num_partitions,
                seed=42,
                drop_remainder=True,
            ),
        )

    if partitioner_name == 'DirichletPartitioner':
        partitioner = DirichletPartitioner(
            num_partitions=num_partitions,
            partition_by="fine_label",
            alpha=alpha,
            seed=42
        )
        fds = FederatedDataset(
            dataset="uoft-cs/cifar100",
            partitioners={"train": partitioner},
        )
    if partitioner_name == 'IidPartitioner':
        partitioner = IidPartitioner(
            num_partitions=num_partitions
        )
        fds = FederatedDataset(
            dataset="uoft-cs/cifar100",
            partitioners={"train": partitioner},
        )
    train_partitioner = fds.partitioners["train"]
    

def load_centralized_dataset():
    test_dataset = load_dataset("uoft-cs/cifar100", split="test")
    test_dataset = test_dataset.with_transform(lambda b: apply_transforms(b, is_train=False))
    return DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2, pin_memory=True)


def load_public_subset(public_size: int, seed: int, is_train: bool = True):
    """
    Load a deterministic public subset from CIFAR-100 train split.
    MVP: does NOT guarantee disjointness from private partitions.
    """
    ds = load_dataset("uoft-cs/cifar100", split="train")
    # Deterministic shuffle -> take first public_size
    ds = ds.shuffle(seed=int(seed))
    if public_size is not None and public_size > 0:
        ds = ds.select(range(min(public_size, len(ds))))
    ds = ds.with_transform(lambda b: apply_transforms(b, is_train=is_train))
    return ds


def train(net, trainloader, epochs, lr, device, use_scheduler=True):
    net.to(device)

    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1).to(device)

    optimizer = torch.optim.SGD(
        net.parameters(),
        lr=lr,
        momentum=0.9,
        weight_decay=5e-4,
        nesterov=True,
    )

    scheduler = None
    if use_scheduler and epochs > 1:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    net.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for batch in trainloader:
            images = batch["img"].to(device, non_blocking=True)
            labels = batch["fine_label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            outputs = net(images)
            loss = criterion(outputs, labels)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()

        if scheduler is not None:
            scheduler.step()

    return running_loss / max(1, len(trainloader))



def test(net, testloader, device):
    net.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    net.eval()
    
    correct, total, loss = 0, 0, 0.0
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for batch in testloader:
            images = batch["img"].to(device)
            labels = batch["fine_label"].to(device)
            
            outputs = net(images)
            loss += criterion(outputs, labels).item()
            
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = correct / total
    avg_loss = loss / len(testloader)
    
    from sklearn.metrics import f1_score, precision_score, recall_score
    f1 = f1_score(all_labels, all_preds, average='macro')
    precision = precision_score(all_labels, all_preds, average='macro')
    recall = recall_score(all_labels, all_preds, average='macro')
    
    return {
        'loss': avg_loss,
        'accuracy': accuracy,
        'f1_score': f1,
        'precision': precision,
        'recall': recall
    }