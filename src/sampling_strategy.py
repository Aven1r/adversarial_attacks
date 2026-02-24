import numpy as np
from datasets import DatasetDict
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import NaturalIdPartitioner

def make_missing_coarse_equal_size_client_id(
    ds: DatasetDict,
    split: str,
    coarse_col: str,
    fine_col: str,
    num_clients: int,
    p_miss_coarse: float,
    seed: int = 42,
    drop_remainder: bool = True,
    max_resample_tries: int = 50,
) -> DatasetDict:
    """
    Add client_id such that:
      - each client gets exactly the same number of samples
      - each client is missing a fraction of coarse labels (metaclasses)
      - within allowed coarse labels, samples are randomly assigned, so fine labels are randomized
      - all samples are assigned exactly once (unless drop_remainder=True drops a small remainder)

    Feasibility depends on p_miss_coarse and num_clients. If too many coarse labels are forbidden
    across clients, some samples may become impossible to place -> we raise a clear error.
    """
    if not (0.0 <= p_miss_coarse < 1.0):
        raise ValueError("p_miss_coarse must be in [0, 1).")

    rng = np.random.default_rng(seed)

    d = ds[split]
    coarse = np.asarray(d[coarse_col])
    n_total = len(d)

    # Enforce equal size
    if drop_remainder:
        usable = (n_total // num_clients) * num_clients
        if usable == 0:
            raise ValueError("Not enough samples to split across clients.")
        if usable < n_total:
            keep_idx = rng.permutation(n_total)[:usable]
            keep_idx.sort()
            d = d.select(keep_idx.tolist())
            coarse = np.asarray(d[coarse_col])
            n_total = usable
    else:
        if n_total % num_clients != 0:
            raise ValueError(
                f"Dataset size {n_total} not divisible by num_clients={num_clients}. "
                f"Set drop_remainder=True or change num_clients."
            )

    target_size = n_total // num_clients

    unique_coarse = np.unique(coarse)
    num_coarse = len(unique_coarse)

    miss_k = int(np.floor(p_miss_coarse * num_coarse))
    miss_k = min(miss_k, num_coarse - 1)  # ensure at least one coarse label is allowed per client

    # Map actual coarse labels -> 0..(C-1) for easier handling
    coarse_to_idx = {int(lbl): i for i, lbl in enumerate(unique_coarse.tolist())}
    coarse_idx = np.array([coarse_to_idx[int(x)] for x in coarse], dtype=np.int64)

    # ---- 1) Build allowed coarse-label set per client (resample until every coarse is allowed somewhere)
    allowed = None
    for _ in range(max_resample_tries):
        allowed = np.ones((num_clients, num_coarse), dtype=bool)
        for cid in range(num_clients):
            missed = rng.choice(num_coarse, size=miss_k, replace=False)
            allowed[cid, missed] = False

        # Ensure each coarse label is allowed by at least one client
        if np.all(allowed.sum(axis=0) >= 1):
            break
    else:
        raise RuntimeError(
            "Failed to sample client coarse-missing masks such that every coarse label is allowed by "
            "at least one client. Reduce p_miss_coarse or increase num_clients."
        )

    # ---- 2) Assign samples: greedy, per coarse label, place each sample to an allowed client with max remaining capacity
    client_id = np.full(n_total, -1, dtype=np.int64)
    remaining = np.full(num_clients, target_size, dtype=np.int64)

    # Indices per coarse, shuffled
    idx_by_coarse = []
    for c in range(num_coarse):
        idx = np.where(coarse_idx == c)[0]
        rng.shuffle(idx)
        idx_by_coarse.append(idx)

    # Process larger coarse groups first to reduce dead-ends
    coarse_order = np.argsort([len(idx) for idx in idx_by_coarse])[::-1]

    for c in coarse_order:
        idxs = idx_by_coarse[c]
        if len(idxs) == 0:
            continue

        for i in idxs:
            candidates = np.where((allowed[:, c]) & (remaining > 0))[0]
            if candidates.size == 0:
                # No allowed client still has room for this coarse label -> infeasible under constraints
                raise RuntimeError(
                    "Infeasible split: ran out of capacity for some coarse_label under the per-client "
                    "missing-metaclass constraint. Try lowering p_miss_coarse, or using more clients, "
                    "or allow dropping more data."
                )

            # Choose candidate with the most remaining capacity (tie-broken randomly)
            rem = remaining[candidates]
            best = candidates[np.flatnonzero(rem == rem.max())]
            chosen = int(rng.choice(best))

            client_id[i] = chosen
            remaining[chosen] -= 1

    # Sanity checks
    if np.any(client_id == -1):
        raise RuntimeError("Some samples were not assigned (unexpected).")

    sizes = np.bincount(client_id, minlength=num_clients)
    if not np.all(sizes == target_size):
        raise RuntimeError(f"Client sizes not equal. Got {sizes}, expected all {target_size}.")

    ds[split] = d.add_column("client_id", client_id.tolist())
    return ds


def make_equal_size_label_skew_with_global_zero_classes(
    ds: DatasetDict,
    split: str,
    label_col: str,
    num_clients: int,
    p_zero_classes: float,
    clients_per_class: int = 1,
    seed: int = 42,
    drop_remainder: bool = True,
) -> DatasetDict:

    if not (0.0 <= p_zero_classes < 1.0):
        raise ValueError("p_zero_classes must be in [0, 1).")
    if clients_per_class < 1:
        raise ValueError("clients_per_class must be >= 1.")

    rng = np.random.default_rng(seed)
    d = ds[split]
    labels = np.asarray(d[label_col])

    # --- 1) Choose classes to drop globally ---
    all_classes = np.unique(labels)
    num_classes = len(all_classes)
    num_drop = int(np.floor(num_classes * p_zero_classes))

    # Ensure we keep at least 1 class
    num_drop = min(num_drop, num_classes - 1)

    perm = rng.permutation(num_classes)
    drop_classes = set(all_classes[perm[:num_drop]].tolist())
    keep_mask = np.array([lbl not in drop_classes for lbl in labels], dtype=bool)

    d = d.select(np.where(keep_mask)[0].tolist())
    labels = np.asarray(d[label_col])

    kept_classes = np.unique(labels)
    if len(kept_classes) == 0:
        raise ValueError("All classes were dropped; reduce p_zero_classes.")

    # --- 2) Make total divisible by num_clients (optional) ---
    n = len(d)
    if drop_remainder:
        usable = (n // num_clients) * num_clients
        if usable == 0:
            raise ValueError("Not enough samples after dropping classes to split across clients.")
        if usable < n:
            keep_idx = rng.permutation(n)[:usable]
            keep_idx.sort()
            d = d.select(keep_idx.tolist())
            labels = np.asarray(d[label_col])
            n = usable
    else:
        if n % num_clients != 0:
            raise ValueError(
                f"After dropping classes, dataset size {n} is not divisible by num_clients={num_clients}. "
                f"Set drop_remainder=True or change p_zero_classes/num_clients."
            )

    target_size = n // num_clients

    # --- 3) Assign each sample to a client_id with label skew while keeping exact client sizes ---
    client_id = np.full(n, -1, dtype=np.int64)
    remaining = np.full(num_clients, target_size, dtype=np.int64)

    # Indices per class (shuffled)
    idx_by_class = {}
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        idx_by_class[int(c)] = idx

    class_order = list(idx_by_class.keys())
    rng.shuffle(class_order)

    def pick_clients(k: int) -> list[int]:
        """Pick k clients with highest remaining capacity; ties broken randomly."""
        noise = rng.random(num_clients) * 1e-6
        scores = remaining + noise
        return np.argsort(scores)[::-1][:k].tolist()

    for c in class_order:
        idxs = idx_by_class[c]
        if len(idxs) == 0:
            continue

        chosen = pick_clients(min(clients_per_class, num_clients))
        ptr = 0

        while ptr < len(idxs):
            chosen_cap = [cid for cid in chosen if remaining[cid] > 0]
            # If chosen filled up, expand to other clients with capacity (keeps skew but ensures feasibility)
            if not chosen_cap:
                extra = [cid for cid in pick_clients(num_clients) if remaining[cid] > 0 and cid not in chosen]
                if not extra:
                    raise RuntimeError("Ran out of client capacity unexpectedly.")
                add_k = max(1, min(len(extra), 2 * clients_per_class))
                chosen.extend(extra[:add_k])
                continue

            for cid in chosen_cap:
                if ptr >= len(idxs):
                    break
                if remaining[cid] <= 0:
                    continue
                i = idxs[ptr]
                client_id[i] = cid
                remaining[cid] -= 1
                ptr += 1

    if np.any(client_id == -1):
        missing = int(np.sum(client_id == -1))
        raise RuntimeError(
            f"Failed to assign {missing} samples. Try increasing clients_per_class "
            f"or decreasing p_zero_classes."
        )

    # Final sanity: all clients exactly target_size
    counts = np.bincount(client_id, minlength=num_clients)
    if not np.all(counts == target_size):
        raise RuntimeError(f"Client sizes not equal. Got {counts}, expected all {target_size}.")

    ds[split] = d.add_column("client_id", client_id.tolist())
    return ds


def make_stratified_equal_client_id(
    ds: DatasetDict,
    split: str,
    label_col: str,
    num_clients: int,
    seed: int = 42,
    drop_remainder: bool = True,
) -> DatasetDict:

    d = ds[split]
    labels = np.asarray(d[label_col])
    classes = np.unique(labels)

    rng = np.random.default_rng(seed)
    client_id = np.full(len(d), -1, dtype=np.int64)

    for c in classes:
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)

        if drop_remainder:
            # Keep only a multiple of num_clients so each client gets equal from this class
            m = (len(idx) // num_clients) * num_clients
            idx = idx[:m]
        else:
            # This keeps all samples, but if len(idx) not divisible by num_clients,
            # some clients will get +1 for this class (so not "exactly equal").
            m = len(idx)

        # Assign in blocks so each client receives exactly m/num_clients from this class
        per_client = m // num_clients
        for cid in range(num_clients):
            start = cid * per_client
            end = (cid + 1) * per_client
            client_id[idx[start:end]] = cid

    # If drop_remainder=True and some samples were never assigned, remove them
    if drop_remainder:
        keep = np.where(client_id != -1)[0]
        d = d.select(keep)
        client_id = client_id[keep]

    ds[split] = d.add_column("client_id", client_id.tolist())
    return ds


def make_equal_size_label_skew_client_id(
    ds: DatasetDict,
    split: str,
    label_col: str,
    num_clients: int,
    clients_per_class: int = 1,
    seed: int = 42,
    drop_remainder: bool = True,
) -> DatasetDict:

    if clients_per_class < 1:
        raise ValueError("clients_per_class must be >= 1")

    d = ds[split]
    labels = np.asarray(d[label_col])
    n = len(d)

    # Decide how many samples each client should get
    if drop_remainder:
        usable = (n // num_clients) * num_clients
    else:
        if n % num_clients != 0:
            raise ValueError(
                f"Dataset size {n} not divisible by num_clients={num_clients}. "
                f"Either set drop_remainder=True or change num_clients."
            )
        usable = n

    target_size = usable // num_clients
    rng = np.random.default_rng(seed)

    # If we drop remainder, select a subset of rows to use (random but reproducible)
    if usable < n:
        keep_idx = rng.permutation(n)[:usable]
        keep_idx.sort()  # keep stable ordering for Dataset.select
        d = d.select(keep_idx.tolist())
        labels = np.asarray(d[label_col])
        n = usable

    # Prepare assignment
    client_id = np.full(n, -1, dtype=np.int64)
    remaining = np.full(num_clients, target_size, dtype=np.int64)

    # Group indices by class
    classes = np.unique(labels)
    idx_by_class = {}
    for c in classes:
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        idx_by_class[int(c)] = idx

    # Shuffle class processing order to avoid systematic bias
    class_order = list(idx_by_class.keys())
    rng.shuffle(class_order)

    def pick_clients(k: int) -> list[int]:
        """Pick k clients with highest remaining capacity (ties broken randomly)."""
        # add tiny noise for tie-breaking reproducibly
        noise = rng.random(num_clients) * 1e-6
        scores = remaining + noise
        return np.argsort(scores)[::-1][:k].tolist()

    for c in class_order:
        idxs = idx_by_class[c]
        if len(idxs) == 0:
            continue

        # Start with limited subset of clients for this class => missing classes elsewhere
        chosen = pick_clients(min(clients_per_class, num_clients))

        # Assign indices in round-robin among chosen clients, respecting capacity.
        ptr = 0
        while ptr < len(idxs):
            # Filter chosen to those still having capacity
            chosen_cap = [cid for cid in chosen if remaining[cid] > 0]

            # If no capacity in chosen, expand to other clients with capacity
            if not chosen_cap:
                extra = [cid for cid in pick_clients(num_clients) if remaining[cid] > 0 and cid not in chosen]
                if not extra:
                    # Should not happen if accounting is correct
                    raise RuntimeError("Ran out of capacity before assigning all samples.")
                # Add a few more clients (keeps skew but ensures feasibility)
                # Add at least 1, up to 2*clients_per_class each time.
                add_k = max(1, min(len(extra), 2 * clients_per_class))
                chosen.extend(extra[:add_k])
                continue

            # Round-robin assignment among clients with capacity
            for cid in chosen_cap:
                if ptr >= len(idxs):
                    break
                if remaining[cid] <= 0:
                    continue
                i = idxs[ptr]
                client_id[i] = cid
                remaining[cid] -= 1
                ptr += 1

    if np.any(client_id == -1):
        # If this triggers, it means feasibility failed (should be rare due to expansion).
        # But we can still fail fast with a helpful message.
        missing = int(np.sum(client_id == -1))
        raise RuntimeError(f"Failed to assign {missing} samples. Try increasing clients_per_class.")

    counts = np.bincount(client_id, minlength=num_clients)
    if not np.all(counts == target_size):
        raise RuntimeError(f"Client sizes not equal. Got {counts}, expected all {target_size}.")

    ds[split] = d.add_column("client_id", client_id.tolist())
    return ds