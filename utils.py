"""Training helpers, reproducibility, and checkpoint persistence."""

import random

import numpy as np
import torch


def seed_everything(seed):
    """Set seed for reproducibility across common Python ML libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)  # for multi-GPU

    # Ensure deterministic behavior in cuDNN (at the cost of performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def contrastive_loss(descriptors, labels, margin=0.5):
    """TODO: implement the project's contrastive objective and return a scalar loss."""
    descriptors = descriptors.float()

    #Computin coisine similiarity
    S = descriptors @ descriptors.T

    # mask for keeping only distinct pairs
    distinct_mask = ~torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    same_label = labels[:, None] == labels[None, :]

    S = S[distinct_mask]
    pos_mask = same_label[distinct_mask]
    neg_mask = ~pos_mask

    # Average positive and negative pairs separately, bcs there are more negatives
    pos_loss = (1.0 - S[pos_mask]).mean() if pos_mask.any() else S.new_tensor(0.0)
    neg_loss = torch.relu(S[neg_mask] - margin).mean() if neg_mask.any() else S.new_tensor(0.0)
    #contrastive_loss.last = f"pos={pos_loss.item():.4f}, neg={neg_loss.item():.4f}, S_pos={S[pos_mask].mean().item():.4f}, S_neg={S[neg_mask].mean().item():.4f}"

    return pos_loss + neg_loss

def save_checkpoint(path, model, optimizer, scaler, epoch, best_recall, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": epoch,
        "best_validation_recall_at_1": best_recall,
        "seed": args.seed,
        "backbone_training": args.backbone_training,
        "backbone": args.backbone,
        "aggregation": args.aggregation,
        "num_clusters": args.num_clusters,
        "similarity_margin": args.similarity_margin,
        "training_split_hash": getattr(args, "training_split_hash", None),
        "training_config": {
            "batch_size": args.batch_size,
            "images_per_place": args.images_per_place,
            "min_images_per_place": args.min_images_per_place,
            "val_fraction": args.val_fraction,
            "steps_per_epoch": args.steps_per_epoch,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
        },
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)
