import numpy as np
import torch
import math
import argparse
import os
import dataloader as pi_loader

from network import PiVisionNet
from torchvision import transforms
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader
from typing import Tuple

IMG_SIZE = (128, 128)

train_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.ColorJitter(brightness=(1.0, 1.5)),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def load_model_from_ckpt(ckpt_path, backbone="resnet18", out_agents=2, device="cuda"):
    model = PiVisionNet(backbone_name=backbone, pretrained=False, out_agents=out_agents)
    ckpt = torch.load(ckpt_path, map_location="cpu")

    # two formats supported:
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)

    model.to(device).eval()
    return model


def _angle_from_posY(x, y):
    # angle (deg) measured from +Y axis, CCW positive
    #return torch.atan2(x, y) * (180.0 / math.pi)
    # manual adjust axis
    return torch.atan2(y, x) * (180.0 / math.pi)

def _wrap_deg(d):
    return (d + 180.0) % 360.0 - 180.0

def filter_by_conf_and_visibility(
    rel_xyc: torch.Tensor,
    conf_thresh: float = 0.5,
    angle_thresh_deg: float = 2.0,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Filter detections by confidence and non-blocking visibility.

    Input:
        rel_xyc: Tensor of shape (N, 3), each row = [x, y, conf]
                 x,y are relative coordinates in self-head local frame
                 (+x forward, +y left). Units arbitrary but consistent.
        conf_thresh: keep only rows with conf > conf_thresh
        angle_thresh_deg: two agents considered collinear if their
                          angle difference is within this tolerance (degrees)
        eps: small number to break distance ties

    Output:
        filtered: Tensor of rows that pass both filters
        keep_mask: Boolean mask of shape (N,) indicating kept rows

    Blocking rule:
        A detection i is marked blocked if there exists another detection j
        such that:
            - conf_j > conf_thresh
            - |angle_i - angle_j| <= angle_thresh
            - dist_i > dist_j - eps   (i is strictly farther than j)
        Blocked rows are removed.
    """
    assert rel_xyc.dim() == 2 and rel_xyc.size(1) == 3, "Expected (N,3) tensor [x,y,conf]."
    if rel_xyc.numel() == 0:
        return rel_xyc, torch.zeros((0,), dtype=torch.bool, device=rel_xyc.device)

    x = rel_xyc[:, 0]
    y = rel_xyc[:, 1]
    conf = rel_xyc[:, 2]

    # 1) Confidence mask
    conf_mask = conf > conf_thresh
    if conf_mask.sum() <= 1:
        # Zero or one confident detection: nothing can block it
        keep_mask = conf_mask.clone()
        return rel_xyc[keep_mask], keep_mask

    # Polar quantities
    angles = torch.atan2(y, x)                     # radians in (-pi, pi]
    dists = torch.hypot(x, y)                      # distance >= 0
    angle_thresh = angle_thresh_deg * torch.pi / 180.0

    # Pairwise angle differences wrapped to (-pi, pi]
    # diff[i,j] = angle_i - angle_j (wrapped)
    diff = angles[:, None] - angles[None, :]
    diff = (diff + torch.pi) % (2 * torch.pi) - torch.pi
    angle_close = torch.abs(diff) <= angle_thresh  # (N, N) bool

    # Pairwise distance comparison: is i farther than j?
    farther = dists[:, None] > (dists[None, :] - eps)  # (N, N) bool

    # Only confident j can block; ignore self-comparison on diagonal
    conf_j = conf_mask[None, :].expand_as(angle_close)
    not_self = ~torch.eye(len(rel_xyc), dtype=torch.bool, device=rel_xyc.device)

    # i is blocked if exists j: angle_close & farther & conf_j & not_self
    blocked_matrix = angle_close & farther & conf_j & not_self
    blocked = blocked_matrix.any(dim=1)

    # Keep: confident and not blocked
    keep_mask = conf_mask & (~blocked)
    filtered = rel_xyc[keep_mask]
    return filtered, keep_mask

@torch.no_grad()
def hungarian_match_and_metrics(
    pred: torch.Tensor,      # [N,3] (x, y, conf)
    target: torch.Tensor,    # [N,3] (x, y, conf)
    conf_thresh: float = 0.5,
    cost_type: str = "l2",
    weight_cost_by_conf: bool = True,
    aggregate_weighted: bool = True,
    pos_scale: float = 1.0,
):
    """
    Match pred ↔ target with Hungarian algo after filtering out low-confidence rows.
    """
    assert pred.ndim == 2 and target.ndim == 2 and pred.size(1) >= 3 and target.size(1) >= 3
    device = pred.device

    # --- filter out low confidence rows ---
    pred_mask = pred[:, 2] >= conf_thresh
    # target_mask = target[:, 2] >= conf_thresh
    pred = pred[pred_mask]
    # target = target[target_mask]
    target, target_mask = filter_by_conf_and_visibility(target, conf_thresh=0.5, angle_thresh_deg=2.)
    
    # print(torch.sigmoid(pred[:, 2]))
    # print(pred)
    # print(target)

    if pred.numel() == 0 or target.numel() == 0:
        status = 'abnormal'
        if pred.numel() == 0 and target.numel() > 0:
            status = 'false positive'
        elif pred.numel() > 0 and target.numel() == 0:
            status = 'false negative'
        elif pred.numel() == 0 and target.numel() == 0:
            status = 'true negative'
            
        # nothing left after filtering
        return {
            "status": status,
            "masked_pred": pred,
            "masked_target": target,
            "row_ind": torch.empty(0, dtype=torch.long, device=device),
            "col_ind": torch.empty(0, dtype=torch.long, device=device),
            "per_pair": {},
            "mean": {},
        }

    # split
    x_p, y_p = pred[:, 0], pred[:, 1]
    x_t, y_t = target[:, 0], target[:, 1]
    conf_t = target[:, 2]

    Np, Nt = pred.size(0), target.size(0)

    # --- cost matrix ---
    xp = x_p.cpu().numpy()
    yp = y_p.cpu().numpy()
    xt = x_t.cpu().numpy()
    yt = y_t.cpu().numpy()
    wt = conf_t.cpu().numpy() if weight_cost_by_conf else np.ones_like(xt)

    C = np.zeros((Np, Nt), dtype=np.float64)
    if cost_type == "l2":
        for i in range(Np):
            dx = xp[i] - xt
            dy = yp[i] - yt
            C[i, :] = np.sqrt(dx * dx + dy * dy) * wt * pos_scale
    else:  # l1
        for i in range(Np):
            C[i, :] = (np.abs(xp[i] - xt) + np.abs(yp[i] - yt)) * wt * pos_scale

    row_ind, col_ind = linear_sum_assignment(C)
    row_ind_t = torch.as_tensor(row_ind, device=device, dtype=torch.long)
    col_ind_t = torch.as_tensor(col_ind, device=device, dtype=torch.long)

    # gather matched
    xph = x_p[row_ind_t]
    yph = y_p[row_ind_t]
    xth = x_t[col_ind_t]
    yth = y_t[col_ind_t]
    w_match = conf_t[col_ind_t] if aggregate_weighted else torch.ones_like(xph)

    dx = xph - xth
    dy = yph - yth
    L1 = dx.abs() + dy.abs()
    L2 = torch.hypot(dx, dy)

    theta_pred = _angle_from_posY(xph, yph)
    theta_tgt = _angle_from_posY(xth, yth)
    angle_diff = _wrap_deg(theta_pred - theta_tgt)

    wsum = torch.clamp(w_match.sum(), min=1e-8)
    mean_L1 = (w_match * L1).sum() / wsum
    mean_L2 = (w_match * L2).sum() / wsum
    mean_ang = (w_match * np.abs(angle_diff)).sum() / wsum

    return {
        "status": 'true positive',
        "masked_pred": pred,
        "masked_target": target,
        "row_ind": row_ind_t,
        "col_ind": col_ind_t,
        "per_pair": {
            "L1": L1,
            "L2": L2,
            "theta_pred_deg": theta_pred,
            "theta_target_deg": theta_tgt,
            "angle_diff_deg": angle_diff,
            "weight": w_match,
        },
        "mean": {
            "L1": mean_L1,
            "L2": mean_L2,
            "angle_diff_deg": mean_ang,
        }
    }

def batch_metric(batch_pred, batch_target):
    assert batch_pred.size(0) == batch_target.size(0)
    batch_num = batch_pred.size(0)
    
    case_count = {"true positive": 0, 
                  "false positive": 0, 
                  "false negative": 0, 
                  "true negative": 0
                  }
    values_sum = {'L1': 0, "L2": 0, "angle": 0}
    values_tensor = {'pred': [], "target": []}
    for i in range(batch_num):
        single_metric = hungarian_match_and_metrics(batch_pred[i], batch_target[i], weight_cost_by_conf=False)
        case_count[single_metric['status']] += 1
        if single_metric['status'] == 'true positive':
            values_sum["L1"] += single_metric['mean']['L1']
            values_sum["L2"] += single_metric['mean']['L2']
            values_sum["angle"] += single_metric['mean']['angle_diff_deg']
            
            # values_tensor["L1"].append(single_metric['per_pair']['L1'])
            # values_tensor["angle"].append(single_metric['per_pair']['angle_diff_deg'])
            # values_tensor["L2"].append(single_metric['per_pair']['L2'])
            
            values_tensor["pred"].append(single_metric['masked_pred'])
            values_tensor["target"].append(single_metric['masked_target'])
            
    return values_sum, values_tensor, case_count

def evaluate_ds(model, dataloader, model_type='torch'):
    case_count_all = {"true positive": 0, 
                    "false positive": 0, 
                    "false negative": 0, 
                    "true negative": 0
                    }
    values_sum_all = {'L1': 0, "L2": 0, "angle": 0}
    values_tensor_all = {'pred': [], "target": []}

    for val_bt in dataloader:
        img_bt, target_bt = val_bt
        pred_bt = model(img_bt.cuda()).detach().cpu()
        
        values_sum, values_tensor, case_count = batch_metric(pred_bt, target_bt)
        
        for k in values_sum.keys():
            values_sum_all[k] += values_sum[k]
            
        for k in values_tensor.keys():
            values_tensor_all[k] += values_tensor[k]
            
        for k in case_count.keys():
            case_count_all[k] += case_count[k]
        
    for k in values_sum_all.keys():
            values_sum_all[k] /= case_count_all['true positive']
            
    print(case_count_all)
    print(values_sum_all)
    # print(values_tensor_all)
    
    return case_count_all, values_sum_all, values_tensor_all

def evaluate_folders(model, folders, model_type='torch'):
    test_dataset = pi_loader.PiCarDataset(
        roots=folders,
        csv_glob="*.csv",
        transform=train_transform,          # we’ll override for val subset below
        target_transform=None,              # you can plug one in if needed
        strict=False,
        keep_last_n_levels=2, 
        max_time_diff=3e6,                 # e.g., 0.050 for 50 ms tolerance
        train=True
    )
    
    print(f"Evaluating with {len(test_dataset)} images on {model_type} model")

    num_workers = 4
    batch_size = 32

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        # collate_fn=smart_collate,
        drop_last=False
    )
    
    return evaluate_ds(model, test_loader, model_type)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate PiVisionNet on PiCarDataset")
    parser.add_argument("--backbone", type=str, default="resnet18", help="Model backbone architecture (e.g., resnet18, mobilenet_v3_large)")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the trained model checkpoint")
    parser.add_argument("--eval_folder", type=str, required=True, help="Folder containing data sub folders to evaluate on")
    args = parser.parse_args()
   
    eval_folders = os.listdir(args.eval_folder)
    eval_folders = [os.path.join(args.eval_folder, f) for f in eval_folders if os.path.isdir(os.path.join(args.eval_folder, f))]
    print(f"Found {len(eval_folders)} subfolders for evaluation: ")
    for f in eval_folders:
        print(f"  {f}")

    test_dataset = pi_loader.PiCarDataset(
        roots=eval_folders,
        csv_glob="*.csv",
        transform=train_transform,          # we’ll override for val subset below
        target_transform=None,              # you can plug one in if needed
        strict=False,
        keep_last_n_levels=2, 
        max_time_diff=3e6,                 # e.g., 0.050 for 50 ms tolerance
        train=True
    )

    num_workers = 4
    batch_size = 32

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        # collate_fn=smart_collate,
        drop_last=False
    )

    print(f"Evaluating with {len(test_dataset)} images on {args.backbone} model")
    torch_model = load_model_from_ckpt(args.model_path, backbone=args.backbone, out_agents=4)
    output = evaluate_ds(torch_model, test_loader, model_type="torch")