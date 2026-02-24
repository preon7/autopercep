from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Any
from utils import *
import re
import csv
import torch
from torch.utils.data import Dataset
from PIL import Image
import math

import pandas as pd

from torchvision import transforms
import bisect

# --- updated dataset ---
class PiCarDataset(Dataset):
    def __init__(
        self,
        roots,
        csv_glob="*.csv",
        img_col=0,                         # still supported (index or name)
        label_cols=None,                   # optional: restrict which pose columns to keep
        keep_last_n_levels=None,
        transform=None,
        target_transform=None,
        strict=False,
        ts_shift=0,                     
        oob_threshold=(-33, 30),
        img_col_name='image',              # NEW
        img_ts_col='image_timestamp',      # NEW
        pose_ts_col='pose_timestamp',          # NEW
        label_type='x_y',
        max_time_diff=1e5,                 # if set, drop pairs farther than this
        train=True,
        debug=False,
        heatmap_size=(500, 500),
        heatmap_coord_range=((0.0, 2000.0), (-1000.0, 1000.0)),
        heatmap_sigma_range=(45,135),
    ):
        self.roots = [Path(r) for r in roots]
        self.csv_glob = csv_glob
        self.img_col = img_col
        self.label_cols = label_cols
        self.keep_last_n_levels = keep_last_n_levels
        self.transform = transform
        self.target_transform = target_transform
        self.strict = strict
        self.ts_shift = 0 if ts_shift is None else ts_shift
        self.oob_threshold = oob_threshold

        self.img_col_name = img_col_name
        self.img_ts_col = img_ts_col
        self.pose_ts_col = pose_ts_col
        self.max_time_diff = max_time_diff
        self.label_type = label_type
        self.train = train
        
        self.heatmap_size = heatmap_size
        self.coord_range = heatmap_coord_range
        self.sigma_range = heatmap_sigma_range
        self.debug = debug

        self.samples = []
        self._build_index()

    def _split_anysep(self, s: str):
        return [p for p in re.split(r"[\\/]+", s) if p]

    def _rebase_to_csv_dir(self, csv_dir: Path, orig: str) -> Path:
        parts = self._split_anysep(orig)
        if self.keep_last_n_levels is not None and len(parts) >= self.keep_last_n_levels:
            parts = parts[-self.keep_last_n_levels:]
        return csv_dir.joinpath(*parts)

    @staticmethod
    def _to_float_safe(x):
        try:
            return float(x)
        except Exception:
            return None

    @staticmethod
    def _closest_index(sorted_vals, val):
        """Return index of closest value to 'val' in a sorted list 'sorted_vals'."""
        if not sorted_vals:
            return None
        i = bisect.bisect_left(sorted_vals, val)
        if i == 0:
            return 0
        if i == len(sorted_vals):
            return len(sorted_vals) - 1
        # choose closer of neighbors
        before = sorted_vals[i - 1]
        after = sorted_vals[i]
        return i - 1 if (val - before) <= (after - val) else i

    def _build_index(self):
        for root in self.roots:
            for csv_path in root.rglob(self.csv_glob):
                with open(csv_path, "r", newline="") as f:
                    rows = list(csv.reader(f))
                if not rows:
                    continue

                header = rows[0]

                # map helper: accept int index or column name
                def col_idx(val_or_idx, default_name=None):
                    if isinstance(val_or_idx, int):
                        return val_or_idx
                    name = val_or_idx if val_or_idx is not None else default_name
                    try:
                        return header.index(name)
                    except ValueError:
                        if self.strict:
                            raise ValueError(f"Column '{name}' not found in {csv_path}")
                        return None

                img_idx = col_idx(self.img_col, self.img_col_name)
                img_ts_idx = col_idx(None, self.img_ts_col)
                pose_ts_idx = col_idx(None, self.pose_ts_col)
                if img_idx is None or img_ts_idx is None or pose_ts_idx is None:
                    if self.strict:
                        raise ValueError(f"Missing required columns in {csv_path}")
                    continue

                # Decide which pose columns to keep: everything except image + image_timestamp + pose_stamp
                excluded = {img_idx, img_ts_idx, pose_ts_idx}
                if self.label_cols is not None:
                    keep_pose_idxs = [c if isinstance(c, int) else header.index(c)
                                      for c in self.label_cols
                                      if (c if isinstance(c, int) else header.index(c)) not in excluded]
                else:
                    keep_pose_idxs = [i for i in range(len(header)) if i not in excluded]

                pose_names = [header[i] for i in keep_pose_idxs]

                # Pass 1: collect pose rows (timestamp -> dict of pose fields)
                pose_list = []   # list of (pose_ts, pose_dict)
                for i, row in enumerate(rows[1:], start=1):
                    if len(row) <= pose_ts_idx:
                        continue
                    ts = self._to_float_safe(row[pose_ts_idx])
                    if ts is None:
                        continue
                    # parse pose values
                    pose_dict = {}
                    bad = False
                    for idx, name in zip(keep_pose_idxs, pose_names):
                        if idx >= len(row):
                            bad = True; break
                        v = self._to_float_safe(row[idx])
                        if v is None or (isinstance(v, float) and math.isnan(v)):
                            bad = True; break
                        pose_dict[name] = v
                    if bad:
                        continue
                    pose_list.append((ts, pose_dict))

                # sort by pose timestamp for binary search
                pose_list.sort(key=lambda x: x[0])
                pose_ts_sorted = [t for t, _ in pose_list]

                # Pass 2: iterate image rows, match nearest pose by timestamp
                for i, row in enumerate(rows[1:], start=1):
                    if len(row) <= max(img_idx, img_ts_idx):
                        if self.strict:
                            raise ValueError(f"Bad row {i} in {csv_path}")
                        continue

                    img_path_str = row[img_idx].strip()
                    if img_path_str.lower() == 'none' or img_path_str == '':
                        continue

                    img_path = self._rebase_to_csv_dir(csv_path.parent, img_path_str)

                    if not img_path.exists():
                        if self.strict:
                            raise FileNotFoundError(f"Image not found after rebasing: {img_path} (from {csv_path}:{i})")
                        continue

                    img_ts = self._to_float_safe(row[img_ts_idx])
                    if img_ts is None:
                        if self.strict:
                            raise ValueError(f"Bad image timestamp at {csv_path}:{i}")
                        continue

                    # find closest pose row
                    ci = self._closest_index(pose_ts_sorted, img_ts + self.ts_shift)

                    if ci is None:
                        continue
                    pose_ts, pose_dict = pose_list[ci]
                    
                    # pass_row = False
                    # for pose_value in pose_dict.values():
                    #     if pose_value is 'nan':
                    #         pass_row = True
                    #         break
                        
                    # if pass_row:
                    #     continue

                    # optionally enforce max_time_diff
                    if self.max_time_diff is not None and abs(pose_ts - img_ts) > self.max_time_diff:
                        # too far apart; skip
                        if self.debug:
                            print(f"pose: {pose_ts}, img: {img_ts}")
                            print("pair ts diff too large")
                        continue

                    # build label_dict (pose fields + stamps for reference)
                    label_dict = dict(pose_dict)  # copy
                    label_dict['ts'] = pose_ts
                    label_dict[self.pose_ts_col] = pose_ts
                    label_dict[self.img_ts_col] = img_ts
                    label_dict['path'] = str(img_path)

                    try:
                        if self.label_type == 'dist_angle':
                            rel_dists, rel_angles = calculate_dist_angles(label_dict)
                            # label_tensor = torch.tensor([
                            #     rel_dists,
                            #     rel_angles,
                            #     [confidence_from_angle(ang, self.oob_threshold) for ang in rel_angles]
                            # ]).T
                            # label_dict['label_tensor'] = label_tensor
                            # rel_dists, rel_angles already computed (angles in degrees)
                            cos_sin = [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in rel_angles]
                            confs   = [confidence_from_angle(a, self.oob_threshold) for a in rel_angles]

                            # per agent row: (dist, cos, sin, conf)
                            label_tensor = torch.tensor(
                                [[d, c, s, w] for d, (c, s), w in zip(rel_dists, cos_sin, confs)],
                                dtype=torch.float32
                            )
                        elif self.label_type == 'x_y':
                            label_tensor = rel_positions_tensor(label_dict, self.oob_threshold)
                        elif self.label_type == 'heatmap':
                            label_tensor = rel_positions_tensor(label_dict, self.oob_threshold)
                        else:
                            raise Exception("Invalid label type")
                        
                        label_dict['label_tensor'] = label_tensor
                    except Exception as e:
                        if self.strict:
                            raise Exception("image error")
                        else:
                            # if pose fields incomplete for dist/angle calc, still keep raw dict
                            pass

                    self.samples.append((img_path, label_dict))

        if not self.samples and self.strict:
            raise RuntimeError("No samples indexed.")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        p, label_dict = self.samples[idx]
        # print(label_dict)
        with Image.open(p) as im:
            try:
                im = im.convert("RGB")
            except:
                print(f'image: {p}')
                raise Exception("image error")
        x = self.transform(im) if self.transform else torch.from_numpy(
            (torch.ByteTensor(torch.ByteStorage.from_buffer(im.tobytes()))
             .view(im.size[1], im.size[0], 3)
             .permute(2, 0, 1).float() / 255.0).numpy()
        )
        # y = self.target_transform(label_dict) if self.target_transform else label_dict
        # y = self.target_transform(label_dict['label_tensor']) if self.target_transform else label_dict['label_tensor']
        label_tensor = label_dict['label_tensor']
        
        if self.label_type == 'dist_angle':
            sort_idx = torch.argsort(label_tensor[:, 0])  # ascending by distance
            label_tensor = label_tensor[sort_idx]
        elif self.label_type == 'x_y':
            pass
        elif self.label_type == 'heatmap':
            heatmap = points_to_heatmap(label_tensor, 
                                        sigma_min=self.sigma_range[0], 
                                        sigma_max=self.sigma_range[1], 
                                        coord_range=self.coord_range, 
                                        heatmap_size=self.heatmap_size)
            label_dict['label_tensor'] = heatmap
            label_tensor = heatmap
    
        if self.train:
            return x, label_tensor
        else:
            return x, label_dict 
        
count = 0

def pair_by_timestamp_with_tolerance(
    img_df: pd.DataFrame,
    pose_df: pd.DataFrame,
    ts_col: str = "timestamp_ns",
    tolerance: str | int | float = "5ms",   # e.g. "3ms", "200us", or ns as int
    img_delay=-2.5e9,
    direction: str = "nearest",             # "nearest" | "backward" | "forward"
) -> pd.DataFrame:
    """
    Pairs rows in img_df to the closest row in pose_df within a max time difference.

    - img_df columns: [ ..., timestamp_ns, filename, ...]
    - pose_df columns: [ ..., timestamp_ns, self_x, self_y, ...]
    - ts_col is in nanoseconds (int). If it's already datetime64, just skip the conversion.
    - tolerance:
        * string like "5ms", "200us", "1s"
        * int/float interpreted as nanoseconds

    Returns an inner-like merge: rows with no match inside tolerance are dropped.
    The pose columns will be suffixed with "_pose" if there are name clashes.
    """
    # Normalize timestamps to datetime64[ns] for asof to understand timedeltas easily
    def _to_datetime_ns(s):
        if pd.api.types.is_datetime64_ns_dtype(s):
            return s
        return pd.to_datetime(s.astype("int64"), unit="ns", errors="coerce")

    img = img_df.copy()
    pose = pose_df.copy()
    
    img[ts_col] = img[ts_col] + img_delay

    img[ts_col] = _to_datetime_ns(img[ts_col])
    pose[ts_col] = _to_datetime_ns(pose[ts_col] * 1000)

    # Sort by time (required by merge_asof)
    img = img.sort_values(ts_col)
    pose = pose.sort_values(ts_col)

    # Normalize tolerance
    if isinstance(tolerance, (int, float)):
        tol = pd.to_timedelta(int(tolerance), unit="ns")
    else:
        tol = pd.to_timedelta(tolerance)
        
    pose = pose.rename(columns={ts_col: 'pose_ts'})

    merged = pd.merge_asof(
        img, pose,
        # on=ts_col,
        left_on=ts_col, 
        right_on='pose_ts',
        direction=direction,
        tolerance=tol,
        suffixes=("", "_pose")
    )
    
    global count
    if count == 0:
        merged.to_csv("/home/lab/Documents/picar/picar_ros2/training/debug/data_merge.csv", sep=',')
        img.to_csv("/home/lab/Documents/picar/picar_ros2/training/debug/data_img.csv", sep=',')
        pose.to_csv("/home/lab/Documents/picar/picar_ros2/training/debug/data_pose.csv", sep=',')
        count += 1
    
    # global count
    # merged.to_csv(f"/home/lab/Documents/picar/picar_ros2/training/debug/data_{count}.csv", sep=',')
    # count += 1

    # Drop rows with no match (merge_asof gives NaNs if no within tolerance)
    merged = merged.dropna(subset=[c for c in pose.columns if c != ts_col])
    return merged


class PicarImgPoseDataset(Dataset):
    """
    Expects directory layout:
      root/
        AGENT_ID/
          DATE_YYYYMMDD/
            {agent}_img_{time}.csv         # columns: index|idx, timestamp_ns, filename
            {agent}_pose_{time}.csv        # columns: idx, timestamp_ns, self_x, self_y, self_angle_deg, <agentX>_x, <agentX>_y, <agentX>_angle_deg, ...
            {time}/
              <image files referenced in {agent}_img_{time}.csv>
    """

    IMG_CSV_RE = re.compile(r"^(?P<agent>.+?)_img_(?P<time>[^.]+)\.csv$")
    POSE_CSV_RE = re.compile(r"^(?P<agent>.+?)_pose_(?P<time>[^.]+)\.csv$")
    POSE_KEY_RE = re.compile(r"^(?P<name>.+?)_(?P<field>x|y|angle_deg)$", re.IGNORECASE)

    def __init__(
        self,
        root: str | Path,
        oob_threshold=(-33, 30),
        transform: Optional[Callable] = None,
        image_loader: Optional[Callable[[Path], Image.Image]] = None,
        return_paths: bool = False,
        drop_missing: bool = True,      # skip rows if image file is missing
        match_time_tolerance="50ms",
        train=True,
    ):
        self.root = Path(root)
        self.transform = transform
        self.image_loader = image_loader or self._default_loader
        self.return_paths = return_paths
        self.drop_missing = drop_missing
        self.oob_threshold = oob_threshold
        self.tolerlance = match_time_tolerance
        self.train = train

        # Discover agent/date folders
        self._agent_dirs = []
        for agent_dir in sorted(self.root.iterdir()):
            if not agent_dir.is_dir():
                continue
            agent_id = agent_dir.name
            # Filter dates if provided
            for date_dir in sorted(agent_dir.iterdir()):
                if not date_dir.is_dir():
                    continue
                date_name = date_dir.name
                self._agent_dirs.append((agent_id, date_name, date_dir))

        # Build a flat index of samples
        self._index: List[Dict[str, Any]] = self._build_index()

    def _default_loader(self, path: Path) -> Image.Image:
        with Image.open(path) as img:
            return img.convert("RGB")

    def _find_csv_pairs(self, date_dir: Path) -> Dict[Tuple[str, str], Dict[str, Path]]:
        """
        Returns { (agent, time): {'img': path, 'pose': path} }
        """
        pairs: Dict[Tuple[str, str], Dict[str, Path]] = {}
        for csv_path in date_dir.glob("*.csv"):
            name = csv_path.name
            m_img = self.IMG_CSV_RE.match(name)
            m_pose = self.POSE_CSV_RE.match(name)
            if m_img:
                key = (m_img["agent"], m_img["time"])
                pairs.setdefault(key, {})["img"] = csv_path
            elif m_pose:
                key = (m_pose["agent"], m_pose["time"])
                pairs.setdefault(key, {})["pose"] = csv_path
        # keep only complete pairs
        return {k: v for k, v in pairs.items() if "img" in v and "pose" in v}

    @staticmethod
    def _normalize_img_df(df: pd.DataFrame) -> pd.DataFrame:
        cols = {c.lower(): c for c in df.columns}
        # Accept either 'index' or 'idx'
        if "idx" not in cols and "index" in cols:
            df = df.rename(columns={cols["index"]: "idx"})
        elif "idx" in cols:
            df = df.rename(columns={cols["idx"]: "idx"})
        # normalize timestamp_ns casing
        if "timestamp_ns" not in df.columns:
            for c in df.columns:
                if c.lower() == "timestamp_ns":
                    df = df.rename(columns={c: "timestamp_ns"})
                    break
        return df

    @staticmethod
    def _normalize_pose_df(df: pd.DataFrame) -> pd.DataFrame:
        # normalize idx / timestamp
        if "idx" not in df.columns:
            for c in df.columns:
                if c.lower() == "idx" or c.lower() == "index":
                    df = df.rename(columns={c: "idx"})
                    break
        if "timestamp_ns" not in df.columns:
            for c in df.columns:
                if c.lower() == "timestamp_ns":
                    df = df.rename(columns={c: "timestamp_ns"})
                    break
        # normalize self_* casing
        ren = {}
        for c in df.columns:
            lc = c.lower()
            if lc in ("self_x", "self_y", "self_angle_deg"):
                ren[c] = lc
        if ren:
            df = df.rename(columns=ren)
        return df

    def _extract_agents_from_pose_cols(self, pose_cols: List[str]) -> Dict[str, Dict[str, str]]:
        """
        Returns mapping:
          agent_name -> {'x': col_name or None, 'y': col_name or None, 'angle_deg': col_name or None}
        """
        agents: Dict[str, Dict[str, Optional[str]]] = {}
        for c in pose_cols:
            m = self.POSE_KEY_RE.match(c)
            if not m:
                continue
            name, field = m["name"], m["field"].lower()
            if name.lower() == "self":
                continue
            agents.setdefault(name, {"x": None, "y": None, "angle_deg": None})
            agents[name][field] = c
        # cast Optional[str] -> str | None type
        return agents  # type: ignore

    def _build_index(self) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []

        for agent_id, date_name, date_dir in self._agent_dirs:
            pairs = self._find_csv_pairs(date_dir)
            for (agent, time_token), files in sorted(pairs.items()):
                try:
                    img_df = pd.read_csv(files["img"])
                    pose_df = pd.read_csv(files["pose"])
                except Exception as e:
                    print(f"[WARN] Failed reading CSVs for {date_dir}/{agent} {time_token}: {e}")
                    continue

                img_df = self._normalize_img_df(img_df)
                pose_df = self._normalize_pose_df(pose_df)

                # standardize column names
                if "filename" not in img_df.columns:
                    # try to find 'file' like column
                    alt = [c for c in img_df.columns if c.lower() in ("file", "filepath", "image", "name")]
                    if not alt:
                        print(f"[WARN] No 'filename' column in {files['img']}, skipping.")
                        continue
                    img_df = img_df.rename(columns={alt[0]: "filename"})

                merged = pair_by_timestamp_with_tolerance(img_df, pose_df, tolerance=self.tolerlance, direction="nearest")
                if merged.empty:
                    print(f"[WARN] Empty merge for {files['img'].name} & {files['pose'].name}.")
                    continue

                # agent subfolder holding images = {time_token}
                img_subdir = date_dir / time_token

                # Which agent columns exist (besides self_*)
                agent_col_map = self._extract_agents_from_pose_cols(list(merged.columns))

                for _, row in merged.iterrows():
                    img_name = str(row["filename"])
                    img_path = img_subdir / img_name
                    if not img_path.exists():
                        if self.drop_missing:
                            # silently skip or log
                            # print(f"[INFO] Missing image file: {img_path}")
                            continue
                        else:
                            pass  # keep, will error on load

                    # Collect self pose
                    sample: Dict[str, Any] = {
                        "agent_id": agent_id,
                        "date": date_name,
                        "time_token": time_token,
                        "timestamp_ns": row.get("timestamp_ns", -1) if pd.notna(row.get("timestamp_ns", None)) else None,
                        "image_path": img_path,
                        "self": {
                            "x": float(row.get("self_x", float("nan"))),
                            "y": float(row.get("self_y", float("nan"))),
                            "angle_deg": float(row.get("self_angle_deg", float("nan"))),
                        },
                        "agents": {},  # filled below
                    }
                    
                    pose_dict = {
                            "self_x": float(row.get("self_x", float("nan"))),
                            "self_y": float(row.get("self_y", float("nan"))),
                            "self_angle_deg": float(row.get("self_angle_deg", float("nan"))),
                        }

                    # Fill other agents (any columns like "<name>_x|y|angle_deg")
                    for name, fields in agent_col_map.items():
                        ax = row.get(fields.get("x")) if fields.get("x") in merged.columns else None
                        ay = row.get(fields.get("y")) if fields.get("y") in merged.columns else None
                        aa = row.get(fields.get("angle_deg")) if fields.get("angle_deg") in merged.columns else None
                        
                        pose_dict[f"{name}_x"] = ax
                        pose_dict[f"{name}_y"] = ay
                        pose_dict[f"{name}_angle_deg"] = aa

                        # Add only if at least x or y present
                        if pd.notna(ax) or pd.notna(ay) or pd.notna(aa):
                            sample["agents"][name] = {
                                "x": float(ax) if pd.notna(ax) else None,
                                "y": float(ay) if pd.notna(ay) else None,
                                "angle_deg": float(aa) if pd.notna(aa) else None,
                            }
                            
                    # if self.label_type == 'x_y':
                    label_tensor = rel_positions_tensor(pose_dict, self.oob_threshold, column_keys=['_x', '_y', '_angle_deg'])
                        
                    sample['label_tensor'] = label_tensor

                    records.append(sample)

        if len(records) == 0:
            print("[WARN] No samples indexed. Check paths, CSV naming, and columns.")
        return records

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self._index[idx]
        img = self.image_loader(rec["image_path"])

        if self.transform is not None:
            img = self.transform(img)
        else:
            # default: convert to torch tensor [C,H,W] in 0..1
            img = torch.from_numpy(
                (torch.ByteTensor(torch.ByteStorage.from_buffer(img.tobytes()))
                 .numpy()
                 .reshape(img.size[1], img.size[0], 3))
            ).permute(2, 0, 1).float() / 255.0
            
        if self.train:
            return img, rec['label_tensor']
        else:
            # out = {
            #     "image": img,
            #     "timestamp_ns": rec["timestamp_ns"],
            #     "self": rec["self"],
            #     "agents": rec["agents"],
            #     "meta": {
            #         "agent_id": rec["agent_id"],
            #         "date": rec["date"],
            #         "time_token": rec["time_token"],
            #     },
            # }
            out = {'self_pose_x': rec["self"]['x'],
                   'self_pose_y': rec["self"]['y'],
                   'self_pose_angle': rec["self"]['angle_deg']}
            
            for agent_id in rec['agents'].keys():
                out[f'{agent_id}_pose_x'] = rec['agents'][agent_id]['x']
                out[f'{agent_id}_pose_y'] = rec['agents'][agent_id]['y']
                out[f'{agent_id}_pose_angle'] = rec['agents'][agent_id]['angle_deg']
            
            # if self.return_paths:
            #     out["image_path"] = str(rec["image_path"])
            return img, out