"""Data loading, model construction and prediction shared by detector training and later evaluation."""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
import timm
from torch.utils.data import Dataset, DataLoader

cv2.setNumThreads(0)
TRAIN_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]  # FaceShifter is test-only (unseen)
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)


def load_labels(root):
    df = pd.read_csv(Path(root) / "labels.csv")
    n0 = len(df)
    df = df[df.detected == 1].reset_index(drop=True)  # drop centre-crop fallbacks (no real face found)
    print(f"labels.csv: {n0:,} rows, {len(df):,} kept after dropping centre-crop fallbacks")
    return df


class CropDataset(Dataset):
    def __init__(self, df, root, train=False):
        self.paths = [str(Path(root) / p) for p in df.out_path]
        self.labels = df.label.astype("float32").values
        self.train = train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = cv2.imread(self.paths[i], cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(self.paths[i])
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        if self.train and np.random.rand() < 0.5:  # horizontal flip is the ONLY augmentation
            im = im[:, ::-1]
        x = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float() / 255.0
        x = (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]
        return x, torch.tensor(self.labels[i])


def make_loader(df, root, bs, train, workers):
    return DataLoader(CropDataset(df, root, train), batch_size=bs, shuffle=train, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), drop_last=train,
                      persistent_workers=workers > 0)


def build_model(pretrained=True):
    return timm.create_model("legacy_xception", pretrained=pretrained, num_classes=1)


@torch.no_grad()
def predict(model, df, root, bs=64, workers=0, desc="predict"):
    from tqdm import tqdm
    dev = next(model.parameters()).device
    model.eval()
    out = []
    for x, _ in tqdm(make_loader(df, root, bs, False, workers), desc=desc, leave=False):
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            out.append(model(x.to(dev, non_blocking=True)).float().squeeze(1).cpu())
    return torch.cat(out).numpy()
