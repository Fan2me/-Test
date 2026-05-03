import os
import time
from datetime import datetime

import mir_eval
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


LEN_SEG = 128


class SegmentDataset(Dataset):
    def __init__(self, inputs, targets):
        self.inputs = inputs
        self.targets = targets

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        return self.inputs[index], self.targets[index]


class UnifiedLogger:
    def __init__(self, save_dir):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.training_log = os.path.join(save_dir, "training.txt")
        self.info_file = os.path.join(save_dir, "info.txt")
        self.error_log = os.path.join(save_dir, "error.txt")

    def _write(self, path, message):
        with open(path, "a", encoding="utf-8") as f:
            f.write(message + "\n")

    def log(self, message):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] {message}"
        print(message)
        self._write(self.training_log, line)

    def info(self, message):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] {message}"
        print(f"INFO: {message}")
        self._write(self.info_file, line)

    def error(self, message):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] ERROR: {message}"
        print(f"ERROR: {message}")
        self._write(self.error_log, line)


def set_seed(seed=1):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def f02img(y, bin_num=320):
    y = y.long().clone()
    y[y >= bin_num] = bin_num - 1
    img = torch.zeros([y.size(0), bin_num + 1, LEN_SEG], dtype=torch.float32)
    for i in range(y.size(0)):
        img[i, y[i] + 1, torch.arange(LEN_SEG)] = 1
    return img


def to_log(**kwargs):
    log_string = ""
    if "info" in kwargs:
        log_string += f"{kwargs.get('info', '')}:\n"
    log_string += "***********************************\n"
    for key, value in kwargs.items():
        if key != "info":
            log_string += f"{key}:\t{value}\n"
    log_string += "***********************************\n"
    return log_string


def freq_to_bin(y, bin_per_octave=60, base_freq=32.70319566257483):
    if isinstance(y, (int, float)):
        if y == 0:
            return -1
        return int(np.round(np.log2(y / base_freq) * bin_per_octave))
    y = np.asarray(y)
    out = np.full_like(y, -1, dtype=int)
    mask = y != 0
    out[mask] = np.round(np.log2(y[mask] / base_freq) * bin_per_octave).astype(int)
    return out


def bin_to_freq(bin_value, bin_per_octave=60, base_freq=32.70319566257483):
    if isinstance(bin_value, (int, float)):
        if bin_value < 0:
            return 0.0
        return base_freq * (2 ** (bin_value / bin_per_octave))
    bin_value = np.asarray(bin_value)
    out = np.zeros_like(bin_value, dtype=float)
    mask = bin_value >= 0
    out[mask] = base_freq * (2 ** (bin_value[mask] / bin_per_octave))
    return out


def freq_to_tone_index(frequency):
    if frequency <= 0:
        return -1
    semitones_from_a4 = 12 * np.log2(frequency / 440.0)
    tone_index = int(np.round(semitones_from_a4)) % 12
    return (tone_index + 9) % 12


def melody_eval(ref_time, ref_freq, est_time, est_freq):
    output_eval = mir_eval.melody.evaluate(ref_time, ref_freq, est_time, est_freq)
    return np.array(
        [
            output_eval["Voicing Recall"] * 100.0,
            output_eval["Voicing False Alarm"] * 100.0,
            output_eval["Raw Pitch Accuracy"] * 100.0,
            output_eval["Raw Chroma Accuracy"] * 100.0,
            output_eval["Overall Accuracy"] * 100.0,
        ]
    )


def load_list(path):
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    print(path)
    print(f"{len(lines):d} files: ", lines)
    return lines


def load_data(fp, data_path="./data/", cfp_path="cfp", ref_path="./data/f0ref/"):
    if not fp.endswith(".npy"):
        fp += ".npy"
    x_path = os.path.join(data_path, cfp_path, fp)
    X = np.load(x_path)
    num_seg = X.shape[2] // LEN_SEG
    X = torch.tensor(
        np.array([X[:, :, LEN_SEG * i : LEN_SEG * i + LEN_SEG] for i in range(num_seg)]),
        dtype=torch.float32,
    )
    X = X.squeeze(1).squeeze(-1)

    y_path = os.path.join(ref_path, fp.replace(".npy", "") + ".txt")
    if os.path.exists(y_path):
        with open(y_path, "r", encoding="utf-8") as f:
            y = [freq_to_bin(float(line.strip().split()[1])) for line in f.readlines()]
        num_seg = min(len(y) // LEN_SEG, num_seg)
        y = torch.tensor(
            np.array([y[LEN_SEG * i : LEN_SEG * i + LEN_SEG] for i in range(num_seg)]),
            dtype=torch.float32,
        )
    else:
        y = torch.zeros((num_seg, LEN_SEG), dtype=torch.float32)

    return X[:num_seg], y[:num_seg]


def load_train_data(path, cfp_path="cfp", data_path="./data/", ref_path="./data/f0ref/"):
    tick = time.time()
    train_list = load_list(path)
    X, y = [], []
    num_seg = 0
    for i, item in enumerate(train_list, start=1):
        print(f"({i:d}/{len(train_list):d}) Loading data: ", item)
        X_data, y_data = load_data(item, data_path=data_path, cfp_path=cfp_path, ref_path=ref_path)
        seg = X_data.size(0)
        num_seg += seg
        X.append(X_data)
        y.append(y_data)
        print(f"({i:d}/{len(train_list):d}) {item} loaded: {seg:2d} segments")
    print(f"Data loaded in {time.time() - tick:.2f}(s): {num_seg:d} segments")
    return torch.cat(X, dim=0), torch.cat(y, dim=0)


@torch.no_grad()
def test_model(net, path, data_path="./data/", cfp_path="cfp", ref_path="./data/f0ref/", log_file=None, idx=None):
    net.eval()
    test_list = load_list(path)
    eval_arr = np.zeros(5, dtype=np.double)
    count = 0
    for i in range(len(test_list)):
        count += 1
        if idx is not None:
            i = idx
        print(f"\r\b{test_list[i]}", end="")
        X_test, y_test = load_data(test_list[i], data_path=data_path, cfp_path=cfp_path, ref_path=ref_path)
        dataset = SegmentDataset(X_test, y_test)
        loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)
        outputs = []
        for x, _ in loader:
            x = x.to(next(net.parameters()).device)
            preds = net(x)
            pred_bins = preds.argmax(1) - 1
            outputs.extend(pred_bins.cpu().numpy().flatten())
        est_freq = np.array(outputs)
        ref_freq = y_test.flatten().numpy()
        if log_file:
            with open(log_file, "w", encoding="utf-8") as f:
                for est, ref in zip(est_freq, ref_freq):
                    f.write(f"{est}\t{ref}\n")
        time_series = np.arange(len(ref_freq)) * 0.01
        ref_freq = np.array([bin_to_freq(freq, bin_per_octave=60) for freq in ref_freq])
        est_freq = np.array([bin_to_freq(freq, bin_per_octave=60) for freq in est_freq])
        eval_arr += melody_eval(time_series, ref_freq, time_series, est_freq)
        if idx is not None:
            break
    return eval_arr / count
