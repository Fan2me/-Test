import os
import sys
import time
import traceback
from datetime import datetime

DEVICE = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = DEVICE

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from model import MelodyNet as Model
from utils import UnifiedLogger, f02img, load_train_data, set_seed, test_model, to_log

DATA_PATH = "./data/"
CFP_PATH = "cfp"
REF_PATH = "./data/f0ref/"
TRAIN_LIST = os.path.join("lists", "train.txt")
TEST_SETS = {
    "ADC2004": "test_04_npy.txt",
    "MIREX05": "test_05_npy.txt",
    "MedleyDB": "test_DB_npy.txt",
}
LR = 6e-4
BATCH_SIZE = 16
MAX_EPOCHS = 200
MOTHER_DIR = "experiments"
MODEL_NAME = "MelodyNet"
LOG_SUBDIR = "baseline"
DESC = ""

ABBREVIATIONS = {
    "ADC2004": "04",
    "MIREX05": "05",
    "MedleyDB": "DB",
}


def main():
    global logger, save_dir
    lr = LR
    batch_size = BATCH_SIZE
    seed = np.random.randint(0, np.iinfo(np.int32).max)
    set_seed(seed)

    ts = time.strftime("%Y%m%d_%H%M%S")
    test_abbs = "_".join([ABBREVIATIONS[k] for k in TEST_SETS.keys()])
    save_dir = f"{MOTHER_DIR}/{MODEL_NAME}/{LOG_SUBDIR}/{lr:.0e}_{batch_size}/{DESC}/{ts}_{test_abbs}_{seed}"
    model_dir = os.path.join(save_dir, "model")
    os.makedirs(model_dir, exist_ok=True)
    for dataset_name in TEST_SETS.keys():
        os.makedirs(os.path.join(model_dir, dataset_name), exist_ok=True)

    logger = UnifiedLogger(save_dir)
    logger.info(
        to_log(
            info="Training started",
            start_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            lr=lr,
            batch_size=batch_size,
            seed=seed,
            data_path=DATA_PATH,
            cfp_path=CFP_PATH,
            ref_path=REF_PATH,
        )
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, y_360 = load_train_data(
        TRAIN_LIST, cfp_path=CFP_PATH, data_path=DATA_PATH, ref_path=REF_PATH
    )
    y_360 = f02img(y_360.long(), bin_num=360)
    logger.info(f"Data loaded - X: {X.shape}, y_360: {y_360.shape}")

    loader = DataLoader(
        TensorDataset(X, y_360),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )

    net = Model().to(device)
    model_params = sum(p.numel() for p in net.parameters())
    logger.info(f"Model type: {MODEL_NAME}")
    logger.info(f"Model parameters: {model_params:,}")
    logger.log(f"Model initialized - {MODEL_NAME}, params: {model_params:,}")

    opt = torch.optim.Adam(net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt,
        last_epoch=-1,
    )
    criterion = nn.BCEWithLogitsLoss()
    best = {dataset_name: [[0, 0, 0, 0, 0], 0] for dataset_name in TEST_SETS.keys()}
    start = time.time()

    for epoch in range(MAX_EPOCHS):
        net.train()
        summary_losses = []
        bce_360_losses = []
        with tqdm(total=len(loader), desc=f"Epoch {epoch}", unit="step") as pbar:
            for _, (bX, bY_360) in enumerate(loader):
                bX = bX.to(device)
                bY_360 = bY_360.to(device)
                if bX.shape[0] == 1:
                    bX = torch.cat([bX, bX], dim=0)
                    bY_360 = torch.cat([bY_360, bY_360], dim=0)
                pred = net(bX)
                opt.zero_grad()
                bce_360 = criterion(pred, bY_360.float())
                bce_360.backward()
                opt.step()
                summary_losses.append(bce_360.item())
                bce_360_losses.append(bce_360.item())
                pbar.set_postfix(
                    aloss=f"{bce_360.item():.6f}", l360=f"{bce_360.item():.6f}"
                )
                pbar.update(1)

        scheduler.step()

        avg_loss = float(np.mean(summary_losses))
        avg_bce_360 = float(np.mean(bce_360_losses))
        logger.log(
            to_log(
                info=f"Epoch {epoch}",
                avg_loss=f"{avg_loss:.6f}",
                avg_bce_360=f"{avg_bce_360:.6f}",
                lr=opt.param_groups[0]["lr"],
                time=time.time() - start,
            )
        )

        all_results = {}
        for dataset_name, test_file in TEST_SETS.items():
            logger.log(f"Testing on {dataset_name}...")
            VR, VFA, RPA, RCA, OA = test_model(
                net,
                test_file,
                data_path=DATA_PATH,
                cfp_path=CFP_PATH,
                ref_path=REF_PATH,
            )
            all_results[dataset_name] = [OA, VFA, RPA, RCA, VR]
            if OA > best[dataset_name][0][0]:
                best[dataset_name] = [[OA, VFA, RPA, RCA, VR], epoch]
                best_improved = True
                logger.log(
                    f"New best for {dataset_name}! OA: {OA:.2f}% (Epoch {epoch})"
                )
            torch.save(
                net.state_dict(),
                os.path.join(model_dir, f"{dataset_name}/{OA:.2f}_{epoch}.pth"),
            )

        for dataset_name, results in all_results.items():
            OA, VFA, RPA, RCA, VR = results
            logger.log(
                to_log(
                    info=f"{dataset_name} results",
                    OA=f"{OA:.2f}",
                    VFA=f"{VFA:.2f}",
                    RPA=f"{RPA:.2f}",
                    RCA=f"{RCA:.2f}",
                    VR=f"{VR:.2f}",
                    BEST=f"{best[dataset_name][0][0]:.2f} at epoch {best[dataset_name][1]}",
                )
            )

    logger.log("Training completed")
    logger.info("Best Results Summary:")
    logger.info("Dataset\tOA\tVFA\tRPA\tRCA\tVR\tEpoch")
    for dataset_name, (metrics, epoch) in best.items():
        logger.info(
            f"{dataset_name}\t"
            + "\t".join([f"{v:.2f}" for v in metrics])
            + f"\t{epoch}"
        )


if __name__ == "__main__":
    logger = None
    try:
        main()
    except SystemExit as e:
        sys.exit(e.code)
    except BaseException as e:
        error_info = traceback.format_exc()
        print(error_info)
        try:
            if logger is not None:
                logger.error(f"Exception occurred: {str(e)}")
                logger.error(f"Full traceback:\n{error_info}")
            else:
                with open("error.log", "a", encoding="utf-8") as f:
                    f.write(
                        f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] ERROR: {str(e)}\n"
                    )
                    f.write(f"Full traceback:\n{error_info}\n")
        except Exception as log_error:
            print(f"Failed to log error: {log_error}")
        sys.exit(1)
