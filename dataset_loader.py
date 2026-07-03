import os

import numpy as np
import torch.utils.data as data

import utils
from options import DATASET_CONFIG


class VideoDataset(data.DataLoader):
    """Unified replacement for BN-WVAD's XDVideo/UCFVideo.

    The two base-paper classes differed only in the list-file prefix, the
    train normal/abnormal split index, and the substring used to decide
    whether a video is "normal". All three are pulled from DATASET_CONFIG
    here; the resampling (linspace-bin + mean-pool) and __getitem__ logic
    are otherwise copied verbatim from the base implementation.
    """

    def __init__(
        self, dataset, root_dir, mode, num_segments, len_feature, list_dir="list", seed=-1, is_normal=None
    ):
        if seed >= 0:
            utils.set_seed(seed)

        cfg = DATASET_CONFIG[dataset]
        self.dataset = dataset
        self.normal_marker = cfg["normal_marker"]

        self.data_path = root_dir
        self.mode = mode
        self.num_segments = num_segments
        self.len_feature = len_feature

        self.feature_path = self.data_path
        split_path = os.path.join(list_dir, "{}_{}.list".format(cfg["list_prefix"], self.mode))
        with open(split_path, "r", encoding="utf-8") as split_file:
            self.vid_list = [line.split() for line in split_file]

        if self.mode == "Train":
            idx = cfg["normal_split_idx"]
            if is_normal is True:
                self.vid_list = self.vid_list[idx:]
            elif is_normal is False:
                self.vid_list = self.vid_list[:idx]
            else:
                assert is_normal is None
                print("Please sure is_normal = [True/False]")
                self.vid_list = []

    def __len__(self):
        return len(self.vid_list)

    def __getitem__(self, index):
        data_, label = self.get_data(index)
        return data_, label

    def get_data(self, index):
        vid_name = self.vid_list[index][0]
        label = 0 if self.normal_marker in vid_name else 1

        video_feature = np.load(os.path.join(self.feature_path, vid_name)).astype(np.float32)

        if self.mode == "Train":
            new_feature = np.zeros((self.num_segments, self.len_feature)).astype(np.float32)

            sample_index = np.linspace(0, video_feature.shape[0], self.num_segments + 1, dtype=np.uint16)

            for i in range(len(sample_index) - 1):
                if sample_index[i] == sample_index[i + 1]:
                    new_feature[i, :] = video_feature[sample_index[i], :]
                else:
                    new_feature[i, :] = video_feature[sample_index[i] : sample_index[i + 1], :].mean(0)

            video_feature = new_feature

        return video_feature, label
