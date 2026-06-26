from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

NSL_KDD_COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "label",
    "difficulty",
]

# Standard NSL-KDD attack family groups for multiclass experiments.
DOS_ATTACKS = {"back", "land", "neptune", "pod", "smurf", "teardrop", "mailbomb", "apache2", "processtable", "udpstorm"}
PROBE_ATTACKS = {"ipsweep", "nmap", "portsweep", "satan", "mscan", "saint"}
R2L_ATTACKS = {"ftp_write", "guess_passwd", "imap", "multihop", "phf", "spy", "warezclient", "warezmaster", "sendmail", "named", "snmpgetattack", "snmpguess", "xlock", "xsnoop", "worm"}
U2R_ATTACKS = {"buffer_overflow", "loadmodule", "perl", "rootkit", "httptunnel", "ps", "sqlattack", "xterm"}


@dataclass
class DatasetProfile:
    train_rows: int
    test_rows: int
    train_class_distribution: dict[str, int]
    test_class_distribution: dict[str, int]


def _map_attack_family(label: str) -> str:
    if label == "normal":
        return "normal"
    if label in DOS_ATTACKS:
        return "dos"
    if label in PROBE_ATTACKS:
        return "probe"
    if label in R2L_ATTACKS:
        return "r2l"
    if label in U2R_ATTACKS:
        return "u2r"
    return "unknown"


def _apply_target_mode(df: pd.DataFrame, target_mode: Literal["binary", "family"]) -> pd.DataFrame:
    out = df.copy()
    if target_mode == "binary":
        out["target"] = (out["label"] != "normal").astype(int)
    elif target_mode == "family":
        out["target"] = out["label"].map(_map_attack_family)
    else:
        raise ValueError(f"Unsupported target_mode: {target_mode}")
    return out


def load_nsl_kdd(
    train_path: str | Path,
    test_path: str | Path,
    target_mode: Literal["binary", "family"] = "binary",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(train_path, header=None, names=NSL_KDD_COLUMNS)
    test_df = pd.read_csv(test_path, header=None, names=NSL_KDD_COLUMNS)
    train_df = _apply_target_mode(train_df, target_mode)
    test_df = _apply_target_mode(test_df, target_mode)
    return train_df, test_df


def dataset_profile(train_df: pd.DataFrame, test_df: pd.DataFrame) -> DatasetProfile:
    return DatasetProfile(
        train_rows=len(train_df),
        test_rows=len(test_df),
        train_class_distribution=train_df["target"].value_counts(dropna=False).to_dict(),
        test_class_distribution=test_df["target"].value_counts(dropna=False).to_dict(),
    )
