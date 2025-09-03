import os
import json
import pandas as pd
import numpy as np
from tqdm import tqdm

def collect_statistics(data_roots, domain_name, action_key="action", state_key="observation.state"):
    action_list = []
    state_list = []

    # 遍历所有 parquet 文件
    data_folder = os.path.join(data_roots, domain_name, "data", "chunk-000")
    for root, dirs, files in os.walk(data_folder):
        for file in files:
            if file.endswith(".parquet"):
                parquet_path = os.path.join(root, file)
                try:
                    data = pd.read_parquet(parquet_path)
                    # 假设 data[action_key] 是 [N, D] 或 [N, 1, D]
                    print(data)
                    actions = np.array(data[action_key].tolist())
                    if actions.ndim == 3:  # [N, 1, D]
                        actions = actions[:, 0, :]
                    states = np.array(data[state_key].tolist())
                    if states.ndim == 3:
                        states = states[:, 0, :]
                    action_list.append(actions)
                    state_list.append(states)
                except Exception as e:
                    print(f"Error reading {parquet_path}: {e}")

    # 合并所有数据
    all_actions = np.concatenate(action_list, axis=0)
    all_states = np.concatenate(state_list, axis=0)

    # 统计 joint
    joint_mean = all_actions.mean(axis=0).tolist()
    joint_std = all_actions.std(axis=0).tolist()
    state_mean = all_states.mean(axis=0).tolist()
    state_std = all_states.std(axis=0).tolist()

    # 统计 delta_joint
    delta_actions = all_actions[1:] - all_actions[:-1]
    delta_mean = delta_actions.mean(axis=0).tolist()
    delta_std = delta_actions.std(axis=0).tolist()
    print("delta_actions min/max:", delta_actions.min(), delta_actions.max())
    print("delta_actions mean/std:", delta_mean, delta_std)
    print("all action 10", all_actions[:10])

    return {
        f"{domain_name}_joint": {"mean": joint_mean, "std": joint_std},
        f"{domain_name}_delta_joint": {"mean": delta_mean, "std": delta_std},
        f"{domain_name}_state_joint": {"mean": state_mean, "std": state_std},
    }

if __name__ == "__main__":
    # 修改为你的数据路径和 domain 名称
    data_roots = "/home/agx/jedata"
    domain_name = "test_0807a_modified"

    stats = collect_statistics(data_roots, domain_name)
    print(json.dumps(stats, indent=2))