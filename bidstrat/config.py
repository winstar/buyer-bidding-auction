"""
Configuration file for the Bidding strategy model.
"""

import argparse
import torch
import random
import numpy as np


def setup_seed(seed):
    """Set a random seed for reproducibility across various libraries."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def init_parser():
    """Initialize the argument parser for the script."""
    parser = argparse.ArgumentParser()

    # Data and file paths
    parser.add_argument('--data_path', default='../data/')
    parser.add_argument('--campaign_id', default='1458/', help='1458, 3358, 3386, 3427, 3476')
    parser.add_argument('--predictions_path', default='predictions/')
    parser.add_argument('--save_log_dir', default='logs/')
    parser.add_argument('--result_path', type=str, default='results/')
    parser.add_argument('--save_param_dir', default='checkpoints/')
    parser.add_argument('--load_checkpoint', type=str, default='results/1458/checkpoints', help='Path to the checkpoint directory to load the model from')

    # Training parameters
    parser.add_argument('--episodes', type=int, default=25)
    parser.add_argument('--model_name', default='FAB')
    parser.add_argument('--lr_A', type=float, default=3e-4)  # Learning rate for Agent
    parser.add_argument('--lr_C', type=float, default=3e-4)  # Learning rate for Critic
    parser.add_argument('--neuron_nums', type=list, default=[128, 64])  # Number of neurons in each layer
    parser.add_argument('--tau', type=float, default=0.0005)
    parser.add_argument('--memory_size', type=float, default=100000)
    parser.add_argument('--rl_batch_size', type=int, default=32)
    parser.add_argument('--rl_early_stop_iter', type=int, default=20)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--time_fraction', type=int, default=96)
    parser.add_argument('--input_dims', type=int, default=4)

    # Budget parameters
    parser.add_argument('--budget', type=float, default=16e6)
    parser.add_argument('--budget_para', type=int, default=2, help='2,4,8,16')  # Budget adjustment ratio

    # Reward parameters - op: scaled reward, nop: non-scaled reward, clk: use clicks as reward
    parser.add_argument('--reward_type', type=str, default='clk', help='op, nop_2.0, clk')

    args = parser.parse_args()

    return args
