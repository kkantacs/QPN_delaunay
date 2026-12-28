"""Train and test the models of an experiment from the command line.

    python run.py n4            main comparison, n = 4
    python run.py n5            main comparison, n = 5
    python run.py sweep_n4      number of trainable parameters, n = 4
    python run.py n4 --test     test the trained models again, without training
    python run.py n4 --lr-search
"""
import argparse
import os

import torch

from qpn import EXPERIMENTS, lr_search, test_experiment, train_experiment
from qpn.report import summary

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('experiment', choices=EXPERIMENTS)
    parser.add_argument('--test', action='store_true', help='only test the models that are already trained')
    parser.add_argument('--lr-search', action='store_true', help='repeat the learning-rate search instead')
    parser.add_argument('--threads', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument('--verbose', action='store_true', help='print every epoch')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.lr_search:
        if args.experiment == 'sweep_n4':
            parser.error('the sweep uses the fixed learning rates found for n4')
        lr_search(args.experiment)
    else:
        if not args.test:
            train_experiment(args.experiment, verbose=args.verbose)
        print(summary(test_experiment(args.experiment)).to_string(index=False))
