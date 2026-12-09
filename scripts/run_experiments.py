"""Run comparable active learning experiments with one shared configuration."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', choices=['MNIST', 'CIFAR10'], default='MNIST')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--algorithms', nargs='+',
                        choices=['rand', 'entropy', 'coreset', 'badge', 'bald', 'batchbald',
                                 'acquisition'],
                        default=['rand', 'entropy', 'coreset', 'badge', 'bald', 'batchbald', 'acquisition'])
    parser.add_argument('--model', choices=['mlp', 'lin', 'resnet', 'vgg'], default=None)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--nEmb', type=int, default=128)
    parser.add_argument('--n-drop', type=int, default=20)
    parser.add_argument('--joint-samples', type=int, default=1000)
    parser.add_argument('--max-epochs', type=int, default=50)
    parser.add_argument('--trunc', type=int, default=-1)
    parser.add_argument('--nStart', type=int, default=None)
    parser.add_argument('--nQuery', type=int, default=None)
    parser.add_argument('--nEnd', type=int, default=None)
    parser.add_argument('--rounds', type=int, default=0)
    parser.add_argument('--val-per-round', type=int, default=None)
    parser.add_argument('--acq-hidden', type=int, default=32)
    parser.add_argument('--acq-lr', type=float, default=0.001)
    parser.add_argument('--acq-temperature', type=float, default=1.0)
    parser.add_argument('--acq-baseline-decay', type=float, default=0.9)
    parser.add_argument('--path', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.val_per_round is None:
        # Share the same validation partition and label cost across this run group.
        args.val_per_round = 2 if 'acquisition' in args.algorithms else 0
    if args.n_drop < 2 or args.joint_samples < args.n_drop or args.joint_samples % args.n_drop:
        parser.error('Require n-drop >= 2 and joint-samples >= n-drop, divisible by n-drop')
    if not 0 <= args.dropout < 1:
        parser.error('dropout must be in [0, 1)')
    if any(alg in ('bald', 'batchbald', 'acquisition') for alg in args.algorithms) and args.dropout <= 0:
        parser.error('BALD/BatchBALD/acquisition require --dropout > 0')
    defaults = (500, 500, 5000) if args.data == 'CIFAR10' else (100, 20, 1000)
    for key, value in zip(('nStart', 'nQuery', 'nEnd'), defaults):
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.val_per_round < 0 or args.val_per_round >= args.nQuery:
        parser.error('--val-per-round must be nonnegative and less than --nQuery')
    if 'acquisition' in args.algorithms:
        if args.val_per_round < 1:
            parser.error('acquisition requires --val-per-round > 0')
    if (args.acq_hidden < 1 or args.acq_lr <= 0 or args.acq_temperature <= 0
            or not 0 <= args.acq_baseline_decay < 1):
        parser.error('Invalid acquisition hyperparameters')
    root = Path(__file__).resolve().parents[1]
    model = args.model or ('mlp' if args.data == 'MNIST' else 'resnet')
    for seed in args.seeds:
        for alg in args.algorithms:
            output = args.output.resolve() / f'{args.data}_{model}_{alg}_seed{seed}'
            command = [sys.executable, str(root / 'run.py'), '--data', args.data,
                       '--model', model, '--alg', alg, '--seed', str(seed),
                       '--device', args.device, '--max-epochs', str(args.max_epochs),
                       '--nStart', str(args.nStart), '--nQuery', str(args.nQuery),
                       '--nEnd', str(args.nEnd), '--rounds', str(args.rounds),
                       '--lr', str(args.lr), '--dropout', str(args.dropout),
                       '--nEmb', str(args.nEmb), '--n-drop', str(args.n_drop),
                       '--joint-samples', str(args.joint_samples), '--trunc', str(args.trunc),
                       '--val-per-round', str(args.val_per_round),
                       '--acq-hidden', str(args.acq_hidden), '--acq-lr', str(args.acq_lr),
                       '--acq-temperature', str(args.acq_temperature),
                       '--acq-baseline-decay', str(args.acq_baseline_decay),
                       '--path', str(args.path.resolve()), '--output', str(output)]
            checkpoint = output / 'checkpoint.pt'
            if args.resume and checkpoint.exists():
                command += ['--resume', str(checkpoint)]
            subprocess.run(command, cwd=root, check=True)


if __name__ == '__main__':
    main()
