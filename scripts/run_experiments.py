"""Run the four primary methods on the same three seeds, sequentially."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', choices=['MNIST', 'CIFAR10'], default='MNIST')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--max-epochs', type=int, default=10)
    parser.add_argument('--nStart', type=int, default=None)
    parser.add_argument('--nQuery', type=int, default=None)
    parser.add_argument('--nEnd', type=int, default=None)
    parser.add_argument('--rounds', type=int, default=0)
    parser.add_argument('--path', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    defaults = (500, 500, 5000) if args.data == 'CIFAR10' else (100, 100, 1000)
    for key, value in zip(('nStart', 'nQuery', 'nEnd'), defaults):
        if getattr(args, key) is None:
            setattr(args, key, value)
    root = Path(__file__).resolve().parents[1]
    model = 'mlp' if args.data == 'MNIST' else 'resnet'
    for seed in args.seeds:
        for alg in ['rand', 'entropy', 'coreset', 'badge']:
            output = args.output.resolve() / f'{args.data}_{model}_{alg}_seed{seed}'
            command = [sys.executable, str(root / 'run.py'), '--data', args.data,
                       '--model', model, '--alg', alg, '--seed', str(seed),
                       '--device', args.device, '--max-epochs', str(args.max_epochs),
                       '--nStart', str(args.nStart), '--nQuery', str(args.nQuery),
                       '--nEnd', str(args.nEnd), '--rounds', str(args.rounds),
                       '--path', str(args.path.resolve()), '--output', str(output)]
            checkpoint = output / 'checkpoint.pt'
            if args.resume and checkpoint.exists():
                command += ['--resume', str(checkpoint)]
            subprocess.run(command, cwd=root, check=True)


if __name__ == '__main__':
    main()
