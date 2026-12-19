"""Run comparable active learning experiments with one shared configuration."""
import argparse
import math
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', choices=['MNIST', 'CIFAR10'], default='MNIST')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--algorithms', nargs='+',
                        choices=['rand', 'entropy', 'coreset', 'badge', 'bald', 'herding',
                                 'acquisition', 'decal', 'decal-no-classifier'],
                        default=['rand', 'entropy', 'coreset', 'badge', 'bald', 'acquisition'])
    parser.add_argument('--model', choices=['mlp', 'lin', 'resnet', 'vgg'], default=None)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--aug', type=int, choices=[0, 1], default=None)
    parser.add_argument('--nEmb', type=int, default=128)
    parser.add_argument('--n-drop', type=int, default=20)
    parser.add_argument('--max-epochs', type=int, default=50)
    parser.add_argument('--trunc', type=int, default=10000)
    parser.add_argument('--nStart', type=int, default=None)
    parser.add_argument('--nQuery', type=int, default=None)
    parser.add_argument('--nEnd', type=int, default=None)
    parser.add_argument('--rounds', type=int, default=0)
    parser.add_argument('--val-per-round', type=int, default=None)
    parser.add_argument('--acq-hidden', type=int, default=32)
    parser.add_argument('--acq-lr', type=float, default=0.0003)
    parser.add_argument('--acq-temperature', type=float, default=1.0)
    parser.add_argument('--acq-baseline-decay', type=float, default=0.9)
    parser.add_argument('--acq-ppo-epochs', type=int, default=5)
    parser.add_argument('--acq-clip-eps', type=float, default=0.1)
    parser.add_argument('--acq-target-kl', type=float, default=0.01)
    parser.add_argument('--ocil-hidden', type=int, default=32)
    parser.add_argument('--ocil-lr', type=float, default=0.001)
    parser.add_argument('--ocil-epochs', type=int, default=10)
    parser.add_argument('--ocil-replay-size', type=int, default=2048)
    parser.add_argument('--ocil-minibatch', type=int, default=64)
    parser.add_argument('--ocil-warmup-rounds', type=int, default=3)
    parser.add_argument('--ocil-objective', choices=['classification', 'regression'],
                        default='classification',
                        help='acquisition learner objective')
    parser.add_argument('--ocil-prior',
                        choices=['badge', 'entropy', 'entropy-topk', 'uniform'],
                        default=None,
                        help='acquisition prior (default: entropy)')
    parser.add_argument('--ocil-top-k', type=int, default=100,
                        help='candidate count for the entropy-topk prior')
    parser.add_argument('--ocil-guidance-power', type=float, default=None,
                        help='power applied to classifier guidance (default: 1.0)')
    parser.add_argument('--ocil-virtual-lr', type=float, default=None,
                        help='virtual last-layer SGD learning rate (default: 0.01)')
    parser.add_argument('--ocil-virtual-steps', type=int, default=1)
    parser.add_argument('--ocil-target', choices=['median', 'sign'], default=None,
                        help='binary target rule (default: sign)')
    parser.add_argument('--ocil-floor', type=float, default=0.2)
    parser.add_argument('--ocil-exploration', type=float, default=0.1)
    parser.add_argument('--ocil-selection', choices=['badge'], default='badge')
    parser.add_argument('--ocil-use-labeled-distance', type=int, choices=[0, 1], default=1)
    parser.add_argument('--ocil-utility', choices=['full-batch-loo', 'sequential-prefix'],
                        default='full-batch-loo')
    parser.add_argument('--ocil-batch-context', choices=['none', 'gradient-summary'],
                        default=None)
    parser.add_argument('--ocil-reference', choices=['archive', 'future', 'historical-cross'], default='archive')
    parser.add_argument('--ocil-future-rounds', type=int, default=3)
    parser.add_argument('--ocil-history-states', type=int, default=3)
    parser.add_argument('--ocil-observe-per-query', action='store_true')
    parser.add_argument('--mmd-eval', action='store_true')
    parser.add_argument('--mmd-dim', type=int, default=256)
    parser.add_argument('--mmd-bandwidth', type=float, default=7.0)
    parser.add_argument('--path', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.mmd_dim < 2 or not math.isfinite(args.mmd_bandwidth) or args.mmd_bandwidth <= 0:
        parser.error('Invalid MMD dimension/bandwidth')
    if args.ocil_observe_per_query and (args.ocil_utility != 'sequential-prefix' or
            args.ocil_reference != 'archive' or any(a != 'decal' for a in args.algorithms)):
        parser.error('--ocil-observe-per-query requires DECAL sequential-prefix archive')
    if args.ocil_virtual_steps < 1 or (args.ocil_virtual_steps > 1 and
            'decal' in args.algorithms and args.ocil_utility != 'sequential-prefix'):
        parser.error('Multiple virtual steps require DECAL sequential-prefix')
    if args.ocil_batch_context is None:
        args.ocil_batch_context = ('gradient-summary'
                                   if args.ocil_utility == 'sequential-prefix' else 'none')
    if args.ocil_future_rounds < 1 or (args.ocil_reference == 'future' and
            (args.ocil_utility != 'sequential-prefix' or any(a != 'decal' for a in args.algorithms))):
        parser.error('Future reference requires DECAL sequential-prefix and positive future rounds')
    if args.ocil_history_states < 1 or (args.ocil_reference == 'historical-cross' and
            (args.ocil_utility != 'sequential-prefix' or any(a != 'decal' for a in args.algorithms))):
        parser.error('Historical reference requires DECAL sequential-prefix and positive history states')
    if ((args.ocil_utility, args.ocil_batch_context) not in
            (('full-batch-loo', 'none'), ('sequential-prefix', 'gradient-summary'))):
        parser.error('Invalid --ocil-utility/--ocil-batch-context combination')
    if (args.ocil_utility == 'sequential-prefix'
            and (args.ocil_objective != 'classification'
                 or args.ocil_target not in (None, 'sign'))):
        parser.error('Sequential DECAL requires classification and sign targets')
    if args.val_per_round is None:
        # Share the same validation partition and label cost across this run group.
        args.val_per_round = 2 if 'acquisition' in args.algorithms else 0
    if args.n_drop < 2:
        parser.error('n-drop must be >= 2')
    if not 0 <= args.dropout < 1:
        parser.error('dropout must be in [0, 1)')
    if any(alg in ('bald', 'acquisition') for alg in args.algorithms) and args.dropout <= 0:
        parser.error('BALD/acquisition require --dropout > 0')
    defaults = (500, 500, 5000) if args.data == 'CIFAR10' else (100, 20, 1000)
    for key, value in zip(('nStart', 'nQuery', 'nEnd'), defaults):
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.val_per_round < 0 or args.val_per_round >= args.nQuery:
        parser.error('--val-per-round must be nonnegative and less than --nQuery')
    if 'decal' in args.algorithms and args.val_per_round != 0:
        parser.error('DECAL requires --val-per-round 0')
    if 'decal-no-classifier' in args.algorithms and args.val_per_round != 0:
        parser.error('DECAL w/o Classifier requires --val-per-round 0')
    if 'acquisition' in args.algorithms:
        if args.val_per_round < 1:
            parser.error('acquisition requires --val-per-round > 0')
    if (args.acq_hidden < 1 or args.acq_lr <= 0 or args.acq_temperature <= 0
            or not 0 <= args.acq_baseline_decay < 1
            or args.acq_ppo_epochs < 1 or not 0 < args.acq_clip_eps < 1
            or not math.isfinite(args.acq_target_kl) or args.acq_target_kl <= 0):
        parser.error('Invalid acquisition hyperparameters')
    if (args.ocil_hidden < 1 or args.ocil_epochs < 1 or args.ocil_replay_size < 1
            or args.ocil_minibatch < 1 or args.ocil_warmup_rounds < 0
            or args.ocil_top_k < 1
            or not math.isfinite(args.ocil_lr) or args.ocil_lr <= 0
            or not math.isfinite(args.ocil_floor) or not 0 <= args.ocil_floor <= 1
            or not math.isfinite(args.ocil_exploration)
            or not 0 <= args.ocil_exploration <= 1):
        parser.error('Invalid DECAL hyperparameters')
    if ((args.ocil_guidance_power is not None
         and (not math.isfinite(args.ocil_guidance_power)
              or args.ocil_guidance_power < 0))
            or (args.ocil_virtual_lr is not None
                and (not math.isfinite(args.ocil_virtual_lr)
                     or args.ocil_virtual_lr <= 0))):
        parser.error('Invalid DECAL guidance/virtual-utility hyperparameters')
    if (any(alg in ('decal', 'decal-no-classifier') for alg in args.algorithms)
            and args.ocil_prior == 'entropy-topk'
            and args.ocil_top_k < math.floor(
                (1.0 - args.ocil_exploration) * args.nQuery
            )):
        parser.error('--ocil-top-k must cover the entropy-topk exploitation quota')
    if 'decal-no-classifier' in args.algorithms:
        if args.ocil_objective != 'classification':
            parser.error('DECAL w/o Classifier has no acquisition objective')
        if args.ocil_prior not in (None, 'entropy', 'entropy-topk'):
            parser.error(
                'DECAL w/o Classifier requires --ocil-prior entropy or entropy-topk'
            )
        if args.ocil_guidance_power not in (None, 0, 0.0):
            parser.error('DECAL w/o Classifier requires --ocil-guidance-power 0')
        if 'decal' in args.algorithms and args.ocil_guidance_power is None:
            args.ocil_guidance_power = 0.0
    if args.aug is None:
        args.aug = int(args.data == 'CIFAR10')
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
                       '--aug', str(args.aug), '--nEmb', str(args.nEmb), '--n-drop', str(args.n_drop),
                       '--trunc', str(args.trunc),
                       '--val-per-round', str(args.val_per_round),
                       '--acq-hidden', str(args.acq_hidden), '--acq-lr', str(args.acq_lr),
                       '--acq-temperature', str(args.acq_temperature),
                       '--acq-baseline-decay', str(args.acq_baseline_decay),
                       '--acq-ppo-epochs', str(args.acq_ppo_epochs),
                       '--acq-clip-eps', str(args.acq_clip_eps),
                       '--acq-target-kl', str(args.acq_target_kl),
                       '--ocil-hidden', str(args.ocil_hidden), '--ocil-lr', str(args.ocil_lr),
                       '--ocil-epochs', str(args.ocil_epochs),
                       '--ocil-replay-size', str(args.ocil_replay_size),
                       '--ocil-minibatch', str(args.ocil_minibatch),
                       '--ocil-warmup-rounds', str(args.ocil_warmup_rounds),
                       '--ocil-objective', args.ocil_objective,
                       '--ocil-top-k', str(args.ocil_top_k),
                       '--ocil-floor', str(args.ocil_floor),
                       '--ocil-exploration', str(args.ocil_exploration),
                       '--ocil-selection', args.ocil_selection,
                       '--ocil-use-labeled-distance', str(args.ocil_use_labeled_distance),
                       '--ocil-utility', args.ocil_utility,
                       '--ocil-batch-context', args.ocil_batch_context,
                       '--ocil-reference', args.ocil_reference,
                       '--ocil-future-rounds', str(args.ocil_future_rounds),
                       '--ocil-history-states', str(args.ocil_history_states),
                       '--ocil-virtual-steps', str(args.ocil_virtual_steps),
                       '--mmd-dim', str(args.mmd_dim), '--mmd-bandwidth', str(args.mmd_bandwidth),
                       '--path', str(args.path.resolve()), '--output', str(output)]
            if args.ocil_observe_per_query:
                command.append('--ocil-observe-per-query')
            if args.mmd_eval or alg == 'herding':
                command.append('--mmd-eval')
            for flag, value in (
                    ('--ocil-prior', args.ocil_prior),
                    ('--ocil-guidance-power', args.ocil_guidance_power),
                    ('--ocil-virtual-lr', args.ocil_virtual_lr),
                    ('--ocil-target', args.ocil_target)):
                if value is not None:
                    command.extend([flag, str(value)])
            checkpoint = output / 'checkpoint.pt'
            if args.resume and checkpoint.exists():
                command += ['--resume', str(checkpoint)]
            subprocess.run(command, cwd=root, check=True)


if __name__ == '__main__':
    main()
