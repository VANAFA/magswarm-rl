"""Record a deterministic evaluation episode using the existing MagSwarm renderer.

Run from the repository root, e.g.:
    .venv/bin/python scripts/video_joaco.py manual_reach
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
os.environ.setdefault('OMP_NUM_THREADS', '2')

import numpy as np
import yaml
from magswarm.env import make_env
from magswarm.physics import PhysicsParams
from magswarm.baselines import BASELINES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'stages/06_evaluacion/output/evidencias_joaco/videos'
CASES = ('manual_reach', 'sac', 'sac_her', 'sac_sparse', 'manual_gather3', 'manual_gather5')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=CASES)
    parser.add_argument('--seed', type=int, help='Environment seed (default 1000 for reach, 10000 for gather)')
    parser.add_argument('--train-seed', type=int, choices=range(5), default=0)
    args = parser.parse_args()
    manual = args.case.startswith('manual_')
    gather = args.case.startswith('manual_gather')
    task = 'gather' if gather else 'reach'
    seed = args.seed if args.seed is not None else (10000 if gather else 1000)
    cfg, model_path = {}, None
    if manual:
        kwargs = {'n_particles': int(args.case[-1])} if gather else {}
    else:
        run = ROOT / 'runs' / f'{args.case}_s{args.train_seed}'
        cfg = yaml.safe_load((run / 'config.yaml').read_text())
        if cfg['task'] != task or cfg['algo'] != args.case:
            raise ValueError('Unexpected training configuration')
        kwargs = dict(cfg['env'])
        model_path = run / 'last_model.zip'
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
    # All controllers use the same rendering options. Disable only the field-line
    # overlay for readability; this does not change physics, observations or reward.
    kwargs.update(render_mode='rgb_array', render_options={
        'style': 'dark', 'show_goal': True, 'show_field_lines': False,
    })
    stem = f'{args.case}_env{seed}' + ('' if manual else f'_s{args.train_seed}')
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / f'{stem}.mp4'
    metadata = OUT / f'{stem}.json'
    temp = OUT / f'{stem}.part.mp4'
    if any(p.exists() for p in (output, metadata, temp)):
        raise FileExistsError(f'Existing recording: {stem}; choose another seed or archive it first')
    env = make_env(task, physics=PhysicsParams(**cfg.get('physics', {})), **kwargs)
    process = None
    try:
        if not manual:
            import torch
            from stable_baselines3 import SAC
            torch.set_num_threads(2)
            # HER requires the matching environment even for loading a policy.
            model = SAC.load(model_path, env=env, device='cpu')
        obs, info = env.reset(seed=seed)
        frame = np.ascontiguousarray(env.render(), dtype=np.uint8)
        h, w, channels = frame.shape
        if channels != 3:
            raise ValueError('Expected RGB frames')
        fps = 1.0 / env.physics.control_dt
        process = subprocess.Popen([
            'ffmpeg', '-hide_banner', '-loglevel', 'error', '-n',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
            '-framerate', str(fps), '-i', '-', '-an', '-c:v', 'libx264',
            '-threads', '2', '-pix_fmt', 'yuv420p', '-crf', '20',
            '-movflags', '+faststart', str(temp),
        ], stdin=subprocess.PIPE)
        process.stdin.write(frame.tobytes())
        steps, total = 0, 0.0
        success = bool(info['is_success'])
        success_step = 0 if success else None
        terminated = truncated = False
        while not (terminated or truncated):
            action = BASELINES[task](env) if manual else model.predict(obs, deterministic=True)[0]
            action = np.asarray(action, dtype=np.float32)
            if not env.action_space.contains(action):
                raise ValueError(f'Invalid action: {action}')
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            total += float(reward)
            if info['is_success'] and success_step is None:
                success_step = steps
            process.stdin.write(np.ascontiguousarray(env.render(), dtype=np.uint8).tobytes())
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError('FFmpeg failed')
        temp.rename(output)
        result = {
            'controller': args.case, 'task': task, 'n_particles': env.n_particles,
            'environment_seed': seed, 'training_seed': None if manual else args.train_seed,
            'model': None if manual else str(model_path.relative_to(ROOT)),
            'steps': steps, 'success': success_step is not None,
            'success_step': success_step, 'return': total,
            'terminated': bool(terminated), 'truncated': bool(truncated),
            'fps': fps, 'frames': steps + 1, 'simulated_seconds': steps * env.physics.control_dt,
            'render_options': kwargs['render_options'],
        }
        metadata.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(result, indent=2))
        print(f'Video: {output.relative_to(ROOT)}')
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        if temp.exists():
            temp.unlink()
        env.close()


if __name__ == '__main__':
    main()
