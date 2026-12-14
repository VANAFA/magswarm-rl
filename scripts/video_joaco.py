"""Record a deterministic evaluation episode using the existing MagSwarm renderer.

Run from the repository root, e.g.:
    .venv/bin/python scripts/video_joaco.py manual_reach
    .venv/bin/python scripts/video_joaco.py ppo_propio --train-seed 3 --robot-scale 4 --gif --out stages/07_informe_defensa/output/videos

ppo_propio loads runs/ppo_propio_s<seed>.pt (scripts/ppo_propio.py writes it) and acts with the actor's mean, as in
its evaluation. --gif writes an animated GIF with Pillow instead of an MP4 (no FFmpeg needed; 10 frames a second,
every other control step, still in real time).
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
CASES = ('manual_reach', 'sac', 'sac_her', 'sac_sparse', 'ppo_propio', 'manual_gather3', 'manual_gather5')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=CASES)
    parser.add_argument('--seed', type=int, help='Environment seed (default 1000 for reach, 10000 for gather)')
    parser.add_argument('--train-seed', type=int, choices=range(5), default=0)
    parser.add_argument('--robot-scale', type=float, default=1.0,
                        help='Draw robots this many times bigger (drawing only); adds _x<scale> to the file name')
    parser.add_argument('--gif', action='store_true', help='Write an animated GIF with Pillow instead of an MP4')
    parser.add_argument('--out', help='Output folder, relative to the repository root (default: %(default)s)',
                        default=str(OUT.relative_to(ROOT)))
    args = parser.parse_args()
    manual = args.case.startswith('manual_')
    gather = args.case.startswith('manual_gather')
    task = 'gather' if gather else 'reach'
    seed = args.seed if args.seed is not None else (10000 if gather else 1000)
    cfg, model_path = {}, None
    ppo = args.case == 'ppo_propio'
    if manual:
        kwargs = {'n_particles': int(args.case[-1])} if gather else {}
    elif ppo:
        kwargs = {}  # scripts/ppo_propio.py trains on make_env('reach') with its defaults
        model_path = ROOT / 'runs' / f'ppo_propio_s{args.train_seed}.pt'
        if not model_path.is_file():
            raise FileNotFoundError(f'{model_path} (run scripts/ppo_propio.py --semilla {args.train_seed})')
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
        **({'robot_scale': args.robot_scale} if args.robot_scale != 1 else {}),
    })
    stem = f'{args.case}_env{seed}' + ('' if manual else f'_s{args.train_seed}')
    if args.robot_scale != 1:
        stem += f'_x{args.robot_scale:g}'
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    ext = 'gif' if args.gif else 'mp4'
    output = out / f'{stem}.{ext}'
    metadata = out / f'{stem}.json'
    temp = out / f'{stem}.part.{ext}'
    if any(p.exists() for p in (output, metadata, temp)):
        raise FileExistsError(f'Existing recording: {stem}; choose another seed or archive it first')
    env = make_env(task, physics=PhysicsParams(**cfg.get('physics', {})), **kwargs)
    process = None
    try:
        if ppo:
            import sys
            import gymnasium as gym
            import torch
            sys.path.insert(0, str(ROOT / 'scripts'))
            from ppo_propio import ActorCritico
            torch.set_num_threads(2)
            flat = gym.spaces.flatten_space(env.observation_space)
            net = ActorCritico(flat.shape[0], env.action_space.shape[0])
            net.load_state_dict(torch.load(model_path, map_location='cpu'))
            net.eval()

            def policy(o):
                x = 2.0 * (gym.spaces.flatten(env.observation_space, o) - flat.low) / (flat.high - flat.low) - 1.0
                with torch.no_grad():  # the actor's mean, unclipped as in training (the rig clips to [-1, 1])
                    return net.actor(torch.as_tensor(x, dtype=torch.float32)).numpy()
        elif not manual:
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
        frames = []

        class GifSink:  # the same interface the loop uses for FFmpeg's stdin
            def write(self, data):
                frames.append(np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3))

            def close(self):
                pass

        if args.gif:
            sink = GifSink()
        else:
            process = subprocess.Popen([
            'ffmpeg', '-hide_banner', '-loglevel', 'error', '-n',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
            '-framerate', str(fps), '-i', '-', '-an', '-c:v', 'libx264',
            '-threads', '2', '-pix_fmt', 'yuv420p', '-crf', '20',
            '-movflags', '+faststart', str(temp),
            ], stdin=subprocess.PIPE)
            sink = process.stdin
        sink.write(frame.tobytes())
        steps, total = 0, 0.0
        success = bool(info['is_success'])
        success_step = 0 if success else None
        terminated = truncated = False
        while not (terminated or truncated):
            if ppo:
                action = policy(obs)
            else:
                action = BASELINES[task](env) if manual else model.predict(obs, deterministic=True)[0]
            action = np.asarray(action, dtype=np.float32)
            if not ppo and not env.action_space.contains(action):
                raise ValueError(f'Invalid action: {action}')
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            total += float(reward)
            if info['is_success'] and success_step is None:
                success_step = steps
            sink.write(np.ascontiguousarray(env.render(), dtype=np.uint8).tobytes())
        sink.close()
        if args.gif:
            from PIL import Image
            shown = frames[::2] + ([frames[-1]] if len(frames) % 2 == 0 else [])
            pics = [Image.fromarray(f).quantize(colors=128, dither=Image.Dither.NONE) for f in shown]
            pics[0].save(temp, format='GIF', save_all=True, append_images=pics[1:], loop=0,
                         duration=[int(2000 / fps)] * (len(pics) - 1) + [2000], optimize=True)
        elif process.wait() != 0:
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
