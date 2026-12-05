"""Protocol tests with a small deterministic fake env; no physics assumptions."""
import csv
import numpy as np
from magswarm.evaluation import EVAL_SEEDS, FINAL_SEEDS, baseline_seeds, evaluate, evaluate_episode, summarize, write_csv


class Space:
    shape = (4,)
    def contains(self, action):
        return action.shape == self.shape and np.all(np.abs(action) <= 1)


class FakeEnv:
    action_space = Space()
    def reset(self, seed):
        self.seed, self.t = seed, 0
        return None, {'is_success': False}
    def step(self, action):
        self.t += 1
        success = self.seed % 2 == 0 and self.t == 2
        return None, 1.0 if success else -1.0, success, self.t == 3, {'is_success': success, 'energy': 2.0, 'distance': 0.0 if success else 10.0}


def policy(env, obs):
    return np.zeros(4)


def test_protocol_seeds():
    assert EVAL_SEEDS == baseline_seeds(0)
    assert len(set(s for k in range(5) for s in baseline_seeds(k))) == 100
    assert not set(FINAL_SEEDS) & set(EVAL_SEEDS)


def test_success_return_and_truncation():
    rows = evaluate(FakeEnv(), policy, [0, 1])
    assert rows[0]['pasos_hasta_exito'] == 2 and rows[0]['terminated'] == 1
    assert rows[1]['pasos_hasta_exito'] is None and rows[1]['truncated'] == 1
    assert rows[0]['energia_media'] == 2
    assert summarize(rows, 5000) == {'pasos': 5000, 'exito': 50., 'recompensa_media': -1.5}
    _, trace = evaluate_episode(FakeEnv(), policy, 1, trace=True)
    assert len(trace) == 3 and trace[-1]['retorno_acumulado'] == -3


def test_csv(tmp_path):
    path = tmp_path / 'curve.csv'
    row = summarize(evaluate(FakeEnv(), policy, [0, 1]), 5000)
    write_csv(path, [row], append=True)
    write_csv(path, [dict(row, pasos=10000)], append=True)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert [r['pasos'] for r in rows] == ['5000', '10000']
    assert list(rows[0]) == ['pasos', 'exito', 'recompensa_media']
