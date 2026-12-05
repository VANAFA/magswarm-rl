import numpy as np
from magswarm.physics import PhysicsParams
from magswarm.tasks import ReachTask, GatherTask


def test_reach_dense_sparse_same_success():
    dense = ReachTask(PhysicsParams())
    sparse = ReachTask(PhysicsParams(), sparse=True)
    achieved = np.array([[0., 0.], [3., 4.], [6., 0.]])
    desired = np.zeros_like(achieved)
    assert np.array_equal(dense.is_success(achieved, desired), [True, True, False])
    assert np.array_equal(sparse.is_success(achieved, desired), dense.is_success(achieved, desired))
    assert np.allclose(dense.compute_reward(achieved, desired), [1., .75, -.3])
    assert np.array_equal(sparse.compute_reward(achieved, desired), [0., 0., -1.])
    assert np.all(sparse.compute_reward(achieved, achieved) == 0)


def test_gather_proxy_is_not_all_inside():
    task = GatherTask(PhysicsParams())
    # 1 robot outside the circle, but small RMS and acceptable centroid.
    pos = np.array([[48.,50.], [52.,50.], [50.,48.], [50.,52.], [71.,50.]])
    goal = np.array([50.,50.,20.])
    assert task.is_success(task.achieved_goal(pos), goal)
    assert task.metrics(pos, goal)['fraction_inside'] == .8
