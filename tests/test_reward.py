import numpy as np
import pytest
from hdfs_sim.env.cluster import Cluster
from hdfs_sim.env.reward import RewardConfig, compute_reward

@pytest.fixture
def cluster():
    c = Cluster(num_racks=3, nodes_per_rack=4, num_files=10, file_size_range=(2.0, 5.0), max_replication=5, rng=np.random.default_rng(42))
    c.reset()
    return c

class TestRewardBasicProperties:

    def test_reward_returns_breakdown(self, cluster):
        actions = np.full(cluster.num_files, 3)
        cluster.apply_replication_actions(actions)
        result = compute_reward(cluster)
        assert hasattr(result, 'total_reward')
        assert hasattr(result, 'storage_cost')
        assert hasattr(result, 'unavailability_penalty')
        assert hasattr(result, 'data_loss_penalty')
        assert hasattr(result, 'access_bonus')

    def test_components_are_normalized(self, cluster):
        actions = np.full(cluster.num_files, 3)
        cluster.apply_replication_actions(actions)
        result = compute_reward(cluster)
        assert 0.0 <= result.storage_cost <= 1.0
        assert 0.0 <= result.unavailability_penalty <= 1.0
        assert 0.0 <= result.data_loss_penalty <= 1.0
        assert 0.0 <= result.access_bonus <= 1.0

    def test_reward_is_finite(self, cluster):
        actions = np.full(cluster.num_files, 3)
        cluster.apply_replication_actions(actions)
        result = compute_reward(cluster)
        assert np.isfinite(result.total_reward)

class TestRewardEdgeCases:

    def test_all_files_lost_has_worst_reward(self, cluster):
        result_no_replicas = compute_reward(cluster)
        actions = np.full(cluster.num_files, 3)
        cluster.apply_replication_actions(actions)
        result_with_replicas = compute_reward(cluster)
        assert result_no_replicas.total_reward < result_with_replicas.total_reward
        assert result_no_replicas.data_loss_penalty == 1.0

    def test_no_data_loss_with_replicas(self, cluster):
        actions = np.full(cluster.num_files, 3)
        cluster.apply_replication_actions(actions)
        result = compute_reward(cluster)
        assert result.data_loss_penalty == 0.0

    def test_over_replication_increases_storage_cost(self, cluster):
        actions_low = np.full(cluster.num_files, 2)
        cluster.apply_replication_actions(actions_low)
        result_low = compute_reward(cluster)
        cluster.reset()
        actions_high = np.full(cluster.num_files, 5)
        cluster.apply_replication_actions(actions_high)
        result_high = compute_reward(cluster)
        assert result_high.storage_cost > result_low.storage_cost

    def test_single_replica_is_unavailable_risk(self, cluster):
        actions = np.full(cluster.num_files, 1)
        cluster.apply_replication_actions(actions)
        result = compute_reward(cluster)
        assert result.unavailability_penalty == 0.0

    def test_unavailability_when_under_replicated(self, cluster):
        actions = np.full(cluster.num_files, 1)
        cluster.apply_replication_actions(actions)
        for f in cluster.files.values():
            f.desired_replication = 4
        result = compute_reward(cluster)
        assert result.unavailability_penalty > 0.0

class TestRewardConfigWeights:

    def test_higher_gamma_amplifies_data_loss(self, cluster):
        config_low = RewardConfig(gamma=10.0)
        config_high = RewardConfig(gamma=100.0)
        result_low = compute_reward(cluster, config_low)
        result_high = compute_reward(cluster, config_high)
        assert result_high.total_reward < result_low.total_reward

    def test_zero_weights_eliminate_components(self, cluster):
        config = RewardConfig(alpha=0.0, beta=0.0, gamma=0.0, delta=0.0)
        result = compute_reward(cluster, config)
        assert result.total_reward == 0.0

    def test_access_bonus_with_replicated_hot_files(self, cluster):
        for f in cluster.files.values():
            f.access_frequency = 0.9
        actions = np.full(cluster.num_files, 3)
        cluster.apply_replication_actions(actions)
        config = RewardConfig(access_threshold=2)
        result = compute_reward(cluster, config)
        assert result.access_bonus > 0.5