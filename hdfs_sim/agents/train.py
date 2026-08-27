import os
import argparse
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.utils import get_linear_fn
from hdfs_sim.env.hdfs_env import HDFSReplicationEnv
from hdfs_sim.env.reward import RewardConfig
from hdfs_sim.env.failure import FailureModel

def _make_env_factory(cluster_cfg, episode_cfg, reward_config_obj, failure_model, log_dir=None, seed=None):

    def _init():
        env = HDFSReplicationEnv(num_racks=cluster_cfg.get('num_racks', 3), nodes_per_rack=cluster_cfg.get('nodes_per_rack', 4), node_capacity_gb=cluster_cfg.get('node_capacity_gb', 100.0), num_files=cluster_cfg.get('num_files', 20), file_size_range=tuple(cluster_cfg.get('file_size_range', [1.0, 10.0])), max_replication=cluster_cfg.get('max_replication', 5), max_steps=episode_cfg.get('max_steps', 100), time_step_hours=episode_cfg.get('time_step_hours', 1.0), reward_config=reward_config_obj, failure_model=failure_model, seed=seed)
        if log_dir is not None:
            env = Monitor(env, log_dir)
        return env
    return _init

def train(config_path: str, total_timesteps: int, output_dir: str, n_envs: int=4):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    cluster_cfg = config.get('cluster', {})
    episode_cfg = config.get('episode', {})
    reward_cfg = config.get('reward', {})
    failure_cfg = config.get('failure', {})
    reward_config_obj = RewardConfig(**reward_cfg)
    log_dir = os.path.join(output_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)

    def _make_failure_model():
        return FailureModel(**failure_cfg)
    train_env_fns = [_make_env_factory(cluster_cfg, episode_cfg, reward_config_obj, _make_failure_model(), log_dir=log_dir, seed=i) for i in range(n_envs)]
    train_env = DummyVecEnv(train_env_fns)
    eval_log_dir = os.path.join(output_dir, 'eval_monitor')
    os.makedirs(eval_log_dir, exist_ok=True)
    eval_env = DummyVecEnv([_make_env_factory(cluster_cfg, episode_cfg, reward_config_obj, _make_failure_model(), log_dir=eval_log_dir, seed=42)])
    checkpoint_callback = CheckpointCallback(save_freq=max(10000 // n_envs, 1), save_path=os.path.join(output_dir, 'checkpoints'), name_prefix='hdfs_ppo_model')
    eval_callback = EvalCallback(eval_env, best_model_save_path=os.path.join(output_dir, 'best_model'), log_path=os.path.join(output_dir, 'eval_logs'), eval_freq=max(10000 // n_envs, 1), n_eval_episodes=20, deterministic=True, render=False)
    model = PPO('MlpPolicy', train_env, verbose=1, tensorboard_log=os.path.join(output_dir, 'tensorboard'), device='cpu', n_steps=2048, batch_size=256, n_epochs=5, learning_rate=get_linear_fn(0.0001, 1e-06, 1.0), gamma=0.99, gae_lambda=0.95, clip_range=0.1, clip_range_vf=0.1, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5, policy_kwargs=dict(net_arch=[256, 256]))
    print(f'\nStarting training for {total_timesteps} timesteps across {n_envs} parallel environments...')
    print(f'  Effective steps per update: {n_envs * 1024}')
    print(f'  Eval env: independent (separate RNG) -- 20 episodes per eval\n')
    model.learn(total_timesteps=total_timesteps, callback=[checkpoint_callback, eval_callback], progress_bar=False)
    final_model_path = os.path.join(output_dir, 'final_model')
    model.save(final_model_path)
    print(f'\nModel saved -> {final_model_path}.zip')
    train_env.close()
    eval_env.close()
    print('\nTraining complete.')
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train PPO agent for HDFS replication')
    parser.add_argument('--config', type=str, default='configs/cluster_config.yaml', help='Path to cluster config file')
    parser.add_argument('--timesteps', type=int, default=500000, help='Total training timesteps (default: 500k)')
    parser.add_argument('--output', type=str, default='ppo_agent_phase3', help='Output directory for models and logs')
    parser.add_argument('--n_envs', type=int, default=4, help='Number of parallel training environments (default: 4)')
    args = parser.parse_args()
    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), config_path)
    train(config_path, args.timesteps, args.output, args.n_envs)