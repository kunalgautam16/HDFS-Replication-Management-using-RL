from hdfs import InsecureClient
from typing import Dict, Any, List

class HDFSBridge:

    def __init__(self, webhdfs_url: str, user: str='hdfs'):
        self.client = InsecureClient(webhdfs_url, user=user)

    def get_file_status(self, hdfs_path: str) -> Dict[str, Any]:
        return self.client.status(hdfs_path)

    def set_replication(self, hdfs_path: str, replication: int) -> bool:
        return self.client.set_replication(hdfs_path, replication)

    def get_cluster_status(self) -> Dict[str, Any]:
        return {'status': 'Not fully implemented yet (requires JMX)'}

    def sync_decisions(self, file_paths: List[str], actions: List[int]):
        if len(file_paths) != len(actions):
            raise ValueError('file_paths and actions must have the same length.')
        for path, rep in zip(file_paths, actions):
            try:
                self.set_replication(path, rep)
                print(f'Set replication of {path} to {rep}')
            except Exception as e:
                print(f'Failed to set replication for {path}: {e}')