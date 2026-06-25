import random

def assign_res_with_friction(self, action, task):
    """Modified assignment with Resource Jitter and Inference Penalty"""
    
    # 1. Inference Overhead: GNN processing takes time (e.g., 1-3ms)
    inference_delay = random.uniform(0.001, 0.003)
    task.duration += inference_delay 
    
    # 2. Resource Jitter: Tasks often consume +/- 10% more than requested
    jitter_factor = random.uniform(0.95, 1.15)
    real_cpu = task.CPU * jitter_factor
    real_ram = task.RAM * jitter_factor
    
    resid = action * 4
    # Check if real consumption (with jitter) fits
    if np.all(self.ResourcesTemp[resid : resid+4] >= [real_cpu, real_ram, task.disk, task.bw]):
        self.ResourcesTemp[resid : resid+4] -= [real_cpu, real_ram, task.disk, task.bw]
        return True
    return False

def get_noisy_latency(self, base_latency):
    """Simulates Network Jitter (Stochastic Latency)"""
    # Adds a 5-15% variance to the static latency table
    jitter = random.uniform(0.9, 1.1)
    return base_latency * jitter