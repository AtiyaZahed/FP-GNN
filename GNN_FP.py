import os
import string
import concurrent.futures
from collections import deque
import numpy as np
import time
import queue
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch as T
import random
import pandas as pd

# PyTorch Geometric imports for GNN
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Data, Batch

# original configuration
N = 5  # functions
W = 4  # terminals
U = 3  # edge devices
V = 2  # cloud devices
numberofEP = 5000
batch_size = 256

# resource normalized 
edge_res=[[.2, 1024/5120, 1024/10240 ,1024/4096],[.4, 512/5120, 1024/10240, 2048/4096],[.2 ,256/5120, 1024/10240, 4096/4096]]
server_res=[[.8 ,2049/5120, 10240/10240, 4096/4096],[1 ,5120/5120,10240/10240, 4096/4096]]
func_res=[[1/5, 128/5120, 128/10240, 128/4096, 10], [2/5, 256/5120, 128/10240, 256/4096 ,20], [4/5 ,128/5120 ,256/10240 ,256/4096, 40], [1/5, 100/5120 ,10/10240  ,10/4096 ,80], [2/5 ,200/5120, 20/10240, 10/4096, 160]]
func_res_runtim = [.002, .004, .008, .001, .004]
latency = [[1, 2, 1, 10, 20], [1.5, 2.5, 1.5, 10, 20], [3, 1, 2, 15, 15], [2, 2, 1, 12, 16]]

# GNN model

class GNNDeepQNetwork(nn.Module):
    def __init__(self, n_node_features, n_actions):
        super(GNNDeepQNetwork, self).__init__()
        # Graph Convolutional Layers
        self.conv1 = GCNConv(n_node_features, 64)
        self.conv2 = GCNConv(64, 64)
        
        # Output layers and to decide placement
        self.fc1 = nn.Linear(64, 32)
        self.fc2 = nn.Linear(32, n_actions)

        self.optimizer = optim.Adam(self.parameters(), lr=0.003)
        self.loss = nn.MSELoss()
        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, data):
        # x is the node feature matrix, edge_index is connectivity 
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        # Pass through Graph Convolutions
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        
        # Aggregate node features into a graph representation
        x = global_mean_pool(x, batch) 
        
        x = F.relu(self.fc1(x))
        actions = self.fc2(x)
        return actions

#  REPLAY BUFFER 

class GraphReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)

    def store(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self):
        sample = random.sample(self.buffer, batch_size)
     
        states, actions, rewards, next_states, dones = zip(*sample)
        
        state_batch = Batch.from_data_list(list(states))
        next_state_batch = Batch.from_data_list(list(next_states))
        
        return state_batch, T.tensor(actions), T.tensor(rewards, dtype=T.float), next_state_batch, dones

    def size(self):
        return len(self.buffer)

# GNN AGENT 

class GNNAgent:
    def __init__(self, n_features, n_actions, eps_dec):
        self.n_actions = n_actions
        self.epsilon = 1.0
        self.eps_min = 0.01
        self.eps_dec = eps_dec
        self.gamma = 0.99
        
        self.Q = GNNDeepQNetwork(n_features, n_actions)
        self.target_Q = copy.deepcopy(self.Q)
        self.buffer = GraphReplayBuffer()
        self.exploration = 0
        self.exploitation = 0

    def choose_action(self, graph_data):
        if np.random.random() > self.epsilon:
            graph_data = graph_data.to(self.Q.device)
            graph_data.batch = T.zeros(graph_data.x.shape[0], dtype=T.long).to(self.Q.device)
            actions = self.Q.forward(graph_data)
            action = T.argmax(actions).item()
            self.exploitation += 1
        else:
            action = np.random.randint(self.n_actions)
            self.exploration += 1
        return action

    def learn(self):
        if self.buffer.size() < batch_size:
            return

        self.Q.optimizer.zero_grad()
        states, actions, rewards, next_states, dones = self.buffer.sample()
        
        states = states.to(self.Q.device)
        next_states = next_states.to(self.Q.device)
        actions = actions.to(self.Q.device)
        rewards = rewards.to(self.Q.device)

        #  Q values for the chosen actions
        q_pred = self.Q.forward(states).gather(1, actions.unsqueeze(-1)).squeeze(-1)
        
        # Max Q values for next states from Target Network
        q_next = self.target_Q.forward(next_states).max(dim=1)[0]
        q_target = rewards + self.gamma * q_next

        loss = self.Q.loss(q_target, q_pred)
        loss.backward()
        self.Q.optimizer.step()
        
        if self.epsilon > self.eps_min:
            self.epsilon -= self.eps_dec

#  ENVIRONMENT 

class GraphEnvironment(object):
    def __init__(self, numTASK):
        self.edge_res = edge_res
        self.server_res = server_res
        # Total 5 nodes: 0,1,2 (Edge) and 3,4 (Cloud)
        # Define graph edges (Connectivity)
        self.edge_index = T.tensor([
            [0, 1, 2, 3, 4, 0, 1, 2], 
            [3, 3, 4, 4, 3, 1, 2, 0]  
        ], dtype=T.long)
        
        self.ResourcesTemp = np.array(self.edge_res + self.server_res).flatten()
        self.task_list = []
        self.numTASK = numTASK
        
    def get_graph_state(self):
        # Reshape flat resources into [Nodes, Features]
        node_features = self.ResourcesTemp.reshape(U + V, 4)
        x = T.tensor(node_features, dtype=T.float)
        return Data(x=x, edge_index=self.edge_index)

    def assign_res(self, action, task):
        resid = action * 4
        if np.all(self.ResourcesTemp[resid : resid+4] >= [task.CPU, task.RAM, task.disk, task.bw]):
            self.ResourcesTemp[resid : resid+4] -= [task.CPU, task.RAM, task.disk, task.bw]
            return True
        return False

    def release_res(self, task):
        resid = task.processordevice * 4
        self.ResourcesTemp[resid : resid+4] += [task.CPU, task.RAM, task.disk, task.bw]

