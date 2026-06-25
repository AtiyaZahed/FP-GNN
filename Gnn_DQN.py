import torch
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Data, Batch

class GNNDeepQNetwork(nn.Module):
    def __init__(self, n_node_features, n_actions):
        super(GNNDeepQNetwork, self).__init__()
        # Graph Convolution Layers
        self.conv1 = GCNConv(n_node_features, 64)
        self.conv2 = GCNConv(64, 64)
        
        # Fully connected layers to map graph features to action values
        self.fc1 = nn.Linear(64, 32)
        self.fc2 = nn.Linear(32, n_actions)

        self.optimizer = optim.Adam(self.parameters(), lr=0.003)
        self.loss = nn.MSELoss()
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, data):
        # x: Node features [num_nodes, features]
        # edge_index: Graph connectivity [2, num_edges]
        x, edge_index = data.x, data.edge_index
        
        # Graph Message Passing
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        
        # Global pooling to get a single graph representation
        # Or, if choosing a specific node, skip pooling and use node-level features
        x = global_mean_pool(x, data.batch) 
        
        x = F.relu(self.fc1(x))
        actions = self.fc2(x)
        return actions