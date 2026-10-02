# Implementing the Graph-Persistent Transformer

This guide provides a modular blueprint for retrofitting an existing Transformer with a continuous-memory Read/Write head. By isolating the modules, you can test the graph topology, the attention fusion, and the training loop independently before integrating them into your main model pipeline.

## 1. Core Concepts & Definitions

Before diving into the code, we must strictly define the mathematical and structural paradigms we are implementing:

*   **Fast Pathway (Working Memory):** The standard self-attention mechanism operating on the current context window $X \in \mathbb{R}^{n \times d_{model}}$. This handles syntax, grammar, and immediate token-to-token reasoning.
*   **Slow Pathway (Long-Term Memory):** A cross-attention adapter layer. It uses the sequence $X$ as the Query, and a retrieved sub-graph of node embeddings $G \in \mathbb{R}^{m \times d_{model}}$ as the Keys and Values.
*   **Adjacency Masking ($M_{adj}$):** A binary or continuous matrix $M_{adj} \in \mathbb{R}^{n \times m}$ ensuring that the Slow Pathway respects graph topology. If node $A$ is not connected to node $B$, their attention score is forced to $-\infty$.
*   **Elastic Weight Consolidation (EWC):** A regularization technique used during the Write Head's update phase. It prevents catastrophic forgetting by anchoring the updated weights to the pre-trained weights using the Fisher Information Matrix $F$. The loss penalty is calculated as:
    $$ L_{ewc} = \frac{\lambda}{2} \sum_i F_i (\theta_i - \theta_{i,0})^2 $$

---

## Module 1: The Graph Topology Manager

This module manages the non-parametric state. It handles node embeddings, topological relationships (edges), and generates the localized adjacency masks required by the Slow Pathway. 

**File:** `graph_manager.py`

```python
import torch
import networkx as nx

class KnowledgeGraphState:
    def __init__(self, d_model):
        self.d_model = d_model
        self.graph = nx.DiGraph()
        # Dictionary mapping node_id to its embedding tensor
        self.node_embeddings = {} 

    def add_node(self, node_id, embedding):
        """Adds a new entity node to the persistent state."""
        assert embedding.shape == (self.d_model,), "Embedding must match d_model"
        self.graph.add_node(node_id)
        self.node_embeddings[node_id] = embedding

    def add_edge(self, source_id, target_id, relation_weight=1.0):
        """Creates a topological link between entities."""
        self.graph.add_edge(source_id, target_id, weight=relation_weight)

    def retrieve_subgraph(self, anchor_ids, k_hops=1):
        """
        Retrieves a k-hop neighborhood around anchor nodes.
        Returns:
            nodes_tensor: Tensor of shape (num_nodes, d_model)
            adj_matrix: Tensor of shape (num_nodes, num_nodes)
        """
        subgraph_nodes = set()
        for anchor in anchor_ids:
            if anchor in self.graph:
                # Get k-hop neighborhood
                neighborhood = nx.single_source_shortest_path_length(self.graph, anchor, cutoff=k_hops)
                subgraph_nodes.update(neighborhood.keys())
        
        subgraph_nodes = list(subgraph_nodes)
        if not subgraph_nodes:
            return torch.empty(0, self.d_model), torch.empty(0, 0)

        # Build Tensors
        nodes_tensor = torch.stack([self.node_embeddings[n] for n in subgraph_nodes])
        
        # Build Adjacency Matrix
        sub_g = self.graph.subgraph(subgraph_nodes)
        adj_numpy = nx.adjacency_matrix(sub_g, nodelist=subgraph_nodes).todense()
        adj_matrix = torch.tensor(adj_numpy, dtype=torch.float32)
        
        return nodes_tensor, adj_matrix
```

---

## Module 2: The Dual-Pathway Attention Layer

This module replaces your standard `nn.MultiheadAttention` layer. It computes the Fast Pathway using frozen base weights, computes the Slow Pathway using adapter weights, and fuses them.

**File:** `dual_attention.py`

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class DualPathwayAttention(nn.Module):
    def __init__(self, d_model, heads):
        super().__init__()
        self.d_model = d_model
        self.heads = heads
        self.d_k = d_model // heads
        
        # --- Fast Pathway (Standard Self-Attention) ---
        self.W_q_f = nn.Linear(d_model, d_model)
        self.W_k_f = nn.Linear(d_model, d_model)
        self.W_v_f = nn.Linear(d_model, d_model)
        
        # --- Slow Pathway (Graph Cross-Attention Adapter) ---
        self.W_q_s = nn.Linear(d_model, d_model)
        self.W_k_s = nn.Linear(d_model, d_model)
        self.W_v_s = nn.Linear(d_model, d_model)
        
        # --- Fusion Layer ---
        self.W_o = nn.Linear(d_model * 2, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, graph_nodes=None, adj_mask=None):
        batch, seq_len, _ = x.size()
        
        # 1. Fast Pathway (Self-Attention)
        q_f = self.W_q_f(x).view(batch, seq_len, self.heads, self.d_k).transpose(1, 2)
        k_f = self.W_k_f(x).view(batch, seq_len, self.heads, self.d_k).transpose(1, 2)
        v_f = self.W_v_f(x).view(batch, seq_len, self.heads, self.d_k).transpose(1, 2)
        
        scores_f = torch.matmul(q_f, k_f.transpose(-2, -1)) / (self.d_k ** 0.5)
        attn_f = F.softmax(scores_f, dim=-1)
        out_f = torch.matmul(attn_f, v_f).transpose(1, 2).contiguous().view(batch, seq_len, self.d_model)
        
        # 2. Slow Pathway (Graph-Attention)
        if graph_nodes is not None and graph_nodes.size(1) > 0:
            _, num_nodes, _ = graph_nodes.size()
            q_s = self.W_q_s(x).view(batch, seq_len, self.heads, self.d_k).transpose(1, 2)
            k_s = self.W_k_s(graph_nodes).view(batch, num_nodes, self.heads, self.d_k).transpose(1, 2)
            v_s = self.W_v_s(graph_nodes).view(batch, num_nodes, self.heads, self.d_k).transpose(1, 2)
            
            scores_s = torch.matmul(q_s, k_s.transpose(-2, -1)) / (self.d_k ** 0.5)
            
            # Apply topological mask if provided
            if adj_mask is not None:
                scores_s = scores_s.masked_fill(adj_mask == 0, float('-inf'))
                
            attn_s = F.softmax(scores_s, dim=-1)
            out_s = torch.matmul(attn_s, v_s).transpose(1, 2).contiguous().view(batch, seq_len, self.d_model)
        else:
            # Fallback if no graph data is retrieved
            out_s = torch.zeros_like(out_f)
            
        # 3. Fusion Pipeline
        fused = torch.cat([out_f, out_s], dim=-1)
        fused_proj = self.W_o(fused)
        
        return self.norm(x + fused_proj)
```

---

## Module 3: Continuous Update & EWC (The Write Head)

This module handles the parameter freezing and the training loop for updating the graph state without destroying base weights.

**File:** `trainer.py`

```python
import torch
import torch.nn as nn

class MemoryUpdater:
    def __init__(self, model, ewc_lambda=400.0):
        self.model = model
        self.ewc_lambda = ewc_lambda
        self.base_weights = {}
        self.fisher_matrix = {}
        
        self._freeze_fast_pathway()
        
    def _freeze_fast_pathway(self):
        """Freezes core Transformer weights, leaving only the Slow adapter and Fusion."""
        for name, param in self.model.named_parameters():
            if "_f" in name: # Matches W_q_f, W_k_f, W_v_f
                param.requires_grad = False
                
    def register_ewc_anchors(self, dataloader, loss_fn):
        """Approximates the Fisher Information Matrix for EWC."""
        # Store original weights
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.base_weights[name] = param.data.clone()
                self.fisher_matrix[name] = torch.zeros_like(param.data)
                
        # Calculate Fisher Diagonal (Simplified mock-up)
        self.model.eval()
        for batch in dataloader:
            self.model.zero_grad()
            inputs, targets = batch
            outputs = self.model(inputs)
            loss = loss_fn(outputs, targets)
            loss.backward()
            
            for name, param in self.model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    self.fisher_matrix[name] += param.grad.data ** 2
                    
        # Normalize Fisher
        for name in self.fisher_matrix:
            self.fisher_matrix[name] /= len(dataloader)

    def calculate_ewc_loss(self):
        """Calculates the EWC penalty to add to the main loss."""
        loss_ewc = 0
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.fisher_matrix:
                fisher = self.fisher_matrix[name]
                base_param = self.base_weights[name]
                loss_ewc += (fisher * (param - base_param) ** 2).sum()
        return (self.ewc_lambda / 2) * loss_ewc
```

---

## Module 4: Unit Tests

Run these tests to ensure dimensions match and gradients only flow where intended.

**File:** `test_graph_transformer.py`

```python
import unittest
import torch
from dual_attention import DualPathwayAttention
from graph_manager import KnowledgeGraphState

class TestGraphTransformer(unittest.TestCase):
    
    def setUp(self):
        self.batch_size = 2
        self.seq_len = 16
        self.d_model = 64
        self.heads = 4
        
        self.attention = DualPathwayAttention(self.d_model, self.heads)
        self.graph = KnowledgeGraphState(self.d_model)
        
    def test_forward_pass_dimensions(self):
        # Mock Input
        x = torch.rand(self.batch_size, self.seq_len, self.d_model)
        
        # Mock Graph Data (e.g., 5 nodes retrieved)
        num_nodes = 5
        graph_nodes = torch.rand(self.batch_size, num_nodes, self.d_model)
        
        # Mock Adjacency Mask [batch, heads, seq, nodes]
        adj_mask = torch.ones(self.batch_size, self.heads, self.seq_len, num_nodes)
        
        output = self.attention(x, graph_nodes, adj_mask)
        
        # Output must strictly match original input shape
        self.assertEqual(output.shape, (self.batch_size, self.seq_len, self.d_model))
        
    def test_gradient_flow_isolation(self):
        # Freeze fast pathway
        for name, param in self.attention.named_parameters():
            if "_f" in name:
                param.requires_grad = False
                
        x = torch.rand(self.batch_size, self.seq_len, self.d_model)
        graph_nodes = torch.rand(self.batch_size, 5, self.d_model)
        
        out = self.attention(x, graph_nodes)
        loss = out.sum()
        loss.backward()
        
        # Assert fast pathway has NO gradients
        self.assertIsNone(self.attention.W_q_f.weight.grad)
        
        # Assert slow pathway and fusion HAVE gradients
        self.assertIsNotNone(self.attention.W_q_s.weight.grad)
        self.assertIsNotNone(self.attention.W_o.weight.grad)

if __name__ == '__main__':
    unittest.main()