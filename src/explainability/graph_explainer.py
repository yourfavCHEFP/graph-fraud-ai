"""Neighbour lookups over the precomputed neighbour matrix.

History: the first version scanned ``graph.edge_index[0] == transaction_id``
inside every request -- a pass over every edge for a value that never changes.
That moved to a startup-built dict, and now to an offline matrix shipped in
``models/production/probabilities.pt``, so serving never loads the graph at
all (see ``scripts/precompute_probabilities.py``).

NOTE ON WHAT THESE IDS REPRESENT: the graph is heterogeneous -- transaction,
card, email, device and address nodes share one node-ID space per
``src/graph/pyg_converter.py``. Neighbours are therefore NOT guaranteed to be
transaction nodes; they may be any adjacent entity node. These are graph node
indices, not ``TransactionID`` values.
"""

import torch


def build_neighbor_index(edge_index, num_nodes, limit=5):
    """First ``limit`` neighbours per source node as ``int32``, ``-1`` padded.

    Offline only: this is the one remaining pass over every edge.
    """
    index = torch.full((num_nodes, limit), -1, dtype=torch.int32)
    filled = torch.zeros(num_nodes, dtype=torch.long)

    for source, target in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        position = int(filled[source])
        if position < limit:
            index[source, position] = target
            filled[source] = position + 1

    return index


def neighbors_for_node(neighbor_index, node_index, limit=5):
    """Neighbours stored for ``node_index``, dropping ``-1`` padding."""
    row = neighbor_index[node_index][:limit].tolist()
    return [int(node) for node in row if node >= 0]
