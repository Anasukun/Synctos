import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvTemporalGraphical(nn.Module):
    """
    The basic module for applying a graph convolution.
    """
    def __init__(self, in_channels, out_channels, kernel_size, t_kernel_size=1, t_stride=1, t_padding=0, t_dilation=1, bias=True):
        super().__init__()
        
        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(
            in_channels,
            out_channels * kernel_size,
            kernel_size=(t_kernel_size, 1),
            padding=(t_padding, 0),
            stride=(t_stride, 1),
            dilation=(t_dilation, 1),
            bias=bias)

    def forward(self, x, A):
        assert A.size(0) == self.kernel_size
        
        x = self.conv(x)
        n, kc, t, v = x.size()
        x = x.view(n, self.kernel_size, kc//self.kernel_size, t, v)
        
        x = torch.einsum('nkctv,kvw->nctw', (x, A))
        
        return x.contiguous()


class st_gcn_block(nn.Module):
    """
    Applies a spatial temporal graph convolution over an input graph sequence.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dropout=0, residual=True):
        super().__init__()

        assert len(kernel_size) == 2
        assert kernel_size[0] % 2 == 1
        padding = ((kernel_size[0] - 1) // 2, 0)

        self.gcn = ConvTemporalGraphical(in_channels, out_channels, kernel_size[1])

        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                (kernel_size[0], 1),
                (stride, 1),
                padding,
            ),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout, inplace=True),
        )

        if not residual:
            self.residual = lambda x: 0
        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, A):
        res = self.residual(x)
        x = self.gcn(x, A)
        x = self.tcn(x) + res
        return self.relu(x)


class STGCN(nn.Module):
    """
    Spatial Temporal Graph Convolutional Networks.
    N, C, T, V, M
    """
    def __init__(self, in_channels, num_class, graph_args, edge_importance_weighting=True, dropout=0.2, **kwargs):
        super().__init__()
        
        # Load graph
        # For simplicity, passing adjacency matrix A directly or creating via graph_args
        from bim_graph.graph_definition import get_adjacency_matrix
        A = get_adjacency_matrix()
        
        self.register_buffer('A', torch.tensor(A, dtype=torch.float32, requires_grad=False))

        spatial_kernel_size = A.shape[0]
        temporal_kernel_size = 9
        kernel_size = (temporal_kernel_size, spatial_kernel_size)
        
        self.data_bn = nn.BatchNorm1d(in_channels * A.shape[1])

        self.st_gcn_networks = nn.ModuleList((
            st_gcn_block(in_channels, 64, kernel_size, 1, dropout=dropout, residual=False),
            st_gcn_block(64, 64, kernel_size, 1, dropout=dropout),
            st_gcn_block(64, 64, kernel_size, 1, dropout=dropout),
            st_gcn_block(64, 128, kernel_size, 2, dropout=dropout),
            st_gcn_block(128, 128, kernel_size, 1, dropout=dropout),
            st_gcn_block(128, 128, kernel_size, 1, dropout=dropout),
            st_gcn_block(128, 256, kernel_size, 2, dropout=dropout),
            st_gcn_block(256, 256, kernel_size, 1, dropout=dropout),
            st_gcn_block(256, 256, kernel_size, 1, dropout=dropout),
        ))

        # Edge importance weighting
        if edge_importance_weighting:
            self.edge_importance = nn.ParameterList([
                nn.Parameter(torch.ones(self.A.size()))
                for i in self.st_gcn_networks
            ])
        else:
            self.edge_importance = [1] * len(self.st_gcn_networks)

        # Classifier
        self.fcn = nn.Conv2d(256, num_class, kernel_size=1)

    def forward(self, x):
        # x is N, C, T, V, M
        N, C, T, V, M = x.size()
        x = x.permute(0, 4, 3, 1, 2).contiguous() # N, M, V, C, T
        x = x.view(N * M, V * C, T)
        x = self.data_bn(x)
        x = x.view(N, M, V, C, T)
        x = x.permute(0, 1, 3, 4, 2).contiguous() # N, M, C, T, V
        x = x.view(N * M, C, T, V)

        # forward
        for gcn, importance in zip(self.st_gcn_networks, self.edge_importance):
            x = gcn(x, self.A * importance)

        # global pooling
        x = F.avg_pool2d(x, x.size()[2:])
        x = x.view(N, M, -1, 1, 1).mean(dim=1)

        # prediction
        x = self.fcn(x)
        x = x.view(x.size(0), -1)

        return x

class LightweightStaticSTGCN(STGCN):
    """
    A shallower version for static signs (8-16 frames).
    """
    def __init__(self, in_channels, num_class, graph_args, edge_importance_weighting=True, dropout=0.35, **kwargs):
        super().__init__(
            in_channels,
            num_class,
            graph_args,
            edge_importance_weighting,
            dropout=dropout,
            **kwargs,
        )
        
        # Override networks for a lighter model
        from bim_graph.graph_definition import get_adjacency_matrix
        A = get_adjacency_matrix()
        spatial_kernel_size = A.shape[0]
        temporal_kernel_size = 5 # smaller temporal kernel
        kernel_size = (temporal_kernel_size, spatial_kernel_size)
        
        self.st_gcn_networks = nn.ModuleList((
            st_gcn_block(in_channels, 64, kernel_size, 1, dropout=dropout, residual=False),
            st_gcn_block(64, 64, kernel_size, 1, dropout=dropout),
            st_gcn_block(64, 128, kernel_size, 2, dropout=dropout),
            st_gcn_block(128, 128, kernel_size, 1, dropout=dropout),
            st_gcn_block(128, 256, kernel_size, 2, dropout=dropout)
        ))
        
        if edge_importance_weighting:
            self.edge_importance = nn.ParameterList([
                nn.Parameter(torch.ones(self.A.size()))
                for i in self.st_gcn_networks
            ])


class CompactMotionSTGCN(STGCN):
    """
    Smaller ST-GCN for CPU-friendly grouped motion retraining.
    Keeps the same graph-convolution structure and tensor contract as STGCN.
    """
    def __init__(self, in_channels, num_class, graph_args=None, edge_importance_weighting=True, dropout=0.25, **kwargs):
        super().__init__(in_channels, num_class, graph_args, edge_importance_weighting, dropout=dropout, **kwargs)

        from bim_graph.graph_definition import get_adjacency_matrix
        A = get_adjacency_matrix()
        spatial_kernel_size = A.shape[0]
        temporal_kernel_size = 7
        kernel_size = (temporal_kernel_size, spatial_kernel_size)

        self.st_gcn_networks = nn.ModuleList((
            st_gcn_block(in_channels, 32, kernel_size, 1, dropout=dropout, residual=False),
            st_gcn_block(32, 32, kernel_size, 1, dropout=dropout),
            st_gcn_block(32, 64, kernel_size, 2, dropout=dropout),
            st_gcn_block(64, 64, kernel_size, 1, dropout=dropout),
            st_gcn_block(64, 128, kernel_size, 2, dropout=dropout),
            st_gcn_block(128, 128, kernel_size, 1, dropout=dropout),
        ))

        if edge_importance_weighting:
            self.edge_importance = nn.ParameterList([
                nn.Parameter(torch.ones(self.A.size()))
                for _ in self.st_gcn_networks
            ])
        else:
            self.edge_importance = [1] * len(self.st_gcn_networks)

        self.fcn = nn.Conv2d(128, num_class, kernel_size=1)


class TinyMotionSTGCN(STGCN):
    """
    Very small ST-GCN for CPU-only retraining experiments.
    """
    def __init__(self, in_channels, num_class, graph_args=None, edge_importance_weighting=True, dropout=0.30, **kwargs):
        super().__init__(in_channels, num_class, graph_args, edge_importance_weighting, dropout=dropout, **kwargs)

        from bim_graph.graph_definition import get_adjacency_matrix
        A = get_adjacency_matrix()
        spatial_kernel_size = A.shape[0]
        temporal_kernel_size = 5
        kernel_size = (temporal_kernel_size, spatial_kernel_size)

        self.st_gcn_networks = nn.ModuleList((
            st_gcn_block(in_channels, 16, kernel_size, 1, dropout=dropout, residual=False),
            st_gcn_block(16, 32, kernel_size, 2, dropout=dropout),
            st_gcn_block(32, 64, kernel_size, 2, dropout=dropout),
            st_gcn_block(64, 64, kernel_size, 1, dropout=dropout),
        ))

        if edge_importance_weighting:
            self.edge_importance = nn.ParameterList([
                nn.Parameter(torch.ones(self.A.size()))
                for _ in self.st_gcn_networks
            ])
        else:
            self.edge_importance = [1] * len(self.st_gcn_networks)

        self.fcn = nn.Conv2d(64, num_class, kernel_size=1)
