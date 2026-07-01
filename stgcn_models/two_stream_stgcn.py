import torch
import torch.nn as nn
from stgcn_models.stgcn import STGCN, LightweightStaticSTGCN

class TwoStreamSTGCN(nn.Module):
    """
    Two-stream Spatial Temporal Graph Convolutional Network.
    Stream 1: Joint Coordinates
    Stream 2: Bone Vectors (or Velocity)
    Late fusion via logits summation.
    """
    def __init__(self, in_channels, num_class, graph_args, is_static=False, **kwargs):
        super().__init__()
        
        if is_static:
            self.joint_stream = LightweightStaticSTGCN(in_channels, num_class, graph_args, **kwargs)
            self.bone_stream = LightweightStaticSTGCN(in_channels, num_class, graph_args, **kwargs)
        else:
            self.joint_stream = STGCN(in_channels, num_class, graph_args, **kwargs)
            self.bone_stream = STGCN(in_channels, num_class, graph_args, **kwargs)

    def forward(self, x_joint, x_bone):
        # Compute logits for both streams
        out_joint = self.joint_stream(x_joint)
        out_bone = self.bone_stream(x_bone)
        
        # Late fusion (summation)
        return out_joint + out_bone
