import numpy as np

# MediaPipe Holistic node indices relevant to BIM recognition
# Left Hand: 21 nodes
# Right Hand: 21 nodes
# Upper Body Pose: selected nodes
# Face: selected nodes for facial grammar

NODE_NAMES = [
    # Right Hand (0-20)
    "RH_WRIST", "RH_THUMB_CMC", "RH_THUMB_MCP", "RH_THUMB_IP", "RH_THUMB_TIP",
    "RH_INDEX_FINGER_MCP", "RH_INDEX_FINGER_PIP", "RH_INDEX_FINGER_DIP", "RH_INDEX_FINGER_TIP",
    "RH_MIDDLE_FINGER_MCP", "RH_MIDDLE_FINGER_PIP", "RH_MIDDLE_FINGER_DIP", "RH_MIDDLE_FINGER_TIP",
    "RH_RING_FINGER_MCP", "RH_RING_FINGER_PIP", "RH_RING_FINGER_DIP", "RH_RING_FINGER_TIP",
    "RH_PINKY_MCP", "RH_PINKY_PIP", "RH_PINKY_DIP", "RH_PINKY_TIP",
    
    # Left Hand (21-41)
    "LH_WRIST", "LH_THUMB_CMC", "LH_THUMB_MCP", "LH_THUMB_IP", "LH_THUMB_TIP",
    "LH_INDEX_FINGER_MCP", "LH_INDEX_FINGER_PIP", "LH_INDEX_FINGER_DIP", "LH_INDEX_FINGER_TIP",
    "LH_MIDDLE_FINGER_MCP", "LH_MIDDLE_FINGER_PIP", "LH_MIDDLE_FINGER_DIP", "LH_MIDDLE_FINGER_TIP",
    "LH_RING_FINGER_MCP", "LH_RING_FINGER_PIP", "LH_RING_FINGER_DIP", "LH_RING_FINGER_TIP",
    "LH_PINKY_MCP", "LH_PINKY_PIP", "LH_PINKY_DIP", "LH_PINKY_TIP",
    
    # Pose (42-49)
    "NOSE", "LEFT_EYE", "RIGHT_EYE", 
    "LEFT_SHOULDER", "RIGHT_SHOULDER",
    "LEFT_ELBOW", "RIGHT_ELBOW", "TORSO_REFERENCE"
]

NUM_NODES = len(NODE_NAMES)

# Define inward edges (towards center/root)
INWARD_EDGES = [
    # Right Hand Fingers to Wrist
    (1, 0), (2, 1), (3, 2), (4, 3), # Thumb
    (5, 0), (6, 5), (7, 6), (8, 7), # Index
    (9, 0), (10, 9), (11, 10), (12, 11), # Middle
    (13, 0), (14, 13), (15, 14), (16, 15), # Ring
    (17, 0), (18, 17), (19, 18), (20, 19), # Pinky
    
    # Left Hand Fingers to Wrist
    (22, 21), (23, 22), (24, 23), (25, 24), # Thumb
    (26, 21), (27, 26), (28, 27), (29, 28), # Index
    (30, 21), (31, 30), (32, 31), (33, 32), # Middle
    (34, 21), (35, 34), (36, 35), (37, 36), # Ring
    (38, 21), (39, 38), (40, 39), (41, 40), # Pinky
    
    # Pose connections (Arms to Shoulders to Torso)
    (0, 48),  # RH_WRIST (0) to RIGHT_ELBOW (48)
    (48, 46), # RIGHT_ELBOW (48) to RIGHT_SHOULDER (46)
    (21, 47), # LH_WRIST (21) to LEFT_ELBOW (47)
    (47, 45), # LEFT_ELBOW (47) to LEFT_SHOULDER (45)
    
    # Shoulders to Torso Reference
    (45, 49), # LEFT_SHOULDER to TORSO
    (46, 49), # RIGHT_SHOULDER to TORSO
    
    # Face to Nose
    (43, 42), # LEFT_EYE to NOSE
    (44, 42)  # RIGHT_EYE to NOSE
]

# Outward edges are the reverse of inward edges
OUTWARD_EDGES = [(j, i) for (i, j) in INWARD_EDGES]

# Self links
SELF_LINKS = [(i, i) for i in range(NUM_NODES)]

def get_adjacency_matrix():
    """Returns A0, A1, A2 as defined for ST-GCN."""
    A0 = np.zeros((NUM_NODES, NUM_NODES))
    A1 = np.zeros((NUM_NODES, NUM_NODES))
    A2 = np.zeros((NUM_NODES, NUM_NODES))
    
    for i, j in SELF_LINKS:
        A0[i, j] = 1
        
    for i, j in INWARD_EDGES:
        A1[j, i] = 1 # i is target, j is source
        
    for i, j in OUTWARD_EDGES:
        A2[j, i] = 1
        
    # Normalize matrices
    def normalize(A):
        Dl = np.sum(A, 0)
        num_node = A.shape[0]
        Dn = np.zeros((num_node, num_node))
        for i in range(num_node):
            if Dl[i] > 0:
                Dn[i, i] = Dl[i] ** (-1)
        return np.dot(A, Dn)
        
    A0 = normalize(A0)
    A1 = normalize(A1)
    A2 = normalize(A2)
    
    ADJACENCY_MATRIX = np.stack((A0, A1, A2))
    return ADJACENCY_MATRIX
