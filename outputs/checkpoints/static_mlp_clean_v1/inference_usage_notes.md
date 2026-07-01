# Inference Usage Notes

This folder contains the finalized static sign language model (Static MLP v1) which successfully resolved the zero-tensor corruption and A-class overprediction anomaly.

## How to use for Inference

When building an inference pipeline with this model, the input landmarks **must** be preprocessed exactly as follows:

1. **Target Extract**: Extract Pose (33), Left Hand (21), and Right Hand (21) using MediaPipe Holistic, flattening it into a (75, 3) array.
2. **Subset**: Subset to exactly 50 nodes (Left Hand 21, Right Hand 21, Pose [11,12,13,14,15,16,23,24]).
3. **Corruption Filter**: Check if both hands are fully zeros. If true, DROP the sample. It is invalid.
4. **Handedness Normalization**:
   - If ONLY the Left Hand is present, mirror its X-coordinates (x = -x) and place it into the Right Hand slot.
   - If ONLY the Right Hand is present, leave it as the canonical hand.
   - If BOTH hands are present, do nothing (preserve two-handed signs).
5. **Center & Normalize**: Center the active landmarks around the origin (0,0,0) and scale the max absolute distance to 1.0.
6. **Geometric Feature (Wrist-Relative Distance)**: For every node, compute its Euclidean distance to its respective wrist node. Append this as the 4th channel. The final shape per frame must be `(50, 4)`.
7. **Flatten**: The MLP takes a flattened 1D array of size `50 * 4 = 200`.

Load the checkpoint `static_mlp_best.pth` and pass the flattened tensor to achieve >97% F1 performance.
