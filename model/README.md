# Common pelvic velocity estimator

The seven-node network takes one independently initialized window at a time. Three experts estimate the same three-dimensional velocity of the Pelvis1–4 optical marker centroid. The pelvis expert pools its own node. Each side expert pools the nodes on its side plus the pelvis when available. All experts receive a masked global motion feature.

## Run

From the repository root, with Python 3.10 or later and PyTorch installed, run `python demo_model.py`. The smoke test uses synthetic tensors, random weights and one CPU thread. It checks the observation masks, normalized fusion weights, trainable parameter counts, field routes and the matched-output identity between H and A supplied with zero standardized lengths.

```python
from model import build_model

net = build_model("H").eval()
# Output of net(x, node_available, prior, prior_available):
# velocity [batch, time, 3], expert_velocity [batch, time, expert, 3],
# available [batch, time], expert_available and fusion_weights [batch, time, expert].
```

## Input contract

- `x` is a floating-point tensor of shape `[batch, 200, 7, 6]`. In node order, the seven IMUs are pelvis, left thigh, right thigh, left shank, right shank, left foot and right foot. The six channels are gravity-removed acceleration (x, y, z; originally m/s²) and angular rate (x, y, z; originally rad/s) obtained from changes in the vendor orientation. Both are in the aligned frame and standardized per node and channel using training data.
- `node_available` is a boolean tensor of shape `[batch, 200, 7]`. A missing interval is indicated explicitly. A step with no available expert returns an unavailable flag and NaN velocity.
- `prior` is a floating-point tensor of shape `[batch, 8]`. The stored field order is height, mass, sex, total leg length, left thigh length, right thigh length, left shank length, right shank length. A/H/G use height and the four segment-length slots. Height and segment lengths are recorded in metres before training-set standardization. Supply availability separately in the boolean tensor `prior_available` of shape `[batch, 8]`.
- The returned velocity is standardized. For velocity in m/s, multiply its three components by the training velocity standard deviations and add the corresponding training means. For a trajectory, average predictions on overlapping intervals, then integrate once with the actual interval durations from the reference start. The networks return the contribution coefficients used in the weighted sum.

## Arms

| Architecture key | Use of personal measurements |
|---|---|
| A | Height shared; measured thigh and shank lengths assigned to the corresponding side. |
| H | Same routes and availability indicators as A; all four numerical standardized segment lengths set to zero at the encoder. |
| G | Height shared; all four measured segment lengths broadcast to each expert. |
| B | Same network as A, trained with flagged node loss on segment draws. |
| B_mean | Same training augmentation as B; all five active numerical measurements are set to their TRAIN means. |
| E_person and E_mean | The early modulation uses measured dimensions or standardized TRAIN means. Both retain the late personal branch. Use `build_model("E_mean", seed=23)` to select the reported early-layer initialization stream; set the ordinary PyTorch training seed separately. |

A, H and G were independently trained under matching seeds for the reported results. The smoke test pairs their weights to check the implementation of the numerical intervention. Released architecture code initializes a new model; model weights and the prepared Kuopio input tensor store are separate experimental assets.

## Source identity

[provenance.json](provenance.json) maps the public files to archived source paths and SHA-256 digests. The shared encoder, expert heads and fusion in `base.py` are copied verbatim. The inherited side-specific, broadcast and early-conditioning models use package-relative imports. `arms.py` preserves the frozen H intervention and supplies a portable architecture factory, replacing the archive loader's dependencies on original server paths, training manifests and checkpoints.

For the public packaging check, all seven architecture keys were compared with the frozen model definitions using matching random initializations (seed 23) and identical synthetic CPU inputs. Parameter tensors and all returned forward tensors agreed at zero tolerance. This compares implementations, not trained-model accuracy.
