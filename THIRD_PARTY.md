# Related software and data

The public files under `external/` implement the study's input adaptation, frozen-feature displacement readout, and matched-window scoring. Obtain upstream models and their assets separately under the respective authors' terms.

| Component used in the study | Source and scope |
|---|---|
| EqNIO | Jayanth et al., *EqNIO: Subequivariant Neural Inertial Odometry*, ICLR 2025. The single-pelvis experiment adapted the O(2)/TLIO configuration at [commit 97b7a60](https://github.com/RoyinaJayanth/EqNIO/tree/97b7a60a5e5cc8f0132bba343c83de114211f827). The BSD notice bundled with its TLIO dataloader explicitly applies to that component. Upstream training and model code must be obtained from its authors. |
| IMUCoCo | Zhou et al., *IMUCoCo: Enabling Flexible On-Body IMU Placement for Human Pose Estimation and Activity Recognition*, UIST 2025. The study used the frozen encoder at [commit d7dd17c](https://github.com/cmusmashlab/IMUCoCo/tree/d7dd17c70abccfc63935ce9e25452c6d312df630) with a displacement readout fit on Kuopio training windows. Its source bears a GPL-3.0-or-later notice. Obtain model assets from the upstream authors. [Publication](https://doi.org/10.1145/3746059.3747695) |
| Earlier IPIN whole-body estimator | The study retrained an adaptation of the earlier model for comparison. The original implementation is available from the [authors' repository](https://github.com/GrEenzzi/Anthropometric-Prior-Enhanced-Pedestrian-Inertial-Localization) and its [software archive](https://doi.org/10.5281/zenodo.21394287). Refer to that archive for its GPL license. [Conference paper](https://doi.org/10.1109/IPIN72673.2026.11772465) |
| Kuopio walking measurements | Lavikainen et al., *Gait data from 51 healthy participants with motion capture, inertial measurement units, and computer vision*, Data in Brief 56, 110841 (2024). Individuals' recordings and anthropometric measurements are supplied by the data authors under CC BY 4.0. [Dataset v1.0.0](https://doi.org/10.5281/zenodo.10559504) · [Article](https://doi.org/10.1016/j.dib.2024.110841) |

The released scripts use Python libraries through their public APIs. Upstream model implementations, pretrained or trained weights, raw participant records, and licensed body-model assets are obtained separately where needed. [SMPL asset provider](https://smpl.is.tue.mpg.de/)
