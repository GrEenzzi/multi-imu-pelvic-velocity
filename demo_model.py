"""Run the published network shapes and routing on synthetic normalized inputs."""
import torch

from model import build_model


def main():
    torch.set_num_threads(1)
    torch.manual_seed(11)
    x = torch.randn(1, 200, 7, 6)
    nodes_available = torch.ones(1, 200, 7, dtype=torch.bool)
    anthropometry = torch.randn(1, 8)
    fields_available = torch.ones(1, 8, dtype=torch.bool)
    # Exercise missing measurements while preserving their indicators in H.
    fields_available[:, 6] = False
    nodes_available[:, 20:40, 0] = False
    nodes_available[:, -1, :] = False

    models = {arm: build_model(arm).eval() for arm in ("A", "H", "G")}
    if any(sum(p.numel() for p in m.parameters()) != 74264 for m in models.values()):
        raise ValueError("Unexpected number of parameters in a primary study arm")
    # Pair weights to isolate the numerical length intervention exactly.
    models["H"].load_state_dict(models["A"].state_dict(), strict=True)
    mean_lengths = anthropometry.clone()
    mean_lengths[:, 4:8] = 0
    with torch.inference_mode():
        actual = models["H"](x, nodes_available, anthropometry, fields_available)
        expected = models["A"](x, nodes_available, mean_lengths, fields_available)
        for key in ("velocity", "expert_velocity", "fusion_weights"):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0, equal_nan=True)
        for arm, net in models.items():
            out = net(x, nodes_available, anthropometry, fields_available)
            assert out["velocity"].shape == (1, 200, 3)
            assert out["expert_velocity"].shape == (1, 200, 3, 3)
            assert out["expert_available"][0, 25].tolist() == [False, True, True]
            assert not out["available"][0, -1] and out["velocity"][0, -1].isnan().all()
            torch.testing.assert_close(out["fusion_weights"].sum(-1), out["available"].float())
            print(f"{arm}: 74,264 parameters, normalized velocity {tuple(out['velocity'].shape)}")
    assert not models["A"].route[0].any()
    assert models["A"].route[1].nonzero().flatten().tolist() == [4, 6]
    assert models["A"].route[2].nonzero().flatten().tolist() == [5, 7]
    assert models["G"].route[:, 4:8].all() and not models["G"].route[:, :4].any()
    print("Passed matched H/A outputs, sensor masking, weight sums and anatomical routes.")
    print("Synthetic inputs and randomly initialized weights; no performance metrics computed.")


if __name__ == "__main__":
    main()
