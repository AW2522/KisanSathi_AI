"""The detector must read both config formats: single EfficientNet (E1-E5) and ensemble members (E6-E8)."""

from utils import disease_detector as dd

OLD = {"architecture": "efficientnet_b0", "img_size": 224, "resize": 256, "tta": True}
NEW = {"members": [{"arch": "convnext_tiny", "weights": "convnext_tiny.pt", "img_size": 288, "resize": 320, "weight": 0.7},
                   {"arch": "efficientnet_b0", "weights": "efficientnet_b0.pt", "img_size": 224, "resize": 256, "weight": 0.3}],
       "views": ["center", "center_flip"]}


def test_old_config_is_one_member():
    m = dd.members(OLD)
    assert len(m) == 1 and m[0]["arch"] == "efficientnet_b0" and m[0]["weights"] == dd.WEIGHTS_PATH.name
    assert dd.views(OLD) == ["center", "center_flip"]
    assert dd.views({**OLD, "tta": False}) == ["center"]


def test_new_config_members_and_views():
    assert [m["arch"] for m in dd.members(NEW)] == ["convnext_tiny", "efficientnet_b0"]
    assert dd.views(NEW) == ["center", "center_flip"]


def test_view_tensor_shapes_and_flip():
    from PIL import Image
    img = Image.new("RGB", (400, 300), "green")
    img.putpixel((0, 150), (255, 0, 0))
    for view in ("center", "full", "center_flip", "full_flip"):
        assert tuple(dd.view_tensor(img, view, 288, 320).shape) == (1, 3, 288, 288)
    a, b = dd.view_tensor(img, "full", 64, 72), dd.view_tensor(img, "full_flip", 64, 72)
    assert (a.flip(dims=[3]) - b).abs().max() < 1e-6


def test_both_architectures_build():
    for arch in ("efficientnet_b0", "convnext_tiny"):
        net = dd.build_network(arch, 39)
        assert sum(p.numel() for p in net.parameters()) > 1e6
        assert dd._cam_layer(net) is not None
