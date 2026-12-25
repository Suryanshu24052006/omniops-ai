import numpy as np

from dl_model.cam import cam_from_features, overlay


def test_cam_peaks_where_class_evidence_is() -> None:
    feats = np.zeros((4, 7, 7), dtype=np.float32)
    feats[2, 1, 5] = 10.0                     # channel 2 fires top-right
    feats[0, 5, 1] = 10.0                     # channel 0 fires bottom-left
    w = np.zeros((3, 4), dtype=np.float32)
    w[1, 2] = 1.0                             # class 1 relies on channel 2 only
    cam = cam_from_features(feats, w, class_idx=1)
    assert cam.shape == (224, 224) and 0.0 <= cam.min() and cam.max() <= 1.0
    y, x = np.unravel_index(cam.argmax(), cam.shape)
    assert y < 112 and x > 112                # top-right quadrant, not bottom-left


def test_negative_evidence_is_clipped() -> None:
    feats = np.ones((2, 7, 7), dtype=np.float32)
    w = np.array([[-1.0, -1.0]], dtype=np.float32)
    assert cam_from_features(feats, w, 0).max() == 0.0


def test_overlay_shape() -> None:
    from PIL import Image
    img = Image.new("L", (200, 200), 128)
    assert overlay(img, np.zeros((224, 224), dtype=np.float32)).size == (224, 224)
