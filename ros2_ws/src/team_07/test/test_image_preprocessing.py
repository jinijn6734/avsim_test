import numpy as np
import pytest

from team_07.image_preprocessing import letterbox_bgr


def test_camera_pixels_and_labels_move_together_without_color_change():
    image = np.zeros((480, 640, 3), np.uint8)
    image[100, 200] = (0, 0, 255)
    processed, geometry = letterbox_bgr(image)
    assert processed.shape == (640, 640, 3)
    assert tuple(processed[180, 200]) == (0, 0, 255)
    assert tuple(processed[0, 0]) == (114, 114, 114)
    assert geometry.top == 80 and geometry.left == 0
    values = list(map(float, geometry.transform_labels("1 0.5 0.5 0.2 0.2", "detect").split()))
    np.testing.assert_allclose(values, [1, 0.5, 0.5, 0.2, 0.15])
    values = list(map(float, geometry.transform_labels("0 0 0 1 0 1 1", "segment").split()))
    np.testing.assert_allclose(values, [0, 0, 0.125, 1, 0.125, 1, 0.875])


def test_portrait_rounding_restores_boxes_and_pose_coordinates():
    _, geometry = letterbox_bgr(np.zeros((533, 337, 3), np.uint8))
    original = np.array([[10, 20, 300, 500]], dtype=np.float32)
    scaled = original.copy()
    scaled[:, [0, 2]] = original[:, [0, 2]] * geometry.resized_width / 337 + geometry.left
    scaled[:, [1, 3]] = original[:, [1, 3]] * geometry.resized_height / 533 + geometry.top
    np.testing.assert_allclose(geometry.restore_boxes(scaled), original, atol=1e-4)
    points = np.array([[[scaled[0, 0], scaled[0, 1], 0.9], [0, 0, 0]]])
    np.testing.assert_allclose(geometry.restore_keypoints(points), [[[10, 20, 0.9], [0, 0, 0]]], atol=1e-4)


def test_rejects_malformed_labels_and_keeps_negative_examples_empty():
    _, geometry = letterbox_bgr(np.zeros((480, 640, 3), np.uint8))
    assert geometry.transform_labels("", "detect") == ""
    for row in ("0 nan 0.5 0.2 0.2", "0 0.1 0.1 0.5 0.5", "0 0.5 0.5 0 0.2"):
        with pytest.raises(ValueError):
            geometry.transform_labels(row, "detect")
