import torch
import pytest

from luna_open.anatomical_routing import build_anatomical_routing, complete_vertex_labels


def test_surface_distance_does_not_jump_to_nearby_disconnected_sheet():
    vertices = torch.tensor([[0., 0, 0], [2., 0, 0], [0., 3, 0],
                             [0., 0, .01], [1., 0, .01], [0., 1, .01]])
    faces = torch.tensor([[0, 1, 2], [3, 4, 5]])
    labels = torch.tensor([0, 2, 3, 4, 4, 4])
    before = labels.clone()
    completed, repairs = complete_vertex_labels(labels, vertices, faces)
    assert completed.tolist() == [2, 2, 3, 4, 4, 4]
    assert repairs == (dict(vertex=0, source_vertex=1, distance_m=2., label_id=2),)
    torch.testing.assert_close(labels, before)


def test_missing_chain_uses_original_seeds_and_rejects_disconnected_missing_component():
    vertices = torch.tensor([[0., 0, 0], [1., 0, 0], [2., 0, 0], [3., 0, 0]])
    faces = torch.tensor([[0, 1, 2], [1, 2, 3]])
    completed, repairs = complete_vertex_labels(torch.tensor([4, 0, 0, 5]), vertices, faces)
    assert completed.tolist() == [4, 4, 5, 5]
    assert [r['source_vertex'] for r in repairs] == [0, 3]
    with pytest.raises(ValueError, match='no labelled seed'):
        complete_vertex_labels(torch.tensor([0, 0, 0, 5]), vertices,
                               torch.tensor([[0, 1, 2]]))


def test_equal_distances_have_stable_source_vertex_tie_break():
    vertices = torch.tensor([[0., 0, 0], [-1., 0, 0], [1., 0, 0]])
    labels = torch.tensor([0, 6, 2])
    a, _ = complete_vertex_labels(labels, vertices, torch.tensor([[0, 1, 2]]))
    b, _ = complete_vertex_labels(labels, vertices, torch.tensor([[2, 1, 0]]))
    assert a.tolist() == b.tolist() == [6, 6, 2]


def test_query_transfer_preserves_order_and_omits_empty_parts(monkeypatch):
    import luna_open.anatomical_routing as routing
    labels = torch.tensor([1, 0, 3, 2])
    monkeypatch.setattr(routing, 'anatomical_tables', lambda *args, **kwargs:
                        (labels, None, None, ['unlabelled', 'head', 'hand', 'neck']))
    vertices = torch.tensor([[0., 0, 0], [.1, 0, 0], [1., 0, 0], [2., 0, 0]])
    faces = torch.tensor([[0, 1, 2], [1, 2, 3]])
    indices = torch.tensor([2, 1, 0, 2])
    result = build_anatomical_routing('unused', vertices, faces, indices)
    assert result.part_names == ('head', 'neck')
    assert result.gaussian_part_ids.tolist() == [1, 0, 0, 1]
    assert result.query_vertex_indices.tolist() == indices.tolist()
    assert result.repairs[0]['part'] == 'head'
    assert labels.tolist() == [1, 0, 3, 2]
    direct = build_anatomical_routing('unused', vertices, faces)
    assert direct.part_names == ('head', 'hand', 'neck')
    with pytest.raises(ValueError, match='mapping'):
        build_anatomical_routing('unused', vertices, faces, torch.tensor([4]))
