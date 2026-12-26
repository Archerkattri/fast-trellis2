from io import BytesIO

import torch

from o_voxel.io.vxz import read_vxz, read_vxz_info, write_vxz


def test_vxz_chunk_offsets_and_round_trip():
    coords = torch.tensor([[0, 0, 0], [8, 0, 0], [9, 0, 0], [24, 0, 0]], dtype=torch.int32)
    colors = torch.arange(12, dtype=torch.uint8).reshape(4, 3)
    stream = BytesIO()
    write_vxz(stream, coords, {"rgb": colors}, chunk_size=8, compression="deflate", num_threads=2)

    stream.seek(0)
    info = read_vxz_info(stream)
    assert [chunk["idx"] for chunk in info["chunks"]] == [[0, 0, 0], [1, 0, 0], [3, 0, 0]]
    offset = 0
    for chunk in info["chunks"]:
        start, length = chunk["ptr"]
        assert start == offset
        offset += length
    assert offset == info["compressed_size"]

    stream.seek(0)
    decoded, attributes = read_vxz(stream, num_threads=2)
    assert torch.equal(decoded, coords)
    assert torch.equal(attributes["rgb"], colors)
