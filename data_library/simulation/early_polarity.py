"""Counter-based Hybrid early-reflection signs shared by the reference and CUDA paths."""
import numpy as np


def early_source_keys(seeds, source_offsets, width):
    """Small per-scene/source keys, independent of source padding and chunking."""
    seeds = np.fromiter((int(seed) & ((1 << 64) - 1) for seed in seeds), dtype=np.uint64)
    scene = seeds.astype(np.uint32) ^ ((seeds >> 32).astype(np.uint32) * np.uint32(0x9E3779B1))
    source = np.asarray(source_offsets, dtype=np.uint32)[:, None] + np.arange(width, dtype=np.uint32)
    return scene[:, None] ^ (source * np.uint32(0xD1B54A35)) ^ np.uint32(0x63D83595)


def early_image_keys(images):
    """Key shoebox image coordinates so changing coverage or enumeration keeps common paths paired."""
    x, y, z = np.asarray(images, dtype=np.int64).astype(np.uint32).T
    return (x * np.uint32(0xC2B2AE3D)) ^ (y * np.uint32(0x165667B1)) ^ (z * np.uint32(0xD3A2646D))


def early_negative_mask(source_keys, image_keys, first_knot, knots, microphones, negative_count):
    """Reference [scene, knot, source, microphone, image] signs using unsigned wraparound."""
    knot = np.arange(first_knot, first_knot + knots, dtype=np.uint32) * np.uint32(0x85EBCA77)
    mic = np.arange(microphones, dtype=np.uint32) * np.uint32(0x27D4EB2F)
    counter = (source_keys[:, None, :, None, None] ^ knot[None, :, None, None, None]
               ^ mic[None, None, None, :, None] ^ image_keys)
    counter ^= counter >> 16
    counter *= np.uint32(0x7FEB352D)
    counter ^= counter >> 15
    counter *= np.uint32(0x846CA68B)
    counter ^= counter >> 16
    return counter <= np.uint32(negative_count - 1)
