import struct
import zlib

MAGIC = b'NZIP'
VERSION = 1

def pack_nzip(latent_bytes, width, height, channels):
    """
    Packs data into .nzip format.
    Header: [4B MAGIC] [1B VERSION] [2B width] [2B height] [1B channels]
    Data: zlib compressed latent_bytes
    """
    header = struct.pack('>4sBHHB', MAGIC, VERSION, width, height, channels)
    compressed_data = zlib.compress(latent_bytes)
    return header + compressed_data

def unpack_nzip(binary_data):
    """
    Unpacks data from .nzip format.
    Returns: (latent_bytes, width, height, channels)
    """
    header_size = struct.calcsize('>4sBHHB')
    if len(binary_data) < header_size:
        raise ValueError("Invalid NZIP file: too small.")
        
    magic, version, width, height, channels = struct.unpack('>4sBHHB', binary_data[:header_size])
    
    if magic != MAGIC:
        raise ValueError("Invalid magic bytes. Not an NZIP file.")
    if version != VERSION:
        raise ValueError(f"Unsupported version: {version}")
        
    compressed_data = binary_data[header_size:]
    latent_bytes = zlib.decompress(compressed_data)
    
    return latent_bytes, width, height, channels
