"""TAP file writer for ZX Spectrum.

ZX Spectrum TAP format: each block is a 2-byte little-endian length prefix
followed by the block data. Block data is: flag byte + payload + XOR checksum.

Header block (flag=0x00): type (1) + 10-char filename + data_len (2) + param1 (2) + param2 (2)
Data block (flag=0xFF): raw bytes.
"""

import argparse
import sys
from pathlib import Path


def _xor_checksum(data: bytes) -> int:
    result = 0
    for b in data:
        result ^= b
    return result


def _make_header_block(
    block_type: int,
    filename: str,
    data_len: int,
    param1: int,
    param2: int,
) -> bytes:
    name_bytes = filename.encode("ascii")[:10].ljust(10, b" ")
    payload = bytes([block_type]) + name_bytes
    payload += data_len.to_bytes(2, "little")
    payload += param1.to_bytes(2, "little")
    payload += param2.to_bytes(2, "little")

    flag = 0x00
    content = bytes([flag]) + payload
    checksum = _xor_checksum(content)
    block = content + bytes([checksum])
    return len(block).to_bytes(2, "little") + block


def _make_data_block(payload: bytes) -> bytes:
    flag = 0xFF
    content = bytes([flag]) + payload
    checksum = _xor_checksum(content)
    block = content + bytes([checksum])
    return len(block).to_bytes(2, "little") + block


def _int5(value: int) -> bytes:
    """Spectrum 5-byte integer: 0x00 + sign + lo + hi + 0x00."""
    sign = 0xFF if value < 0 else 0x00
    unsigned = value & 0xFFFF
    return bytes([0x00, sign, unsigned & 0xFF, (unsigned >> 8) & 0xFF, 0x00])


def _basic_line(line_num: int, body: bytes) -> bytes:
    terminated = body + bytes([0x0D])
    return (
        line_num.to_bytes(2, "big")
        + len(terminated).to_bytes(2, "little")
        + terminated
    )


def _make_basic_loader(start_addr: int, load_screen: bool = False) -> bytes:
    """Build BASIC loader, optionally displaying a SCREEN$ block before CODE."""
    clear_val = start_addr - 1
    clear_str = str(clear_val).encode("ascii")
    addr_str = str(start_addr).encode("ascii")

    body = bytearray()
    body += bytes([0xFD])
    body += clear_str + bytes([0x0E]) + _int5(clear_val)
    if load_screen:
        body += bytes([0x3A, 0xEF, 0x22, 0x22, 0x20, 0xAA])
    body += bytes([0x3A, 0xEF, 0x22, 0x22, 0xAF])
    body += bytes([0x3A, 0xF9, 0xC0])
    body += addr_str + bytes([0x0E]) + _int5(start_addr)

    return _basic_line(10, bytes(body))


def write_tap(
    binary_path: str,
    tap_path: str,
    name: str = "beeper",
    start_addr: int = 0x8000,
    screen_path: str | None = None,
) -> None:
    """Write a Spectrum TAP, optionally with a loading screen before CODE."""
    binary_data = Path(binary_path).read_bytes()
    screen_data = Path(screen_path).read_bytes() if screen_path else None
    if screen_data is not None and len(screen_data) != 6912:
        raise ValueError(f"{screen_path}: SCREEN$ data must be exactly 6912 bytes")
    basic = _make_basic_loader(start_addr, load_screen=screen_data is not None)

    tap = bytearray()
    tap += _make_header_block(0, name, len(basic), 10, len(basic))
    tap += _make_data_block(basic)
    if screen_data is not None:
        tap += _make_header_block(3, name, len(screen_data), 0x4000, 0)
        tap += _make_data_block(screen_data)
    tap += _make_header_block(3, name, len(binary_data), start_addr, 0x8000)
    tap += _make_data_block(binary_data)
    Path(tap_path).write_bytes(bytes(tap))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="machine-code binary")
    parser.add_argument("output", help="output TAP file")
    parser.add_argument("--name", default="beeper", help="TAP filename (default: beeper)")
    parser.add_argument(
        "--start-addr",
        type=lambda value: int(value, 0),
        default=0x8000,
        help="machine-code load address (default: 0x8000)",
    )
    parser.add_argument("--screen", help="optional 6912-byte SCREEN$ file loaded before CODE")
    args = parser.parse_args()
    try:
        write_tap(args.input, args.output, args.name, args.start_addr, args.screen)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)
