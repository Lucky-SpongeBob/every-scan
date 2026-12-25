#!/usr/bin/env python3
"""Carry panorama UDP datagrams across the project's TCP-only SSH tunnels."""

import argparse
import asyncio
import socket
import struct


MAX_FRAME_BYTES = 65535
FRAME_HEADER = struct.Struct("!I")


def encode_frame(payload):
    data = bytes(payload)
    if not data or len(data) > MAX_FRAME_BYTES:
        raise ValueError("panorama UDP payload size is out of range")
    return FRAME_HEADER.pack(len(data)) + data


class UdpToTcpProtocol(asyncio.DatagramProtocol):
    def __init__(self, queue):
        self.queue = queue

    def datagram_received(self, data, _address):
        if not data or len(data) > MAX_FRAME_BYTES:
            return
        if self.queue.full():
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            self.queue.put_nowait(bytes(data))
        except asyncio.QueueFull:
            pass


async def run_udp_to_tcp(args):
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue(maxsize=max(1, args.queue_size))
    transport, _ = await loop.create_datagram_endpoint(
        lambda: UdpToTcpProtocol(queue),
        local_addr=(args.listen_host, args.listen_port),
    )
    writer = None
    try:
        while True:
            if writer is None or writer.is_closing():
                try:
                    _, writer = await asyncio.open_connection(
                        args.connect_host,
                        args.connect_port,
                    )
                    print(
                        "UDP relay connected: %s:%d -> %s:%d"
                        % (
                            args.listen_host,
                            args.listen_port,
                            args.connect_host,
                            args.connect_port,
                        ),
                        flush=True,
                    )
                except OSError as exc:
                    writer = None
                    print(
                        "UDP relay waiting for TCP tunnel: %s" % exc,
                        flush=True,
                    )
                    await asyncio.sleep(0.5)
                    continue
            try:
                payload = await asyncio.wait_for(
                    queue.get(),
                    timeout=1.0,
                )
            except asyncio.TimeoutError:
                continue
            try:
                writer.write(encode_frame(payload))
                await writer.drain()
            except (ConnectionError, OSError) as exc:
                print(
                    "UDP relay TCP connection lost: %s" % exc,
                    flush=True,
                )
                writer.close()
                try:
                    await writer.wait_closed()
                except (ConnectionError, OSError):
                    pass
                writer = None
    finally:
        transport.close()
        if writer is not None:
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, OSError):
                pass


async def run_tcp_to_udp(args):
    loop = asyncio.get_running_loop()
    remote_address = (
        socket.gethostbyname(args.remote_host),
        args.remote_port,
    )
    udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_socket.setblocking(False)
    udp_socket.connect(remote_address)

    async def handle(reader, writer):
        try:
            while True:
                header = await reader.readexactly(FRAME_HEADER.size)
                (size,) = FRAME_HEADER.unpack(header)
                if size <= 0 or size > MAX_FRAME_BYTES:
                    raise ValueError("invalid panorama relay frame")
                payload = await reader.readexactly(size)
                await loop.sock_sendall(udp_socket, payload)
        except (
            asyncio.IncompleteReadError,
            ConnectionError,
            OSError,
            ValueError,
        ):
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, OSError):
                pass

    server = await asyncio.start_server(
        handle,
        args.listen_host,
        args.listen_port,
    )
    print(
        "TCP relay listening: %s:%d -> UDP %s:%d"
        % (
            args.listen_host,
            args.listen_port,
            remote_address[0],
            remote_address[1],
        ),
        flush=True,
    )
    try:
        async with server:
            await server.serve_forever()
    finally:
        udp_socket.close()


def build_parser():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True)
    udp_to_tcp = subparsers.add_parser("udp-to-tcp")
    udp_to_tcp.add_argument("--listen-host", default="127.0.0.1")
    udp_to_tcp.add_argument("--listen-port", type=int, required=True)
    udp_to_tcp.add_argument("--connect-host", default="127.0.0.1")
    udp_to_tcp.add_argument("--connect-port", type=int, required=True)
    udp_to_tcp.add_argument("--queue-size", type=int, default=32)

    tcp_to_udp = subparsers.add_parser("tcp-to-udp")
    tcp_to_udp.add_argument("--listen-host", default="127.0.0.1")
    tcp_to_udp.add_argument("--listen-port", type=int, required=True)
    tcp_to_udp.add_argument("--remote-host", required=True)
    tcp_to_udp.add_argument("--remote-port", type=int, required=True)
    return parser


def main():
    args = build_parser().parse_args()
    if args.mode == "udp-to-tcp":
        asyncio.run(run_udp_to_tcp(args))
    else:
        asyncio.run(run_tcp_to_udp(args))


if __name__ == "__main__":
    main()
