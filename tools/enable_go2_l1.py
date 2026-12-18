#!/usr/bin/env python3
"""Enable the Go2 L1 LiDAR switch through Unitree's native DDS API."""

import argparse
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interface", default="eth0")
    parser.add_argument(
        "--retry-seconds",
        type=float,
        default=0.0,
        help="retry DDS initialization for this many seconds",
    )
    parser.add_argument("--retry-delay", type=float, default=2.0)
    args = parser.parse_args()

    from unitree_sdk2py.core.channel import (
        ChannelFactoryInitialize,
        ChannelPublisher,
    )
    from unitree_sdk2py.idl.default import std_msgs_msg_dds__String_
    from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_

    deadline = time.monotonic() + max(0.0, args.retry_seconds)
    attempt = 0
    last_error = "L1 switch write failed"

    while True:
        attempt += 1
        try:
            ChannelFactoryInitialize(0, args.interface)
            publisher = ChannelPublisher("rt/utlidar/switch", String_)
            publisher.Init()
            message = std_msgs_msg_dds__String_()
            message.data = "ON"

            # A false return can occur during the short interval after the DDS
            # channel is created but before the robot-side subscriber is ready.
            for _ in range(3):
                result = publisher.Write(message)
                if result:
                    time.sleep(0.3)
                    print(
                        "L1 switch ON: interface=%s attempt=%d write=%s"
                        % (args.interface, attempt, result),
                        flush=True,
                    )
                    return 0
                time.sleep(0.5)
            last_error = "L1 switch write returned false"
        except Exception as exc:  # SDK init can fail briefly during boot
            last_error = "%s: %s" % (type(exc).__name__, exc)

        if time.monotonic() >= deadline:
            print(
                "L1 switch ON failed after %d attempt(s): %s"
                % (attempt, last_error),
                file=sys.stderr,
                flush=True,
            )
            return 1

        time.sleep(max(0.2, args.retry_delay))


if __name__ == "__main__":
    raise SystemExit(main())
