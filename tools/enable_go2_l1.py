#!/usr/bin/env python3
"""Enable the Go2 L1 LiDAR switch through Unitree's native DDS API."""

import argparse
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interface", default="eth0")
    args = parser.parse_args()

    from unitree_sdk2py.core.channel import (
        ChannelFactoryInitialize,
        ChannelPublisher,
    )
    from unitree_sdk2py.idl.default import std_msgs_msg_dds__String_
    from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_

    ChannelFactoryInitialize(0, args.interface)
    publisher = ChannelPublisher("rt/utlidar/switch", String_)
    publisher.Init()
    message = std_msgs_msg_dds__String_()
    message.data = "ON"
    result = publisher.Write(message)
    time.sleep(0.3)
    print(
        "L1 switch ON: interface=%s write=%s" % (args.interface, result),
        flush=True,
    )
    return 0 if result else 1


if __name__ == "__main__":
    raise SystemExit(main())
