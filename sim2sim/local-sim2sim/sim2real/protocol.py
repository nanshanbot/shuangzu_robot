"""Read-only decoder for the firmware-v1.4 PC telemetry protocol."""

import binascii
import struct
import time
import zlib
from dataclasses import dataclass


GET_STATUS = 0x05
CAL_GET = 0x10
STATE = 0x81
STATUS = 0x82
CALIB = 0x83
DISARMED = 1


def encode_query(kind):
    if kind not in (GET_STATUS, CAL_GET):
        raise ValueError("Only read-only STATUS/CALIB requests are permitted")
    body = bytes((kind, 0))
    return b"\xaa\x55" + body + struct.pack("<H", binascii.crc_hqx(body, 0xFFFF))


class Parser:
    def __init__(self):
        self.buffer = bytearray()

    def feed(self, chunk):
        self.buffer.extend(chunk)
        frames = []
        while True:
            start = self.buffer.find(b"\xaa\x55")
            if start < 0:
                self.buffer[:] = self.buffer[-1:] if self.buffer.endswith(b"\xaa") else b""
                break
            del self.buffer[:start]
            if len(self.buffer) < 4:
                break
            length = self.buffer[3] + 6
            if len(self.buffer) < length:
                break
            body = self.buffer[2:length - 2]
            if binascii.crc_hqx(body, 0xFFFF) != struct.unpack_from("<H", self.buffer, length - 2)[0]:
                del self.buffer[0]
                continue
            frames.append((self.buffer[2], bytes(self.buffer[4:length - 2])))
            del self.buffer[:length]
        return frames


@dataclass(frozen=True)
class State:
    timestamp_us: int
    system: int
    fault: int
    feedback_mask: int
    ready_mask: int
    imu_flags: int
    position: tuple
    velocity: tuple
    motor_errors: tuple
    gyro: tuple
    gravity: tuple
    imu_age_s: float
    received_at: float
    torque: tuple = ()


def decode_state(payload, received_at):
    if len(payload) != 106:
        raise ValueError("Unsupported STATE frame length")
    return State(
        struct.unpack_from("<I", payload, 2)[0], payload[6], struct.unpack_from("<H", payload, 8)[0],
        payload[10], payload[11], payload[12],
        tuple(value * 1e-4 for value in struct.unpack_from("<6h", payload, 14)),
        tuple(value * 1e-3 for value in struct.unpack_from("<6h", payload, 26)),
        struct.unpack_from("<6B", payload, 56),
        tuple(value * 1e-3 for value in struct.unpack_from("<3h", payload, 62)),
        tuple(value / 16384 for value in struct.unpack_from("<3h", payload, 68)),
        struct.unpack_from("<H", payload, 80)[0] * 1e-5, received_at,
        tuple(value * 0.01 for value in struct.unpack_from("<6h", payload, 38)),
    )


def decode_status(payload):
    if len(payload) != 134:
        raise ValueError("Unsupported STATUS frame length")
    transport_errors = tuple(struct.unpack_from("<I", payload, 70 + index * 12)[0] for index in range(6))
    return {
        "firmware": list(payload[:2]), "protocol": payload[2], "system": payload[3],
        "fault": struct.unpack_from("<H", payload, 4)[0],
        "last_fault": struct.unpack_from("<H", payload, 6)[0], "fault_joint": payload[8],
        "calibration_from_flash": bool(payload[9]), "calibration_flags": struct.unpack_from("<H", payload, 10)[0],
        "zero_mask": payload[12], "imu_config_status": payload[13],
        "uptime_ms": struct.unpack_from("<I", payload, 14)[0],
        "imu_baud": struct.unpack_from("<I", payload, 18)[0],
        "imu_frames_ok": struct.unpack_from("<I", payload, 22)[0],
        "imu_checksum_errors": struct.unpack_from("<I", payload, 26)[0],
        "imu_gyro_frames": struct.unpack_from("<I", payload, 30)[0],
        "pc_frames_ok": struct.unpack_from("<I", payload, 34)[0],
        "pc_crc_errors": struct.unpack_from("<I", payload, 38)[0],
        "tick_overruns": struct.unpack_from("<I", payload, 46)[0],
        "state_drops": struct.unpack_from("<I", payload, 50)[0],
        "jump_events": struct.unpack_from("<I", payload, 54)[0],
        "cycle_us_last": struct.unpack_from("<H", payload, 58)[0],
        "cycle_us_max": struct.unpack_from("<H", payload, 60)[0],
        "motor_ok": tuple(struct.unpack_from("<I", payload, 62 + index * 12)[0] for index in range(6)),
        "motor_timeouts": tuple(struct.unpack_from("<I", payload, 66 + index * 12)[0] for index in range(6)),
        "motor_errors": transport_errors,
        "motor_transport_errors": transport_errors,
    }


def decode_calibration(payload):
    if len(payload) != 136:
        raise ValueError("Unsupported CALIB frame length")
    magic, version, size, flags, zero_mask = struct.unpack_from("<IHHHB", payload)
    if (magic, version, size) != (0x32435A53, 2, 136):
        raise ValueError("Unknown calibration format")
    if zlib.crc32(payload[:132]) != struct.unpack_from("<I", payload, 132)[0]:
        raise ValueError("Calibration CRC mismatch")
    return {
        "flags": flags, "zero_mask": zero_mask,
        "motor_ids": struct.unpack_from("<6B", payload, 12),
        "signs": struct.unpack_from("<6b", payload, 18),
        "zero_mod": struct.unpack_from("<6f", payload, 24),
        "boot_reference": struct.unpack_from("<6f", payload, 48),
        "minimum": struct.unpack_from("<6f", payload, 72),
        "maximum": struct.unpack_from("<6f", payload, 96),
        "imu_map": struct.unpack_from("<9b", payload, 120),
    }


class ReadOnlyLink:
    def __init__(self, port):
        import serial

        self.serial = serial.Serial(port, 921600, timeout=0, write_timeout=0.02, exclusive=True)
        self.parser = Parser()
        self.state = None
        self.status = None
        self.calibration = None

    def poll(self):
        for kind, payload in self.parser.feed(self.serial.read(min(self.serial.in_waiting, 8192))):
            if kind == STATE:
                state = decode_state(payload, time.monotonic())
                if self.state is not None:
                    delta = (state.timestamp_us - self.state.timestamp_us) & 0xFFFFFFFF
                    if delta == 0:
                        continue
                    if delta >= 0x80000000:
                        raise RuntimeError("MCU timestamp reversed or controller rebooted")
                self.state = state
            elif kind == STATUS:
                self.status = decode_status(payload)
            elif kind == CALIB:
                self.calibration = decode_calibration(payload)

    def handshake(self):
        for kind in (GET_STATUS, CAL_GET):
            frame = encode_query(kind)
            if self.serial.write(frame) != len(frame):
                raise RuntimeError("Short read-only query write")
        deadline = time.monotonic() + 5
        first_timestamp = None
        first_observed_at = None
        while time.monotonic() < deadline:
            self.poll()
            if self.state is not None and self.status is not None and self.calibration is not None:
                if self.status["firmware"] not in ([1, 4], [1, 5], [1, 6], [1, 7], [1, 8], [1, 9]) or self.status["protocol"] != 2:
                    raise RuntimeError("Requires firmware 1.4 through 1.9 / protocol 2")
                if first_timestamp is None:
                    first_timestamp = self.state.timestamp_us
                    first_observed_at = time.monotonic()
                elif time.monotonic() - first_observed_at >= 0.15 and self.state.timestamp_us != first_timestamp:
                    return
            time.sleep(0.002)
        raise TimeoutError("Read-only STATE/STATUS/CALIB handshake incomplete or telemetry stopped")

    def close(self):
        self.serial.close()
