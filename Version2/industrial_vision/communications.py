from __future__ import annotations

from dataclasses import dataclass
import socket

from .models import CommunicationSettings


@dataclass
class SendResult:
    protocol: str
    success: bool
    message: str


class CommunicationHub:
    """Protocol façade. Fieldbus-specific stacks plug in without touching inspection code."""

    def send(self, payload: str, settings: CommunicationSettings) -> list[SendResult]:
        results = []
        if settings.tcp_enabled:
            try:
                with socket.create_connection((settings.tcp_host, settings.tcp_port), timeout=1.5) as client:
                    client.sendall(payload.encode("utf-8") + b"\r\n")
                results.append(SendResult("TCP", True, f"Sent to {settings.tcp_host}:{settings.tcp_port}"))
            except Exception as exc:
                results.append(SendResult("TCP", False, str(exc)))
        if settings.udp_enabled:
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as client:
                    client.sendto(payload.encode("utf-8"), (settings.udp_host, settings.udp_port))
                results.append(SendResult("UDP", True, f"Sent to {settings.udp_host}:{settings.udp_port}"))
            except Exception as exc:
                results.append(SendResult("UDP", False, str(exc)))
        if settings.modbus_enabled:
            try:
                from pymodbus.client import ModbusTcpClient
                client = ModbusTcpClient(settings.modbus_host, port=settings.modbus_port, timeout=1.5)
                ok = client.connect()
                client.close()
                results.append(SendResult("Modbus TCP", ok, "Connected" if ok else "Connection failed"))
            except Exception as exc:
                results.append(SendResult("Modbus TCP", False, str(exc)))
        if settings.serial_enabled:
            try:
                import serial
                with serial.Serial(settings.serial_port, settings.serial_baud, timeout=1) as port:
                    port.write(payload.encode("utf-8") + b"\r\n")
                results.append(SendResult("Serial", True, f"Sent on {settings.serial_port}"))
            except Exception as exc:
                results.append(SendResult("Serial", False, str(exc)))
        return results

    @staticmethod
    def architecture_status() -> dict[str,str]:
        return {
            "TCP/IP client": "implemented", "UDP": "implemented", "Modbus TCP": "adapter implemented",
            "Serial": "adapter implemented", "EtherNet/IP": "vendor adapter required",
            "PROFINET": "vendor adapter required", "Digital I/O": "camera/PLC adapter required",
        }

