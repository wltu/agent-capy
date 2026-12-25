DEFAULT_PORT = 8080


def parse_port(raw: str) -> int:
    raise NotImplementedError("F001: implement parse_port")


def parse_port_range(spec: str) -> tuple[int, int]:
    raise NotImplementedError("F001: implement parse_port_range")
