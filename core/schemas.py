from core.typing import BroadcastableFloat


class Parameters:
    _params: dict[str, BroadcastableFloat]

    def __init__(self, params_dict: dict[str, BroadcastableFloat]):
        self._params = params_dict

    def get(self, name: str) -> BroadcastableFloat:
        return self._params.get(name)

    def set(self, name: str, value: BroadcastableFloat):
        self._params[name] = value
