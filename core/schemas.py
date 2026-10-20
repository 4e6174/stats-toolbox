class Parameters:
    _params: dict[str, float]

    def __init__(self, params_dict: dict[str, float]):
        self._params = params_dict

    def get(self, name: str) -> float:
        return self._params.get(name)

    def set(self, name: str, value: float):
        self._params[name] = value
