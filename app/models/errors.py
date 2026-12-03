class OpenAIAPIError(Exception):
    """Ошибка API OpenAI"""
    status_code = 400

    def __init__(self, message: str):
        super().__init__(message)
        self.detail = {"error": "OpenAIAPIError", "message": message}

    def __str__(self):
        return f"OpenAIAPIError: {self.args[0]}"


class OpenAITimeoutError(Exception):
    """Таймаут при запросе к OpenAI"""
    status_code = 504

    def __init__(self, message: str = "OpenAI не ответил вовремя"):
        super().__init__(message)
        self.detail = {"error": "OpenAITimeoutError", "message": message}

    def __str__(self):
        return f"OpenAITimeoutError: {self.args[0]}"


class OpenAIResponseError(Exception):
    """Ошибка обработки ответа от OpenAI"""
    status_code = 502

    def __init__(self, message: str):
        super().__init__(message)
        self.detail = {"error": "OpenAIResponseError", "message": message}

    def __str__(self):
        return f"OpenAIResponseError: {self.args[0]}"


class InternalServerError(Exception):
    """Внутренняя ошибка сервера"""
    status_code = 500

    def __init__(self, message: str = "Произошла непредвиденная ошибка"):
        super().__init__(message)
        self.detail = {"error": "InternalServerError", "message": message}

    def __str__(self):
        return f"InternalServerError: {self.args[0]}"
