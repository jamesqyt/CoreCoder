"""可反馈给模型的稳定校验错误码，不携带原始消息或服务凭据。"""


class MemoryValidationError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


class MemoryModelError(RuntimeError):
    """标明模型调用边界，保留异常类型但不传播地址、密钥或响应正文。"""
    def __init__(self, error):
        self.code = type(error).__name__
        super().__init__("记忆提取模型调用失败：" + self.code)
