"""记忆服务共用的小型 JSON 请求接口。"""

import json
import math
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class MemoryServiceError(RuntimeError):
    """ 统一错误接口"""
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status    # 网络状态码


class _NoRedirect(HTTPRedirectHandler):
    """ 保证网络安全，不泄露信息，禁止自动跳转"""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # 不把认证头转发给重定向后的服务。
        return None


def request_json(url: str, method: str, body=None, headers=None, *, timeout=30) -> dict:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("请求超时必须是有限正数")
    # 网址合法性校验
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.fragment:
        raise ValueError("服务地址必须是无认证参数的 HTTP(S) 地址")
    
    request = Request(url, method=method, headers={"Content-Type": "application/json", **(headers or {})},
                      data=None if body is None else json.dumps(body).encode("utf-8"))
    
    try:
        with build_opener(_NoRedirect()).open(request, timeout=timeout) as response:
            raw = response.read(4 * 1024 * 1024 + 1)
        if len(raw) > 4 * 1024 * 1024:
            raise MemoryServiceError("记忆服务响应超过 4 MiB")
        
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise ValueError
        return result
    
    except HTTPError as exc:
        raise MemoryServiceError(f"记忆服务 HTTP {exc.code}，请检查配置或服务状态", exc.code) from None
    
    except (OSError, ValueError):
        # 原始异常可能带有请求地址或认证信息，不向上层透传。
        raise MemoryServiceError("记忆服务连接失败或返回了无效 JSON") from None
