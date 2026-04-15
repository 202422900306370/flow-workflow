"""
HMAC authentication module for iFlytek Spark Chat API.

This module implements the HMAC-SHA256 authentication mechanism required
for accessing the Spark Chat WebSocket API endpoints.
"""

import base64
import datetime
import hashlib
import hmac
from time import mktime
from urllib.parse import urlencode, urlparse
from wsgiref.handlers import format_date_time


class SparkChatHmacAuth:
    """
    HMAC authentication handler for Spark Chat API.

    This class handles the generation of authenticated URLs for Spark Chat API
    using HMAC-SHA256 signature mechanism as required by iFlytek's API.
    """

    def __init__(self, url: str, api_key: str, api_secret: str):
        """
        Initialize the HMAC authentication handler.

        :param url: The base URL for the Spark Chat API endpoint
        :param api_key: The API key for authentication
        :param api_secret: The API secret for HMAC signature generation
        """
        self.url = url
        self.api_key = api_key
        self.api_secret = api_secret

    """
    为连接Spark Chat API生成认证URL，包含HMAC-SHA256签名参数
    """
    def create_url(self) -> str:
        """
        Create an authenticated URL for Spark Chat API access.

        This method implements the HMAC-SHA256 authentication flow:
        1. Parse the URL to extract host and path
        2. Generate RFC1123 formatted timestamp
        3. Create signature string with host, date, and request line
        4. Generate HMAC-SHA256 signature using the API secret
        5. Encode authorization header with base64
        6. Append authentication parameters to the URL

        :return: Authenticated URL with HMAC signature parameters
        """
        # Parse URL information
        parsed_url = urlparse(url=self.url)
        # 获取主机名
        host = parsed_url.netloc
        # 获取路径
        path = parsed_url.path

        # 生成RFC1123格式的时间戳
        now = datetime.datetime.now()
        date = format_date_time(mktime(now.timetuple()))

        # 构建签名字符串
        signature_origin = "host: " + host + "\n"
        signature_origin += "date: " + date + "\n"
        signature_origin += "GET " + path + " HTTP/1.1"

        # 对签名字符串进行HMAC-SHA256加密，得到原始签名，该二进制码只有拥有密钥才能解密
        signature_sha = hmac.new(
            self.api_secret.encode("utf-8"),
            signature_origin.encode("utf-8"),
            digestmod=hashlib.sha256,
        ).digest()

        # 对加密的二进制码进行Base64编码，得到最终字符串形式的签名
        signature_sha_base64 = base64.b64encode(signature_sha).decode(encoding="utf-8")
        # 构建认证元数据字符串
        algorithm = 'algorithm="hmac-sha256"'
        header_text = 'headers="host date request-line"'
        authorization_origin = f'api_key="{self.api_key}", {algorithm}, {header_text}, signature="{signature_sha_base64}"'
        # 对认证元数据字符串进行Base64编码，得到最终的Authorization
        authorization = base64.b64encode(authorization_origin.encode("utf-8")).decode(
            encoding="utf-8"
        )

        # 生成最终WebSocket URL，包含认证参数
        v = {"authorization": authorization, "date": date, "host": host}
        url = self.url + "?" + urlencode(v)

        return url
