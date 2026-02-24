"""
Модуль с настройками окружения.
Служит для того, чтобы все настройки лежали в одном месте.
А также для того, чтобы подтягивать переменные из окружения (секретов).

Для того, чтобы переменные сюда подтянулись, нужно создать файл credentials.env
И поместить в него переменные, которые определены в настройках.
Пример находится в файлике credentials.env.example
"""

import os
from base64 import b64encode
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

current_dir = os.path.dirname(os.path.abspath(__file__))
target_dir = os.path.dirname(os.path.dirname(current_dir))
env_file = os.path.join(target_dir, ".env")


class Settings(BaseSettings):
    
    
    KERBEROS_PRINCIPAL: Optional[str] = None
    KERBEROS_PASSWORD: Optional[str] = None
    
    REQUESTS_CA_BUNDLE: Optional[str] = None
    HF_TOKEN: Optional[str] = None
    
    MLFLOW_TRACKING_URI: str
    NO_PROXY: Optional[str] = "backyard.a.mts.ru,localhost,127.0.0.1,::1"

    model_config = SettingsConfigDict(
        env_file=env_file, env_file_encoding="utf-8", frozen=True
    )

    def export_to_env(self, proxy: bool = True):
        
        os.environ['MLFLOW_TRACKING_PASSWORD'] = getattr(self, 'KERBEROS_PASSWORD', None)
        os.environ['MLFLOW_TRACKING_USERNAME'] = getattr(self, 'KERBEROS_PRINCIPAL', None)
        os.environ['MLFLOW_TRACKING_URI'] = getattr(self, 'MLFLOW_TRACKING_URI', None)
        
        os.environ['HF_TOKEN'] = getattr(self, 'HF_TOKEN', None)

        if proxy:
            os.environ['NO_PROXY'] = self.NO_PROXY
            
            os.environ['REQUESTS_CA_BUNDLE'] = getattr(self, 'REQUESTS_CA_BUNDLE', None)
            os.environ['SSL_CERT_FILE'] = getattr(self, 'REQUESTS_CA_BUNDLE', None)

            login = self.KERBEROS_PRINCIPAL
            password = self.KERBEROS_PRINCIPAL
            
            os.environ['HTTP_PROXY'] = f"http://{login}:{password}@bproxy.msk.mts.ru:3131"
            os.environ['HTTPS_PROXY'] = f"http://{login}:{password}@bproxy.msk.mts.ru:3131"


settings = Settings()
