from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    DB_USER: str = "postgres"
    DB_PASSWORD: str = "123123qq"
    DB_HOST: str = "localhost"
    DB_PORT: str = "5432"
    DB_NAME: str = "smart_systems_db"

    RAW_DATA_TABLE_NAME: str = "bank_data"
    CLEANED_DATA_TABLE_NAME: str = "cleaned_bank_data"

    @property
    def database_url_sync(self) -> str:
        return f"postgresql://{self.DB_USER}:{self.DB_PASSWORD}@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"


settings = Settings()
