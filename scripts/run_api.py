"""启动 Feed API（与 main.py 等价，供脚本调用）。"""
import uvicorn
from app.config import get_config_manager

if __name__ == "__main__":
    server_config = get_config_manager().get_server_config()
    host = server_config.get("host", "0.0.0.0")
    port = server_config.get("port", 8001)
    reload = server_config.get("reload", False)
    print(f"启动巧克力 Feed API: {host}:{port}")
    uvicorn.run("main:app", host=host, port=port, reload=reload)
