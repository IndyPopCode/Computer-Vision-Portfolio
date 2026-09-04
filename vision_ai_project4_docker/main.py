# main.py
import uvicorn
import config

if __name__ == "__main__":
    print(f"[SYSTEM] Booting Application on port {config.PORT}...")
    uvicorn.run("api.server:app", host=config.HOST, port=config.PORT, reload=True)