import uvicorn

from fastapi import FastAPI

from app.api.ask import router as ask_router


app = FastAPI()
app.include_router(ask_router)


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
