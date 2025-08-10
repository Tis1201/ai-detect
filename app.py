from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

# Model detect cũ
from model import GPT2PPL
model = GPT2PPL()

app = FastAPI()

class DetectRequest(BaseModel):
    sentence: str

@app.post("/detect")
async def detect_text(request: DetectRequest):
    output, analysis = model(sentence=request.sentence)
    return {
        "output": output,
        "analysis": analysis
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
