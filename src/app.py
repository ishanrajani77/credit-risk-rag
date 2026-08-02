from fastapi import FastAPI
from pydantic import BaseModel
from generate import generate_answer

app = FastAPI()


class AskRequest(BaseModel):
    question: str


@app.post("/ask")
def ask(request: AskRequest):
    # TODO: call generate_answer() using request.question,
    # and return a dict — FastAPI automatically converts a returned
    # dict into a JSON response, no extra work needed.
    # Return something like {"question": ..., "answer": ...}
    answer = generate_answer(request.question)
    return {"question": request.question, "answer": answer}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
