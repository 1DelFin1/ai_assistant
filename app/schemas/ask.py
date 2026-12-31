from pydantic import BaseModel

class ChatRequest(BaseModel):
    question: str

class AgentRequest(BaseModel):
    question: str
    thread_id: int

class AgentResponse(BaseModel):

class ChatResponse(BaseModel):
    answer: str